"""TPU A/B for the strong-decay gradient blocker (roadmap M1.7 / M2).

Modes (each in its own process):
  ref   REPO OUT    FP64 token-serial reference on CPU (all accuracy cases)
  acc   REPO OUT    seven VJPs of every config vs the FP64 reference
  perf  REPO OUT    forward and forward+VJP timing per config and shape

Every config is gated against the reference on its own, and timing runs for all
configs regardless of accuracy results (the 2026-11-29 campaign lost candidate
timings because a failing baseline blocked them). Sizes can be shrunk through
AB_* environment variables for local interpret-mode checks.
"""
import json
import os
import sys
import time
import traceback

mode, repo, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)

import jax  # noqa: E402

if mode == "ref":
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ints = lambda name, default: tuple(int(x) for x in os.environ.get(name, default).split(","))
ACC_L, ACC_D = ints("AB_ACC_L", "256")[0], ints("AB_ACC_D", "128")[0]
SEEDS = ints("AB_SEEDS", "30,31")
DECAYS = tuple(None if x == "none" else float(x)
               for x in os.environ.get("AB_DECAYS", "none,1,3,4,4.5,5").split(","))
PERF_HEADS, PERF_L = ints("AB_PERF_H", "6,16"), ints("AB_PERF_L", "2048,4096")
PERF_B, PERF_D = ints("AB_PERF_B", "4")[0], ints("AB_PERF_D", "128")[0]
REPEATS = ints("AB_REPEATS", "20")[0]
INTERPRET = os.environ.get("AB_INTERPRET") == "1"
LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
LIMIT = 5e-3  # same per-output relative-L2 limit as the campaign ablations


def inputs(B, H, L, D, seed, decay):
    """Same recipe as the campaign: normalized q/k, v*0.2, gates 0.5+-0.2, h0*0.01."""
    rng = np.random.default_rng(seed)
    shape = (B, H, L, D)
    q, k, v, w, b, g = [rng.standard_normal(shape, dtype=np.float32) for _ in range(6)]
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8
    h0 = rng.standard_normal((B, H, D, D), dtype=np.float32) * .01
    g = -.012 - .008 * np.tanh(g) if decay is None else np.full(shape, -decay, np.float32)
    return [q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b), g.astype(np.float32), h0]


def serial(q, k, v, w, b, g, h):
    def step(h, args):
        q, k, v, w, b, g = args
        h = h * jnp.exp(g)[..., None]
        value = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * value[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def run(fn, xs, cot):
    ys, pull = jax.vjp(fn, *xs)
    return ys + pull(cot)


def configs(wy_eps=None):
    from atomic_gdn2.config import make_cfg

    kw = {"interpret": INTERPRET}
    if wy_eps is not None:
        kw["wy_eps"] = wy_eps
    base = make_cfg(**kw)  # production preset: bt=128, bs2=32, btl, g_max=5
    assert base.g_max == 5.0 and base.bs2 == 32 and base.diag == "btl", base
    out = {"btl_bs2_32": base,
           "btl_bs2_16": base.with_(bs2=16),   # g_max stays 5.0: half span 40 instead of 80
           "lean_bs2_32": base.with_(diag="lean")}
    assert all(c.g_max == 5.0 for c in out.values())
    return out


def save(report):
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)


if mode == "ref":
    cpu = jax.devices("cpu")[0]
    arrays = {}
    with jax.default_device(cpu):
        f = jax.jit(lambda xs, cot: run(serial, xs, cot))
        for seed in SEEDS:
            for decay in DECAYS:
                xs = [jnp.asarray(x, jnp.float64) for x in inputs(1, 1, ACC_L, ACC_D, seed, decay)]
                for lab, arr in zip(LABELS, f(xs, (xs[2], xs[-1]))):
                    assert arr.dtype == jnp.float64
                    arrays[f"{seed}_{decay}_{lab}"] = np.asarray(arr)
                print("ref", seed, decay, flush=True)
    np.savez(out, **arrays)
else:
    from atomic_gdn2 import make_blr_trainable

    # same global setting as the 2026-11-29 campaign, so the numbers are comparable
    jax.config.update("jax_default_matmul_precision", "highest")
    report = {"mode": mode, "env": {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
                                    "interpret": INTERPRET, "default_matmul_precision": "highest"}, "rows": {}}
    if mode == "acc":
        ref = np.load(os.environ["AB_REF"])
        # wy_eps=0 isolates the kernel error; 1e-3 is the shipped default
        for wy_eps in (0.0, 1e-3):
            for name, cfg in configs(wy_eps).items():
                try:
                    fn = make_blr_trainable(cfg, 1.0)
                    compiled = jax.jit(lambda xs, ct, fn=fn: run(fn, xs, ct))
                except Exception:
                    report["rows"][f"{name}|wy={wy_eps}"] = {"error": traceback.format_exc()[-3000:]}
                    continue
                for seed in SEEDS:
                    for decay in DECAYS:
                        key = f"{name}|wy={wy_eps}|seed={seed}|decay={decay}"
                        try:
                            xs = [jnp.asarray(x) for x in inputs(1, 1, ACC_L, ACC_D, seed, decay)]
                            got = compiled(xs, (xs[2], xs[-1]))
                            row = {}
                            for lab, arr in zip(LABELS, got):
                                y = ref[f"{seed}_{decay}_{lab}"]
                                x = np.asarray(arr, np.float64)
                                row[lab] = {"rel_l2": float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300)),
                                            "max_abs": float(np.max(np.abs(x - y))),
                                            "ref_norm": float(np.linalg.norm(y)),
                                            "finite": bool(np.isfinite(x).all())}
                            ok = all(r["finite"] and r["rel_l2"] <= LIMIT for r in row.values())
                            report["rows"][key] = {"pass": ok, "metrics": row}
                            print(f"{key}: pass={ok} dg={row['dg']['rel_l2']:.2e} db={row['db']['rel_l2']:.2e}",
                                  flush=True)
                        except Exception:
                            report["rows"][key] = {"pass": False, "error": traceback.format_exc()[-3000:]}
                            print(key, "ERROR", flush=True)
                        save(report)
    else:
        def measure(exe, args):
            for _ in range(3):
                jax.block_until_ready(exe(*args))
            samples = []
            for _ in range(REPEATS):
                t = time.perf_counter()
                jax.block_until_ready(exe(*args))
                samples.append((time.perf_counter() - t) * 1000)
            return {"median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)),
                    "samples_ms": samples}

        names = list(configs())
        for H in PERF_HEADS:
            for L in PERF_L:
                xs = tuple(jnp.asarray(x) for x in inputs(PERF_B, H, L, PERF_D, 31, None))
                cot = (xs[2], xs[-1])
                # two rounds in opposite order inside one session
                for rnd, order in enumerate((names, names[::-1])):
                    for name in order:
                        cfg = configs()[name]
                        for kind in ("forward", "forward_plus_vjp"):
                            key = f"B{PERF_B}_H{H}_L{L}_D{PERF_D}|{name}|{kind}|round{rnd}"
                            try:
                                fn = make_blr_trainable(cfg, 1.0)
                                if kind == "forward":
                                    f, args = (lambda *a, fn=fn: fn(*a)), xs
                                else:
                                    f, args = (lambda xx, ct, fn=fn: run(fn, xx, ct)), (xs, cot)
                                t = time.perf_counter()
                                exe = jax.jit(f).lower(*args).compile()
                                row = {"compile_s": time.perf_counter() - t}
                                mem = exe.memory_analysis()
                                row["temp_bytes"] = getattr(mem, "temp_size_in_bytes", None)
                                row.update(measure(exe, args))
                                report["rows"][key] = row
                                print(f"{key}: {row['median_ms']:.3f} ms", flush=True)
                            except Exception:
                                report["rows"][key] = {"error": traceback.format_exc()[-3000:]}
                                print(key, "ERROR", flush=True)
                            save(report)
    save(report)
print("DONE", mode)
