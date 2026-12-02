"""Validate the bs2=16 preset on TPU and resolve decode cost.

  ref REPO OUT.npz | acc REPO OUT.json | decode REPO OUT.json
EDGE_* variables shrink sizes for the local interpret smoke.
"""
import json
import os
import sys
import time
import traceback
import warnings

mode, repo, out = sys.argv[1:4]
sys.path.insert(0, repo)
import jax  # noqa: E402

if mode == "ref":
    jax.config.update("jax_enable_x64", True)
else:
    jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

E = os.environ.get
D, L = int(E("EDGE_D", "128")), int(E("EDGE_L", "256"))
HEADS = [int(x) for x in E("EDGE_H", "1,16").split(",")]
SEEDS = [int(x) for x in E("EDGE_SEEDS", "30,31").split(",")]
DECAYS = E("EDGE_DECAYS", "natural,mixed,4.5,4.6,4.7,4.8,4.9,5").split(",")
TOKENS, REPEATS = int(E("EDGE_TOKENS", "256")), int(E("EDGE_REPEATS", "20"))
BATCHES = [int(x) for x in E("EDGE_B", "1,8,32").split(",")]
INTERPRET = E("EDGE_INTERPRET") == "1"
LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
LIMIT = 5e-3


def inputs(B, H, L, seed, decay):
    rng = np.random.default_rng(seed)
    shape = (B, H, L, D)
    q, k, v, w, b, g = [rng.standard_normal(shape, dtype=np.float32) for _ in range(6)]
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8
    h0 = rng.standard_normal((B, H, D, D), dtype=np.float32) * .01
    if decay == "natural":
        g = -.012 - .008 * np.tanh(g)
    elif decay == "mixed":  # half the channels slow, half at random strong decay up to the edge
        g = np.where(rng.random((1, 1, 1, D)) < .5, -.012, -5.0 * rng.random(shape))
    else:
        g = np.full(shape, -float(decay))
    return [q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b), g.astype(np.float32), h0]


def step(h, x):
    q, k, v, w, b, g = x
    h = h * jnp.exp(g)[..., None]
    value = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
    h = h + k[..., None] * value[..., None, :]
    return h, jnp.sum(q[..., None] * h, axis=-2)


def serial(q, k, v, w, b, g, h):
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def vjps(fn):
    def f(xs, cot):
        ys, pull = jax.vjp(fn, *xs)
        return ys + pull(cot)
    return jax.jit(f)


def save(r):
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=1)


if mode == "ref":
    arrays, f = {}, vjps(serial)
    with jax.default_device(jax.devices("cpu")[0]):
        for H in HEADS:
            for s in SEEDS:
                for d in DECAYS:
                    xs = [jnp.asarray(x, jnp.float64) for x in inputs(1, H, L, s, d)]
                    res = f(xs, (xs[2], xs[-1]))
                    assert all(a.dtype == jnp.float64 for a in res)
                    arrays.update({f"{H}_{s}_{d}_{n}": np.asarray(a) for n, a in zip(LABELS, res)})
        # directional finite difference of the reference itself (independent of autodiff)
        xs = [jnp.asarray(x, jnp.float64) for x in inputs(1, 1, L, SEEDS[0], "5")]
        cot = (xs[2], xs[-1])
        obj = lambda x: sum(jnp.vdot(a, c) for a, c in zip(serial(*x), cot))
        rng, eps, rows = np.random.default_rng(0), 1e-5, {}
        grads = f(xs, cot)[2:]
        for i, n in enumerate(LABELS[2:]):
            u = jnp.asarray(rng.standard_normal(xs[i].shape))
            p, m = list(xs), list(xs)
            p[i], m[i] = xs[i] + eps * u, xs[i] - eps * u
            fd, ad = float((obj(p) - obj(m)) / (2 * eps)), float(jnp.vdot(grads[i], u))
            rows[n] = abs(fd - ad) / max(abs(ad), 1e-300)
        arrays["fd_rel"] = np.array(list(rows.values()))
        print("reference FD rel:", {k: f"{v:.1e}" for k, v in rows.items()})
    np.savez_compressed(out, **arrays)
else:
    from atomic_gdn2 import make_blr_trainable, make_cfg
    rep = {"env": {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "interpret": INTERPRET}, "rows": {}}
    warnings.simplefilter("ignore")
    if mode == "acc":
        ref = np.load(os.environ["EDGE_REF"])
        base = make_cfg(interpret=INTERPRET)
        assert (base.bs2, base.g_max, base.diag) == (16, 5.0, "btl"), base
        cfgs = {"default_wy1e-3": base, "default_wy0": base.with_(wy_eps=0.),
                "control_old_bs2_32_wy0": base.with_(bs2=32, wy_eps=0.)}
        for H in HEADS:
            for name, cfg in cfgs.items():
                f = vjps(make_blr_trainable(cfg, 1.0))
                for s in SEEDS:
                    for d in DECAYS:
                        key = f"H{H}|{name}|seed{s}|{d}"
                        try:
                            xs = [jnp.asarray(x) for x in inputs(1, H, L, s, d)]
                            row = {}
                            for n, a in zip(LABELS, f(xs, (xs[2], xs[-1]))):
                                x, y = np.asarray(a, np.float64), ref[f"{H}_{s}_{d}_{n}"]
                                row[n] = {"rel_l2": float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300)),
                                          "max_abs": float(np.abs(x - y).max()), "ref_norm": float(np.linalg.norm(y)),
                                          "finite": bool(np.isfinite(x).all())}
                            ok = all(r["finite"] and r["rel_l2"] <= LIMIT for r in row.values())
                            rep["rows"][key] = {"pass": ok, "metrics": row}
                            print(key, ok, f"dg={row['dg']['rel_l2']:.1e}", flush=True)
                        except Exception:
                            rep["rows"][key] = {"pass": False, "error": traceback.format_exc()[-2500:]}
                            print(key, "ERROR", flush=True)
                        save(rep)
    else:
        from atomic_gdn2.inference import decode_step
        cfg = make_cfg(interpret=INTERPRET)

        def plain(h, x):
            return step(h, x)

        def pallas(h, x):
            q, k, v, w, b, g = x
            o, h = decode_step(q, k, v, w, b, g, h, 1.0, cfg=cfg)
            return h, o
        for H in HEADS:
            for B in BATCHES:
                xs = [jnp.asarray(x) for x in inputs(B, H, TOKENS, 31, "natural")]
                seq = tuple(jnp.moveaxis(t, 2, 0) for t in xs[:-1])
                one = tuple(t[0] for t in seq)
                empty = jax.jit(lambda h: h[..., :1, :1] + 0)
                exes = {"plain": jax.jit(lambda h, s: jax.lax.scan(plain, h, s)),
                        "pallas": jax.jit(lambda h, s: jax.lax.scan(pallas, h, s))}
                singles = {"plain": jax.jit(plain), "pallas": jax.jit(pallas)}
                got = {}
                for rnd, order in enumerate((("plain", "pallas"), ("pallas", "plain"))):
                    for n in order:
                        key = f"H{H}|B{B}|{n}|round{rnd}"
                        try:
                            row = {}
                            for label, call in (("scan", lambda n=n: exes[n](xs[-1], seq)),
                                                ("single", lambda n=n: singles[n](xs[-1], one)),
                                                ("empty", lambda: empty(xs[-1]))):
                                for _ in range(3):
                                    jax.block_until_ready(call())
                                ts = []
                                for _ in range(REPEATS):
                                    t = time.perf_counter()
                                    jax.block_until_ready(call())
                                    ts.append((time.perf_counter() - t) * 1e3)
                                row[label + "_ms"] = float(np.median(ts))
                            row["scan_ms_per_token"] = row["scan_ms"] / TOKENS
                            got[n] = [np.asarray(a, np.float64) for a in exes[n](xs[-1], seq)]
                            rep["rows"][key] = row
                            print(key, row, flush=True)
                        except Exception:
                            rep["rows"][key] = {"error": traceback.format_exc()[-2500:]}
                            print(key, "ERROR", flush=True)
                        save(rep)
                if len(got) == 2:
                    rep["rows"][f"H{H}|B{B}|parity"] = {
                        n: {"rel_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)), "ref_norm": float(np.linalg.norm(b))}
                        for n, a, b in zip(("h", "o"), got["pallas"], got["plain"])}
    save(rep)
print("DONE", mode)
