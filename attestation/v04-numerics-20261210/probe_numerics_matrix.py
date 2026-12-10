"""M1: accuracy of every precision mode on every input family, against an FP64 reference.

  python probe_numerics_matrix.py ref  OUT.npz
  python probe_numerics_matrix.py kern OUT.npz OUT.json
CPU interpret mode (bf16x3 is emulated; the MXU accumulates differently, so TPU
confirmation is separate). Reduced shape B=1 H=1 L=256 D=128.

Input families: natural (layer-like small decay), g=-5 (domain edge), and two
ADVERSARIAL ones with nearly identical unit keys and erase gate ~1 (the worst
case for the WY triangular system), with and without decay.
For each gradient the first AdamW step u = g/(|g|+1e-8) is compared too: that is
where small gradient errors become large update errors.
"""
import json
import os
import sys

sys.path.insert(0, os.environ["ATOMIC_OPS"])
import numpy as np
import jax

mode = sys.argv[1]
if mode == "ref":
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

B, H, L, D = 1, 1, 256, int(os.environ.get("PROBE_D", "128"))
SEEDS = (30, 31)
CASES = os.environ.get("PROBE_CASES", "natural,edge5,collinear,collinear_decay").split(",")
LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
GRADS = LABELS[2:]
EPS = 1e-8


def inputs(seed, case):
    rng = np.random.default_rng(seed)
    shape = (B, H, L, D)
    q, k, v, w, b, g = [rng.standard_normal(shape, dtype=np.float32) for _ in range(6)]
    h0 = rng.standard_normal((B, H, D, D), dtype=np.float32) * .01
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    if case.startswith("collinear"):
        base = rng.standard_normal((1, 1, 1, D), dtype=np.float32)
        k = base + 1e-3 * k                       # nearly identical keys
        bb = np.full(shape, .999, np.float32)     # erase gate ~ 1: beta*|k|^2 ~ 1
        ww = np.full(shape, .5, np.float32)
        gg = np.zeros(shape, np.float32) if case == "collinear" else np.full(shape, -.05, np.float32)
    else:
        bb, ww = .5 + .2 * np.tanh(b), .5 + .2 * np.tanh(w)
        gg = -.012 - .008 * np.tanh(g) if case == "natural" else np.full(shape, -5.0, np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    return [q, k, v * .2, ww, bb, gg.astype(np.float32), h0]


def serial(q, k, v, w, b, g, h):
    def step(h, a):
        q, k, v, w, b, g = a
        h = h * jnp.exp(g)[..., None]
        val = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * val[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def vjps(fn):
    def f(xs, cot):
        ys, pull = jax.vjp(fn, *xs)
        return ys + pull(cot)
    return jax.jit(f)


if mode == "ref":
    out, f = {}, vjps(serial)
    for s in SEEDS:
        for c in CASES:
            xs = [jnp.asarray(x, jnp.float64) for x in inputs(s, c)]
            for lab, a in zip(LABELS, f(xs, (xs[2], xs[-1]))):
                assert a.dtype == jnp.float64
                out[f"{s}_{c}_{lab}"] = np.asarray(a)
            print("ref", s, c, flush=True)
    np.savez_compressed(sys.argv[2], **out)
else:
    from atomic_gdn2 import make_blr_trainable, make_cfg
    ref = np.load(sys.argv[2])
    base = make_cfg(interpret=True, wy_eps=0.0)
    cfgs = {
        "highest_all": base.with_(solve_dot_mode="highest", b3_dot_mode="highest"),
        "production": base,                                              # highest / bf16x3 / bf16x3
        "all_bf16x3": base.with_(dot_mode="bf16x3"),
        "b3_bf16": base.with_(b3_dot_mode="bf16"),
        "all_bf16": base.with_(dot_mode="bf16", solve_dot_mode="bf16", b3_dot_mode="bf16"),
        "production_wy1e-3": base.with_(wy_eps=1e-3),
    }
    only = os.environ.get("PROBE_CONFIGS")
    if only:
        cfgs = {k: v for k, v in cfgs.items() if k in only.split(",")}
    rows = {}
    for name, cfg in cfgs.items():
        f = vjps(make_blr_trainable(cfg, 1.0))
        for s in SEEDS:
            for c in CASES:
                xs = [jnp.asarray(x) for x in inputs(s, c)]
                got = f(xs, (xs[2], xs[-1]))
                row = {"rel": {}, "adam": {}}
                for lab, a in zip(LABELS, got):
                    x, y = np.asarray(a, np.float64), ref[f"{s}_{c}_{lab}"]
                    row["rel"][lab] = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))
                    row["rel"][lab] = row["rel"][lab] if np.isfinite(x).all() else float("inf")
                    if lab in GRADS:
                        ux, uy = x / (np.abs(x) + EPS), y / (np.abs(y) + EPS)
                        nz = np.abs(y) > 0
                        row["adam"][lab] = {
                            "upd_rel_l2": float(np.linalg.norm(ux - uy) / max(np.linalg.norm(uy), 1e-300)),
                            "flip_frac": float(np.mean(np.sign(x[nz]) != np.sign(y[nz]))),
                            "big_err_frac": float(np.mean(np.abs(ux - uy) > 0.1)),
                            "near_zero_frac": float(np.mean(np.abs(y) < 1e-7)),
                            "ref_max_abs": float(np.abs(y).max())}
                rows[f"{name}|seed{s}|{c}"] = row
                r = row["rel"]
                print(f"{name:18s} s{s} {c:16s} o={r['o']:.1e} h={r['h']:.1e} dq={r['dq']:.1e} dk={r['dk']:.1e} "
                      f"dg={r['dg']:.1e} db={r['db']:.1e} | adam dg upd={row['adam']['dg']['upd_rel_l2']:.1e} "
                      f"flip={row['adam']['dg']['flip_frac']:.3f}", flush=True)
        with open(sys.argv[3], "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
print("DONE")
