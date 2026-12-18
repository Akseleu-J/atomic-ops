"""T16: the hybrid fused forward (BLRConfig.fused) equals the three-kernel forward
(same residuals to float32 rounding) and passes the FP64 gate at g=-g_max."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable, make_cfg
from atomic_gdn2.fwd import build_scores, wy_solve_leafbatched, recompute_and_scan_slim
from atomic_gdn2.fwd.fused import fused_forward

LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")


def _inputs(B=1, H=2, L=384, D=128, seed=5, decay=None):
    rng = np.random.default_rng(seed)
    shape = (B, H, L, D)
    q, k, v, w, b, g = (rng.standard_normal(shape, dtype=np.float32) for _ in range(6))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    g = (-.012 - .008 * np.tanh(g)) if decay is None else np.full(shape, -decay, np.float32)
    h0 = rng.standard_normal((B, H, D, D), dtype=np.float32) * .01
    return tuple(map(jnp.asarray, (q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b), g, h0)))


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def test_fused_matches_three_kernel_forward():
    cfg = make_cfg(interpret=True)
    q, k, v, w, b, g, h0 = _inputs()
    ch = lambda t: t.reshape(t.shape[0], t.shape[1], -1, cfg.bt, t.shape[-1])
    q, k, v, w, b, g = map(ch, (q, k, v, w, b, g))
    gc = jnp.cumsum(g, axis=-2)
    Aqk, Akk = build_scores(q, k, b, gc, 1.0, cfg)
    A = wy_solve_leafbatched(Akk, cfg)
    ref = recompute_and_scan_slim(Aqk, q, k, v, w, b, gc, A, 1.0, h0, cfg)
    ref.update(gc=gc, Aqk=Aqk, A=A)
    got = fused_forward(q, k, v, w, b, g, 1.0, h0, cfg)
    err = {n: _rel(got[n], ref[n]) for n in ("o", "h_final", "gc", "Aqk", "A", "h_pre_all", "v_new_all", "gc_last")}
    assert max(err.values()) < 1e-5, err


def _serial(q, k, v, w, b, g, h):
    def step(h, a):
        q, k, v, w, b, g = a
        h = h * jnp.exp(g)[..., None]
        val = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * val[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


@pytest.mark.parametrize("fused", [True, False])     # the default and the `base` preset
def test_trainable_vjps_at_domain_edge(fused):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = make_cfg(interpret=True, wy_eps=0.0, fused=fused)
    xs = _inputs(H=1, L=256, seed=31, decay=cfg.g_max)

    def run(fn):
        def f(x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull((x[2], x[-1]))
        return jax.jit(f)(xs)
    err = {n: _rel(a, r) for n, a, r in zip(LABELS, run(make_blr_trainable(cfg, 1.0)), run(_serial))}
    assert max(err.values()) < 5e-3, err


def test_fused_group_size_does_not_change_results():
    """Blocks of G chunks per grid step (cfg.fused_group) only regroup the work."""
    q, k, v, w, b, g, h0 = _inputs(H=1, L=512)
    cfg = make_cfg(interpret=True)
    ch = lambda t: t.reshape(t.shape[0], t.shape[1], -1, cfg.bt, t.shape[-1])
    args = tuple(map(ch, (q, k, v, w, b, g)))
    one = fused_forward(*args, 1.0, h0, cfg.with_(fused_group=1))
    for G in (2, 4):
        got = fused_forward(*args, 1.0, h0, cfg.with_(fused_group=G))
        err = {n: _rel(got[n], one[n]) for n in ("o", "h_final", "Aqk", "A", "h_pre_all", "v_new_all")}
        assert max(err.values()) < 1e-6, (G, err)
