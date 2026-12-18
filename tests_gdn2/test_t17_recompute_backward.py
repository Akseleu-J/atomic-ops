"""T17: the hybrid recompute backward (fused=True, recompute_bwd=True) gives the
gradients of the stored-residual backward, passes the FP64 gate, and keeps only
the chunk states as residuals."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable, make_cfg
from atomic_gdn2.fwd.fused import fused_forward
from test_t16_fused_forward import LABELS, _inputs, _rel, _serial


def _vjp(cfg, xs):
    fn = make_blr_trainable(cfg, 1.0)

    def f(x):
        ys, pull = jax.vjp(fn, *x)
        return ys + pull((x[2] * .5, x[-1]))
    return jax.jit(f)(xs)


def _cfg(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make_cfg(interpret=True, **kw)


@pytest.mark.parametrize("decay", [None, "zero_mixed"])
def test_recompute_matches_stored_residuals(decay):
    xs = _inputs(H=2, L=384, seed=7)
    if decay == "zero_mixed":   # exact zeros next to strong decay (alpha.6 fix path)
        rng = np.random.default_rng(3)
        g = np.where(rng.random((1, 1, 1, 128)) < .5, 0.0, -5.0 * rng.random(xs[5].shape)).astype(np.float32)
        xs = xs[:5] + (jnp.asarray(g),) + xs[6:]
    stored = _vjp(_cfg(fused=True), xs)
    recomp = _vjp(_cfg(fused=True, recompute_bwd=True), xs)
    err = {n: _rel(a, r) for n, a, r in zip(LABELS, recomp, stored)}
    # o, h, dq, dv, dw, dh0 are bit-identical on CPU; dk/db/dg differ by 3e-7..1.8e-6
    # because the recomputed A enters B4 within one traced body and the compiler
    # fuses (rounds) differently. Both stay at the same distance from FP64.
    assert max(err.values()) < 1e-5, err


def test_recompute_fp64_gate_at_domain_edge():
    cfg = _cfg(wy_eps=0.0, fused=True, recompute_bwd=True)
    xs = _inputs(H=1, L=256, seed=31, decay=cfg.g_max)
    def run(fn):
        def f(x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull((x[2], x[-1]))
        return jax.jit(f)(xs)
    err = {n: _rel(a, r) for n, a, r in zip(LABELS, run(make_blr_trainable(cfg, 1.0)), run(_serial))}
    assert max(err.values()) < 5e-3, err


def test_states_mode_keeps_only_chunk_states():
    cfg = _cfg()
    q, k, v, w, b, g, h0 = _inputs(H=1, L=256)
    ch = lambda t: t.reshape(t.shape[0], t.shape[1], -1, cfg.bt, t.shape[-1])
    args = tuple(map(ch, (q, k, v, w, b, g)))
    full = jax.eval_shape(lambda *a: fused_forward(*a, 1.0, h0, cfg), *args)
    states = jax.eval_shape(lambda *a: fused_forward(*a, 1.0, h0, cfg, residuals="states"), *args)
    res = lambda d: sum(np.prod(s.shape) for n, s in d.items() if n not in ("o", "h_final"))
    assert set(states) == {"o", "h_final", "h_pre_all"}
    T, D = cfg.bt, q.shape[-1]
    assert res(full) == res(states) * (2 * T * D + 2 * T * T + D * D + D) / (D * D)


def test_recompute_needs_fused():
    with pytest.raises(ValueError):
        make_cfg(fused=False, recompute_bwd=True)


def test_recompute_with_blocks_of_two_chunks():
    xs = _inputs(H=1, L=512, seed=9)
    stored = _vjp(_cfg(fused=True, fused_group=1), xs)
    recomp = _vjp(_cfg(fused=True, recompute_bwd=True, fused_group=2), xs)
    err = {n: _rel(a, r) for n, a, r in zip(LABELS, recomp, stored)}
    assert max(err.values()) < 1e-5, err
