"""T18: math/layout optimizations change only rounding (both on by default since 2026-12-13).

stack_dots: one MXU call for matmuls sharing an operand (scores, B4).
leaf_inverse='nilpotent': ladder leaves by (I-N)(I+N^2)(I+N^4) on the MXU.
Each matches the default path closely and passes the FP64 gate at g=-g_max,
alone and on the hybrid fused + recompute path.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable, make_cfg
from atomic_gdn2.fwd import build_scores, wy_solve_leafbatched
from test_t16_fused_forward import LABELS, _inputs, _rel, _serial


def _cfg(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make_cfg(interpret=True, **kw)


def _chunks(cfg, H=2, L=256, decay=None):
    q, k, v, w, b, g, h0 = _inputs(H=H, L=L, decay=decay)
    ch = lambda t: t.reshape(t.shape[0], t.shape[1], -1, cfg.bt, t.shape[-1])
    return tuple(map(ch, (q, k, v, w, b, g)))


@pytest.mark.parametrize("bs2", [16, 32])
def test_stacked_scores_match(bs2):
    base = _cfg(bs2=bs2, stack_dots=False)
    q, k, v, w, b, g = _chunks(base, decay=4.0)
    gc = jnp.cumsum(g, axis=-2)
    ref = build_scores(q, k, b, gc, 0.3, base)
    got = build_scores(q, k, b, gc, 0.3, base.with_(stack_dots=True))
    assert _rel(got[0], ref[0]) < 1e-6 and _rel(got[1], ref[1]) < 1e-6


def test_nilpotent_leaves_match_loop():
    base = _cfg(leaf_inverse="loop")
    q, k, v, w, b, g = _chunks(base)
    gc = jnp.cumsum(g, axis=-2)
    _, Akk = build_scores(q, k, b, gc, 1.0, base)
    ref = wy_solve_leafbatched(Akk, base)
    got = wy_solve_leafbatched(Akk, base.with_(leaf_inverse="nilpotent"))
    assert _rel(got, ref) < 1e-5, _rel(got, ref)


def _gate(cfg):
    xs = _inputs(H=1, L=256, seed=31, decay=cfg.g_max)

    def run(fn):
        def f(x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull((x[2], x[-1]))
        return jax.jit(f)(xs)
    return {n: _rel(a, r) for n, a, r in zip(LABELS, run(make_blr_trainable(cfg, 1.0)), run(_serial))}


@pytest.mark.parametrize("kw", [
    dict(stack_dots=True, leaf_inverse="loop"),
    dict(stack_dots=True, bs2=32),
    dict(leaf_inverse="nilpotent", stack_dots=False),
    dict(stack_dots=True, leaf_inverse="nilpotent", fused=True, recompute_bwd=True),
], ids=["stack", "stack_bs32", "nilpotent", "all_hybrid"])
def test_fp64_gate_at_domain_edge(kw):
    err = _gate(_cfg(wy_eps=0.0, **kw))
    assert max(err.values()) < 5e-3, err
