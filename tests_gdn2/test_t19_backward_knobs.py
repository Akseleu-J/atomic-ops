"""T19: backward precision knobs (b5_mode, b4_dot_mode, wp_dot_mode). Defaults are unchanged; the exact
3-pass cumulative sum matches float64, and the knobs change only rounding."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable
from atomic_gdn2.precision import dot_exact_lhs
from test_t16_fused_forward import LABELS, _inputs, _rel, _serial
from test_t18_math_opts import _cfg


def test_exact_lhs_dot_matches_float64():
    rng = np.random.default_rng(0)
    idx = np.arange(128)
    tri = (idx[:, None] <= idx[None, :]).astype(np.float32)
    x = (rng.standard_normal((128, 128)) * np.exp(rng.uniform(-6, 6, (128, 1)))).astype(np.float32)
    ref = tri.astype(np.float64) @ x.astype(np.float64)
    got = np.asarray(dot_exact_lhs(jnp.asarray(tri), jnp.asarray(x)), np.float64)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 3e-7


def _grads(cfg, seed=31, decay=None):
    xs = _inputs(H=1, L=256, seed=seed, decay=decay)

    def f(x):
        ys, pull = jax.vjp(make_blr_trainable(cfg, 1.0), *x)
        return ys + pull((x[2], x[-1]))
    return dict(zip(LABELS, jax.jit(f)(xs)))


def test_defaults_unchanged():
    c = _cfg()
    assert (c.b4_dot_mode, c.b5_mode, c.wp_dot_mode) == ("highest", "matmul", None)


@pytest.mark.parametrize("kw,tol", [(dict(b5_mode="split3"), 3e-6), (dict(wp_dot_mode="bf16x3"), 2e-4),
                                    (dict(b4_dot_mode="bf16x3"), 2e-3)])
def test_knob_changes_only_rounding(kw, tol):
    ref, got = _grads(_cfg()), _grads(_cfg(**kw))
    worst = max(_rel(got[n], ref[n]) for n in LABELS)
    assert worst < tol, (kw, worst)
