"""T13: gradients must be correct at the g = 0 end of the domain [-g_max, 0].

Found by the M1 accuracy matrix: with g == 0 the dg gradient was wrong by 93-95%
in every precision mode. bwd/mega.py gated the dgc terms with the mask x < 0,
dropping them wherever a chunk-relative decay x is exactly 0 (bug O-1).
The reference is the token-serial recurrence with exp(g) and no clamp, whose
derivative at 0 is the one-sided derivative from inside the domain.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable, make_cfg

LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
L, D = 256, 32


def _g(kind):
    rng = np.random.default_rng(3)
    shape = (1, 1, L, D)
    if kind == "all_zero":
        return np.zeros(shape, np.float32)
    if kind == "half_zero":                      # flat segments inside chunks
        return np.where(rng.random(shape) < .5, 0.0, -.05).astype(np.float32)
    g = np.zeros(shape, np.float32)              # decay first, then flat
    g[:, :, :10] = -1.0
    g[:, :, 128:138] = -1.0
    return g


def _serial(q, k, v, w, b, g, h):
    def step(h, a):
        q, k, v, w, b, g = a
        h = h * jnp.exp(g)[..., None]
        val = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * val[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def _run(fn, xs):
    def f(x):
        ys, pull = jax.vjp(fn, *x)
        return ys + pull((x[2], x[-1]))
    return jax.jit(f)(xs)


@pytest.mark.parametrize("kind", ["all_zero", "half_zero", "decay_then_flat"])
def test_vjps_at_zero_decay(kind):
    rng = np.random.default_rng(0)
    shape = (1, 1, L, D)
    q, k, v, w, b = [rng.standard_normal(shape, dtype=np.float32) for _ in range(5)]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    h0 = rng.standard_normal((1, 1, D, D), dtype=np.float32) * .01
    xs = tuple(map(jnp.asarray, (q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b), _g(kind), h0)))
    cfg = make_cfg(interpret=True, wy_eps=0.0)
    got, ref = _run(make_blr_trainable(cfg, 1.0), xs), _run(_serial, xs)
    err = {n: float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(r, np.float64))
                    / max(np.linalg.norm(np.asarray(r, np.float64)), 1e-30))
           for n, a, r in zip(LABELS, got, ref)}
    assert max(err.values()) < 1e-3, err


def test_positive_g_still_blocked_by_the_clamp():
    """Out of domain (g > 0): exp is clamped at 0, so no gradient flows through it."""
    from atomic_gdn2.precision import exp_nonpos
    y, mask = exp_nonpos(jnp.array([-1.0, 0.0, 1.0]))
    np.testing.assert_allclose(np.asarray(y), [np.exp(-1.0), 1.0, 1.0], rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(mask), [1.0, 1.0, 0.0])
