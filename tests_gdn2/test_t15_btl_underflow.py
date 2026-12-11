"""T15: BTL diagonal backward must not lose dg to float32 underflow at a long half-span.

bs2=32 with g=-g_max=-5 gives legs e^{+-77.5}; without dM scaling the small leg
times the small score gradient falls below the normal float32 range. On TPU
(flush-to-zero) dg was off by 0.70; on CPU (gradual underflow) by ~5.6e-2 for
this seed. The control runs the same config without the fix.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from atomic_gdn2 import make_blr_trainable, make_cfg

LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")


def _inputs(L=256, D=128, seed=31):
    rng = np.random.default_rng(seed)
    shape = (1, 1, L, D)
    q, k, v, w, b = (rng.standard_normal(shape, dtype=np.float32) for _ in range(5))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    h0 = rng.standard_normal((1, 1, D, D), dtype=np.float32) * .01
    return tuple(map(jnp.asarray, (q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b),
                                   np.full(shape, -5.0, np.float32), h0)))


def _serial(q, k, v, w, b, g, h):
    def step(h, a):
        q, k, v, w, b, g = a
        h = h * jnp.exp(g)[..., None]
        val = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * val[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def _dg_error(scaling):
    xs = _inputs()

    def run(fn):
        def f(x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull((x[2], x[-1]))
        return jax.jit(f)(xs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = make_cfg(interpret=True, wy_eps=0.0, bs2=32, g_max=5.0, btl_dm_scaling=scaling)
    got, ref = run(make_blr_trainable(cfg, 1.0)), run(_serial)
    return {n: float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(r, np.float64))
                     / np.linalg.norm(np.asarray(r, np.float64))) for n, a, r in zip(LABELS, got, ref)}


def test_bs2_32_at_g_max_with_dm_scaling():
    err = _dg_error(True)
    assert max(err.values()) < 5e-3, err


def test_control_without_dm_scaling_fails():
    err = _dg_error(False)
    assert err["dg"] > 5e-3, err
