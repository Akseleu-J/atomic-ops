"""T14: the numerical contract of docs/NUMERICS.md on the hardest input family.

Nearly identical unit keys with erase gate ~1 are the worst case for the WY
triangular system. The default preset must stay within 5e-3; bf16 in the
backward B1-B3 stage must be detectably wrong here (control) and must warn.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable, make_cfg

LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
L, D = 256, 32


def _inputs():
    rng = np.random.default_rng(30)
    shape = (1, 1, L, D)
    q, k, v = (rng.standard_normal(shape, dtype=np.float32) for _ in range(3))
    base = rng.standard_normal((1, 1, 1, D), dtype=np.float32)
    k = base + 1e-3 * k
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    h0 = rng.standard_normal((1, 1, D, D), dtype=np.float32) * .01
    full = lambda x: np.full(shape, x, np.float32)
    return tuple(map(jnp.asarray, (q, k, v * .2, full(.5), full(.999), full(-.05), h0)))


def _serial(q, k, v, w, b, g, h):
    def step(h, a):
        q, k, v, w, b, g = a
        h = h * jnp.exp(g)[..., None]
        val = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * val[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def _errors(**kw):
    xs = _inputs()

    def run(fn):
        def f(x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull((x[2], x[-1]))
        return jax.jit(f)(xs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = make_cfg(interpret=True, **kw)
    got, ref = run(make_blr_trainable(cfg, 1.0)), run(_serial)
    return {n: float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(r, np.float64))
                     / max(np.linalg.norm(np.asarray(r, np.float64)), 1e-30))
            for n, a, r in zip(LABELS, got, ref)}


def test_default_preset_within_contract_on_aligned_keys():
    err = _errors()
    assert max(err.values()) < 5e-3, err


def test_bf16_in_b3_is_detectably_wrong_here():
    err = _errors(b3_dot_mode="bf16")
    assert max(err.values()) > 2e-2, err


@pytest.mark.parametrize("kw", [dict(b3_dot_mode="bf16"), dict(solve_dot_mode="bf16"), dict(b3_dot_mode="default")])
def test_low_precision_backward_modes_warn(kw):
    with pytest.warns(UserWarning, match="NUMERICS"):
        make_cfg(**kw)


def test_default_preset_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_cfg()
        make_cfg(dot_mode="bf16x3")
