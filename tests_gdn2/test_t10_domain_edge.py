"""T10: the DEFAULT preset must be gradient-accurate up to its own domain edge g=-g_max.

TPU evidence: attestation/v04-decay-ab-20261201 (btl bs2=32: dg rel-L2 0.70 at g=-5).
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_blr_trainable, make_cfg
from atomic_gdn2.domain import BTL_STOP

LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
LIMIT = 5e-3


def _inputs(seed, g_const, L=256, D=128):
    rng = np.random.default_rng(seed)
    shape = (1, 1, L, D)
    q, k, v, w, b, _ = [rng.standard_normal(shape, dtype=np.float32) for _ in range(6)]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    h0 = rng.standard_normal((1, 1, D, D), dtype=np.float32) * .01
    return tuple(map(jnp.asarray, (q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b),
                                   np.full(shape, g_const, np.float32), h0)))


def _serial(q, k, v, w, b, g, h):
    def step(h, args):
        q, k, v, w, b, g = args
        h = h * jnp.exp(g)[..., None]
        value = w * v - jnp.sum((b * k)[..., None] * h, axis=-2)
        h = h + k[..., None] * value[..., None, :]
        return h, jnp.sum(q[..., None] * h, axis=-2)
    h, o = jax.lax.scan(step, h, tuple(jnp.moveaxis(t, 2, 0) for t in (q, k, v, w, b, g)))
    return jnp.moveaxis(o, 0, 2), h


def _errors(cfg, seed=31):
    xs = _inputs(seed, -cfg.g_max)
    cot = (xs[2], xs[-1])

    def run(fn):
        def f(x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull(cot)
        return jax.jit(f)(xs)
    got, ref = run(make_blr_trainable(cfg, 1.0)), run(_serial)
    return {n: float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64))
                     / np.linalg.norm(np.asarray(b, np.float64))) for n, a, b in zip(LABELS, got, ref)}


def test_default_preset_vjps_at_domain_edge():
    cfg = make_cfg(interpret=True, wy_eps=0.0)
    err = _errors(cfg)
    assert max(err.values()) < LIMIT, (cfg.diag, cfg.bs2, cfg.g_max, err)


def test_this_gate_detects_the_old_preset():
    """Control: the pre-0.4.0-alpha.3 preset (bs2=32, g_max=5, no B4 diagonal fix) must
    fail this gate. With btl_dm_scaling (alpha.7) the same bs2/g_max passes: see T15."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = make_cfg(interpret=True, wy_eps=0.0, bs2=32, g_max=5.0, btl_dm_scaling=False)
    assert _errors(cfg)["dg"] > LIMIT


def test_default_g_max_is_not_raised_by_smaller_bs2():
    assert make_cfg().g_max == 5.0
    assert make_cfg(bs2=8).g_max == 5.0 and make_cfg(bs2=16).g_max == 5.0


def test_default_half_span_below_stop():
    c = make_cfg()
    assert c.btl_half_span_limit < BTL_STOP


def test_unsafe_btl_config_warns():
    with pytest.warns(UserWarning, match="half-span"):
        make_cfg(bs2=32, g_max=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_cfg()
        make_cfg(bs2=32, g_max=4.5)
        make_cfg(bs2=32, g_max=5.0, diag="lean")
