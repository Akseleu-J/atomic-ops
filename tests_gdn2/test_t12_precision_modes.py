"""T12: numerical contract of the matmul precision modes, at the primitive level.

highest  : full float32 products and accumulation
bf16x3   : three bfloat16 passes (hi*hi + hi*lo + lo*hi), float32 accumulation
bf16     : one bfloat16 pass (inputs rounded to bfloat16, float32 accumulation)

"default" is NOT a contract mode: it is whatever the backend's default matmul is
(bf16 on TPU, float32 on CPU). "bf16" gives the TPU behaviour on every backend.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import make_cfg
from atomic_gdn2.precision import make_dot, make_einsum

N = 128


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N, N)).astype(np.float32)
    b = rng.standard_normal((N, N)).astype(np.float32)
    return a, b


def _rel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def test_bf16_mode_is_accepted_everywhere():
    for key in ("dot_mode", "solve_dot_mode", "b3_dot_mode"):
        assert getattr(make_cfg(**{key: "bf16"}), key) == "bf16"


def test_bf16_dot_is_one_bf16_pass_on_every_backend():
    a, b = _pair()
    got = make_dot("bf16")(jnp.asarray(a), jnp.asarray(b))
    ref = np.asarray(jnp.asarray(a).astype(jnp.bfloat16), np.float32).astype(np.float64) @ \
        np.asarray(jnp.asarray(b).astype(jnp.bfloat16), np.float32).astype(np.float64)
    assert got.dtype == jnp.float32
    assert _rel(got, ref) < 1e-6          # exactly the rounded-input product


def test_bf16_einsum_matches_bf16_dot():
    a, b = _pair(1)
    e = make_einsum("bf16")("ij,jk->ik", jnp.asarray(a), jnp.asarray(b))
    d = make_dot("bf16")(jnp.asarray(a), jnp.asarray(b))
    assert e.dtype == jnp.float32 and _rel(e, d) < 1e-6


def test_error_ordering_against_float64():
    """highest < bf16x3 << bf16, with margins that pin each mode's role."""
    a, b = _pair(2)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    err = {m: _rel(make_dot(m)(jnp.asarray(a), jnp.asarray(b)), ref) for m in ("highest", "bf16x3", "bf16")}
    assert err["highest"] < 1e-6, err
    assert err["bf16x3"] < 1e-5, err           # near float32
    assert 1e-4 < err["bf16"] < 2e-2, err      # ~2^-9 per operand
    assert err["highest"] <= err["bf16x3"] < err["bf16"] / 10, err
