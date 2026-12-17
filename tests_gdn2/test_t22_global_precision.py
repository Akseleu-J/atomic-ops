"""A global jax_default_matmul_precision=highest must not reach the bfloat16 dots.

Mosaic rejects a bf16 x bf16 dot at fp32 contract precision ("Bad lhs type"); NB15 hit this when the
fast/mid/precise presets were traced under a global `highest` (a common user setting). Single-pass
bf16 dots therefore pass precision=DEFAULT explicitly (exact for bf16 operands, f32 accumulation)."""
import jax
import jax.numpy as jnp
import pytest

from atomic_gdn2.precision import dot_bf16, dot_bf16x3, dot_exact_lhs, einsum_bf16

S = jax.ShapeDtypeStruct((8, 8), jnp.float32)


@pytest.mark.parametrize("fn", [dot_bf16, lambda a, b: einsum_bf16("ij,jk->ik", a, b), dot_exact_lhs, dot_bf16x3])
def test_bf16_dots_ignore_global_highest(fn):
    with jax.default_matmul_precision("highest"):
        jaxpr = jax.make_jaxpr(fn)(S, S)
    dots = [e for e in jaxpr.eqns if e.primitive.name == "dot_general"]
    assert dots
    for e in dots:
        assert all(p == jax.lax.Precision.DEFAULT for p in e.params["precision"]), e.params["precision"]
