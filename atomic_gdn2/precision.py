"""Matmul precision modes and safe exponentials (invariant g<=0, alpha in (0,1])."""
import jax, jax.numpy as jnp

HIGHEST = jax.lax.Precision.HIGHEST
DEFAULT = jax.lax.Precision.DEFAULT


def split_bf16(x):
    hi = x.astype(jnp.bfloat16).astype(jnp.float32)
    lo = (x - hi).astype(jnp.bfloat16).astype(jnp.float32)
    return hi, lo


def dot_bf16x3(a, b):
    a_hi, a_lo = split_bf16(a); b_hi, b_lo = split_bf16(b)
    return (jnp.dot(a_hi, b_hi, precision=DEFAULT) + jnp.dot(a_hi, b_lo, precision=DEFAULT)
            + jnp.dot(a_lo, b_hi, precision=DEFAULT))


def einsum_bf16x3(spec, a, b):
    a_hi, a_lo = split_bf16(a); b_hi, b_lo = split_bf16(b)
    return (jnp.einsum(spec, a_hi, b_hi, precision=DEFAULT)
            + jnp.einsum(spec, a_hi, b_lo, precision=DEFAULT)
            + jnp.einsum(spec, a_lo, b_hi, precision=DEFAULT))


def dot_bf16(a, b):
    """One bfloat16 pass: inputs rounded to bf16, float32 accumulation (the TPU default,
    but explicit, so it is the same on every backend)."""
    return jnp.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
                    precision=DEFAULT, preferred_element_type=jnp.float32)


def einsum_bf16(spec, a, b):
    return jnp.einsum(spec, a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
                    precision=DEFAULT, preferred_element_type=jnp.float32)


def dot_exact_lhs(m01, x):
    """m01 @ x for a 0/1 (exactly bf16) matrix m01: x is split into three bf16 pieces
    (24 bits) and each piece is multiplied in one DEFAULT pass with float32 accumulation.
    Three passes with the accuracy of HIGHEST (six passes) for this operand pair."""
    m = m01.astype(jnp.bfloat16)
    r = x
    parts = []
    for _ in range(3):
        p = r.astype(jnp.bfloat16)
        parts.append(p)
        r = r - p.astype(jnp.float32)
    acc = jnp.dot(m, parts[2], precision=DEFAULT, preferred_element_type=jnp.float32)      # smallest piece first
    acc = acc + jnp.dot(m, parts[1], precision=DEFAULT, preferred_element_type=jnp.float32)
    return acc + jnp.dot(m, parts[0], precision=DEFAULT, preferred_element_type=jnp.float32)


def make_dot(mode: str):
    if mode == "bf16x3":
        return dot_bf16x3
    if mode == "bf16":
        return dot_bf16
    p = HIGHEST if mode == "highest" else DEFAULT
    return lambda a, b: jnp.dot(a, b, precision=p)


def make_einsum(mode: str):
    if mode == "bf16x3":
        return einsum_bf16x3
    if mode == "bf16":
        return einsum_bf16
    p = HIGHEST if mode == "highest" else DEFAULT
    return lambda spec, a, b: jnp.einsum(spec, a, b, precision=p)


def exp_nonpos(x):
    """exp(min(x,0)) and its derivative mask 1{x<=0}.

    x == 0 is inside the domain (g = 0 gives flat gc segments and zero
    differences), where the derivative of exp is 1. With the earlier mask
    1{x<0} the backward dropped those terms: dg was wrong by 3-97% whenever
    g contained exact zeros (bug O-1, tests_gdn2/test_t13_zero_decay.py).
    x > 0 is out of domain and stays clamped with zero derivative."""
    return jnp.exp(jnp.minimum(x, 0.0)), (x <= 0.0).astype(jnp.float32)


def exp_clipped(x, lo, hi):
    return jnp.exp(jnp.clip(x, lo, hi)), ((x >= lo) & (x <= hi)).astype(jnp.float32)


def sanitize(x, clip: float):
    return jnp.nan_to_num(jnp.clip(x, -clip, clip), nan=0.0, posinf=clip, neginf=-clip)
