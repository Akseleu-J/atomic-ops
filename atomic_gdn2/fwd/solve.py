"""Kernel B: A = (I + (1-eps) Akk)^-1 by block-doubling ladder with leaf-batched base inverses."""
import jax, jax.numpy as jnp
from jax.experimental import pallas as pl
from ..precision import make_einsum, sanitize
from ..layout import cparams, out_struct
from ..config import effective_group


def _leaf_inverse(T_mb, mb, N):
    idx = jnp.arange(mb)
    def body(i, A):
        oh = (idx == i).astype(jnp.float32)
        t_row = jnp.sum(T_mb * oh[None, :, None], axis=1)
        contrib = jnp.sum(t_row[:, :, None] * A, axis=1)
        new_row = oh[None, :] - contrib
        m = oh[None, :, None]
        return A * (1.0 - m) + m * new_row[:, None, :]
    return jax.lax.fori_loop(0, mb, body, jnp.zeros((N, mb, mb), jnp.float32))


def _leaf_inverse_nilpotent(Se, C, base):
    """Inverses of all diagonal base x base blocks of I + Se at once.

    The block-diagonal part N of the strictly lower Se is nilpotent with
    N^base = 0, so (I + N)^-1 = (I - N)(I + N^2)(I + N^4)... exactly (log2(base)
    factors). Each factor is a full C x C matmul (MXU) instead of base sequential
    row substitutions (VPU); the product of block-diagonal matrices stays block
    diagonal. Same device as deltanet-tpu's block inversion."""
    ein = make_einsum("highest")
    i = jnp.arange(C)
    blk = (i[:, None] // base == i[None, :] // base).astype(jnp.float32)
    eye = jnp.eye(C, dtype=jnp.float32)
    N = Se * blk
    P, cur = eye - N, N
    for _ in range(max(0, base.bit_length() - 2)):          # log2(base) - 1 doublings
        cur = ein("...ij,...jk->...ik", cur, cur)
        P = P + ein("...ij,...jk->...ik", P, cur)
    return P


def ladder_inverse_leafbatched(S, eps, C, base, mode="bf16x3", leaf="loop"):
    nb = C // base
    assert C % base == 0 and nb & (nb - 1) == 0 and base & (base - 1) == 0
    ein = make_einsum(mode)
    Se = S * (1.0 - eps)
    if leaf == "nilpotent":
        P = _leaf_inverse_nilpotent(Se, C, base)
        X = [P[..., m*base:(m+1)*base, m*base:(m+1)*base] for m in range(nb)]
    else:
        leaves = jnp.stack([Se[..., m*base:(m+1)*base, m*base:(m+1)*base] for m in range(nb)], axis=-3)
        lead = leaves.shape[:-3]
        flat = leaves.reshape((-1,) + leaves.shape[-3:])
        X0 = jax.vmap(lambda t: _leaf_inverse(t, base, nb))(flat).reshape(lead + (nb, base, base))
        X = [X0[..., m, :, :] for m in range(nb)]
    b = base
    while b < C:
        n2, new = 2 * b, []
        for m in range(C // n2):
            top, bot = X[2*m], X[2*m+1]
            i0 = m * n2
            S_l = Se[..., i0+b:i0+n2, i0:i0+b]
            mid = ein("...ij,...jk->...ik", S_l, top)
            ll = -ein("...ij,...jk->...ik", bot, mid)
            z = jnp.zeros_like(ll)
            new.append(jnp.concatenate([jnp.concatenate([top, z], -1), jnp.concatenate([ll, bot], -1)], -2))
        X, b = new, n2
    return X[0]


def _kernel(akk_ref, a_ref, *, cfg):
    S = akk_ref[0, 0].astype(jnp.float32)
    a_ref[0, 0] = sanitize(ladder_inverse_leafbatched(S, cfg.wy_eps, cfg.bt, cfg.mb, cfg.solve_dot_mode,
                                                       cfg.leaf_inverse), cfg.clip)


def wy_solve_leafbatched(Akk, cfg, group=None):
    bsz, H, nc = Akk.shape[:3]
    g = effective_group(nc, group if group is not None else cfg.group)
    spec = pl.BlockSpec((1, 1, g, cfg.bt, cfg.bt), lambda i, h, c: (i, h, c, 0, 0))
    return pl.pallas_call(
        lambda *r: _kernel(*r, cfg=cfg), grid=(bsz, H, nc // g),
        in_specs=[spec], out_specs=spec,
        out_shape=out_struct(Akk.shape, jnp.float32, Akk),
        compiler_params=cparams(cfg.vmem_mb), interpret=cfg.interpret)(Akk)
