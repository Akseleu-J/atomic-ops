"""Head-major layout (B,H,L,D) <-> chunks (B,H,nc,bt,D): pure reshapes."""
import jax
import jax.numpy as jnp

def to_chunks_hm(t, nc, bt):
    b, h, L, d = t.shape
    assert L == nc * bt, f"L={L} != nc*bt={nc*bt}"
    return t.reshape(b, h, nc, bt, d)

def from_chunks_hm(t):
    b, h, nc, bt, d = t.shape
    return t.reshape(b, h, nc * bt, d)

def causal_masks(T):
    i = jnp.arange(T)
    return (i[:, None] >= i[None, :]).astype(jnp.float32), (i[:, None] > i[None, :]).astype(jnp.float32)

def out_struct(shape, dtype, *inputs):
    """ShapeDtypeStruct for a pallas_call output.

    Under jax.shard_map (check_vma=True, the default) every kernel output must
    declare the mesh axes it varies over; it is the union of the inputs' axes.
    Older jax versions without jax.typeof / manual_axis_type get a plain struct.
    """
    typeof = getattr(jax, "typeof", None)
    if typeof is not None:
        mats = [m for m in (getattr(typeof(t), "mat", None) for t in inputs) if m is not None]
        if mats:
            varying = frozenset().union(*(m.varying for m in mats))
            return jax.ShapeDtypeStruct(shape, dtype, manual_axis_type=mats[0].update(varying=varying))
    return jax.ShapeDtypeStruct(shape, dtype)


def cparams(vmem_mb, semantics=None):
    from jax.experimental.pallas import tpu as pltpu
    kw = {} if semantics is None else {"dimension_semantics": tuple(semantics)}
    for nm in ("CompilerParams", "TPUCompilerParams"):
        c = getattr(pltpu, nm, None)
        if c is not None:
            return c(vmem_limit_bytes=int(vmem_mb * 1024 * 1024), **kw)
    return None
