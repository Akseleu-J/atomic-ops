"""Hybrid recompute backward (docs/HYBRID_KERNEL.md, phase 2).

The forward keeps only the chunk-start states h_pre (D x D per chunk). This
kernel walks blocks of G chunks in reverse (grid axis sequential, index map
c -> nb-1-c) and carries dL/dh in a VMEM scratch (as deltanet-tpu does). Per
block it rebuilds gc, Aqk, A and v_new of all G chunks with the forward's own
pieces — scores per chunk, one batched solve, chunk_scan from the stored h_pre
(no dependence on dL/dh, so this part is not on the sequential chain) — and
then applies the shared per-chunk backward (bwd/mega.py::chunk_backward) in
reverse order.

Residual memory per chunk: D^2 floats instead of 2*T*D + 2*T^2 + D^2 + D.
Cost: the scores and solve are computed twice.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..config import effective_group
from ..fwd.fused import chunk_scan, chunk_scores, solve_batch
from ..layout import cparams, out_struct
from .mega import chunk_backward


def _kernel(q_ref, k_ref, b_ref, w_ref, v_ref, g_ref, hpre_ref, do_ref, dht_ref,
            dq_ref, dk_ref, db_ref, dw_ref, dvraw_ref, dg_ref, dh0_ref, dh_scr, *, scale, cfg):
    @pl.when(pl.program_id(2) == 0)
    def _():
        dh_scr[...] = dht_ref[0, 0].astype(jnp.float32)

    f32 = lambda r: r[0, 0].astype(jnp.float32)
    q, k, b, w, v, g, h_pre, do = map(f32, (q_ref, k_ref, b_ref, w_ref, v_ref, g_ref, hpre_ref, do_ref))
    G = q.shape[0]
    sc = [chunk_scores(q[j], k[j], b[j], g[j], scale=scale, cfg=cfg) for j in range(G)]
    A = solve_batch(jnp.stack([s[2] for s in sc]), cfg)
    fw = [chunk_scan(q[j], k[j], v[j], w[j], b[j], sc[j][0], A[j], sc[j][1], h_pre[j], scale=scale, cfg=cfg)
          for j in range(G)]
    dh = dh_scr[...]
    for j in range(G - 1, -1, -1):
        outs = chunk_backward(q[j], k[j], b[j], w[j], v[j], sc[j][0], A[j], sc[j][1], h_pre[j],
                              fw[j]["v_new"], fw[j]["gc_last"], do[j], dh, scale=scale, cfg=cfg)
        for ref, val in zip((dq_ref, dk_ref, db_ref, dw_ref, dvraw_ref, dg_ref), outs[:6]):
            ref[0, 0, j] = val
        dh = outs[6]
    dh_scr[...] = dh
    dh0_ref[0, 0] = dh                                   # the last step (first block) leaves dL/dh0


def fused_backward(q, k, v, w, b, g, h_pre, do, dh_final, scale, cfg):
    """All (B,H,nc,...) chunked; g raw (not cumulated). Returns dict dq,dk,db,dw,dv_raw,dg,dh0."""
    scale = float(scale)
    bsz, H, nc, T, D = q.shape
    G = effective_group(nc, cfg.fused_group)
    nb = nc // G
    rev = lambda i, h, c: (i, h, nb - 1 - c, 0, 0)
    io = pl.BlockSpec((1, 1, G, T, D), rev)
    hp = pl.BlockSpec((1, 1, G, D, D), rev)
    hs = pl.BlockSpec((1, 1, D, D), lambda i, h, c: (i, h, 0, 0))
    vary = (q, k, v, w, b, g, h_pre, do, dh_final)
    out = pl.pallas_call(
        lambda *r: _kernel(*r, scale=scale, cfg=cfg), grid=(bsz, H, nb),
        in_specs=[io] * 6 + [hp, io, hs], out_specs=[io] * 6 + [hs],
        out_shape=[out_struct((bsz, H, nc, T, D), jnp.float32, *vary)] * 6
                  + [out_struct((bsz, H, D, D), jnp.float32, *vary)],
        scratch_shapes=[pltpu.VMEM((D, D), jnp.float32)],
        compiler_params=cparams(cfg.vmem_mb, ("parallel", "parallel", "arbitrary")),
        interpret=cfg.interpret,
    )(q, k, b, w, v, g, h_pre, do, dh_final)
    dq, dk, db, dw, dv_raw, dg, dh0 = out
    return dict(dq=dq, dk=dk, db=db, dw=dw, dv_raw=dv_raw, dg=dg, dh0=dh0)
