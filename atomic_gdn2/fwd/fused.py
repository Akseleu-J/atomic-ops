"""Hybrid fused forward (docs/HYBRID_KERNEL.md, phase 1).

One pallas_call, grid (B, H, n_chunks) with the chunk axis sequential. Per chunk:
  gc = tril @ g in the kernel                        (Marin, deltanet-tpu)
  Aqk, Akk by two-level BLR with the BTL diagonal    (Atomic)
  A = (I + (1-eps) Akk)^-1 by the leaf-batched ladder (Atomic)
  WY recompute, output and state update, the state living in a VMEM scratch
  carried across the chunk axis                      (deltanet-tpu)
Inputs stream one chunk at a time, so the sequence length is not bounded by VMEM.
It returns the same residuals as the three-kernel forward, so the backward is
unchanged.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..layout import causal_masks, cparams, out_struct
from ..precision import exp_nonpos, make_dot, sanitize
from .scores import blr_rows
from .solve import ladder_inverse_leafbatched


def _kernel(q_ref, k_ref, v_ref, w_ref, b_ref, g_ref, h0_ref,
            o_ref, hf_ref, gc_ref, aqk_ref, a_ref, hpre_ref, vnew_ref, gcl_ref,
            h_scr, *, scale, cfg):
    T = cfg.bt
    dot = make_dot(cfg.dot_mode)
    hi = make_dot("highest")

    @pl.when(pl.program_id(2) == 0)
    def _():
        h_scr[...] = h0_ref[0, 0].astype(jnp.float32)

    q = q_ref[0, 0, 0].astype(jnp.float32); k = k_ref[0, 0, 0].astype(jnp.float32)
    v = v_ref[0, 0, 0].astype(jnp.float32); w = w_ref[0, 0, 0].astype(jnp.float32)
    b = b_ref[0, 0, 0].astype(jnp.float32); g = g_ref[0, 0, 0].astype(jnp.float32)
    causal, strict = causal_masks(T)
    gc = hi(causal, g)                                    # in-kernel cumulative decay

    # scores (two-level BLR, BTL or lean diagonal)
    rq, rk = blr_rows(q, k, b * k, gc, scale, cfg, dot)
    Aq = sanitize(jnp.concatenate(rq, 0) * causal, cfg.clip)
    Akk = sanitize(jnp.concatenate(rk, 0) * strict, cfg.clip)

    # WY solve
    A = sanitize(ladder_inverse_leafbatched(Akk, cfg.wy_eps, T, cfg.mb, cfg.solve_dot_mode), cfg.clip)

    # WY recompute, output, state update (same math as fwd/cd_slim.py)
    h = h_scr[...]
    egc, _ = exp_nonpos(gc)
    wp = sanitize(dot(A, b * k * egc), cfg.clip)
    u = sanitize(dot(A, w * v), cfg.clip)
    gc_last = gc[T - 1]
    ekg, _ = exp_nonpos(gc_last[None, :] - gc)
    kg = sanitize(k * ekg, cfg.clip); qg = sanitize(q * egc, cfg.clip)
    v_new = u - dot(wp, h)
    o_c = scale * dot(qg, h) + dot(Aq, v_new)
    dec, _ = exp_nonpos(gc_last)
    h_next = sanitize(h * dec[:, None] + dot(kg.T, v_new), cfg.clip)

    hpre_ref[0, 0, 0] = h
    h_scr[...] = h_next
    hf_ref[0, 0] = h_next                                # last chunk's write is the final state
    o_ref[0, 0, 0] = sanitize(o_c, cfg.clip)
    gc_ref[0, 0, 0] = gc
    aqk_ref[0, 0, 0] = Aq
    a_ref[0, 0, 0] = A
    vnew_ref[0, 0, 0] = v_new
    gcl_ref[0, 0, 0] = gc_last[None, :]


def fused_forward(q, k, v, w, b, g, scale, h0, cfg):
    """q..g: (B,H,nc,bt,D) chunked, head-major; h0 (B,H,D,D).

    Returns o, h_final and the residuals of the three-kernel forward:
    gc, Aqk, A, h_pre_all, v_new_all, gc_last."""
    scale = float(scale)
    bsz, H, nc, T, D = q.shape
    io = pl.BlockSpec((1, 1, 1, T, D), lambda i, h, c: (i, h, c, 0, 0))
    sc = pl.BlockSpec((1, 1, 1, T, T), lambda i, h, c: (i, h, c, 0, 0))
    hs = pl.BlockSpec((1, 1, D, D), lambda i, h, c: (i, h, 0, 0))
    hp = pl.BlockSpec((1, 1, 1, D, D), lambda i, h, c: (i, h, c, 0, 0))
    gl = pl.BlockSpec((1, 1, 1, 1, D), lambda i, h, c: (i, h, c, 0, 0))
    ins = (q, k, v, w, b, g, h0)
    shapes = ((bsz, H, nc, T, D), (bsz, H, D, D), (bsz, H, nc, T, D), (bsz, H, nc, T, T),
              (bsz, H, nc, T, T), (bsz, H, nc, D, D), (bsz, H, nc, T, D), (bsz, H, nc, 1, D))
    o, hf, gc, aqk, A, hpre, vnew, gcl = pl.pallas_call(
        lambda *r: _kernel(*r, scale=scale, cfg=cfg), grid=(bsz, H, nc),
        in_specs=[io] * 6 + [hs], out_specs=[io, hs, io, sc, sc, hp, io, gl],
        out_shape=[out_struct(s, jnp.float32, *ins) for s in shapes],
        scratch_shapes=[pltpu.VMEM((D, D), jnp.float32)],
        compiler_params=cparams(cfg.vmem_mb, ("parallel", "parallel", "arbitrary")),
        interpret=cfg.interpret)(*ins)
    return dict(o=o, h_final=hf, gc=gc, Aqk=aqk, A=A, h_pre_all=hpre, v_new_all=vnew,
                gc_last=gcl[:, :, :, 0, :])
