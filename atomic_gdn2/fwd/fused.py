"""Hybrid fused forward (docs/HYBRID_KERNEL.md, phases 1-2).

One pallas_call, grid (B, H, n_chunks) with the chunk axis sequential. Per chunk:
  gc = tril @ g in the kernel                        (Marin, deltanet-tpu)
  Aqk, Akk by two-level BLR with the BTL diagonal    (Atomic)
  A = (I + (1-eps) Akk)^-1 by the leaf-batched ladder (Atomic)
  WY recompute, output and state update, the state living in a VMEM scratch
  carried across the chunk axis                      (deltanet-tpu)
Inputs stream one chunk at a time, so the sequence length is not bounded by VMEM.

residuals="full" returns what the stored-residual backward (bwd/mega.py) needs;
residuals="states" returns only the chunk-start states, for the recompute
backward (bwd/fused_bwd.py), which rebuilds everything else with chunk_forward.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..layout import causal_masks, cparams, out_struct
from ..precision import exp_nonpos, make_dot, sanitize
from .scores import blr_rows
from .solve import ladder_inverse_leafbatched


def chunk_forward(q, k, v, w, b, g, h, *, scale, cfg):
    """Forward of one chunk from raw inputs and the state h before it (all float32).
    Deterministic: the recompute backward calls it again and gets the same values."""
    T = cfg.bt
    dot = make_dot(cfg.dot_mode)
    causal, strict = causal_masks(T)
    gc = make_dot("highest")(causal, g)                   # in-kernel cumulative decay
    rq, rk = blr_rows(q, k, b * k, gc, scale, cfg, dot)
    Aq = sanitize(jnp.concatenate(rq, 0) * causal, cfg.clip)
    Akk = sanitize(jnp.concatenate(rk, 0) * strict, cfg.clip)
    A = sanitize(ladder_inverse_leafbatched(Akk, cfg.wy_eps, T, cfg.mb, cfg.solve_dot_mode,
                                                  cfg.leaf_inverse), cfg.clip)
    egc, _ = exp_nonpos(gc)
    wp = sanitize(dot(A, b * k * egc), cfg.clip)
    u = sanitize(dot(A, w * v), cfg.clip)
    gc_last = gc[T - 1]
    ekg, _ = exp_nonpos(gc_last[None, :] - gc)
    kg = sanitize(k * ekg, cfg.clip); qg = sanitize(q * egc, cfg.clip)
    v_new = u - dot(wp, h)
    o = sanitize(scale * dot(qg, h) + dot(Aq, v_new), cfg.clip)
    dec, _ = exp_nonpos(gc_last)
    h_next = sanitize(h * dec[:, None] + dot(kg.T, v_new), cfg.clip)
    return dict(o=o, h_next=h_next, gc=gc, Aqk=Aq, A=A, v_new=v_new, gc_last=gc_last)


def _kernel(*refs, scale, cfg, full):
    q_ref, k_ref, v_ref, w_ref, b_ref, g_ref, h0_ref = refs[:7]
    o_ref, hf_ref, hpre_ref = refs[7:10]
    extra, h_scr = refs[10:-1], refs[-1]

    @pl.when(pl.program_id(2) == 0)
    def _():
        h_scr[...] = h0_ref[0, 0].astype(jnp.float32)

    f32 = lambda r: r[0, 0, 0].astype(jnp.float32)
    h = h_scr[...]
    r = chunk_forward(f32(q_ref), f32(k_ref), f32(v_ref), f32(w_ref), f32(b_ref), f32(g_ref), h,
                      scale=scale, cfg=cfg)
    hpre_ref[0, 0, 0] = h
    h_scr[...] = r["h_next"]
    hf_ref[0, 0] = r["h_next"]                           # the last chunk's write is the final state
    o_ref[0, 0, 0] = r["o"]
    if full:
        gc_ref, aqk_ref, a_ref, vnew_ref, gcl_ref = extra
        gc_ref[0, 0, 0] = r["gc"]
        aqk_ref[0, 0, 0] = r["Aqk"]
        a_ref[0, 0, 0] = r["A"]
        vnew_ref[0, 0, 0] = r["v_new"]
        gcl_ref[0, 0, 0] = r["gc_last"][None, :]


def fused_forward(q, k, v, w, b, g, scale, h0, cfg, residuals="full"):
    """q..g: (B,H,nc,bt,D) chunked, head-major; h0 (B,H,D,D).

    Returns o, h_final, h_pre_all and, for residuals="full", also the other
    residuals of the three-kernel forward: gc, Aqk, A, v_new_all, gc_last."""
    if residuals not in ("full", "states"):
        raise ValueError("residuals must be 'full' or 'states'")
    full = residuals == "full"
    scale = float(scale)
    bsz, H, nc, T, D = q.shape
    io = pl.BlockSpec((1, 1, 1, T, D), lambda i, h, c: (i, h, c, 0, 0))
    sc = pl.BlockSpec((1, 1, 1, T, T), lambda i, h, c: (i, h, c, 0, 0))
    hs = pl.BlockSpec((1, 1, D, D), lambda i, h, c: (i, h, 0, 0))
    hp = pl.BlockSpec((1, 1, 1, D, D), lambda i, h, c: (i, h, c, 0, 0))
    gl = pl.BlockSpec((1, 1, 1, 1, D), lambda i, h, c: (i, h, c, 0, 0))
    ins = (q, k, v, w, b, g, h0)
    specs = [io, hs, hp] + ([io, sc, sc, io, gl] if full else [])
    shapes = [(bsz, H, nc, T, D), (bsz, H, D, D), (bsz, H, nc, D, D)]
    if full:
        shapes += [(bsz, H, nc, T, D), (bsz, H, nc, T, T), (bsz, H, nc, T, T), (bsz, H, nc, T, D),
                   (bsz, H, nc, 1, D)]
    outs = pl.pallas_call(
        lambda *r: _kernel(*r, scale=scale, cfg=cfg, full=full), grid=(bsz, H, nc),
        in_specs=[io] * 6 + [hs], out_specs=specs,
        out_shape=[out_struct(s, jnp.float32, *ins) for s in shapes],
        scratch_shapes=[pltpu.VMEM((D, D), jnp.float32)],
        compiler_params=cparams(cfg.vmem_mb, ("parallel", "parallel", "arbitrary")),
        interpret=cfg.interpret)(*ins)
    res = dict(o=outs[0], h_final=outs[1], h_pre_all=outs[2])
    if full:
        res.update(gc=outs[3], Aqk=outs[4], A=outs[5], v_new_all=outs[6], gc_last=outs[7][:, :, :, 0, :])
    return res
