"""Hybrid fused forward (docs/HYBRID_KERNEL.md, phases 1-2).

One pallas_call, grid (B, H, n_chunks) with the chunk axis sequential. Per chunk:
  gc = tril @ g in the kernel                        (Marin, deltanet-tpu)
  Aqk, Akk by two-level BLR with the BTL diagonal    (Atomic)
  A = (I + (1-eps) Akk)^-1 by the leaf-batched ladder (Atomic)
  WY recompute, output and state update, the state living in a VMEM scratch
  carried across the chunk axis                      (deltanet-tpu)
Inputs stream G chunks (cfg.fused_group) at a time, so the sequence length is not
bounded by VMEM. Within a block the scores of all G chunks and one batched solve
run before the sequential scan: per-chunk grid steps (G=1) left the solve's
sequential steps unshared and were 0.68-0.82x of the three-kernel forward on TPU.

residuals="full" returns what the stored-residual backward (bwd/mega.py) needs;
residuals="states" returns only the chunk-start states, for the recompute
backward (bwd/fused_bwd.py), which rebuilds everything else with chunk_forward.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..config import effective_group
from ..layout import causal_masks, cparams, out_struct
from ..precision import exp_nonpos, make_dot, sanitize
from .scores import blr_rows
from .solve import ladder_inverse_leafbatched


def chunk_scores(q, k, b, g, *, scale, cfg):
    """gc, Aqk, Akk of one chunk (independent of the state)."""
    T = cfg.bt
    causal, strict = causal_masks(T)
    gc = make_dot("highest")(causal, g)                   # in-kernel cumulative decay
    rq, rk = blr_rows(q, k, b * k, gc, scale, cfg, make_dot(cfg.dot_mode))
    return (gc, sanitize(jnp.concatenate(rq, 0) * causal, cfg.clip),
            sanitize(jnp.concatenate(rk, 0) * strict, cfg.clip))


def solve_batch(Akk, cfg):
    """A = (I + (1-eps) Akk)^-1 for any leading batch of chunks in one ladder call,
    so its sequential steps are shared by the whole batch."""
    return sanitize(ladder_inverse_leafbatched(Akk, cfg.wy_eps, cfg.bt, cfg.mb, cfg.solve_dot_mode,
                                               cfg.leaf_inverse), cfg.clip)


def chunk_scan(q, k, v, w, b, gc, A, Aq, h, *, scale, cfg):
    """WY recompute, output and state update of one chunk given its state h."""
    T = cfg.bt
    dot = make_dot(cfg.dot_mode)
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
    return dict(o=o, h_next=h_next, v_new=v_new, gc_last=gc_last)


def chunk_forward(q, k, v, w, b, g, h, *, scale, cfg):
    """Forward of one chunk from raw inputs and the state h before it (all float32).
    Deterministic: the recompute backward calls the same pieces again."""
    gc, Aq, Akk = chunk_scores(q, k, b, g, scale=scale, cfg=cfg)
    A = solve_batch(Akk, cfg)
    r = chunk_scan(q, k, v, w, b, gc, A, Aq, h, scale=scale, cfg=cfg)
    return dict(r, gc=gc, Aqk=Aq, A=A)


def block_forward(xs, h, *, scale, cfg):
    """Forward of G consecutive chunks: scores of all G (independent), one batched
    solve, then the sequential scan. xs: 6 arrays (G, T, D). Returns per-chunk dicts
    and the state after the block."""
    G = xs[0].shape[0]
    q, k, v, w, b, g = xs
    sc = [chunk_scores(q[j], k[j], b[j], g[j], scale=scale, cfg=cfg) for j in range(G)]
    A = solve_batch(jnp.stack([s[2] for s in sc]), cfg)
    out = []
    for j in range(G):
        r = chunk_scan(q[j], k[j], v[j], w[j], b[j], sc[j][0], A[j], sc[j][1], h, scale=scale, cfg=cfg)
        out.append(dict(r, h_pre=h, gc=sc[j][0], Aqk=sc[j][1], A=A[j]))
        h = r["h_next"]
    return out, h


def _kernel(*refs, scale, cfg, full):
    q_ref, k_ref, v_ref, w_ref, b_ref, g_ref, h0_ref = refs[:7]
    o_ref, hf_ref, hpre_ref = refs[7:10]
    extra, h_scr = refs[10:-1], refs[-1]

    @pl.when(pl.program_id(2) == 0)
    def _():
        h_scr[...] = h0_ref[0, 0].astype(jnp.float32)

    xs = [r[0, 0].astype(jnp.float32) for r in (q_ref, k_ref, v_ref, w_ref, b_ref, g_ref)]
    out, h = block_forward(xs, h_scr[...], scale=scale, cfg=cfg)
    h_scr[...] = h
    hf_ref[0, 0] = h                                     # the last block's write is the final state
    for j, r in enumerate(out):
        hpre_ref[0, 0, j] = r["h_pre"]
        o_ref[0, 0, j] = r["o"]
        if full:
            gc_ref, aqk_ref, a_ref, vnew_ref, gcl_ref = extra
            gc_ref[0, 0, j] = r["gc"]
            aqk_ref[0, 0, j] = r["Aqk"]
            a_ref[0, 0, j] = r["A"]
            vnew_ref[0, 0, j] = r["v_new"]
            gcl_ref[0, 0, j] = r["gc_last"][None, :]


def fused_forward(q, k, v, w, b, g, scale, h0, cfg, residuals="full"):
    """q..g: (B,H,nc,bt,D) chunked, head-major; h0 (B,H,D,D).

    Returns o, h_final, h_pre_all and, for residuals="full", also the other
    residuals of the three-kernel forward: gc, Aqk, A, v_new_all, gc_last."""
    if residuals not in ("full", "states"):
        raise ValueError("residuals must be 'full' or 'states'")
    full = residuals == "full"
    scale = float(scale)
    bsz, H, nc, T, D = q.shape
    G = effective_group(nc, cfg.fused_group)
    io = pl.BlockSpec((1, 1, G, T, D), lambda i, h, c: (i, h, c, 0, 0))
    sc = pl.BlockSpec((1, 1, G, T, T), lambda i, h, c: (i, h, c, 0, 0))
    hs = pl.BlockSpec((1, 1, D, D), lambda i, h, c: (i, h, 0, 0))
    hp = pl.BlockSpec((1, 1, G, D, D), lambda i, h, c: (i, h, c, 0, 0))
    gl = pl.BlockSpec((1, 1, G, 1, D), lambda i, h, c: (i, h, c, 0, 0))
    ins = (q, k, v, w, b, g, h0)
    specs = [io, hs, hp] + ([io, sc, sc, io, gl] if full else [])
    shapes = [(bsz, H, nc, T, D), (bsz, H, D, D), (bsz, H, nc, D, D)]
    if full:
        shapes += [(bsz, H, nc, T, D), (bsz, H, nc, T, T), (bsz, H, nc, T, T), (bsz, H, nc, T, D),
                   (bsz, H, nc, 1, D)]
    outs = pl.pallas_call(
        lambda *r: _kernel(*r, scale=scale, cfg=cfg, full=full), grid=(bsz, H, nc // G),
        in_specs=[io] * 6 + [hs], out_specs=specs,
        out_shape=[out_struct(s, jnp.float32, *ins) for s in shapes],
        scratch_shapes=[pltpu.VMEM((D, D), jnp.float32)],
        compiler_params=cparams(cfg.vmem_mb, ("parallel", "parallel", "arbitrary")),
        interpret=cfg.interpret)(*ins)
    res = dict(o=outs[0], h_final=outs[1], h_pre_all=outs[2])
    if full:
        res.update(gc=outs[3], Aqk=outs[4], A=outs[5], v_new_all=outs[6], gc_last=outs[7][:, :, :, 0, :])
    return res
