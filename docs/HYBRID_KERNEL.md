# Hybrid fused kernel (0.5 line): Atomic + Marin + deltanet-tpu

Status: design + phase 1 (fused forward) implemented behind `BLRConfig.fused`.
Code from Marin (Apache-2.0, itself derived from this repository) and
deltanet-tpu is not copied; the devices below are re-implemented here.

## What each implementation does best

| Area | Atomic (this repo) | Marin (levanter candidate) | deltanet-tpu |
|---|---|---|---|
| Intra-chunk scores | two-level BLR on the MXU; BTL diagonal on the MXU (accurate since alpha.7) | 2 sub-chunks; diagonal pairwise on VPU, mask before `exp` | 16-row sub-blocks; diagonal pairwise, `exp(min(x,0))` |
| Off-diagonal decay | centred legs, both <= 1 | centred at the last token of the earlier block, both <= 1 | centred at the sub-block start, both <= 1 |
| Cumulative decay | `jnp.cumsum` in XLA, `gc` in HBM | `tril @ g` inside the kernel | `tril @ g` inside the kernel, masked by document |
| WY solve | leaf-batched ladder, bf16x3 | static micro-substitution (no gathers, v4) | block doubling + Neumann product + one Newton–Schulz step, all MXU |
| State recurrence | whole sequence of a head in one kernel instance (`(1,1,nc,…)` blocks, VMEM bounds `max_chunks_per_call`) | XLA `lax.scan` | grid axis over chunks (`arbitrary`), state in a VMEM scratch, per-chunk DMA |
| Documents | boundaries only on chunk starts | none | any boundary inside a chunk (segment-masked decay) |
| Prologue | outside | outside | optional in-kernel L2 norm, sigmoid gates, `g = -exp(min(g,5))` |
| Backward | B1–B3 fused (`mega`), B4 analytic | five kernels | parallel prepass + sequential state kernel, states recomputed |
| Contract | FP64 gates, numerics modes, `shard_map` vma, decode on XLA | — | inference paths |

## The hybrid

One forward `pallas_call`, grid `(B, H, n_chunks)`, chunk axis sequential:

1. **In-kernel `gc`** (Marin, deltanet): `gc = tril @ g` at HIGHEST; no `gc` input
   tensor. `gc` is still written as a residual so the backward sees the same values.
2. **Scores** (Atomic): two-level BLR with the fixed BTL diagonal on the MXU, or
   `diag="lean"` with mask-before-exp (Marin/deltanet).
3. **Solve** (Atomic ladder; deltanet's doubling + Newton–Schulz as a later option).
4. **WY recompute + output + state update** with the state in a VMEM scratch
   carried across the chunk axis (deltanet). Inputs stream per chunk, so the
   sequence length is no longer bounded by VMEM.

Removed HBM traffic per chunk vs the three-kernel forward: `gc` read twice,
`Akk` write+read, `A` write+read, `Aqk` read (Aqk and A are still written as
residuals for the backward; phase 2 recomputes them instead).

## Phases

1. **Fused forward** (this change): drop-in for `build_scores` +
   `wy_solve_leafbatched` + `recompute_and_scan_slim`; same residuals; backward
   unchanged. Gate: equal to the three-kernel forward to float32 rounding, FP64
   gates unchanged, TPU time.
2. **Recompute backward** (deltanet): store only chunk-boundary states (or
   recompute them), recompute `Aqk`, `A` per chunk inside the backward;
   residual memory drops from `O(L·T)` to `O(L/T·D²)`.
3. **In-chunk documents** (deltanet): segment-masked `gc`, scores and state
   reset, lifting the chunk-start restriction of `chunk_forward_inference`.
4. **Fused prologue** (deltanet): optional in-kernel q/k normalisation and gate
   activations.
5. **Solve option**: doubling + Newton–Schulz inverse vs the ladder, A/B on TPU.

Each phase keeps the FP64 gates (T10, T13–T15) and adds a TPU A/B against the
previous phase.
