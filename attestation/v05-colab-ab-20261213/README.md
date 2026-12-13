# Hybrid / math-option A/B, Colab TPU v5e-1, 2026-12-13

> **DRAFT.** One chip, one session per notebook (NB5 repeats the leaders in a
> second session). Kernel only unless stated (NB4 is a small LM step).

Source: public `6d83faf` + the 12 `atomic_gdn2` files of local commit `b00b222`
(sha256-checked in each notebook), jax/jaxlib 0.11.2, libtpu 0.0.48.1. Result
JSONs and per-notebook MANIFESTs are in the subfolders; the original zips'
sha256 in `ZIP_SHA256.json`. Built by `scripts/colab/build.py`, worker
`scripts/colab/worker.py` (sha256 `67e560df…`).

## Accuracy against float64 (NB1, L=256, D=128, seeds 30/31, `wy_eps=0`)

Worst rel L2 over o, h and 7 gradients; inputs natural, mixed, exact-zero
mixed, aligned keys, g = -4.5 … -5.

| Variant | H=1 worst | dg at g <= -4.7 | H=16 worst |
|---|---|---|---|
| base (bs2=16, alpha.7 B4 fix) | 1.9e-4 (aligned) | 1.4e-5 | — (stage crashed, see below) |
| base without B4 fix | 1.3e-3 | 1.3e-3 | — |
| bs2=32 | 6.4e-4 (g=-5) | 6.4e-4 | — |
| bs2=32 without B4 fix | **0.70** (g=-5, 6/16 fail) | 0.70 | — |
| bf16x3 everywhere | 2.1e-4 | 1.5e-5 | 1.7e-4 |
| stack + nilpotent | 2.0e-4 | 1.4e-5 | 1.7e-4 |
| bs32 + stack + nilpotent | 6.4e-4 | 6.4e-4 | 3.9e-4 |
| … + bf16x3 | 4.4e-4 | 4.4e-4 | 3.8e-4 |
| fused / fused + recompute | 2.0e-4 | 1.7e-5 | 1.7e-4 |
| hybrid_all (bs32, fused, recompute, stack, nilpotent) | 6.4e-4 | 6.4e-4 | 3.9e-4 |

All pass the 5e-3 gate except bs2=32 without the B4 fix, which reproduces the
2026-12 cliff exactly. On TPU the fixed bs2=32 diagonal is 45x less accurate in
`dg` than bs2=16 (6.4e-4 vs 1.4e-5; on CPU 1.3e-5). Hypothesis, not tested: the
multi-pass bf16 emulation of float32 matmuls drops the low parts of operands
near e^-77, which fall below the normal float32 range.

Stage `acc_a` aborted when compiling `bs32_lean` (XLA `layout.h: Check failed:
rem == 0`): the alpha.7 lean diagonal `exp(where(bool3d, d, -inf))` does not
compile on TPU. Replaced by `exp(min(d, 0)) * mask` (not yet re-run on TPU).
`stack` and `nil` alone and all acc_a variants at H=16 were therefore not measured.

## Speed, forward+VJP (NB2/NB3, confirmed in NB5), median of 3 rounds x 20

| Variant | 1x16x4096 | 1x48x2048 | 4x8x2048 | 1x16x16384 | NB5 repeat |
|---|---|---|---|---|---|
| base | 4.86 ms | 6.94 ms | 4.77 ms | 23.26 ms | 4.94 / 7.01 / 23.32 |
| bs2=32 | 1.17x | 1.19x | 1.17x | 1.14x | 1.16x / 1.18x / 1.14x |
| stack | 1.06x | 1.05x | 1.05x | | |
| nilpotent | 1.00x | 1.01x | 1.00x | | |
| bf16x3 | 1.01x | 1.02x | 1.00x | | |
| stack + nilpotent | 1.06x | 1.06x | 1.06x | | |
| bs32 + stack + nilpotent | 1.21x | 1.24x | 1.22x | | 1.20x / 1.24x / 1.17x |
| … + bf16x3 | 1.23x | 1.37x | 1.36x | | (not repeated) |
| fused | 0.82x | 0.78x | | 0.82x | |
| fused + recompute | 0.56x | 0.54x | | 0.59x | |
| hybrid_all | 0.75x | 0.71x | | 0.75x | 0.74x / 0.72x / 0.75x |

Compiled temp memory: recompute 160 -> 32 MiB (1x16x4096), 240 -> 48 MiB
(1x48x2048), 1663 -> 1220 MiB (1x16x16384). Forward only (prefill): fused
0.68–0.72x, hybrid_all 0.83–0.84x of the three-kernel forward.

## Small LM training step (NB4: 8 layers, d_model 1024, 8 heads x 128, B=4, L=2048, AdamW, 200 steps)

| Variant | step | tokens/s | vs base | max abs loss diff vs base (200 steps) | compile |
|---|---|---|---|---|---|
| base | 267.0 ms | 30.7k | 1.000x | 0 | 146 s |
| bs32 + stack + nilpotent | 259.3 ms | 31.6k | 1.030x | 9.5e-7 | 130 s |
| hybrid_all | 278.3 ms | 29.4k | 0.960x | 9.5e-7 | 82 s |
| hybrid_all + bf16x3 | 277.1 ms | 29.6k | 0.964x | 9.5e-7 | 82 s |

The kernel is a small part of this step; projections and MLP dominate.

## Reading

* The B4 fix (alpha.7) is confirmed on TPU.
* Worth keeping: bs2=32 (+14–19%), stacked dots (+5–6%); together with the
  nilpotent leaves +17–24% in two sessions. bf16x3 adds speed only on top of
  bs2=32 and was not repeated in a second session.
* The fused single-kernel forward is slower on TPU (0.68–0.82x); its value is
  memory (recompute) and compile time, not speed. Phase 3 (documents in chunk)
  and phase 4 (prologue) are not pursued for speed until the fused path is fixed.
