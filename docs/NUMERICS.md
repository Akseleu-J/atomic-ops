# Numerical contract of atomic_gdn2

> **DRAFT.** Updated 2026-12-11 for 0.4.0-alpha.7 (CPU numbers; TPU check pending).

Status: 2026-12-10, version 0.4.0-alpha.6. All numbers below are relative L2
errors against a float64 token-serial reference unless said otherwise.

## Precision modes

| mode | meaning |
|---|---|
| `highest` | float32 products and accumulation |
| `bf16x3` | three bfloat16 passes (hi·hi + hi·lo + lo·hi), float32 accumulation. Not bit-equal to float32: about 4e-6 on a single matmul against 2e-7 for `highest` |
| `bf16` | one bfloat16 pass, explicit, the same on every backend (about 2e-3 on a matmul) |
| `default` | the backend's own matmul: bfloat16 on TPU, float32 on CPU. Not a contract mode |

Stages and their config keys: `dot_mode` (scores, C/D, B5, wp recompute),
`solve_dot_mode` (WY ladder), `b3_dot_mode` (backward B1–B3). B4 always uses
`highest`.

**Default preset: `dot_mode=highest`, `solve_dot_mode=bf16x3`,
`b3_dot_mode=bf16x3`, `wy_eps=1e-3`, `bs2=16`, `g_max=5`.**

## Domain

`g ∈ [-g_max, 0]`, both ends included. `k` normalised and `b` in (0, 1) as the
layer constructs them. Gradients are correct for exact zeros in `g` since
0.4.0-alpha.6 (before, `dg` was wrong by 3–97% there). Up to alpha.6 `dg` at
`g = -g_max` had an error of about 1.2e-3 in every mode. It was not a float32
limit but cancellation in the backward BTL diagonal (B4), fixed in alpha.7:
`dg` at `g = -5` is now 1.4e-6 (all `highest`) to 5.5e-6 (default modes).

## Measured accuracy (CPU interpret, B=1 H=1 L=256 D=128, seeds 30/31, `wy_eps=0`)

Worst gradient (rel L2) per input family; "aligned keys" means nearly identical
unit keys with erase gate 0.999, the hardest case for the WY system.

| preset | natural | g = −5 | aligned, g = 0 | aligned, g = −0.05 |
|---|---|---|---|---|
| all `highest` | 6e-7 | 2e-6 † | 7e-6 | 3e-6 |
| default modes | 8e-6 | 9e-6 † | 4e-4 | 7e-5 |
| all `bf16x3` | 9e-6 | 1.2e-3 | 4e-4 | 7e-5 |
| `b3_dot_mode=bf16` | 4e-3 | 4e-3 | **0.20** | **0.03** |
| all `bf16` | 5e-3 | 5e-3 | **0.16** | **0.04** |
| default modes, `wy_eps=1e-3` | 9e-4 | 1.1e-3 | 2e-3 | 2e-3 |

† Re-measured after the alpha.7 B4 fix (was 1.2e-3). The other rows of the
`g = −5` column were measured before the fix and are upper bounds.

Forward output and state: ≤ 1e-6 (`highest`), ≤ 4e-5 (default), ≤ 1e-4 (all
`bf16x3`), up to 3e-2 (all `bf16`).

### Thresholds

* Default preset: every output and gradient ≤ **5e-3**, enforced by
  `tests_gdn2/test_t10`, `t13`, `t14` and the TPU attestations.
* `bf16` (or `default` on TPU) in `solve_dot_mode` / `b3_dot_mode` is **outside
  the contract**; the config warns.
* `wy_eps=1e-3` (training default) adds about 1e-3 of bias, mostly to `db`;
  `wy_eps=0` removes it. Both are within the threshold.

## Hybrid presets (fused forward, backward knobs)

Config keys: `fused`, `recompute_bwd`, `fused_group`, `b5_mode` (`matmul` | `split3`), `b4_dot_mode`,
`wp_dot_mode`. Three presets, measured on TPU v5e (L=256, D=128, 2 seeds, float64 and 110-digit references
agree; worst gradient, relative L2) and timed at B=16, L=4096, H=6:

| preset | keys on top of `fused=True, fused_group=8, b5_mode="split3", wp_dot_mode="bf16x3"` | natural | aligned, g = 0 | g = −4.7 | g = −5 | ms |
|---|---|---|---|---|---|---|
| base (three kernels) | default modes | 8.9e-6 | 2.0e-4 | 1.3e-5 | 9.5e-6 | 4.60 |
| fast | `b4_dot_mode="bf16x3"` | 1.1e-5 | 1.9e-4 | 5.0e-5 | 4.3e-5 | 3.55 |
| mid | fast + `b3_dot_mode="highest"` | 9.5e-6 | 5.0e-5 | 4.4e-5 | 4.4e-5 | 4.00 |
| precise | `b3_dot_mode="highest", solve_dot_mode="highest"`, `b4_dot_mode` default | 4.0e-6 | 1.4e-5 | 1.5e-5 | 5.2e-6 | 4.58 |

`recompute_bwd=True` keeps only chunk states (34 MB against 168 MB temporary memory at 16×4096) for +25% time on
`fast`; accuracy is unchanged. `b4_dot_mode="bf16x3"` saves about 10% time but is 3–5× worse at g = −4.7 and −5.
`solve_dot_mode="highest"` adds nothing once `b4_dot_mode="bf16x3"` is on. Error is flat in sequence length
(L = 1024, 4096, 16384 measured) and does not accumulate with it.

Select a preset with `make_cfg(preset="mid")` (`atomic_gdn2.PRESETS`; explicit keywords override it). `hybrid` is
the fused path with default dot modes (`fused=True, fused_group=8`), `lowmem` is `fast` with `recompute_bwd=True`.

**Default (M2 decision, 2026-12-18): `hybrid`.** `BLRConfig()` and `make_cfg()` now run the fused forward
(`fused=True, fused_group=8`); `make_cfg(preset="base")` (`fused=False`) keeps the three-kernel forward. Reasons:
forward+backward −12% at 16×4096 and −5% at 24×8192 in repeated TPU sessions, the same memory, accuracy within
3e-6 of `base`, the full `tests_gdn2` suite passing on the TPU VM, and an identical loss in the training runs below. The
gain on a whole training step is 0.6–1.9% with dense layers also at `highest` (see the caution below). Measured at D=128 only; `fused_group=8` at larger D is not measured.
Prefill (`chunk_forward_inference`) has its own kernels and does not use `fused`. `mid` is recommended for training
(all outputs ≤ 5e-5); `fast` is for runs that accept 5e-5 at the domain edge, `precise` for reference-grade gradients.

**Third TPU session (NB13, 2026-12-17, order reversed, 5 rounds, jax 0.11.2, libtpu 0.0.48.1, commit `7387421`).**
Forward+backward, median ms (ratio to `base`), 1x16x4096: base 4.65, hybrid 4.11 (0.88), mid 4.04 (0.87), fast 3.62
(0.78), precise 4.65 (1.00), lowmem 4.51 (0.97, 34 MB of temporaries against 168 MB). 1x24x8192: base 16.77, hybrid 15.86
(0.95), mid 15.56 (0.93), fast 14.32 (0.85), precise 17.31 (1.03), lowmem 16.90 (1.01). Accuracy against the CPU float64
reference (seeds 30, 31; natural, aligned, g = -4.7 and -5): hybrid and base 9e-6 to 1.9e-4 (aligned keys),
fast 1.9e-4 on aligned keys and at most 5.0e-5 elsewhere, mid at most 5.0e-5, precise at most 1.5e-5. Speed and
accuracy match NB12, so `mid` is now confirmed in two sessions as well.

**Test suite on TPU: not passing.** `tests_gdn2` (not slow) on the TPU backend gave 72 passed, 20 failed, 1 skipped
(files t13, t14, t17, t19, t20; all use `interpret=True`, the Pallas interpreter running on the TPU backend). In the same
session the compiled kernels meet the contract (accuracy above). A diagnosis run (NB14) repeated the five files with
`JAX_DEFAULT_MATMUL_PRECISION=highest`: the same 20 fail with identical numbers, so the default dot precision is not the
cause. The failures include t17, which compares two interpret runs with each other (no float64 reference) and differ by
3e-3..5e-3 on TPU versus ~1e-6 on CPU, and t19, where the `split3`/`bf16x3` knobs move results by 2e-3..4e-3 instead of
≤2e-4. So the Pallas interpreter on the TPU backend does not reproduce float32 at the precision these tests need; the
exact mechanism is not established. These five modules are therefore pinned to the CPU device (`tests_gdn2/conftest.py`),
and the compiled TPU kernels are gated by the worker's accuracy mode (T20 thresholds), not by these tests.

**Fourth TPU session (NB15), tests and end-to-end.** With those modules on CPU the full `tests_gdn2` (not slow) on the TPU
VM gives **92 passed, 1 skipped, 0 failed**. A small-LM training run (4×2048, d=1024, 8 layers, 8 heads, 100 steps,
global `jax_default_matmul_precision=highest` set by the worker) gave `base` 263.7 ms/step and `hybrid` (H0) 258.8 ms/step
(−1.9%: the kernel is a small share of the whole step at this size), identical loss trajectory (max |Δloss| 9.5e-7, loss
5.546 → 3.541). `fast`, `mid`, `precise` and `lowmem` failed to compile in that run: Mosaic "Bad lhs type" on a bf16×bf16
dot at fp32 contract precision. Cause (reproduced in the jaxpr on CPU): the single-pass bf16 dots (`dot_bf16`,
`einsum_bf16`, `dot_exact_lhs`) did not pass `precision`, so they inherited a global `highest`. This is a user-visible
hazard, not only a harness artefact. Fixed by passing `precision=DEFAULT` explicitly (exact for bf16 operands with float32
accumulation; `tests_gdn2/test_t22_global_precision.py`). Confirmed on TPU in NB16 (below).

**Fifth TPU session (NB16), training step of every preset under a global `highest`.** All six presets compile and run.
Median step time, ratio to `base`:

| preset | 4×2048, d=1024, 8 heads, 8 layers (100 steps) | 1×8192, d=2048, 16 heads, 4 layers (60 steps) |
|---|---|---|
| base | 264.98 ms | 490.16 ms |
| hybrid | 259.82 ms (0.981) | 487.07 ms (0.994) |
| fast | 253.12 ms (0.955) | 482.75 ms (0.985) |
| mid | 259.03 ms (0.978) | 486.45 ms (0.992) |
| precise | 263.60 ms (0.995) | 491.03 ms (1.002) |
| lowmem | 261.48 ms (0.987) | 490.10 ms (1.000) |

One session, no interleaving, so differences below about 1% are not resolved. The kernel-level gain (12–22%) becomes
0.6–4.5% of a whole step here. Caution: the global `highest` also applies to the dense layers of the model (six matmul
passes instead of one), which inflates the rest of the step, so these shares understate the gain of a normal run with
default dense precision. A measurement at default precision is pending. The loss agrees with `base` within 9.5e-7 at every step and the gradient norm within
2.2e-7 relative. This is a weak test of training quality: the data is a first-order Markov source, which a model can fit
without using the memory, and the gates stay near their initial values. It shows that the presets compile, run and do not
diverge, not that they train a real model equally well.

**Threshold for the hybrid presets** (enforced by `tests_gdn2/test_t20_hybrid_contract.py`): fast and mid
≤ 5e-4, precise ≤ 1e-4, on natural gates and at g = −4.7 / −5. The measured values above, and those on CPU interpret (≤ 4.0e-5 for fast and mid, ≤ 9.5e-6 for precise), are about 10× lower.

External kernels on the same inputs (fp32): natural 3.2–3.5e-6, aligned 1.2e-5, g = −5 6.3e-4 – 8.3e-4 (they have
no `g_max` guard).

## How often the trained models reach strong decay

FP32 serial forward of the published checkpoints (`Akseleu/Atomic-GDN2`, `hybrid` 307M and `baseline` 334M) on
24 × 512 real OpenWebText tokens per model; mean next-token loss 2.87 and 2.88. `g = -min(softplus(·), 5)` was
recorded at every GDN-2 layer (21 and 28 layers; 264M and 352M channel-token values). Window means use aligned
32-token windows (`bs2=32`). Raw per-layer counts: Kaggle kernel `atomic-gdn2-gate-dist`, model revision `253ecc40`.

| | hybrid 307M | baseline 334M |
|---|---|---|
| median \|g\| bin | 0.25–0.5 | 0.25–0.5 |
| values with \|g\| > 1 | 6.9% | 6.8% |
| values with \|g\| ≥ 4.5 | 0.014% | 0.021% |
| clamped at `g_max = 5` | 0.005% | 0.012% |
| 32-token windows with mean \|g\| > 3 | 0.0099% | 0.024% |
| 32-token windows with mean \|g\| > 4.5 | 0 | 0.0071% (783 of 11.0M) |
| largest window mean \|g\| | 4.29 | 5.00 (fully clamped) |

So the `g = −5` region that decides the `dg` accuracy and the `bs2=32` limit (valid only for `g_max ≲ 4.5`) is almost
unused by these models: windows beyond 4.5 exist only in the baseline (layers `Block_2/GDN2Sub_3`, `Block_3/GDN2Sub_1`)
and make up less than 0.01% of windows. This is a forward measurement on 12k tokens, not a training-dynamics result;
it says nothing about how much the `dg` error matters when the gate is near −5 during training.

## Clip, sanitize and `wy_eps` on real activations

Inputs (`q, k, v, w, b, g`) were taken from the published 307M and 334M checkpoints at the 8 GDN-2 layers with the
strongest decay (window mean \|g\| up to 5.00, plus one typical layer per model): 256-token segments, 2 heads, zero
initial state, `bs2=32` as trained. Kernel (CPU interpret, default modes) against a float64 token-serial reference,
worst of the nine outputs/gradients, relative L2:

| variant | worst, max over 8 dumps | worst, median | `dg` max | `db` max |
|---|---|---|---|---|
| default (`clip=1e4`, `wy_eps=1e-3`) | 9.9e-4 | 8.0e-4 | 7.5e-4 | 9.9e-4 |
| `wy_eps=0` | 1.7e-5 | 1.2e-5 | 7.2e-6 | 1.7e-5 |
| `clip=1e30` (sanitize effectively off) | 9.9e-4 | 8.0e-4 | 7.5e-4 | 9.9e-4 |
| both off | 1.7e-5 | 1.2e-5 | 7.2e-6 | 1.7e-5 |

* **`clip` / `sanitize` never act on these inputs.** Raising the clip changes no output by even one bit (max abs
  difference 0.0 in all 8 dumps), and every result is finite. Removing it is safe here, but this covers only the 8
  layer segments above and the gates the trained models produce; it is not a proof for other inputs (the
  clip still guards against overflow if `|g|` exceeds the domain).
* **`wy_eps=1e-3` is the whole error.** The ~1e-3 error is bias in `db` that disappears with `wy_eps=0` (1.7e-5 at
  most). Removing `wy_eps` changes outputs and gradients by up to 4e-3 in absolute value, so a model trained with
  `wy_eps=1e-3` should be evaluated, not assumed, under `wy_eps=0`. No stability issue appeared without it on the aligned
  keys of these layers, but the earlier aligned-key stress (`test_t14`) is where `wy_eps` matters, so it stays in the
  training default until the stress case is re-run without it.

## What this means for the first AdamW step

With zero moments the first update is `g / (|g| + 1e-8)`, which turns tiny
gradient errors into large update errors when `|g| ≲ 1e-8`.

* Natural inputs, default modes: no sign flips; update rel L2 9e-3.
* `g = −5`: half of the `dg` coordinates have `|g| < 1e-7`. Up to alpha.6
  about 0.6% of update signs differed in every mode; after the alpha.7 B4 fix
  none differ (all `highest` and default modes, seeds 30/31), update rel L2
  ≤ 2e-4.
* `b3_dot_mode=bf16` on aligned keys: about 9% of update signs differ.

## What is not established

* All numbers are CPU interpret; the TPU MXU accumulates bf16x3 differently.
  TPU attestations cover the default preset only
  (`attestation/v04-edge-check-20261202`), and the zero-`g` fix has not yet run
  on TPU.
* Real checkpoint activations were used only for 8 layer segments (section "Clip, sanitize and `wy_eps`"); removing clipping, `sanitize`
  or `wy_eps` (as Marin does) is not justified or ruled out here.
* A bfloat16 training path for 1B would need `b3` and `solve` kept in `bf16x3`;
  `dot_mode=bf16` alone has not been measured.
* The historical seed 0/1 parameter-update gate failures of the earlier kernel
  generation are described in `KNOWN_LIMITATIONS.md` and were not re-examined.

Script and raw results: `attestation/v04-numerics-20261210/` (`ref`, then `kern` per config).
