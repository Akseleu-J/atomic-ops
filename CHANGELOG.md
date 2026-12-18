# Changelog

## [Unreleased]

### Changed (draft) — 2026-12-18

- **The default config is now the `hybrid` preset** (`BLRConfig.fused=True`, `fused_group=8`). Results change at the rounding level (within 3e-6 of `base` against float64). `make_cfg(preset="base")` or `fused=False` restores the three-kernel forward. `recompute_bwd=True` no longer needs an explicit `fused=True`.
- Docs: decode uses the XLA path (already the default of `decode_step`); the README example passed `g, b, w` in place of `w, b, g`, which gives wrong results without an error. The `fuse_prologue` docstring now states the gate formula the code computes.

### Fixed (draft) — 2026-12-17

- Single-pass bfloat16 dots (`dot_bf16`, `einsum_bf16`, `dot_exact_lhs`) now pass `precision=DEFAULT` explicitly. Under a global `jax_default_matmul_precision=highest` they inherited `highest` and Mosaic refused to compile the `fast`, `mid`, `precise` and `lowmem` presets ("Bad lhs type"). Test: `tests_gdn2/test_t22_global_precision.py`.
- Tests that compare Pallas `interpret=True` runs at 1e-6..1e-5 (t13, t14, t17, t19, t20) run on the CPU device; on a TPU backend the interpreter does not meet that. Full `tests_gdn2` on the TPU VM: 92 passed.

### Package hardening (M6, draft) — 2026-12-16

- Add `atomic_gdn2.__all__` and the public-API snapshot test `tests_gdn2/test_t21_public_api.py`; add `docs/API.md` with the compatibility rules.
- Add `ci/check_secrets.py` (credential-shaped strings, values never printed), wired into pre-commit and CI.
- Add `NOTICE` with acknowledgements; file-by-file provenance confirmation is still open before 1.0.0.
- Add `constraints-ci.txt`, `docs/VERSIONS.md` (version map), `scripts/make_sbom.py` (CycloneDX SBOM) and a CI `package` job that builds the wheel, installs it into a clean environment and uploads wheel plus SBOM.
- Add `docs/GUIDE.md` and a December 2026 section in `KNOWN_LIMITATIONS.md`.
- Publishing moves to Trusted Publishing (OIDC) with secret scan, tests and a clean-install check before the build; see `docs/VERSIONS.md` for the one-time PyPI setup.
- Add named presets (`make_cfg(preset=...)`); the default stays `base`.

### Documentation and evidence — 2026-10-17

- Add current four-path timings: 411.75 ± 5.13× peak gradient microbenchmark and 117.76 ± 0.15× synthetic LM step relative to OLD.
- Add numerical cancellation case study, original captures, exact TPU confirmation, independent verifier, reproduction notebooks and raw logs.
- Preserve historical and incomplete runs with roles and hashes; update README and known limitations.
- Kernel source, public APIs and package version unchanged. No new release is created.

**Why the headline numbers changed.** Earlier reports gave approximately 468× kernel
and 200.17× end-to-end speedups. The current three-seed, zero-damping protocol with
full-return-tree synchronization measures **411.75 ± 5.13×** and **117.76 ± 0.15×**,
respectively, against the author's OLD implementation. These are new measurements
under a corrected, explicitly documented protocol, not a rescaling of the old samples.
Comparator wrappers, numerical settings and the executable E2E setup also differ;
OLD uses block rematerialization in the current synthetic 34,873,952-parameter step.
The evidence does not isolate how much each protocol change contributes to the ratio
difference, and the incomplete original timing provenance does not establish that
the earlier figures were single-run measurements. Historical records remain unchanged.
See [current methods](benchmarks/README.md) and [scope](KNOWN_LIMITATIONS.md).


## [0.5.0-dev] - 2026-12-11 (hybrid kernel, phases 1-2; DRAFT, not released)

### Added
- **Hybrid fused forward** (`BLRConfig(fused=True)`, `fwd/fused.py`, design in
  `docs/HYBRID_KERNEL.md`): scores, WY solve, WY recompute and the state scan in
  one `pallas_call` with grid `(B, H, n_chunks)`, the chunk axis sequential and
  the state in a VMEM scratch (deltanet-tpu), `gc = tril @ g` inside the kernel
  (Marin, deltanet-tpu), two-level BLR with the BTL diagonal and the ladder
  solve (Atomic). Inputs stream per chunk. Residuals are the same, so the
  backward is unchanged. CPU: equal to the three-kernel forward to 4e-7;
  FP64 gate at g=-5 identical (worst 7.4e-6). Default off until TPU timing.
- `tests_gdn2/test_t16_fused_forward.py`; T11 traces the fused path under `shard_map`.
- **Phase 2, recompute backward** (`BLRConfig(fused=True, recompute_bwd=True)`,
  `bwd/fused_bwd.py`): the forward keeps only the chunk-start states (5x fewer
  residual floats at T = D = 128); the backward rebuilds scores, solve and
  `v_new` per chunk on a reversed sequential grid axis with `dL/dh` in VMEM.
  Per-chunk math is shared: `fwd/fused.py::chunk_forward` and
  `bwd/mega.py::chunk_backward` (extracted, the stored-residual kernel is
  otherwise unchanged). CPU: matches the stored-residual backward (bit-identical
  except dk/db/dg within 2e-6), FP64 gate unchanged. `tests_gdn2/test_t17_*`.
- **Math/layout options** (off by default, TPU A/B pending), `tests_gdn2/test_t18_*`:
  - `stack_dots`: matmuls that share an operand run as one MXU call — `[q; bk]`
    against the common key side in the scores; `[dMq; dMk]` against `kt` and one
    contraction for `dMqᵀ·qt + dMkᵀ·bkt` in B4. In the BTL diagonal the right
    dots stay separate: a shared column scale let terms underflow again at
    bs2=32, g=-5 (`dg` 1.3e-5 -> 1.2e-4, caught on CPU, fixed).
  - `leaf_inverse="nilpotent"`: ladder leaves from
    `(I-N)(I+N^2)(I+N^4)` on the block-diagonal part (exact since `N^8 = 0`),
    full C x C MXU matmuls instead of 8 sequential row substitutions.
  - CPU: both match the default path to <= 2e-6 and pass the FP64 gate at
    g=-5 alone, at bs2=32 and on the full hybrid path.
- **TPU A/B (Colab v5e-1, `attestation/v05-colab-ab-20261213`)**: alpha.7 B4
  fix confirmed (bs2=32 without it: `dg` 0.70 at g=-5; with it 6.4e-4; bs2=16
  1.4e-5). Speed vs default: bs2=32 1.14-1.19x, stack 1.05-1.06x, nilpotent
  ~1.00x, bs32+stack+nilpotent 1.17-1.24x (two sessions). The fused forward is
  slower (0.68-0.82x; with recompute 0.54-0.65x) but cuts compiled temp memory
  up to 5x and compile time ~45%. Small LM step: bs32+stack+nilpotent 1.03x,
  loss identical to 1e-6 over 200 steps.

### Fixed
- `diag="lean"` (alpha.7 form `exp(where(bool3d, d, -inf))`) failed to compile
  on TPU (XLA layout check, `rem == 0`). Now `exp(min(d, 0)) * mask`, the same
  values (d <= 0 on causal pairs). CPU re-checked; TPU re-run pending.

## [0.4.0-alpha.7] - 2026-12-11 (BTL backward diagonal; preview)

### Fixed
- **`dg` error of the BTL diagonal in the backward (B4)**, the cause of the
  bs2=32 cliff at g=-4.7..-5 measured on TPU (`dg` rel 0.70 at g=-5) and of
  part of the ~1e-3 `dg` floor at strong decay. Two causes, both in
  `bwd/b4.py::_diag_btl`:
  1. *Cancellation.* `dgc = q*dq + bk*dbk - k*dk` is a row-minus-column sum in
     which the `i == j` terms cancel exactly in real arithmetic. Through the
     legs `exp(+-half)` each such term carries the legs' rounding (~half *
     6e-8 relative); at strong decay the true `dgc` is small, so the residue
     dominated (B4-only `dgc` rel 4.5e-3 at bs2=32, g=-5, CPU float32).
     The `i == j` pair has decay exactly 1: it is now taken out of the dots,
     its `dq`/`dk` contribution added analytically and left out of `dgc`.
  2. *Underflow.* The small leg `e^{-half}` times a small score gradient falls
     below the float32 normal range; TPU flushes it to zero. Each row (left
     dots) or column (right dots) of `dM` is now scaled to max 1 before the
     dot and the scale restored after the large leg.
  B4-only `dgc` rel error at bs2=32, g=-5: 4.5e-3 -> 3.8e-6 (CPU); end to end
  (T10 old preset) `dg` 1.3e-5. The default bs2=16 path also improves
  (`dgc` 1.1e-4 -> 1.0e-7). `BLRConfig.btl_dm_scaling=False` restores the old
  formula (used as the control in T10/T15). Marin and deltanet-tpu avoid the
  problem differently: their diagonal is pairwise on the VPU with the mask
  applied before `exp`, like our `diag="lean"`.
- The 1.2e-3 `dg` error at `g=-g_max` reported in alpha.6 as a float32 floor
  was this B4 cancellation: now 1.4e-6 (all `highest`) / 5.5e-6 (default),
  and no first-step AdamW sign flips at g=-5 (was 0.6%).
- **`diag="lean"`**: the pairwise diagonal now masks before `exp`
  (`exp(where(i >= j, gc_i - gc_j, -inf))`, the Marin / deltanet-tpu device)
  instead of clipping to `+-diff_clip`, which biased strong decay upward; the
  backward also drops the `i == j` pair from `dgc`. B4-only `dgc` at bs2=32,
  g=-5: 8.6e-5 -> 8.1e-8. `diff_clip` no longer affects the diagonal.
- Defaults unchanged (`bs2=16`) until the TPU check (`scripts/btl_fix_check`)
  confirms bs2=32 and its speed.

### Added
- `tests_gdn2/test_t15_btl_underflow.py`; `PR-prep/audit_probes/probe_b4_localize.py`
  (outside the package) localizes the error to B4 against float64.

## [0.4.0-alpha.6] - 2026-12-10 (M1 numerics; preview)

### Fixed
- **Wrong `dg` gradient wherever `g` has exact zeros** (inside the domain
  `[-g_max, 0]`): `bwd/mega.py` gated terms with `exp_nonpos`'s mask `x < 0`,
  dropping them when a chunk-relative decay was exactly 0. Measured `dg`
  rel-L2 error 0.97 (all zeros), 0.035 (half zeros), 0.066 (decay then flat);
  the other eight outputs were unaffected. The mask is now `x <= 0`. This
  affected every precision mode and every earlier version; strictly negative
  `g` (what the layer normally produces) was not affected.
  Regression: `tests_gdn2/test_t13_zero_decay.py`. Not yet re-run on TPU.

### Added
- Dot mode `"bf16"`: one explicit bfloat16 pass with float32 accumulation, the
  same on every backend (`"default"` stays backend-dependent).
- `tests_gdn2/test_t12_precision_modes.py`: contract of the three modes.

## [0.4.0-alpha.5] - 2026-12-05 (shard_map; preview)

### Fixed
- Every `pallas_call` output now declares its manual axis type (the union of its
  inputs'), so training, prefill and Pallas decode type-check under
  `jax.shard_map` with the default `check_vma=True`. Before, only
  `check_vma=False` worked.

### Tests
- `tests_gdn2/test_t11_shard_map.py` traces the compiled paths under
  `shard_map` (red before, green after). JAX's CPU Pallas interpreter fails
  under `check_vma=True` (jax 0.12.0.1), so numerics under sharding rest on
  `attestation/v04-shard-check-20261204`. TPU compile of the training path under
  default `check_vma` confirmed in `attestation/v04-vma-check-20261206`;
  prefill and Pallas decode under `shard_map` are traced only.

## [0.4.0-alpha.4] - 2026-12-02 (decode on XLA; preview)

### Changed
- `decode_step` runs as plain JAX ops by default (`impl="xla"`). On TPU v5e
  inside a jitted `lax.scan` the Pallas step was 2.0-3.1x slower per token with
  identical results (`attestation/v04-edge-check-20261202`). The kernel stays
  available as `impl="pallas"`; both paths share one formula.

### Tests
- `test_decode_xla_matches_pallas`: both paths agree, including reset,
  bfloat16 state, the stability cap and the checkpoint gate prologue.

## [0.4.0-alpha.3] - 2026-12-01 (training gradient accuracy; preview)

### Changed
- Default `bs2` 32 -> 16 with `g_max=5` (owner decision). With `bs2=32` the `dg`
  gradient was wrong at `g=-5` (rel L2 0.70 on TPU). Measured cost: +10-21%
  forward+VJP (`attestation/v04-decay-ab-20261201`).
- `make_cfg` no longer raises `g_max` for small `bs2` (bs2=16 gave 10, bs2=8
  gave 20). Callers relying on the wider domain must pass `g_max` explicitly.
- `BTL_STOP` 80 -> 70, and a `UserWarning` for BTL configs whose half-span at
  `g=-g_max` exceeds it (explicit `bs2=32, g_max=5` still works but warns).

Confirmed on TPU v5e 2026-12-02 (`attestation/v04-edge-check-20261202`): the
new preset passes all seven VJPs at H=1/16 up to g=-5; bs2=32 fails from g=-4.7.

### Tests
- `tests_gdn2/test_t10_domain_edge.py`: seven VJPs of the default preset at
  `g=-g_max`, with a control that the old preset fails the same gate.

## [0.4.0-alpha.2] - 2026-11-26 (TPU serving-gate fixes; preview)

Fixes for the five serving gates that failed on Colab TPU v5e
(`gdn2_colab_inference_checks`, 2026-11-24). Each has a scaled-down CPU
interpret regression test (`tests/test_inference_v03.py::test_tpu_gate_*`),
red before the fix and green after. Confirmed on Kaggle TPU v5e 2026-11-29: all
`FIX_*` serving gates pass on the committed module
(`attestation/v04-tpu-campaign-20261129`).

### Known issue (training, found by the same campaign)
- With the default `diag="btl"`, `bs2=32`, the `dg` gradient has relative L2
  0.65-0.70 at `g=-5` (the `g_max` domain edge) on TPU; it passes at `g=-4.5`.
  `bs2=16` with `g_max=5` passes (+10-21% forward+VJP), `diag="lean"` passes
  (+64-83%). Fixed in 0.4.0-alpha.3
  (`attestation/v04-decay-ab-20261201`).

### Fixed
- **Segment ids in later launches** (`A_segment_offsets_in_second_launch`,
  rel L2 0.186 on TPU): the padded per-row segment block was built once from
  chunks `0..n-1`, so every launch after the first read the first launch's
  document ids. The block is now built per launch from that launch's chunks.
- **Tail-only prefill dropped `h0`** (`A_tail_only_preserves_nonzero_h0`,
  rel L2 0.90): with `L < bt` the first tail token was compared with id 0 and
  reset the state whenever the first document's id was not 0. It is now
  compared with itself: `h0` belongs to the first document whatever its id.
- **`cu_seqlens` boundary inside a chunk accepted**
  (`A_reject_cu_seqlen_inside_chunk`): the A2 check ran before the
  `cu_seqlens` conversion. It now runs on the converted ids.
- **`jax.jit` of `decode_step` and `chunk_forward_inference`**
  (`A_decode_jittable`, `A_prefill_jittable`): the numpy round-trip of pallas
  outputs failed on tracers. It now runs only for eager interpret-mode
  outputs, which also removes a device-to-host copy per call on TPU.

### Added
- `check_document_boundaries(segment_ids, bt)` and
  `cu_seqlens_to_segment_ids(cu_seqlens, bsz, L)`, exported from
  `atomic_gdn2`. Under `jax.jit` the ids are traced and the in-call boundary
  and g-domain checks are skipped; a serving loop validates on the host with
  these helpers before dispatch.

## [0.4.0-alpha] - 2026-11-20 (audit Stage 3; preview)

### Added
- **Arbitrary length (B7)**: `chunk_forward_inference` no longer requires
  `L % bt == 0` — full chunks run through the chunkwise kernel, the tail
  (`L % bt` tokens) runs through sequential decode steps with per-token
  document resets derived from `segment_ids` (a boundary inside the tail is
  handled by the decode reset path; boundaries inside the full-chunk region
  still raise per A2).
- **`LayerInputs` container** (audit Stage 3.1, B3 final): named frozen
  dataclass `LayerInputs(q, k, v, w, b, g)` with `validate(Dk, Dv)`; both
  entry points accept `inputs=LayerInputs(...)` as an alternative to six
  positional tensors — argument order can no longer be confused.
- **B4 friendly errors**: non-Python-float `scale` / `stability_tau` raise a
  clear `ValueError` ("concrete Python float") instead of a deep
  ConcretizationTypeError.
- Tests: arbitrary-length-vs-serial (with and without tail document resets),
  LayerInputs equivalence, B4 static-param error, adversarial zero-k /
  extreme-in-domain-g (21 gates total, all green).

## [0.3.1] - 2026-11-20

### Fixed (production audit — PR-prep/V0.3.0_PRODUCTION_AUDIT_AND_PLAN.md)
- **A1**: `segment_ids` with B>1 read only row 0's boundaries (34.8% silent
  cross-document state mixing) -> per-row TPU-legal padded blocks
  `(B, 8, PAD_N=128)`.
- **A2**: a document boundary inside a chunk was silently ignored (20.9%)
  -> now raises `ValueError` with the offending chunk/row (chunk-granularity
  resets only; callers split at boundaries).
- **A3**: `cu_seqlens` crashed for 1 and 3+ documents and for B>1 -> general
  conversion (1-D shared and per-batch `(B, n_docs+1)` forms; a boundary
  token starts its document).
- **A4**: `fuse_prologue` could not consume the checkpoint gate construction
  -> now takes `a_log (H,)` / `dt_bias (D,)` and computes
  `g = -exp(A_log) * softplus(g_raw + dt_bias)` in-kernel (NVlabs contract).
- **A5**: NaN/Inf persisted forever in a decode row -> in-kernel cleanup
  policy: non-finite state/output entries are zeroed (row restarts clean).
- **A6**: prefill never validated the `g` domain (58-205% silent error for
  out-of-domain inputs) -> clamped identically to decode (`g <= 0`) and
  raises outside the layer domain `[-g_max, 0]`.
- **B1**: `stability_tau` per-head in decode (matches prefill).
- **B3**: unified decode argument order `(q, k, v, w, b, g)`.
- **B2**: prefill accepts bfloat16 inputs (cast at the API boundary).
- **B5**: inference tests included in CI.

### Changed (training semantics — audit Stage 2.1)
- **`layer.py`: the write gate `w` is now squashed with a sigmoid**, matching
  the GDN-2 definition (arXiv:2605.22791) and the NVlabs reference
  (`w_proj(...).sigmoid()`). **Pre-0.3.1 checkpoints were trained with a
  linear (unbounded) write gate** — they remain internally consistent but
  deviate from the published GDN-2 semantics; re-evaluate or retrain before
  mixing with checkpoint-construction inference paths. Discovered during the
  production audit.

### Tests
- 16 gates total (audit probes A1-A6 and B1 became regression tests; the
  reviewer's P1-P10 probe scenarios all reproduce and are covered).

## [0.3.0] - 2026-11-16

### Added
- `atomic_gdn2.inference` module (also exported from the package root):
  - `decode_step`: single-token Pallas kernel for serving — per-row `reset=`,
    bfloat16 state storage (float32 compute), optional `stability_tau`
    Frobenius cap on the returned state. Verified bit-tight against
    `reference.token_serial_ref` in interpret mode.
  - `chunk_forward_inference`: forward-only prefill with bounded outputs
    (no training residuals), `segment_ids` document resets at chunk
    boundaries, bfloat16 state storage, optional stability cap.
- `fuse_prologue=True` on `decode_step`: l2-normalization and gate activations
  computed inside the kernel from raw projections (prologue-fusion method
  adapted from the deltanet-tpu inference stack to our domain contract).
- `cu_seqlens` on `chunk_forward_inference`: 1-D token offsets converted to
  per-token segment ids internally (boundary token starts the new document).
- Tests `tests/test_inference_v03.py` (8 gates, all pass in interpret mode on
  CPU): decode-vs-serial, reset-vs-separate, chunked-prefill-vs-serial,
  segment-ids-vs-separate, bf16-state drift, stability-tau cap,
  fuse-prologue-vs-pre-activated, cu-seqlens-vs-segment-ids.

## [0.2.0] — 2026-09-27

### Added — `atomic_gdn2` package
- Unified mega-backward: B2+B1+B3+B4+B5 in one Pallas launch
- T-22 numerical boundary documented (`half_span < 88`, `BTL_STOP=80`)
- Test suite T1–T9 under `tests_gdn2/`
- Reference implementations: `forward_ref`, `token_serial_ref`, `b4_exact_f64_np`
- Tools `tools_gdn2/`: `bench.py`, `t0_diagnose.py`
- Per-layer Amdahl decomposition (R² > 0.9999)

### Fixed
- O-1: removed clamp masks that gated `dgc`

### Removed
- `b4_dot_mode` config field. T4 phantom-parameter audit found no effect
  for `diag='btl'` at proj_dim>=768. Removed rather than fixed.
  B4 diagonal matmuls now always use `precision=HIGHEST`.
- `beta/gdn2_hybrid.py` hybrid path. Closed as `HYPOTHESIS-REJECTED`.
  Code preserved at `archive/gdn2_hybrid.py`.

### Historical performance

Earlier headline measurements are superseded for current reporting by the October 2026 three-seed experiment. Original documentation is preserved in `artifacts/historical-documentation/CHANGELOG.md`; raw historical records remain unchanged.

### Known issues

- Attestation reports **145 PASS / 1 FAIL**. The single FAIL is
  `3.1.easy_old`: the `associative_scan` legacy baseline hits
  `RESOURCE_EXHAUSTED: 234.76G temporaries exceed 15.75G HBM` on
  that shape. This is **expected baseline OOM, not a regression in
  `atomic_gdn2`** — the legacy scan materializes per-head state
  that the fused kernel does not. Documented for transparency, see
  `attestation/final_report.json`.


## [0.1.0] - 2026-09-06

First public release under the `atomic_ops` name (renamed from
`atomic_ops` prior to release; no prior published history).

### Added

- Fused GDN-2 forward kernels for TPU v5e in JAX/Pallas:
  Kernel A (chunk scores), Kernel B (WY block solve), Kernel C (recompute),
  Kernel D (inter-chunk scan).
- Fused backward kernels B1-B5 with a `jax.custom_vjp` trainable wrapper
  (`gdn2_pallas_forward_trainable`) that reuses forward residuals instead of
  recomputing them.
- Automatic fallback: CPU/GPU or `d_head != 128` dispatches to a checkpointed
  pure-JAX chunked-WY reference with identical `wy_eps` damping semantics.
- `KernelConfig` with TPU v5e presets `KAGGLE_SMALL` / `KAGGLE_MEDIUM` /
  `KAGGLE_LARGE`, plus `estimate_memory` / `get_recommended_config` helpers.
- Numerical-safety sanitizers at every kernel boundary and a per-stage
  diagnostic mode via the `GDN2_FWD_DIAG=1` environment flag.
- Layered correctness suite: CPU smoke tests, multi-seed TPU sweeps,
  finite-difference gradient checks, isolated B3-B5 backward-stage tests,
  BF16 dtype-contract checks, `wy_eps` damping coverage
  (see `docs/TESTING_STRATEGY.md`).
- Speed and memory benchmarks with raw results (`benchmarks/`).
- `beta/gdn2_hybrid.py`: experimental, opt-in hybrid JAX-forward +
  fused-Pallas-backward path. Not wired into the public dispatcher
  (`gdn2_forward_trainable`); see `KNOWN_LIMITATIONS.md` section 5 and
  `ROADMAP.md` for status and open validation items before this is
  recommended for production training.
- `ROADMAP.md`: tracked hypotheses and open performance items (MXU-factorized
  pairwise decay / `use_centering`, Kernel B block-solve investigation),
  explicitly marked as not-yet-implemented where applicable.
- `KNOWN_LIMITATIONS.md`: documented gaps (forward slower than pure-JAX WY
  forward, VPU-bound pairwise decay, TPU-only / `d_head=128` requirement,
  shape constraints, hybrid-path open items, kernel-gap diagnostic).
- MIT `LICENSE`.

### Known limitations

- The fused forward is currently slower than the pure-JAX WY forward
  (~0.62x on TPU v5e-8, forward-only). Training steps are backward-dominated,
  so the full cycle is still faster than the best pure-JAX baseline end-to-end.
- The pairwise decay computation (Kernel A / B4) is VPU-bound rather than
  MXU-bound; an MXU-factorized `use_centering` alternative is a documented
  hypothesis in `ROADMAP.md`, not implemented in this release.
- See `KNOWN_LIMITATIONS.md` for the full list, including the experimental
  hybrid path's open validation items.

### Performance (TPU v5e-8, train shape B=8, L=4096, 6 heads, d_head=128)

| Metric | FP32 | BF16 |
| --- | --- | --- |
| fwd+bwd vs associative_scan | 27.2x | 13.3x |
| fwd+bwd vs pure-JAX chunked WY | 2.6x | 3.4x |
| Best-case vs associative_scan (all shapes) | 38.8x | 18.7x |

[Unreleased]: https://github.com/Akseleu-J/atomic-ops/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Akseleu-J/atomic-ops/releases/tag/v0.1.0
