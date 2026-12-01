# TPU campaign 2026-11-29 (Kaggle TPU v5e, one chip)

Runtime: jax 0.11.2, jaxlib 0.11.2, libtpu 0.0.48, numpy 2.5.4. D=128.
Campaign status `dispatch_finished`, 0.38 h; result archive manifest 95/95 verified.
Workers ran serially on one chip (eight-chip isolation was not established).
Training/Marin/ablation workers use the public pin recorded in `CAMPAIGN.json`
(`c4b8d62`).
Files are verbatim copies; hashes in `SHA256SUMS.json`.

## Serving module under test
`atomic_gdn2/inference.py` at commit `fb40181`, sha256 `48428c0a5c6c1cee1927ea9cf22223eb7b1ef9c96cbfe13b003e63f957ed6864` (matches the
hash recorded inside the TPU session).

All 17 `FIX_*` gates pass: FIX_PERF_prefill_L128, FIX_PERF_prefill_L2048, FIX_PERF_prefill_L4096, FIX_bf16_inputs_and_state, FIX_checkpoint_gate_formula, FIX_decode_bf16_drift, FIX_decode_cap_and_cleanup, FIX_decode_fp32_reset_handoff, FIX_decode_jit, FIX_fp32_tail, FIX_packed_segment_offsets, FIX_prefill_jit_packed_against_serial, FIX_reject_cu_seqlens_inside_chunk, FIX_reject_negative_gate_outside_domain, FIX_reject_segment_inside_chunk, FIX_row_specific_cu_seqlens, FIX_tail_only_h0.
The five failing `A_*` serving gates belong to the pre-fix v0.3.1 baseline module
that runs first in the same worker, and are retained.

Limits: H=2/8 serving shapes (not the H=16 target), synthetic inputs, no real
weights. Decode jit latency was measured on the v0.3.1 candidate, not `fb40181`.

## Serving latency, read with care
Jitted Pallas decode (0.31-0.35 ms) is not faster than a plain jitted JAX step
(0.26-0.38 ms) at B=1/8/32: both sit near the dispatch floor, so kernel cost is
not resolved. Eager wrappers are far slower (decode ~150 ms, prefill L=4096
8746 ms against 1.24 ms jitted).

## Open failures (retained)
- Training default `diag="btl"`, `bs2=32`, `wy_eps=0`: at `g=-5` the `dg`
  gradient has relative L2 0.65-0.70 against the CPU serial reference
  (`masked-diagonal__REPORT.json` arm `btl`, `microsolve__REPORT.json` arm
  `base`; `MARIN_*_strong_decay` atomic parity false). `diag="lean"` gives
  1.0-1.1e-3 on the same inputs.
- `microsolve` / `masked-diagonal` candidate speed was not measured: the
  strong-decay gate failed on the baseline arm and blocked the timed shapes.
