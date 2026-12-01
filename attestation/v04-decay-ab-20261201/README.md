# Strong-decay A/B, Kaggle TPU v5e (one chip), 2026-12-01

Kernel commit `fb40181`; jax 0.11.2; default matmul precision `highest`; `g_max=5`.
Accuracy: seven VJPs, output and state against a CPU FP64 token-serial reference,
B=1 H=1 L=256 D=128, seeds 30/31, constant g in {natural, -1, -3, -4, -4.5, -5},
`wy_eps` 0 and 1e-3; gate rel-L2 <= 5e-3.

- `btl bs2=32` (default): passes through g=-4.5 (dg 8.3e-4), FAILS at g=-5
  (dg 0.70 on both seeds' worst case, absolute error 4.4e-5, |dg| 2.0e-3).
- `btl bs2=16` and `lean bs2=32` pass everywhere (dg 1.3e-3 and 1.2e-3 at g=-5).
- `wy_eps=1e-3` alone contributes about 1e-3 to db at every decay.

Forward+VJP cost against the default, two opposite-order rounds in one session
(B=4 D=128): bs2=16 +16%/+11% (H=6, L=2048/4096), +21%/+10% (H=16); lean
+73%/+64% (H=6), +83%/+65% (H=16). H=16 ran without compile or memory errors.

Not established: the mechanism (an FP32 range effect near half span 77.5 is the
working hypothesis), the exact threshold between 4.5 and 5, non-constant g, a
second session, and any effect on training.
