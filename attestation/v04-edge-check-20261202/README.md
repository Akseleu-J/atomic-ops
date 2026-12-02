# Edge check of the bs2=16 preset, Kaggle TPU v5e (one chip), 2026-12-02

Code: `43cb4b6` with `atomic_gdn2/config.py` from `e2b895c` (sha256 in STATUS.json).
jax 0.11.2, default matmul precision `highest`. Reference: CPU FP64 token-serial
VJPs, itself checked by directional finite differences (rel <= 3.2e-7).
Seven VJPs, output and state; B=1, L=256, D=128, H=1 and H=16, seeds 30/31.

## Accuracy (gate rel-L2 <= 5e-3)
- Default `btl bs2=16 g_max=5`, `wy_eps` 0 and 1e-3: passes every case
  (natural, mixed channels, constant g = -4.5 ... -5). Worst dg 1.3e-3 at g=-5.
- Control `bs2=32`: passes at -4.5 and -4.6 (dg 1.3e-3), fails from -4.7
  (7.4e-3) to -5 (0.70), at H=1 and H=16. Realised half-span: 71.3 passes,
  72.9 fails. The config warning threshold `BTL_STOP=70` sits below that.

## Decode (256 tokens in one jitted lax.scan, two opposite-order rounds)
The Pallas `decode_step` is slower than the plain JAX recurrence at every
shape, with bit-identical output and state:

| H | B | plain JAX, ms/token | Pallas, ms/token | Pallas / plain |
|---|---|---|---|---|
| 1 | 1 | 0.0035 | 0.0070 | 2.0 |
| 1 | 8 | 0.0052 | 0.0129 | 2.5 |
| 1 | 32 | 0.0100 | 0.0305 | 3.1 |
| 16 | 1 | 0.0068 | 0.0166 | 2.4 |
| 16 | 8 | 0.0287 | 0.0750 | 2.6 |
| 16 | 32 | 0.1020 | 0.2674 | 2.6 |

Single-call medians (0.23-0.47 ms) sit at the dispatch floor (empty call
0.14-0.23 ms) and do not separate the two.
