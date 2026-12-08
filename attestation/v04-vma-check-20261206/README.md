# shard_map with default check_vma, Kaggle TPU v5e-8, 2026-12-06

Code: `6d83faf` plus the six package files of `e14627a` (hashes in STATUS.json,
verified against that commit). jax 0.11.2. Same harness as
`v04-shard-check-20261204`, but `shard_map` is called with its default
`check_vma=True`. B=8, L=2048, D=128, H=16.

The training forward+VJP compiles and all four (data, heads) meshes match one
chip exactly (rel L2 = 0 on o, h and seven VJPs) with no collectives in HLO.
8 chips: 3.11-3.45 ms against 16.70 ms on one chip.

Not covered on TPU: the prefill and Pallas decode paths under shard_map (traced
by `tests_gdn2/test_t11_shard_map.py` only).
