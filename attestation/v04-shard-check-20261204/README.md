# Head / batch sharding, Kaggle TPU v5e-8, 2026-12-04

Code: `6d83faf` (jax 0.11.2). Training kernel forward+VJP, default preset
(bs2=16, g_max=5, bt=128, wy_eps=1e-3). B=8, L=2048, D=128, H=16 and 48.
Every mesh (data, heads) with 8 chips runs the global forward+VJP under
`shard_map(..., check_vma=False)`; reference is the same computation on one chip.

| H | one chip, ms | 8 chips, ms | speedup | shard alone, ms |
|---|---|---|---|---|
| 16 | 16.53 | 3.09-3.13 | 5.28-5.35x | 2.37-2.54 |
| 48 | 48.13 | 6.92-7.16 | 6.72-6.96x | 6.28-6.39 |

- All 9 outputs (o, h and seven VJPs) match the one-chip result exactly
  (rel L2 = 0) for all meshes (1,8), (2,4), (4,2), (8,1).
- The compiled HLO of every mesh contains no all-gather, all-reduce,
  reduce-scatter, all-to-all or collective-permute; the same counter finds the
  all-reduce of a `psum` control. Mesh choice changes the time by under 4%.
- 8-chip time exceeds the time of one shard alone by ~0.5-0.8 ms.

Limits: one session; synthetic inputs; the kernel only. A model that shards
heads still has to gather head outputs for its projections, and data-parallel
training still reduces gradients; neither is included. `jax.lax.associative_scan`
under `shard_map` (the other half of Q1) was not measured. The package requires
`check_vma=False`, because its `pallas_call` out_shapes declare no
`manual_axis_type`.
