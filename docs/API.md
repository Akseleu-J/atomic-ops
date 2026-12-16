# Public API of `atomic_gdn2` (draft for 1.0.0)

Frozen by `tests_gdn2/test_t21_public_api.py`: exported names, signatures (parameter names, order, plain defaults),
the fields of `LayerInputs` and `BLRConfig`, and the preset names. Anything not listed here is internal and may change
in any release (submodules `fwd`, `bwd`, `pipeline`, helpers with a leading underscore).

| Name | Role |
|---|---|
| `make_cfg(preset=None, **kw)` | Build a `BLRConfig`; `preset` is one of `PRESETS`, explicit keywords override it |
| `PRESETS`, `PROD`, `BLRConfig` | Named configurations (`base`, `hybrid`, `fast`, `mid`, `precise`, `lowmem`), production default, config dataclass |
| `make_blr_trainable(cfg, scale)` | Differentiable chunked layer (`custom_vjp`), inputs `q,k,v,w,b,g` |
| `LayerInputs` | Container of `q,k,v,w,b,g` accepted by the inference entry points via `inputs=` |
| `chunk_forward_inference(...)` | Chunked prefill with optional `h0`, `segment_ids` or `cu_seqlens` |
| `decode_step(...)` | One-token recurrent step with state and optional `reset` |
| `check_document_boundaries`, `cu_seqlens_to_segment_ids` | Packed-document helpers |

## Compatibility rules (from 1.0.0)

- Semantic versioning. A removal or rename of a listed name, parameter or config field is a major change.
- Adding an optional parameter at the end or a new config field with a default is a minor change; the snapshot test
  is updated in the same commit as the CHANGELOG entry.
- A deprecated name keeps working for one minor release and emits `DeprecationWarning`.
- Changing the default of a config field or the default preset changes numerics; it needs a CHANGELOG entry and the
  evidence required in `docs/NUMERICS.md` (the M2 rule: all gates pass, no median loss of 5% or more, a second session).
- The numerical contract per preset (error thresholds against a float64 reference) is part of the API and is checked
  by `tests_gdn2/test_t20_hybrid_contract.py`.

## Open before the freeze

- The default preset is still `base`; the switch to `hybrid` waits for the full `tests_gdn2` suite on TPU.
- `state_dtype` and `impl` accept values whose set is not yet fixed; the freeze covers the names, not those sets.
