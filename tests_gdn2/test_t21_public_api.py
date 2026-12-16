"""T21: frozen public API of atomic_gdn2 (see docs/API.md).

Snapshot of the exported names, call signatures (parameter names, order and plain defaults), the fields of
`LayerInputs` and `BLRConfig`, and the preset names. A change here is an API change: it needs a CHANGELOG entry and,
for a removal or rename, a deprecation period (docs/API.md). Update the snapshot only together with that entry.
"""
import dataclasses
import inspect

import atomic_gdn2 as api

EXPORTS = [
    "BLRConfig", "make_cfg", "PROD", "PRESETS", "make_blr_trainable", "decode_step", "chunk_forward_inference",
    "LayerInputs", "check_document_boundaries", "cu_seqlens_to_segment_ids", "__version__",
]

# name -> [(parameter, default)], default "-" when required, plain values only (annotations are not frozen)
SIGNATURES = {
    "make_blr_trainable": [("cfg", "-"), ("scale", "-")],
    "make_cfg": [("preset", None), ("kw", "-")],
    "check_document_boundaries": [("segment_ids", "-"), ("bt", "-")],
    "cu_seqlens_to_segment_ids": [("cu_seqlens", "-"), ("bsz", "-"), ("L", "-")],
    "decode_step": [("q", None), ("k", None), ("v", None), ("w", None), ("b", None), ("g", None), ("state", None),
                    ("scale", 1.0), ("reset", None), ("state_dtype", "*"), ("stability_tau", None),
                    ("fuse_prologue", False), ("a_log", None), ("dt_bias", None), ("inputs", None), ("cfg", None),
                    ("impl", "xla")],
    "chunk_forward_inference": [("q", None), ("k", None), ("v", None), ("w", None), ("b", None), ("g", None),
                                ("scale", 1.0), ("cfg", None), ("h0", None), ("segment_ids", None),
                                ("cu_seqlens", None), ("state_dtype", "*"), ("stability_tau", None),
                                ("inputs", None)],
}

LAYER_INPUTS = ["q", "k", "v", "w", "b", "g"]
CONFIG_FIELDS = [
    "bt", "bc", "mb", "score_bs", "bs2", "diag", "diff_clip", "btl_dm_scaling", "clip", "wy_eps", "dot_mode",
    "solve_dot_mode", "b3_dot_mode", "b4_dot_mode", "b5_mode", "wp_dot_mode", "group", "max_chunks_per_call", "fused",
    "recompute_bwd", "fused_group", "stack_dots", "leaf_inverse", "interpret", "vmem_mb", "g_max",
]
PRESET_NAMES = ["base", "hybrid", "fast", "mid", "precise", "lowmem"]


def _sig(fn):
    out = []
    for name, p in inspect.signature(fn).parameters.items():
        if p.kind is p.VAR_KEYWORD:
            out.append((name, "-"))
        elif p.default is p.empty:
            out.append((name, "-"))
        elif name == "state_dtype":
            out.append((name, "*"))  # a dtype object: only its presence is frozen
        else:
            out.append((name, p.default))
    return out


def test_exports():
    assert sorted(api.__all__) == sorted(EXPORTS)
    for name in EXPORTS:
        assert hasattr(api, name), name


def test_signatures():
    for name, expected in SIGNATURES.items():
        assert _sig(getattr(api, name)) == expected, name


def test_layer_inputs_fields():
    assert [f.name for f in dataclasses.fields(api.LayerInputs)] == LAYER_INPUTS


def test_config_fields():
    assert [f.name for f in dataclasses.fields(api.BLRConfig)] == CONFIG_FIELDS


def test_preset_names():
    assert list(api.PRESETS) == PRESET_NAMES
    for name in PRESET_NAMES:
        api.make_cfg(preset=name)
