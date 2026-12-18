"""T20: numerical contract of the hybrid (fused) presets against a float64 token-serial reference.

Three presets (see docs/NUMERICS.md, "Hybrid presets"): fast, mid, precise. Each is checked on natural gates and
at strong decay (g = -4.7 and g = -5, the edge of the supported domain). The worst of the seven gradients,
the output and the final state (measured with `wy_eps=0`, which adds ~1e-3 of bias otherwise) must stay below the preset's threshold. Thresholds are about 10x above
the values measured on CPU (fast and mid 4.0e-5, precise 9.5e-6; TPU v5e agrees), so only a real regression trips them.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atomic_gdn2 import PRESETS as CFG_PRESETS, make_blr_trainable
from test_t16_fused_forward import LABELS, _inputs, _rel, _serial
from test_t18_math_opts import _cfg

# preset name -> threshold (config keys live in atomic_gdn2.PRESETS)
PRESETS = {"fast": 5e-4, "mid": 5e-4, "precise": 1e-4}
# decay=None is the natural gate family; floats are |g| per step (g = -decay)
CASES = {"natural": None, "g4.7": 4.7, "g5": 5.0}


def _reference(xs):
    with jax.enable_x64(True):
        x64 = tuple(jnp.asarray(np.asarray(t), jnp.float64) for t in xs)

        def f(x):
            ys, pull = jax.vjp(_serial, *x)
            return ys + pull((x[2], x[-1]))
        return dict(zip(LABELS, f(x64)))


def _kernel(cfg, xs):
    def f(x):
        ys, pull = jax.vjp(make_blr_trainable(cfg, 1.0), *x)
        return ys + pull((x[2], x[-1]))
    return dict(zip(LABELS, jax.jit(f)(xs)))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("preset", PRESETS)
def test_hybrid_preset_within_contract(preset, case):
    tol = PRESETS[preset]
    xs = _inputs(H=1, L=256, seed=31, decay=CASES[case])
    ref, got = _reference(xs), _kernel(_cfg(preset=preset, wy_eps=0.0), xs)
    errs = {n: _rel(got[n], ref[n]) for n in LABELS}
    worst = max(errs.values())
    print(f"T20 {preset:8s} {case:8s} worst={worst:.2e} " + " ".join(f"{n}={e:.1e}" for n, e in errs.items()))
    assert worst < tol, (preset, case, worst, errs)


def test_preset_keys():
    """`hybrid` is the default config; `base` is the three-kernel path; the others change only the documented keys."""
    assert _cfg(preset="hybrid") == _cfg() and CFG_PRESETS["base"] == {"fused": False}
    assert set(CFG_PRESETS) == {"base", "hybrid", "fast", "mid", "precise", "lowmem"}
    for name, kw in CFG_PRESETS.items():
        cfg = _cfg(preset=name)
        assert cfg.fused == (name != "base") and cfg.recompute_bwd == (name == "lowmem"), name
        assert (cfg.b4_dot_mode == "bf16x3") == (name in ("fast", "mid", "lowmem")), name
        assert (cfg.b3_dot_mode == "highest") == (name in ("mid", "precise")), name
    assert _cfg(preset="mid", b4_dot_mode="highest").b4_dot_mode == "highest"
    with pytest.raises(ValueError):
        _cfg(preset="nope")
