"""Single source of truth for kernel configuration."""
from __future__ import annotations
import dataclasses as dc
import math
import warnings
import jax

MB = 1024 * 1024
# "default" is the backend's own default matmul (bf16 on TPU, float32 on CPU); "bf16" is
# explicit single-pass bfloat16 on every backend. See docs/NUMERICS.md.
DOT_MODES = ("highest", "bf16x3", "bf16", "default")
DIAGS = ("btl", "lean")
BTL_HARD_LIMIT = 88.0     # exp overflow of one BTL leg (f32)
BTL_WARN = 60.0
BTL_STOP = 70.0           # TPU: dg accurate at span 69.75 (g=-4.5, bs2=32), wrong at 77.5 (g=-5)


def _default_interpret() -> bool:
    return jax.default_backend() != "tpu"


def effective_group(n_chunks: int, requested):
    if requested is None or requested >= n_chunks:
        return n_chunks
    g = int(requested)
    while g > 1 and n_chunks % g:
        g -= 1
    return max(1, g)


@dc.dataclass(frozen=True)
class BLRConfig:
    # geometry
    bt: int = 128
    bc: int = 64            # bt == 2*bc (kept for reference ladder API)
    mb: int = 8             # ladder leaf size
    score_bs: int = 128     # outer BLR block
    bs2: int = 16           # inner BLR block (BTL diagonal size!). half_span = (bs2-1)/2*|g|
    diag: str = "btl"       # 'btl' (MXU) | 'lean' (exact non-centered, slower)
    diff_clip: float = 20.0
    btl_dm_scaling: bool = True     # B4 BTL diagonal: unit-scale dM rows/cols (float32 underflow fix)
    # numerics
    clip: float = 1e4
    wy_eps: float = 1e-3
    dot_mode: str = "highest"        # scores / cd / B5 / wp recompute
    solve_dot_mode: str = "bf16x3"   # ladder
    b3_dot_mode: str = "bf16x3"      # B1/B2/B3
    b4_dot_mode: str = "highest"     # B4 score-gradient dots (BTL legs, off-diagonal blocks)
    b5_mode: str = "matmul"          # B5 reverse cumulative sum: 'matmul' (triu @ x, HIGHEST) | 'split3' (3 exact bf16 passes)
    wp_dot_mode: str | None = None   # backward recompute of wp = A @ (b k e^gc); None -> dot_mode
    # execution
    group: int | None = None         # None -> all chunks
    max_chunks_per_call: int = 32    # longer sequences are segmented (h carried)
    fused: bool = True               # hybrid forward: scores+solve+scan in one kernel (docs/HYBRID_KERNEL.md)
    recompute_bwd: bool = False      # with fused: keep only chunk states, recompute the rest in backward
    fused_group: int | None = 8      # chunks per fused grid step (None -> all); largest divisor of nc used
    stack_dots: bool = True          # one MXU call for matmuls sharing an operand (scores, B4); TPU 1.05-1.06x
    leaf_inverse: str = "nilpotent"  # ladder leaves: 'nilpotent' (3 MXU matmuls) | 'loop' (row substitution)
    interpret: bool = dc.field(default_factory=_default_interpret)
    vmem_mb: float = 150.0
    # domain
    g_max: float = 5.0               # clamp on |g| per token (see btl_half_span_max)

    def __post_init__(self):
        if self.bt != 2 * self.bc:
            raise ValueError(f"bt={self.bt} must equal 2*bc")
        if self.bt % self.score_bs or self.score_bs % self.bs2:
            raise ValueError("need bt % score_bs == 0 and score_bs % bs2 == 0")
        if self.mb & (self.mb - 1) or self.bt % self.mb or (self.bt // self.mb) & (self.bt // self.mb - 1):
            raise ValueError("mb and bt/mb must be powers of two dividing bt")
        if not 0.0 <= self.wy_eps < 1.0:
            raise ValueError("wy_eps in [0,1)")
        for m in (self.dot_mode, self.solve_dot_mode, self.b3_dot_mode):
            if m not in DOT_MODES:
                raise ValueError(f"dot mode {m} not in {DOT_MODES}")
        # single-pass bf16 ("default" is that on TPU) in the solve / backward B1-B3
        # stages gave db errors up to 0.2 on aligned keys (docs/NUMERICS.md)
        low = [n for n in ("solve_dot_mode", "b3_dot_mode") if getattr(self, n) in ("bf16", "default")]
        if low:
            warnings.warn(f"{', '.join(low)}: single-pass bfloat16 is outside the numerical contract, "
                          "see docs/NUMERICS.md", UserWarning, stacklevel=3)
        if self.diag not in DIAGS:
            raise ValueError(f"diag must be in {DIAGS}")
        if self.b5_mode not in ("matmul", "split3"):
            raise ValueError("b5_mode must be 'matmul' or 'split3'")
        for m in (self.b4_dot_mode, self.wp_dot_mode):
            if m is not None and m not in DOT_MODES:
                raise ValueError(f"dot mode must be in {DOT_MODES}")
        if self.leaf_inverse not in ("loop", "nilpotent"):
            raise ValueError("leaf_inverse must be 'loop' or 'nilpotent'")
        if self.recompute_bwd and not self.fused:
            raise ValueError("recompute_bwd=True needs fused=True")
        # The TPU evidence for BTL_STOP predates btl_dm_scaling (alpha.7); keep the
        # warning until the TPU check of the fix lifts it.
        if self.diag == "btl" and self.btl_half_span_max > BTL_STOP:
            warnings.warn(
                f"BTL half-span {self.btl_half_span_max:.1f} at g=-g_max exceeds {BTL_STOP}: "
                "gradients are inaccurate at the domain edge (attestation/v04-decay-ab-20261201). "
                "Use a smaller bs2, a smaller g_max or diag='lean'.", UserWarning, stacklevel=3)

    @property
    def n_sub(self): return self.bt // self.score_bs
    @property
    def n_inner(self): return self.score_bs // self.bs2
    @property
    def btl_half_span_limit(self): return self.g_max * self.bs2 / 2.0
    @property
    def btl_half_span_max(self):
        """Largest realised BTL half-span for constant g=-g_max."""
        return self.g_max * (self.bs2 - 1) / 2.0
    def with_(self, **kw): return dc.replace(self, **kw)


# Named accuracy / speed points of the hybrid (fused) path, measured on TPU v5e at L=4096, B=16, H=6, D=128
# (docs/NUMERICS.md, "Hybrid presets"). `hybrid` equals the default config; `base` is the earlier three-kernel forward.
PRESETS = {
    "base": dict(fused=False),
    "hybrid": dict(fused=True, fused_group=8),
    "fast": dict(fused=True, fused_group=8, b5_mode="split3", wp_dot_mode="bf16x3", b4_dot_mode="bf16x3"),
    "mid": dict(fused=True, fused_group=8, b3_dot_mode="highest", b5_mode="split3", wp_dot_mode="bf16x3",
                b4_dot_mode="bf16x3"),
    "precise": dict(fused=True, fused_group=8, b3_dot_mode="highest", solve_dot_mode="highest", b5_mode="split3",
                    wp_dot_mode="bf16x3"),
    "lowmem": dict(fused=True, recompute_bwd=True, fused_group=8, b5_mode="split3", wp_dot_mode="bf16x3",
                   b4_dot_mode="bf16x3"),
}


def make_cfg(preset: str | None = None, **kw) -> BLRConfig:
    """PROD preset: bt=128, sbs=128, bs2=16, mb=8, btl, bf16x3 (B3), g_max=5, fused forward.

    ``preset`` selects one of ``PRESETS``; explicit keywords override it.
    g_max is the layer domain, so a smaller bs2 does not widen it; for bs2 > 32
    it shrinks as before (160/bs2).
    """
    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(f"preset must be one of {sorted(PRESETS)}")
        kw = {**PRESETS[preset], **kw}
    kw.setdefault("g_max", min(5.0, 160.0 / kw.get("bs2", 16)))
    return BLRConfig(**kw)


PROD = make_cfg
