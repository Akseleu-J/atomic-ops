"""T11: every Pallas path type-checks under jax.shard_map with its DEFAULT check_vma=True.

Found on 2026-12-03: pallas_call out_shapes declared no manual axis type, so the
package only worked with check_vma=False.

This traces the compiled (interpret=False) paths without compiling them: JAX's
CPU Pallas interpreter itself fails under check_vma=True (hlo_interpreter's
dynamic_slice, jax 0.12.0.1), so numerics are covered by the TPU attestation
(v04-shard-check-20261204) and compilation under check_vma=True by a TPU run.
Runs in a subprocess: the virtual device count must be set before JAX starts.
"""
import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = textwrap.dedent('''
    import sys
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, PartitionSpec as P
    from atomic_gdn2 import make_blr_trainable, make_cfg
    from atomic_gdn2.inference import chunk_forward_inference, decode_step

    which = sys.argv[1]
    B, H, D = 4, 4, 16
    L = {"train": 32, "train_fused": 32, "prefill": 35, "decode": 1, "mixed_axes": 32}[which]
    cfg = make_cfg(bt=16, bc=8, mb=8, score_bs=16, bs2=8, interpret=False, fused=which == "train_fused")
    xs = tuple(jnp.zeros((B, H, L, D), jnp.float32) for _ in range(6)) + (jnp.zeros((B, H, D, D), jnp.float32),)
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "heads"))
    spec = P("data", "heads")

    if which in ("train", "train_fused"):
        fn = make_blr_trainable(cfg, 1.0)
        def f(*x):
            ys, pull = jax.vjp(fn, *x)
            return ys + pull((x[2], x[-1]))
        args, specs, nout = xs, (spec,) * 7, 9
    elif which == "mixed_axes":
        # h0 built inside the body: inputs vary over different mesh axes
        fn = make_blr_trainable(cfg, 1.0)
        def f(*x):
            return fn(*x, jnp.zeros((x[0].shape[0], x[0].shape[1], D, D), jnp.float32))
        args, specs, nout = xs[:6], (spec,) * 6, 2
    elif which == "prefill":
        def f(*x):
            return chunk_forward_inference(*x[:6], 1.0, cfg, h0=x[6])
        args, specs, nout = xs, (spec,) * 7, 2
    else:
        def f(q, k, v, w, b, g, h):
            return decode_step(q, k, v, w, b, g, h, 1.0, cfg=cfg, impl="pallas")
        args = tuple(t[:, :, 0] for t in xs[:6]) + (xs[6],)
        specs, nout = (spec,) * 7, 2

    jaxpr = jax.make_jaxpr(jax.shard_map(f, mesh=mesh, in_specs=specs, out_specs=(spec,) * nout))(*args)
    assert len(jaxpr.out_avals) == nout and "pallas_call" in str(jaxpr)
    print("OK", which)
''')


@pytest.mark.parametrize("which", ["train", "train_fused", "mixed_axes", "prefill", "decode"])
def test_shard_map_default_check_vma(which):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=4",
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    p = subprocess.run([sys.executable, "-c", SCRIPT, which], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0 and f"OK {which}" in p.stdout, p.stderr[-1500:]
