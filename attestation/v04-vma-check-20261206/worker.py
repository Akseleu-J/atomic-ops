"""Head / batch sharding of the training kernel on all chips of one host (JAX #42116 Q1/Q2).

  python worker.py REPO OUT.json
For every mesh (data, heads) with data*heads = number of devices, the global
forward+VJP is run under shard_map and compared with the same computation on
one device; the compiled HLO is scanned for collectives. SHARD_* variables
shrink sizes for a CPU smoke (XLA_FLAGS=--xla_force_host_platform_device_count=8).
"""
import json
import os
import re
import sys
import time
import traceback
import warnings

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

try:
    from jax import shard_map
except ImportError:  # older jax
    from jax.experimental.shard_map import shard_map

jax.config.update("jax_default_matmul_precision", "highest")
warnings.simplefilter("ignore")
from atomic_gdn2 import make_blr_trainable, make_cfg  # noqa: E402

E = os.environ.get
B, L, D = int(E("SHARD_B", "8")), int(E("SHARD_L", "2048")), int(E("SHARD_D", "128"))
HEADS = [int(x) for x in E("SHARD_H", "16,48").split(",")]
REPEATS = int(E("SHARD_REPEATS", "20"))
INTERPRET = E("SHARD_INTERPRET") == "1"
LABELS = ("o", "h", "dq", "dk", "dv", "dw", "db", "dg", "dh0")
COLLECTIVES = ("all-gather", "all-reduce", "reduce-scatter", "all-to-all", "collective-permute")

devs = jax.devices()
n = len(devs)
rep = {"env": {"jax": jax.__version__, "devices": [str(d) for d in devs], "kind": devs[0].device_kind,
               "interpret": INTERPRET}, "shape": {"B": B, "L": L, "D": D}, "rows": {}}
cfg = make_cfg(interpret=INTERPRET)
rep["env"]["cfg"] = {"bs2": cfg.bs2, "g_max": cfg.g_max, "bt": cfg.bt, "wy_eps": cfg.wy_eps}
fn = make_blr_trainable(cfg, 1.0)


def save():
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)


def inputs(H, seed=31):
    rng = np.random.default_rng(seed)
    shape = (B, H, L, D)
    q, k, v, w, b, g = [rng.standard_normal(shape, dtype=np.float32) for _ in range(6)]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    h0 = rng.standard_normal((B, H, D, D), dtype=np.float32) * .01
    xs = (q, k, v * .2, .5 + .2 * np.tanh(w), .5 + .2 * np.tanh(b), -.012 - .008 * np.tanh(g), h0)
    return xs, (xs[2], xs[-1])


def train(xs, cot):
    ys, pull = jax.vjp(fn, *xs)
    return ys + pull(cot)


def timed(exe, args):
    for _ in range(3):
        jax.block_until_ready(exe(*args))
    ts = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        jax.block_until_ready(exe(*args))
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def collectives(exe):
    text = exe.as_text()
    return {c: len(re.findall(r"\b" + c + r"(?:-start)?\(", text)) for c in COLLECTIVES}


meshes = [(dp, n // dp) for dp in (1, 2, 4, 8, 16) if n % dp == 0 and dp <= n]

# control: the collective counter must see a psum, or "0 collectives" means nothing
try:
    cm = Mesh(np.array(devs), ("x",))
    ctrl = shard_map(lambda a: jax.lax.psum(a, "x"), mesh=cm, in_specs=P("x"), out_specs=P())
    cx = jax.device_put(jnp.ones((n * 8,)), jax.sharding.NamedSharding(cm, P("x")))
    rep["collective_counter_control"] = collectives(jax.jit(ctrl).lower(cx).compile())
except Exception:
    rep["collective_counter_control"] = {"error": traceback.format_exc()[-1500:]}
print("control:", rep["collective_counter_control"], flush=True)
assert isinstance(rep["collective_counter_control"], dict) and \
    sum(v for v in rep["collective_counter_control"].values() if isinstance(v, int)) > 0, \
    "collective counter does not detect a psum"
for H in HEADS:
    xs_np, cot_np = inputs(H)
    ref = None
    # one device, global shape: the reference result and the unsharded time
    key = f"H{H}|single_device_global"
    try:
        d0 = devs[0]
        xs = jax.device_put(tuple(map(jnp.asarray, xs_np)), d0)
        cot = jax.device_put(tuple(map(jnp.asarray, cot_np)), d0)
        t = time.perf_counter()
        exe = jax.jit(train).lower(xs, cot).compile()
        c_s = time.perf_counter() - t
        ref = [np.asarray(a, np.float64) for a in exe(xs, cot)]
        med, p95 = timed(exe, (xs, cot))
        rep["rows"][key] = {"median_ms": med, "p95_ms": p95, "compile_s": c_s}
        del exe, xs, cot
    except Exception:
        rep["rows"][key] = {"error": traceback.format_exc()[-2500:]}
    print(key, rep["rows"][key].get("median_ms", "ERROR"), flush=True)
    save()
    for dp, hp in meshes:
        key = f"H{H}|mesh_data{dp}_heads{hp}"
        if B % dp or H % hp:
            rep["rows"][key] = {"skipped": f"B={B} or H={H} not divisible"}
            continue
        try:
            mesh = Mesh(np.array(devs).reshape(dp, hp), ("data", "heads"))
            spec = P("data", "heads")
            # the package's pallas_call out_shapes carry no manual-axis (vma)
            # annotation, so shard_map's default check_vma=True rejects them
            # (found by the CPU smoke); the per-shard math needs no replication
            kw = dict(mesh=mesh, in_specs=((spec,) * 7, (spec, spec)), out_specs=(spec,) * 9)
            if E("SHARD_DEFAULT_VMA") == "1":  # package declares manual axis types
                f = shard_map(train, **kw)
            else:
                try:
                    f = shard_map(train, check_vma=False, **kw)
                except TypeError:  # older jax: check_rep
                    f = shard_map(train, check_rep=False, **kw)
            rep["env"]["check_vma"] = "default" if E("SHARD_DEFAULT_VMA") == "1" else False
            sh = jax.sharding.NamedSharding(mesh, spec)
            xs = tuple(jax.device_put(jnp.asarray(x), sh) for x in xs_np)
            cot = tuple(jax.device_put(jnp.asarray(x), sh) for x in cot_np)
            t = time.perf_counter()
            exe = jax.jit(f).lower(xs, cot).compile()
            c_s = time.perf_counter() - t
            got = exe(xs, cot)
            med, p95 = timed(exe, (xs, cot))
            row = {"median_ms": med, "p95_ms": p95, "compile_s": c_s, "collectives": collectives(exe)}
            if ref is not None:
                row["rel_l2_vs_single"] = {lab: float(np.linalg.norm(np.asarray(a, np.float64) - r)
                                                      / max(np.linalg.norm(r), 1e-300))
                                           for lab, a, r in zip(LABELS, got, ref)}
            # per-chip work alone: the local shard shape on one device, no mesh
            loc = tuple(jax.device_put(jnp.asarray(x[: B // dp, : H // hp]), devs[0]) for x in xs_np)
            lcot = (loc[2], loc[-1])
            lexe = jax.jit(train).lower(loc, lcot).compile()
            row["one_shard_alone_ms"] = timed(lexe, (loc, lcot))[0]
            rep["rows"][key] = row
            del exe, lexe, xs, cot, got
        except Exception:
            rep["rows"][key] = {"error": traceback.format_exc()[-2500:]}
        r = rep["rows"][key]
        print(key, r.get("median_ms", "ERROR"), r.get("collectives"),
              max(r.get("rel_l2_vs_single", {"-": float("nan")}).values()), flush=True)
        save()
print("DONE")
