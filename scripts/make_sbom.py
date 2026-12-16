"""Write a CycloneDX 1.5 SBOM (JSON) for atomic_ops and its installed runtime dependency closure.

Usage: python scripts/make_sbom.py [--wheel dist/atomic_ops-*.whl] [-o sbom.cdx.json]
Uses only the standard library. Versions are those installed in the current environment, so run it in the
environment the release is tested in (CI does). The wheel, if given, is recorded with its SHA-256.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from importlib import metadata

ROOT = "atomic_ops"


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def closure(root):
    seen, todo = {}, [root]
    while todo:
        name = norm(todo.pop())
        if name in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            seen[name] = None  # declared but not installed
            continue
        seen[name] = dist
        for req in dist.requires or []:
            if "extra ==" in req:
                continue  # optional extras are not part of the runtime closure
            todo.append(re.split(r"[ ;<>=!~\[(]", req, maxsplit=1)[0])
    return seen


def component(name, dist, kind="library"):
    ver = dist.version
    c = {"type": kind, "bom-ref": f"pkg:pypi/{name}@{ver}", "name": name, "version": ver,
         "purl": f"pkg:pypi/{name}@{ver}"}
    lic = dist.metadata.get("License-Expression") or dist.metadata.get("License")
    if lic and len(lic) < 80:
        c["licenses"] = [{"license": {"name": lic}}]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel")
    ap.add_argument("-o", "--out", default="sbom.cdx.json")
    a = ap.parse_args()
    dists = closure(ROOT)
    root = dists.get(norm(ROOT))
    if root is None:
        print("atomic_ops is not installed (pip install -e .)", file=sys.stderr)
        return 2
    main_c = component(norm(ROOT), root, "application")
    if a.wheel:
        with open(a.wheel, "rb") as fh:
            main_c["hashes"] = [{"alg": "SHA-256", "content": hashlib.sha256(fh.read()).hexdigest()}]
    comps = [component(n, d) for n, d in sorted(dists.items()) if d is not None and n != norm(ROOT)]
    missing = sorted(n for n, d in dists.items() if d is None)
    bom = {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "metadata": {"timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "component": main_c,
                     "tools": {"components": [{"type": "application", "name": "scripts/make_sbom.py"}]}},
        "components": comps,
        "dependencies": [{"ref": main_c["bom-ref"], "dependsOn": [c["bom-ref"] for c in comps]}],
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(bom, fh, indent=2)
    print(f"{a.out}: {len(comps)} components" + (f"; declared but not installed: {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
