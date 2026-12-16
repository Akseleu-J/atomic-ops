"""Fail if files contain credential-shaped strings. Never prints the matched value.

Usage: python ci/check_secrets.py [paths...]   (no paths: every file tracked by git)
Used by pre-commit (staged files are passed as paths) and by CI (whole tree).
Exit 0 = nothing found, 1 = findings, 2 = usage error. A clean result only means these patterns are absent.
"""
import re
import subprocess
import sys

PATTERNS = {
    "github-token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    "kaggle-token": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}\b"),
    "huggingface-token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "pypi-token": re.compile(r"\bpypi-[A-Za-z0-9_-]{50,}\b"),
    "aws-access-key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private-key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "wandb-key": re.compile(r"\bwandb_v1_[A-Za-z0-9_]{30,}\b"),
}
MAX_BYTES = 2_000_000
SKIP_SUFFIX = (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".npz", ".npy", ".safetensors", ".pyc")


def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8", "replace").split("\0") if p]


def scan(path):
    if path.lower().endswith(SKIP_SUFFIX):
        return []
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_BYTES)
    except OSError:
        return []
    found = []
    for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
        for name, rx in PATTERNS.items():
            if rx.search(line):
                found.append((path, n, name))
    return found


def main(argv):
    paths = argv or tracked()
    hits = [h for p in paths for h in scan(p)]
    for path, n, name in hits:
        print(f"{path}:{n}: {name} (value not shown)")
    if hits:
        print(f"{len(hits)} finding(s): remove the value, revoke the credential, and rewrite history if committed.")
        return 1
    print(f"no credential-shaped strings in {len(paths)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
