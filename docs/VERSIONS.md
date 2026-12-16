# Version map

The supported range is `jax>=0.4.20,<0.13` (pyproject.toml). Only the combinations below were actually run;
a range is not a test result.

| Environment | jax / jaxlib | other | What ran |
|---|---|---|---|
| CPU CI (`constraints-ci.txt`) | 0.11.2 | numpy 2.1.0, scipy 1.15.0, flax 0.12.9, optax 0.2.8; Python 3.12, 3.13 | unit, interpret-mode Pallas, `tests_gdn2` (not slow) |
| TPU v5e (Kaggle campaigns, `requirements.txt`) | 0.11.1 | libtpu 0.0.46.1 | kernel gates and timings in `attestation/` |
| Local development | 0.12.0.1 | numpy 2.5.4, scipy 1.18.1, flax 0.12.9, optax 0.2.9; Python 3.12 | T20 (hybrid contract), T21 (public API) |
| GPU audit of fla (Kaggle T4) | not used | PyTorch, fla `chunk_gdn2` | reference comparison only |

Not yet run: jax 0.12.x on TPU; Python 3.10/3.11 (declared in classifiers, absent from CI).
`jax.experimental.enable_x64` no longer exists in jax 0.12; tests use `jax.enable_x64(True)`.

## Release artifacts

Each CI run builds the wheel, installs it into a clean environment, imports it, and uploads the wheel and a
CycloneDX SBOM (`scripts/make_sbom.py`, runtime dependency closure with installed versions, wheel SHA-256).
The SBOM lists what was installed in CI, not every version the range allows.

## Publishing

`publish.yml` (GitHub release) and `publish-testpypi.yml` (manual) run the secret scan and `tests_gdn2` with the pinned
versions before building, check the wheel in a clean environment, and publish through PyPI Trusted Publishing (OIDC,
no stored token). One-time setup that only the project owner can do: on pypi.org and test.pypi.org add a trusted
publisher for repository `Akseleu-J/atomic-ops`, workflow `publish.yml` / `publish-testpypi.yml`, environment `pypi` /
`testpypi`; create those two environments in the repository settings (add a required reviewer for `pypi`). Until then
the publish job fails at the credential exchange and nothing is uploaded. The `PYPI_API_TOKEN` and `TESTPY_API_TOKEN`
secrets are no longer used and should be deleted.
