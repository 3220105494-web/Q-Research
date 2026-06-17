# Q-Research Supply-Chain Security

## Build Provenance

Release artifacts are built via GitHub Actions with:
- SLSA Level 2 provenance
- SBOM generation (SPDX JSON)
- Attested build environment

## Verification

```bash
# Verify wheel
pip hash dist/*.whl

# Verify SBOM
cat sbom.spdx.json | python -m json.tool

# Verify evidence bundle
qresearch evidence verify --bundle evidence/v1.1.0
```

## Dependency Management

- `uv.lock` ensures reproducible installs
- Dependabot configured for weekly pip, monthly Docker/GitHub Actions updates
- Dependency review on all PRs
- CodeQL analysis on every push and PR

## Release Manifest

Every release records: git commit, git tag, workflow run ID, Python version, uv.lock hash, wheel hash, sdist hash, Docker digest, SBOM hash, Evidence Bundle hash.
