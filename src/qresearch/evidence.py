"""Evidence bundle — build and verify release evidence."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_evidence(release: str, output_dir: str = "evidence") -> Path:
    """Build an evidence bundle for a release version."""
    bundle_dir = Path(output_dir) / release
    bundle_dir.mkdir(parents=True, exist_ok=True)

    evidence_files: dict[str, dict] = {}

    # System info
    system_info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "release": release,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(bundle_dir / "system-info.json", system_info)
    evidence_files["system-info.json"] = _file_meta(bundle_dir / "system-info.json")

    # Test summary
    test_summary = _collect_test_summary()
    _write_json(bundle_dir / "test-summary.json", test_summary)
    evidence_files["test-summary.json"] = _file_meta(bundle_dir / "test-summary.json")

    # Coverage summary
    coverage_summary = _collect_coverage_summary()
    _write_json(bundle_dir / "coverage-summary.json", coverage_summary)
    evidence_files["coverage-summary.json"] = _file_meta(bundle_dir / "coverage-summary.json")

    # CI summary (placeholder — filled by CI)
    _write_json(bundle_dir / "ci-summary.json", {"source": "local", "workflow": "manual"})
    evidence_files["ci-summary.json"] = _file_meta(bundle_dir / "ci-summary.json")

    # Security summary (placeholder)
    _write_json(bundle_dir / "security-summary.json", {"red_team": "pending", "codeql": "pending"})
    evidence_files["security-summary.json"] = _file_meta(bundle_dir / "security-summary.json")

    # Red-team summary
    red_team = _collect_red_team_summary()
    _write_json(bundle_dir / "red-team-summary.json", red_team)
    evidence_files["red-team-summary.json"] = _file_meta(bundle_dir / "red-team-summary.json")

    # Determinism summary
    _write_json(bundle_dir / "determinism-summary.json", {"status": "pending", "note": "Run scripts/check_determinism.py"})
    evidence_files["determinism-summary.json"] = _file_meta(bundle_dir / "determinism-summary.json")

    # Fault injection summary
    _write_json(bundle_dir / "fault-injection-summary.json", {"status": "pending"})
    evidence_files["fault-injection-summary.json"] = _file_meta(bundle_dir / "fault-injection-summary.json")

    # Benchmark summary
    _write_json(bundle_dir / "benchmark-summary.json", {"status": "pending", "note": "Run qresearch benchmark run"})
    evidence_files["benchmark-summary.json"] = _file_meta(bundle_dir / "benchmark-summary.json")

    # Ablation summary
    _write_json(bundle_dir / "ablation-summary.json", {"status": "pending"})
    evidence_files["ablation-summary.json"] = _file_meta(bundle_dir / "ablation-summary.json")

    # Reproduction summary
    _write_json(bundle_dir / "reproduction-summary.json", {"status": "pending"})
    evidence_files["reproduction-summary.json"] = _file_meta(bundle_dir / "reproduction-summary.json")

    # Artifact hashes
    artifact_hashes = _collect_artifact_hashes()
    _write_json(bundle_dir / "artifact-hashes.json", artifact_hashes)
    evidence_files["artifact-hashes.json"] = _file_meta(bundle_dir / "artifact-hashes.json")

    # Manifest
    manifest = {
        "release": release,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "files": evidence_files,
    }
    _write_json(bundle_dir / "manifest.json", manifest)

    # README (included in manifest for hash verification)
    readme = f"""# Q-Research Evidence Bundle — {release}

Generated: {datetime.now(timezone.utc).isoformat()}

## Contents
| File | Hash |
|------|------|
"""
    for fname, meta in evidence_files.items():
        readme += f"| {fname} | {meta['hash']} |\n"

    readme += """
## Verification
```bash
qresearch evidence verify --bundle evidence/{release}
```

## Notes
- manifest.json cannot self-verify its own hash (included in bundle metadata)
- All other files are verified by content hash in manifest.json
"""
    readme_path = bundle_dir / "README.md"
    readme_path.write_text(readme)
    evidence_files["README.md"] = _file_meta(readme_path)
    # Note: manifest.json hash cannot be verified (self-referential)
    # Re-write manifest with README included
    manifest = {
        "release": release,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "files": evidence_files,
        "note": "Total 14 files: 13 verified by hash, manifest.json self-referenced (not hashable)",
    }
    _write_json(bundle_dir / "manifest.json", manifest)

    return bundle_dir


def verify_evidence(bundle_dir: str) -> dict[str, Any]:
    """Verify an evidence bundle against its manifest."""
    bundle = Path(bundle_dir)
    if not bundle.exists():
        return {"valid": False, "error": "Bundle directory not found"}

    manifest_path = bundle / "manifest.json"
    if not manifest_path.exists():
        return {"valid": False, "error": "manifest.json not found"}

    manifest = json.loads(manifest_path.read_text())
    results = {"valid": True, "verified": [], "missing": [], "mismatched": []}

    for fname, meta in manifest.get("files", {}).items():
        fpath = bundle / fname
        if not fpath.exists():
            results["missing"].append(fname)
            results["valid"] = False
            continue

        actual_hash = _hash_file(fpath)
        if actual_hash != meta["hash"]:
            results["mismatched"].append({"file": fname, "expected": meta["hash"], "actual": actual_hash})
            results["valid"] = False
        else:
            results["verified"].append(fname)

    return results


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=str))


def _file_meta(path: Path) -> dict:
    return {
        "path": path.name,
        "hash": _hash_file(path),
        "size": path.stat().st_size,
    }


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _collect_test_summary() -> dict:
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--tb=no"],
        capture_output=True, text=True, timeout=60,
        env={**__import__("os").environ, "QRESEARCH_PROVIDER": "fake"},
    )
    return {"test_count": result.stdout.strip().split("\n")[-1] if result.stdout else "unknown"}


def _collect_coverage_summary() -> dict:
    cov_file = Path(".coverage")
    return {"coverage_file_exists": cov_file.exists(), "source": "local"}


def _collect_red_team_summary() -> dict:
    try:
        from security.red_team_runner import run_red_team
        return run_red_team()
    except Exception:
        return {"status": "not_run"}


def _collect_artifact_hashes() -> dict:
    artifacts = {}
    for p in Path("artifacts").rglob("*"):
        if p.is_file() and p.suffix != ".pyc":
            artifacts[str(p)] = _hash_file(p)
    return artifacts
