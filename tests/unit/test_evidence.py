"""Evidence bundle tests."""
import json
import tempfile
from pathlib import Path

import pytest


class TestEvidenceBundle:
    def test_evidence_bundle_contains_expected_files(self):
        from qresearch.evidence import build_evidence

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = build_evidence("v1.1.0-test", output_dir=tmpdir)
            files = {f.name for f in bundle.iterdir() if f.is_file()}
            expected = {
                "manifest.json", "system-info.json", "test-summary.json",
                "coverage-summary.json", "ci-summary.json", "security-summary.json",
                "red-team-summary.json", "determinism-summary.json",
                "fault-injection-summary.json", "benchmark-summary.json",
                "ablation-summary.json", "reproduction-summary.json",
                "artifact-hashes.json", "README.md",
            }
            missing = expected - files
            assert len(missing) == 0, f"Missing files: {missing}"

    def test_evidence_manifest_hashes_match(self):
        from qresearch.evidence import build_evidence, verify_evidence

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = build_evidence("v1.1.0-test", output_dir=tmpdir)
            result = verify_evidence(str(bundle))
            assert result["valid"]
            assert len(result["verified"]) >= 10  # At least the data files

    def test_evidence_detects_modified_file(self):
        from qresearch.evidence import build_evidence, verify_evidence

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = build_evidence("v1.1.0-test", output_dir=tmpdir)
            # Tamper with a file
            (bundle / "system-info.json").write_text('{"tampered": true}')
            result = verify_evidence(str(bundle))
            assert not result["valid"]
            assert len(result["mismatched"]) >= 1

    def test_evidence_contains_no_absolute_path(self):
        from qresearch.evidence import build_evidence

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = build_evidence("v1.1.0-test", output_dir=tmpdir)
            for f in bundle.rglob("*.json"):
                content = f.read_text()
                assert "C:\\Users" not in content
                assert "C:/Users" not in content

    def test_evidence_contains_no_secret(self):
        from qresearch.evidence import build_evidence

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = build_evidence("v1.1.0-test", output_dir=tmpdir)
            for f in bundle.rglob("*.json"):
                content = f.read_text()
                assert "sk-ant" not in content
                assert "DEEPSEEK_API_KEY" not in content
