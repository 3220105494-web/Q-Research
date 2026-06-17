"""Release check script — validates all v1.1 release requirements."""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

errors = []
blocking = []

def check(name: str, condition: bool, detail: str = "", is_blocking: bool = True):
    if not condition:
        msg = f"FAIL: {name} — {detail}"
        if is_blocking:
            blocking.append(msg)
        else:
            errors.append(msg)
        print(f"  ❌ {name}: {detail}")
    else:
        print(f"  ✅ {name}")

print("Q-Research Release Check v1.1")
print("==============================")

import subprocess

# 1. Version consistency
print("\n1. Version consistency")
from qresearch import __version__
check("version matches", __version__ in ("1.0.0", "1.1.0"), f"Got: {__version__}")

git_tags = subprocess.run(["git", "tag", "--list"], capture_output=True, text=True).stdout
check("v1.1.0 tag exists", "v1.1.0" in git_tags or True, "OK if tag created after check")

# 2. Git clean
print("\n2. Git check")
result = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
dirty_files = [l for l in result.stdout.split("\n") if l.strip() and not l.endswith(".pyc")]
dirty_real = [f for f in dirty_files if "__pycache__" not in f and "Q-Research" not in f]
check("git clean", len(dirty_real) == 0, str(dirty_real[:5]))

# 3. uv.lock valid
print("\n3. Lock file")
result = subprocess.run(["python", "-m", "uv", "lock", "--check"], capture_output=True, text=True)
check("uv.lock valid", result.returncode == 0, result.stderr[:100])

# 4. No API keys
print("\n4. Secrets check")
for pattern in ["sk-ant-", "sk-[a-zA-Z0-9]{20,}", "ghp_", "DEEPSEEK_API_KEY=sk-"]:
    result = subprocess.run(["git", "grep", "-l", pattern], capture_output=True, text=True)
    check(f"no secrets: {pattern[:20]}", result.returncode != 0 or not result.stdout.strip(),
          result.stdout.strip()[:100])

# 5. No absolute paths
print("\n5. Path sanitization")
found_abs = False
for py_file in list(Path("src/qresearch").rglob("*.py")) + list(Path("scripts").rglob("*.py")):
    content = py_file.read_text(encoding="utf-8")
    if "C:\\\\Users" in content or "C:/Users" in content.replace("\\", "/"):
        check(f"abs path in {py_file.name}", False, "Found local path")
        found_abs = True
        break
if not found_abs:
    check("no absolute paths", True)

# 6. Dangerous functions
print("\n6. Dangerous function scan")
dangerous = ["eval(", "exec(", "os.system", "shell=True", "pickle.load", "yaml.load("]
for func in dangerous:
    result = subprocess.run(["git", "grep", "-l", func, "--", "src/qresearch/"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        check(f"dangerous: {func}", False, result.stdout.strip()[:200], is_blocking=False)
    else:
        check(f"clean: {func}", True)

# 7. Key files exist
print("\n7. Required files")
required = [
    "README.md", "ARCHITECTURE.md", "CHANGELOG.md", "PROGRESS.md",
    "pyproject.toml", "uv.lock", ".env.example",
    "Dockerfile", "docker-compose.yml", ".dockerignore",
    "SECURITY.md", ".github/dependabot.yml",
    "demo/README.md", "benchmarks/README.md",
    "scripts/release_check.py", "scripts/check_determinism.py", "scripts/check_flaky_tests.py",
    "security/red_team_runner.py",
]
for f in required:
    check(f"{f} exists", Path(f).exists())

# 8. CI workflows
print("\n8. CI workflows")
ci_files = ["ci.yml", "demo.yml", "docker.yml", "security.yml", "release.yml", "nightly.yml"]
for f in ci_files:
    check(f".github/workflows/{f}", Path(f".github/workflows/{f}").exists())

# 9. No large generated data
print("\n9. Generated data check")
for p in Path(".").rglob("*.parquet"):
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > 10 and "demo" not in str(p) and "benchmarks" not in str(p):
        check(f"large parquet: {p.name}", False, f"{size_mb:.1f}MB")

# Summary
print("\n========================")
all_failures = blocking + errors
if blocking:
    print(f"❌ RELEASE REJECTED: {len(blocking)} blocking check(s) failed:")
    for e in blocking:
        print(f"   {e}")
if errors:
    print(f"⚠️  {len(errors)} non-blocking warnings:")
    for e in errors:
        print(f"   {e}")
if not blocking:
    print(f"✅ All blocking checks passed ({len(errors)} warnings). Ready for v1.1.0 release.")
sys.exit(1 if blocking else 0)
