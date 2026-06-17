"""Release check script — validates all release requirements."""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

errors = []

def check(name: str, condition: bool, detail: str = ""):
    if not condition:
        errors.append(f"FAIL: {name} — {detail}")
        print(f"  ❌ {name}: {detail}")
    else:
        print(f"  ✅ {name}")

print("Q-Research Release Check")
print("========================")

# 1. Version consistency
print("\n1. Version consistency")
from qresearch import __version__
check("version is 1.0.0", __version__ == "1.0.0", f"Got: {__version__}")

# 2. Git clean
print("\n2. Git check")
import subprocess
result = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
dirty_files = [l for l in result.stdout.split("\n") if l.strip() and not l.endswith(".pyc")]
# Allow pycache and plan doc
dirty_real = [f for f in dirty_files if "__pycache__" not in f and "Q-Research" not in f]
check("git clean (no uncommitted changes)", len(dirty_real) == 0, str(dirty_real[:5]))

# 3. No API keys in tracked files
print("\n3. Security check")
import subprocess
result = subprocess.run(
    ["git", "grep", "-l", "sk-ant-"],
    capture_output=True, text=True
)
check("no Anthropic API keys", result.returncode != 0, result.stdout.strip())

result = subprocess.run(
    ["git", "grep", "-l", "DEEPSEEK_API_KEY=sk-"],
    capture_output=True, text=True
)
check("no hardcoded DeepSeek keys", result.returncode != 0, result.stdout.strip())

# 4. No absolute local paths
print("\n4. Path sanitization")
for py_file in Path("src/qresearch").rglob("*.py"):
    content = py_file.read_text(encoding="utf-8")
    if "C:\\\\Users" in content or "C:/Users" in content:
        check(f"no absolute paths in {py_file.name}", False, "Found C:\\Users path")
        break
else:
    check("no absolute local paths in source", True)

# 5. .env.example exists and has no real keys
print("\n5. Config validation")
env_example = Path(".env.example")
check(".env.example exists", env_example.exists())
if env_example.exists():
    content = env_example.read_text()
    check(".env.example has no real API keys", "sk-" not in content.split("DEEPSEEK_API_KEY=")[-1].split("\n")[0])

# 6. Key files exist
print("\n6. Required files")
for f in ["README.md", "ARCHITECTURE.md", "pyproject.toml", "Dockerfile", "docker-compose.yml"]:
    check(f"{f} exists", Path(f).exists())

# 7. Demo configs exist
print("\n7. Demo files")
for f in ["demo/README.md"]:
    check(f"{f} exists", Path(f).exists())

# 8. No large generated artifacts
print("\n8. Artifact check")
for p in Path(".").rglob("*.parquet"):
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > 10 and "demo" not in str(p):
        check(f"no large committed parquet: {p.name}", False, f"{size_mb:.1f}MB")

# Summary
print("\n========================")
if errors:
    print(f"❌ {len(errors)} check(s) failed:")
    for e in errors:
        print(f"   {e}")
    sys.exit(1)
else:
    print("✅ All checks passed. Ready for release.")
    sys.exit(0)
