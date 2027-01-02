"""CPU-only smoke test for the DevZoneX Strata Kaggle helpers.

Runs on Kaggle without a GPU and without the model. It clones this repository
at REPO_REF (env-overridable) and runs the helper unit tests, so a passing run
proves that the helper code imports and behaves correctly on Kaggle's Python.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = os.environ.get("REPO_URL", "https://github.com/jsj3579/strata-kaggle.git")
REPO_REF = os.environ.get("REPO_REF", "main")
REPO_DIR = Path("/kaggle/working/strata-kaggle")

if not (REPO_DIR / "scripts" / "strata_kaggle.py").is_file():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)

subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", REPO_REF], check=True)
subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "--force", "FETCH_HEAD"], check=True)

result = subprocess.run(
    [sys.executable, "-m", "unittest", "tests.test_strata_kaggle", "-v"],
    cwd=str(REPO_DIR),
)
sys.exit(result.returncode)
