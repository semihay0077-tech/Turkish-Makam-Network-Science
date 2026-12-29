"""Core analysis (with tables and figures), optional gate check and tests.

The dataset must already be available locally: python scripts/s00_download_data.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for s in ["run_core.py", "run_optional.py", "run_tests.py"]:
    print(f"=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, s], cwd=ROOT)
    if r.returncode:
        sys.exit(f"{s} failed (exit code {r.returncode})")
