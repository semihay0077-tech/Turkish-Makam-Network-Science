"""Run the tests.

python run_tests.py                 all available tests
python run_tests.py --independent   tests that never need SymbTr
python run_tests.py --dataset       tests that need SymbTr or locally generated outputs
Other arguments are passed to pytest.
"""
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
if "--independent" in args:
    args[args.index("--independent"):args.index("--independent") + 1] = ["-m", "not dataset"]
elif "--dataset" in args:
    args[args.index("--dataset"):args.index("--dataset") + 1] = ["-m", "dataset"]
sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-p", "no:warnings", "-rs", *args],
                         cwd=Path(__file__).resolve().parent))
