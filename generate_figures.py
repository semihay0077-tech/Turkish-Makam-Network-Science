"""Redraw all figures from existing results (needs the outputs of run_core.py)."""
import subprocess
import sys

from src.utils.common import ROOT, p

if not p("results/sensitivity/robustness_summary.csv").exists():
    sys.exit(f"Results not found in {p('results')}. Run python run_core.py first.")
for s in ["scripts/s08_figures.py", "scripts/s11_reference_alignment.py"]:
    subprocess.run([sys.executable, s], cwd=ROOT, check=True)
