"""End-to-end smoke run of every analysis stage on artificial scores, without SymbTr.

Usage: python tests/smoke/run_synthetic_pipeline.py [--workdir EMPTY_DIR] [--stage-limit N]

The run uses a temporary copy of the code and reduced budgets (few null draws, permutations, folds
and seeds), so the repository is left untouched.  It shows that the software works from start to
finish; its numbers are meaningless.  The five checks in s10 that compare corpus sizes with SymbTr
v3.0 (SIZE_CHECKS) must fail here, so s10 must end with its validation exit code.  This exception
exists only in this script; s10 and run_core.py have no option to ignore a failed check.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.validation import VALIDATION_FAILED  # noqa: E402
from tests.synthetic import full_plan, write_corpus  # noqa: E402

SIZE_CHECKS = {"3000 raw files with unique SHA-256", "core = 3000 - exclusions", "Experiment A n = 2560",
               "Experiment B n = 1967", "group descriptive n sums match populations"}
SUB = ["--subset", "SUBSET_FILE"]
STAGES = [["s01_provenance_and_audit"], ["s00_golden_audit"], ["s02_build_corpus"], ["s02b_audit_tables"],
          ["s03_null_models"], ["s04_experiments_AB", "--perm", "50", "--boot", "20"], ["s05_benchmark"],
          ["s06_embeddings_similarity", "--perm", "19"], ["s06b_dispersion_and_zsize"], ["s11_reference_alignment"],
          ["s07_sensitivity"], ["s07b_octave_folding_effects"], ["s03a_null_budget_subset"],
          ["s03_null_models", *SUB, "--n", "20", "--tag", "R1000"],
          ["s03_null_models", *SUB, "--n", "10", "--tag", "seed2", "--seed-offset", "1"], ["s03b_null_stability"],
          ["s05_benchmark", "--reps", "R3rel,Usigned+R3", "--tag", "repr_sensitivity"],
          ["s09_tables_and_summaries"], ["s08_figures"], ["s10_validate_outputs"]]


def check_validation(returncode, report):
    """Accept s10 only if it reported exactly the expected corpus-size failures; return a summary."""
    if returncode != VALIDATION_FAILED:
        raise ValueError(f"s10 returned {returncode}; expected {VALIDATION_FAILED}, because the corpus-size checks must fail")
    c = pd.read_csv(report)
    failed = set(c[c.status == "FAIL"].check)
    if failed != SIZE_CHECKS:
        raise ValueError(f"unexpected failures: {sorted(failed - SIZE_CHECKS)}; "
                         f"expected failures that did not occur: {sorted(SIZE_CHECKS - failed)}")
    return f"Output checks: {(c.status == 'PASS').sum()} passed, {len(failed)} failed as expected (corpus-size checks)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", help="empty or new directory; kept after the run (default: temporary, deleted)")
    ap.add_argument("--stage-limit", type=int, default=len(STAGES), help="run only the first N stages")
    a = ap.parse_args()
    work = Path(a.workdir or tempfile.mkdtemp(prefix="makam_smoke_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        sys.exit(f"{work} is not empty")
    repo, ws = work / "repo", work / "workspace"
    for d in ["src", "scripts", "configs", "tests"]:
        shutil.copytree(ROOT / d, repo / d, ignore=shutil.ignore_patterns("__pycache__"))
    cfg_file = repo / "configs/frozen_primary_analysis.yaml"
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    cfg["groups"]["makam_min_n"] = 5
    cfg["null_models"].update(n_randomizations=10, increased_budget_subset_n=40)
    cfg["benchmark"]["cv_repeats"] = 1
    cfg["umap"].update(seeds=[0, 1], sensitivity_n_neighbors=[5, 15], sensitivity_min_dist=[0.1])
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    print("Artificial scores:", write_corpus(ws, full_plan()), "| work directory:", work, flush=True)
    subset = str(ws / "results/sensitivity/null_budget_subset_ids.txt")
    for name, *args in STAGES[:a.stage_limit]:
        args = [subset if x == "SUBSET_FILE" else x for x in args]
        t = time.time()
        r = subprocess.run([sys.executable, f"scripts/{name}.py", *args], cwd=repo, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", "MAKAM_WORKSPACE": str(ws)})
        error, note = "", ""
        if name == "s10_validate_outputs":
            try:
                note = check_validation(r.returncode, ws / "results/core/output_validation_checks.csv")
            except (ValueError, OSError) as e:
                error = str(e)
        elif r.returncode:
            error = f"exit code {r.returncode}"
        print(f"{'FAIL' if error else 'ok  '} {name} {' '.join(x for x in args if x != subset)} ({time.time() - t:.0f}s)", flush=True)
        if error:
            print(r.stdout[-2000:], r.stderr[-3000:], sep="\n")
            sys.exit(f"Smoke run failed at {name} ({error}); files kept in {work}")
        if note:
            print(note)
    if not a.workdir:
        shutil.rmtree(work)
    print("Smoke run finished")


if __name__ == "__main__":
    main()
