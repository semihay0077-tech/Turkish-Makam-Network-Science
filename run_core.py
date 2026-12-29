"""Run the core analysis in order.  Does not use the network.

First obtain the dataset once:   python scripts/s00_download_data.py
Then run everything:             python run_core.py
Or only matching stages:         python run_core.py s04 s05
Show the order without running:  python run_core.py --list

Null-model draws are checkpointed, so an interrupted run resumes at s03.  Set MAKAM_WORKERS to
control the number of parallel workers.  Data and outputs are kept in the workspace, a directory
outside the repository that can be chosen with MAKAM_WORKSPACE.
"""
import subprocess
import sys

from src.utils.common import ROOT, WORKSPACE, p

SUBSET = ["--subset", str(p("results/sensitivity/null_budget_subset_ids.txt"))]
STEPS = [
    ["scripts/s00_download_data.py", "--offline"],      # verifies and extracts local data only
    ["scripts/s01_provenance_and_audit.py"],
    ["scripts/s00_golden_audit.py"],
    ["scripts/s02_build_corpus.py"],
    ["scripts/s02b_audit_tables.py"],
    ["scripts/s03_null_models.py"],
    ["scripts/s04_experiments_AB.py"],
    ["scripts/s05_benchmark.py"],
    ["scripts/s06_embeddings_similarity.py"],
    ["scripts/s06b_dispersion_and_zsize.py"],
    ["scripts/s11_reference_alignment.py"],
    # sensitivity and robustness
    ["scripts/s07_sensitivity.py"],
    ["scripts/s07b_octave_folding_effects.py"],
    ["scripts/s03a_null_budget_subset.py"],
    ["scripts/s03_null_models.py", *SUBSET, "--n", "1000", "--tag", "R1000"],
    ["scripts/s03_null_models.py", *SUBSET, "--n", "100", "--tag", "seed2", "--seed-offset", "1"],
    ["scripts/s03b_null_stability.py"],
    ["scripts/s05_benchmark.py", "--reps", "R3rel,R1+R3rel,R2+R3rel,R1+R2+R3rel,Usigned,Usigned+R3", "--tag", "repr_sensitivity"],
    # tables, figures and output checks (s10 compares figure data with the results)
    ["scripts/s09_tables_and_summaries.py"],
    ["scripts/s08_figures.py"],
    ["scripts/s10_validate_outputs.py"],
]


def main(argv):
    listing = "--list" in argv
    only = [a for a in argv if a != "--list"]
    steps = [st for st in STEPS if not only or any(o in st[0] for o in only)]
    if not steps:
        sys.exit(f"No stage matches {only}. Use --list to see the stages.")
    print("Workspace:", WORKSPACE, flush=True)
    for st in steps:
        print("===", " ".join(st), flush=True)
        if not listing:
            r = subprocess.run([sys.executable, *st], cwd=ROOT)
            if r.returncode:
                sys.exit(f"Stage failed: {' '.join(st)} (exit code {r.returncode})")


if __name__ == "__main__":
    main(sys.argv[1:])
