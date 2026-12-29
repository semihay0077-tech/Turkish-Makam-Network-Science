"""Select the pieces used to check the Monte Carlo stability of the null models.

Deterministic rule: core pieces ordered by the SHA-256 digest of their file_id; the first 200
(null_models.increased_budget_subset_n) are kept.  Run after s02_build_corpus.py.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.utils.common import load_config, p

n = load_config()["null_models"]["increased_budget_subset_n"]
c = pd.read_csv(p("results/core/corpus_manifest.csv"))
ids = sorted(c[c.included_core].file_id, key=lambda f: hashlib.sha256(f.encode()).hexdigest())[:n]
out = p("results/sensitivity/null_budget_subset_ids.txt")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(ids), encoding="utf-8")
print(len(ids), "pieces ->", out)
