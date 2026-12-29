"""Eligibility check for the optional extensions.  No optional analysis is implemented.

* Temporal evolution: out of scope, because SymbTr v3.0 has no composition dates.
* Traditional seyir categories: needs source-verified labels, which were not available.  To check
  labels of your own, save data/external/seyir_label_manifest.csv in the workspace with the columns makam_id and
  seyir_category ('unresolved' for makams without a sourced label).  The gate requires at least two
  categories with at least two makams each.
"""
import pandas as pd

from src.utils.common import p

print("Temporal evolution: out of scope (no reliable composition dates)")
path = p("data/external/seyir_label_manifest.csv")
if not path.exists():
    print("Seyir categories: gate not met (no source-verified label manifest)")
else:
    s = pd.read_csv(path)
    lab = s[s.seyir_category != "unresolved"]
    ok = (lab.groupby("seyir_category").makam_id.nunique() >= 2).sum() >= 2
    print(f"Seyir categories: {len(lab)} labelled makams; gate {'met' if ok else 'not met'}")
