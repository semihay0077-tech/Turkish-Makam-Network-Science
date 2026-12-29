"""Corpus summary, metric edge-case audit, representation feature dictionary/quality summary."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.representations.features import R1_NAMES, R2_NAMES, R3_NAMES
from src.utils.common import p
R, D = p("results/core"), p("data/processed")
c = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
for _c in ["makam", "form", "usul", "composer", "name_slug"]:
    c[_c] = c[_c].fillna("")
core = c[c.included_core]
rows = []
for scope, d in [("all_files", c), ("core", core)]:
    for col in ["n_valid_notes", "n_distinct_pitches", "total_duration", "n_rest_rows", "n_repeated_note_pairs",
                "n_valid_transitions_nonself", "pitch_range", "n_segments", "n_grace_zero_rows"]:
        v = pd.to_numeric(d[col], errors="coerce")
        rows.append({"scope": scope, "variable": col, "n": int(v.notna().sum()), "sum": v.sum(), "mean": v.mean(),
                     "sd": v.std(), "min": v.min(), "q25": v.quantile(.25), "median": v.median(), "q75": v.quantile(.75), "max": v.max()})
summ = pd.DataFrame(rows)
summ = pd.concat([summ, pd.DataFrame([{"scope": "core", "variable": k, "n": v} for k, v in {
    "n_pieces": len(core), "n_makams": core.makam.nunique(), "n_forms": core.form.nunique(),
    "n_usuls": core.usul.replace("", np.nan).nunique(), "n_composers": core.composer.replace("", np.nan).nunique(),
    "n_missing_composer": int((core.composer == "").sum()), "n_missing_usul": int((core.usul == "").sum()),
    "n_ambiguous_filenames": int(core.filename_ambiguous.sum())}.items()])])
summ.to_csv(R / "corpus_summary.csv", index=False)
b = pd.read_csv(R / "graph_metrics_base.csv")
e = []
for var, g in b.groupby("variant"):
    g = g[g.file_id.isin(core.file_id)]
    for m in ["density", "reciprocity", "weighted_reciprocity_r", "mean_node_entropy", "global_efficiency", "weighted_global_efficiency"]:
        e.append({"variant": var, "metric": m, "n": len(g), "n_nan": int(g[m].isna().sum()), "min": g[m].min(), "max": g[m].max(),
                  "n_at_0": int((g[m] == 0).sum()), "n_at_1": int((g[m] == 1).sum())})
    e.append({"variant": var, "metric": "graphs_with_|V|<2", "n": len(g), "n_nan": int((g.n_nodes < 2).sum())})
    e.append({"variant": var, "metric": "graphs_density_eq_1 (reciprocity undefined)", "n": len(g), "n_nan": int((g.density >= 1).sum())})
    e.append({"variant": var, "metric": "nodes_outdeg0_total", "n": len(g), "sum": int(g.n_nodes_outdeg0.sum())})
    e.append({"variant": var, "metric": "nodes_outdeg1_total", "n": len(g), "sum": int(g.n_nodes_outdeg1.sum())})
    e.append({"variant": var, "metric": "nodes_outdeg2plus_total", "n": len(g), "sum": int(g.n_nodes_outdeg2plus.sum())})
    e.append({"variant": var, "metric": "entropy_conventions_spearman(alln_primary,k1zero)", "n": len(g),
              "max": g.mean_node_entropy.corr(g.mean_node_entropy_k1zero, method="spearman")})
    e.append({"variant": var, "metric": "entropy_conventions_spearman(alln_primary,k2)", "n": len(g),
              "max": g.mean_node_entropy.corr(g.mean_node_entropy_k2, method="spearman")})
    e.append({"variant": var, "metric": "wglobeff_spearman(raw,inverse)", "n": len(g),
              "max": g.weighted_global_efficiency.corr(g.weighted_global_efficiency_inverse, method="spearman")})
pd.DataFrame(e).to_csv(R / "metric_edge_case_audit.csv", index=False)
fd = [{"feature": n, "block": "R1", "definition": f"share (L2-normalised count) of within-segment adjacent pairs with |Δ| mod 53 = {int(n[-2:])} koma", "unit": "L2-normalised count"} for n in R1_NAMES]
fd += [{"feature": n, "block": "R2", "definition": ("ascending" if "up" in n else "descending") + f" pairs with |Δ| mod 53 = {int(n[-2:])} (Δ=0 excluded)", "unit": "L2-normalised count"} for n in R2_NAMES]
r3d = {"wmean_k": "duration-weighted mean Koma53", "wsd_k": "duration-weighted (population) SD of Koma53",
       "frac_asc": "fraction of within-segment transitions starting in region with Δ>0 (0 + flag if none)",
       "frac_desc": "fraction with Δ<0 (0 + flag if none)"}
for n in R3_NAMES:
    if "reg" in n:
        r, f = n.split("_", 2)[1], n.split("_", 2)[2]
        fd.append({"feature": n, "block": "R3", "definition": f"{r_.replace('reg','region ') if (r_:=r) else r}: {r3d[f]}; regions = [floor(rN/3), floor((r+1)N/3))", "unit": "koma or fraction"})
g = {"R3_k_first": "first sounded Koma53", "R3_k_last": "last sounded Koma53", "R3_range": "max−min Koma53",
     "R3_mean_abs_interval": "mean |Δ| (unfolded) over within-segment pairs", "R3_slope": "OLS slope of k_t on t/(N−1)",
     "R3_total_duration": "Σ Pay/Payda (whole-note units)", "R3_wcentroid": "Σ d_t k_t / Σ d_t"}
fd += [{"feature": k, "block": "R3", "definition": v, "unit": "koma" if k not in ("R3_total_duration",) else "whole notes"} for k, v in g.items()]
pd.DataFrame(fd).to_csv(R / "representation_feature_dictionary.csv", index=False)
qa = pd.read_csv(D / "representation_quality_audit.csv")
qa = qa[qa.file_id.isin(core.file_id)]
qsum = qa.drop(columns=["file_id"]).apply(pd.to_numeric, errors="coerce").agg(["sum", "mean"]).T
qsum.to_csv(R / "representation_quality_summary.csv")
r3 = pd.read_csv(D / "R3.csv", index_col=0).loc[core.file_id]
print(summ.tail(8).to_string()); print(pd.DataFrame(e).to_string()); print(qsum.round(4).to_string()); print("R3 NaN per column", r3.isna().sum()[r3.isna().sum() > 0].to_dict())
