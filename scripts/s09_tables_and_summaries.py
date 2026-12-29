"""Ablation summary and result tables (CSV, XLSX, LaTeX, Markdown)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.utils.common import p

R, S, T = p("results/core"), p("results/sensitivity"), p("tables")
T.mkdir(exist_ok=True)
METRICS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy", "global_efficiency",
           "weighted_global_efficiency"]
FORM_TR = {"sarki": "şarkı", "turku": "türkü", "sazsemaisi": "saz semaisi", "kupe": "küpe", "pesrev": "peşrev",
           "aranagme": "aranağme", "beste": "beste", "ilahi": "ilâhî", "agirsemai": "ağır semai",
           "yuruksemai": "yürük semai", "fantezi": "fantezi"}

# ---------------- ablation ----------------
bm = pd.read_csv(R / "representation_benchmarks.csv")
pc = pd.read_csv(R / "representation_pairwise_comparisons.csv")
abl = []
for task in bm.task.unique():
    for clf in ["SVM_RBF", "LogReg"]:
        full = "R1+R2+R3"
        for drop, rest in [("R1", "R2+R3"), ("R2", "R1+R3"), ("R3", "R1+R2")]:
            r = pc[(pc.task == task) & (pc.classifier == clf) & (((pc.rep_a == rest) & (pc.rep_b == full)) | ((pc.rep_a == full) & (pc.rep_b == rest)))]
            if len(r):
                r = r.iloc[0]
                sign = 1 if r.rep_a == full else -1
                abl.append({"task": task, "classifier": clf, "ablation": f"drop {drop} from R1+R2+R3", "reduced": rest,
                            "delta_macro_f1_full_minus_reduced": sign * r.mean_diff_macro_f1,
                            "ci_low": sign * (r.ci_low if sign == 1 else r.ci_high), "ci_high": sign * (r.ci_high if sign == 1 else r.ci_low),
                            "p_holm": r.p_holm})
        b = bm[(bm.task == task) & (bm.classifier == clf) & (bm.scheme == "repeated_stratified")].set_index("representation")
        if "NET+R1+R2+R3 (exploratory)" in b.index:
            abl.append({"task": task, "classifier": clf, "ablation": "add NET to R1+R2+R3 (exploratory; no paired test)",
                        "reduced": full, "delta_macro_f1_full_minus_reduced": b.at["NET+R1+R2+R3 (exploratory)", "macro_f1"] - b.at[full, "macro_f1"]})
sens = S / "representation_benchmarks_repr_sensitivity.csv"
if sens.exists():
    sb = pd.read_csv(sens)
    for task in sb.task.unique():
        for clf in ["SVM_RBF", "LogReg"]:
            b = bm[(bm.task == task) & (bm.classifier == clf) & (bm.scheme == "repeated_stratified")].set_index("representation").macro_f1
            s = sb[(sb.task == task) & (sb.classifier == clf) & (sb.scheme == "repeated_stratified")].set_index("representation").macro_f1
            for a, bb in [("R3rel", "R3"), ("R1+R3rel", "R1+R3"), ("R2+R3rel", "R2+R3"), ("R1+R2+R3rel", "R1+R2+R3"),
                          ("Usigned", "R2"), ("Usigned+R3", "R2+R3")]:
                if a in s.index and bb in b.index:
                    abl.append({"task": task, "classifier": clf, "ablation": f"sensitivity: {a} instead of {bb}",
                                "reduced": bb, "delta_macro_f1_full_minus_reduced": s[a] - b[bb]})
pd.DataFrame(abl).to_csv(S / "ablation_results.csv", index=False)

# ---------------- tables ----------------
tabs = {}
corpus = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
cs = pd.read_csv(R / "corpus_summary.csv")
tabs["T1_corpus_summary"] = cs[(cs.scope == "core")][["variable", "n", "mean", "sd", "min", "median", "max"]].round(2)
gd = pd.read_csv(R / "group_descriptives.csv")
for E, nm in [("A", "T2_form_descriptives"), ("B", "T3_makam_descriptives")]:
    x = gd[gd.experiment == E]
    cols = ["group", "n", "n_notes_median"] + [f"{m}_median" for m in METRICS] + ["n_composers", "top_composer_share"]
    t = x[cols].copy()
    if E == "A":
        t["group"] = t.group.map(FORM_TR)
    tabs[nm] = t.round(3)
om = pd.read_csv(R / "omnibus_test_results.csv")
rows = []
for E in ["A", "B"]:
    for m in METRICS:
        g = om[(om.experiment == E) & (om.metric == m)].set_index("analysis")
        rows.append({"experiment": E, "metric": m, "KW_H": g.at["unadjusted_kruskal", "H"],
                     "epsilon2": g.at["unadjusted_kruskal", "epsilon2"],
                     "KW_p_holm": g.at["unadjusted_kruskal", "p_holm_within_family"],
                     "Wald_M1_length_p_holm": g.at["wald_M1_length_adjusted", "p_holm_within_family"],
                     "Wald_M2_full_p_holm": g.at["wald_M2_additive_full", "p_holm_within_family"],
                     "Wald_M2_composer_cluster_p_holm": g.at["wald_M2_additive_full_composer_cluster", "p_holm_within_family"]})
tabs["T4_omnibus_tests"] = pd.DataFrame(rows)
tabs["T5_benchmark_SVM"] = bm[bm.classifier.isin(["SVM_RBF", "Majority", "StratifiedRandom"])][
    ["task", "scheme", "representation", "classifier", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "balanced_accuracy", "accuracy"]].round(3)
nr = pd.read_csv(R / "null_model_results.csv")
x = nr[~nr.invariant_equal_observed.astype(bool)]
tabs["T6_null_summary"] = x.groupby(["null", "metric"]).agg(n=("z", "size"), median_z=("z", "median"),
                                                             share_above_q975=("p_upper", lambda s: (s < .025).mean()),
                                                             share_below_q025=("p_lower", lambda s: (s < .025).mean())).round(3).reset_index()
rs = pd.read_csv(S / "robustness_summary.csv")
tabs["T7_robustness"] = rs.groupby(["condition", "experiment"]).agg(
    n_metrics=("metric", "size"), kw_sig_persists=("kw_significance_persists", "mean"),
    wald_sig_persists=("wald_significance_persists", "mean"), median_eps2_ratio=("epsilon2_ratio", "median")).round(2).reset_index()
tabs["T8_interaction"] = pd.read_csv(R / "interaction_assessment.csv").round(4)
tabs["T9_permanova"] = pd.read_csv(R / "within_between_group_distances.csv")[
    ["representation", "grouping", "n", "k_groups", "permanova_R2", "permanova_p", "knn10_label_agreement",
     "knn10_agreement_chance", "kmeans_ARI_vs_labels", "silhouette_labels"]].round(3)
tabs["T10_ablation"] = pd.DataFrame(abl).round(4)
man = []
with pd.ExcelWriter(T / "all_tables.xlsx") as xw:
    for k, v in tabs.items():
        v.to_csv(T / f"{k}.csv", index=False)
        v.to_excel(xw, sheet_name=k[:31], index=False)
        (T / f"{k}.md").write_text(v.to_markdown(index=False), encoding="utf-8")
        (T / f"{k}.tex").write_text(v.to_latex(index=False, float_format="%.3g", escape=True), encoding="utf-8")
        man.append({"table": k, "files": f"tables/{k}.csv|md|tex; tables/all_tables.xlsx", "rows": len(v),
                    "script": "scripts/s09_tables_and_summaries.py"})
pd.DataFrame(man).to_csv(T / "table_manifest.csv", index=False)
print(pd.DataFrame(abl).round(3).to_string())
