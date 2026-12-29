"""Checks that support the interpretation of PERMANOVA and null-model z-scores:
(1) PERMDISP-style test of multivariate dispersion homogeneity (Anderson 2006 idea: ANOVA on
    distances to group centroids, label-permutation p) for every representation space, because
    PERMANOVA is sensitive to dispersion differences;
(2) dependence of null-model z-scores on network size (z scales with |V| and length)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.utils.common import p

R, D = p("results/core"), p("data/processed")
c = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
core = c[c.included_core].set_index("file_id")
ids = core.index
gm = pd.read_csv(R / "graph_metrics.csv").set_index("file_id").reindex(ids)
BL = {"NET": gm[["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy", "global_efficiency",
                 "weighted_global_efficiency"]],
      "R1": pd.read_csv(D / "R1.csv", index_col=0).reindex(ids), "R2": pd.read_csv(D / "R2.csv", index_col=0).reindex(ids),
      "R3": pd.read_csv(D / "R3.csv", index_col=0).reindex(ids),
      "G2V": pd.read_csv(R / "graph2vec_embeddings.csv", index_col=0).reindex(ids)}
REPS = {"NET": ["NET"], "R1": ["R1"], "R2": ["R2"], "R3": ["R3"], "R1+R2": ["R1", "R2"], "R1+R3": ["R1", "R3"],
        "R2+R3": ["R2", "R3"], "R1+R2+R3": ["R1", "R2", "R3"], "G2V": ["G2V"]}


def X_of(blocks):
    parts = []
    for b in blocks:
        X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(BL[b].to_numpy(float)))
        parts.append(X / np.sqrt(X.shape[1]))
    return np.hstack(parts)


def disp_F(X, codes, g):
    dist = np.empty(len(X))
    for k in range(g):
        m = codes == k
        dist[m] = np.linalg.norm(X[m] - X[m].mean(0), axis=1)
    grand = dist.mean()
    ssb = sum((codes == k).sum() * (dist[codes == k].mean() - grand) ** 2 for k in range(g))
    ssw = sum(((dist[codes == k] - dist[codes == k].mean()) ** 2).sum() for k in range(g))
    return (ssb / (g - 1)) / (ssw / (len(X) - g)), dist


rng = np.random.default_rng(3)
rows = []
for r, bl in REPS.items():
    X = X_of(bl)
    for gname, mask, col in [("makam_top20", core.top20_makam.to_numpy(), "makam"), ("form_expA", core.expA_form.to_numpy(), "form")]:
        codes, uniq = pd.factorize(core[col].to_numpy()[mask])
        F, dist = disp_F(X[mask], codes, len(uniq))
        Fp = np.array([disp_F(X[mask], rng.permutation(codes), len(uniq))[0] for _ in range(499)])
        per = pd.Series(dist).groupby(codes).mean()
        rows.append({"representation": r, "grouping": gname, "dispersion_F": F, "p_perm_499": (1 + (Fp >= F).sum()) / 500,
                     "min_group_mean_dist": per.min(), "max_group_mean_dist": per.max(),
                     "most_dispersed_group": uniq[per.idxmax()], "least_dispersed_group": uniq[per.idxmin()]})
pd.DataFrame(rows).to_csv(R / "permdisp_dispersion_tests.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())

nr = pd.read_csv(R / "null_model_results.csv")
x = nr[~nr.invariant_equal_observed.astype(bool)].merge(gm[["n_nodes"]], left_on="file_id", right_index=True).merge(
    core[["n_valid_notes"]], left_on="file_id", right_index=True)
zs = x.groupby(["null", "metric"]).apply(lambda g: pd.Series({
    "spearman_z_vs_n_nodes": g.z.corr(g.n_nodes, method="spearman"),
    "spearman_z_vs_n_notes": g.z.corr(g.n_valid_notes, method="spearman"), "n": g.z.notna().sum()})).reset_index()
zs.to_csv(R / "null_z_size_dependence.csv", index=False)
print(zs.round(3).to_string())
