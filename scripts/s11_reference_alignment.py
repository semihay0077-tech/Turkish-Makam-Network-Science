"""Reference-aligned (non-temporal) analyses corresponding to Di Marco et al. (2026):
1. Fig. 2a   - CCDF of edge weights (pooled per group) for Experiment-A forms and top-20 makams;
2. Fig. 4    - UMAP of the L2-normalised R1 vectors used DIRECTLY (no per-feature standardisation);
3. Fig. 4b   - centres of mass of forms and makams in the common R1-UMAP space (bootstrap 95% CI);
4. Fig. 4c/d - Pearson correlations of UMAP coordinates with the 7 network metrics and the 53 R1
               components (Fisher 95% CI, Holm within family, variation across 5 UMAP seeds).
Outputs: results/core/reference_alignment/*, figures/fig21-25*.  Usage: python scripts/s11_reference_alignment.py
"""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.manifold import trustworthiness

from src.statistics.inference import holm
from src.utils.common import load_config, n_workers, p, write_json

warnings.filterwarnings("ignore")
cfg = load_config()
R, D, F = p("results/core"), p("data/processed"), p("figures")
OUT = R / "reference_alignment"
OUT.mkdir(parents=True, exist_ok=True)
(F / "data").mkdir(parents=True, exist_ok=True)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, OTHER = "#191919", "#666666", "#b3b3b3"
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c0282a"])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "svg.fonttype": "none"})
FORM_TR = {"sarki": "şarkı", "turku": "türkü", "sazsemaisi": "saz semaisi", "kupe": "küpe", "pesrev": "peşrev",
           "aranagme": "aranağme", "beste": "beste", "ilahi": "ilâhî", "agirsemai": "ağır semai",
           "yuruksemai": "yürük semai", "fantezi": "fantezi"}
METRICS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy", "global_efficiency",
           "weighted_global_efficiency"]
manifest = []


def save(fig, name, data, caption):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(F / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data.to_csv(F / "data" / f"{name}.csv", index=False)
    manifest.append({"figure": name, "files": f"figures/{name}.png|pdf|svg", "data": f"figures/data/{name}.csv",
                     "script": "scripts/s11_reference_alignment.py", "caption": caption})


c = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
core = c[c.included_core].set_index("file_id")
ids = core.index.to_numpy()
gm = pd.read_csv(R / "graph_metrics.csv").set_index("file_id").reindex(ids)

# ---------------- 1. edge-weight CCDFs ----------------
edges = pd.read_parquet(D / "network_edges.parquet").query("variant == 'primary'")
edges = edges[edges.file_id.isin(ids)].merge(core[["form", "makam", "expA_form", "top20_makam"]], left_on="file_id", right_index=True)
ccdf_rows, summ = [], []
for kind, col, mask in [("form", "form", "expA_form"), ("makam", "makam", "top20_makam")]:
    e = edges[edges[mask]]
    for g, x in e.groupby(col):
        w = np.sort(x.weight.to_numpy())
        u, cnt = np.unique(w, return_counts=True)
        ccdf = 1 - (np.cumsum(cnt) - cnt) / len(w)          # P(W >= u)
        ccdf_rows += [{"grouping": kind, "group": g, "weight": int(a), "ccdf_P_W_ge_w": b} for a, b in zip(u, ccdf)]
        summ.append({"grouping": kind, "group": g, "n_pieces": x.file_id.nunique(), "n_edges": len(w), "mean_weight": w.mean(),
                     "median_weight": np.median(w), "share_weight_1": (w == 1).mean(), "share_weight_ge_10": (w >= 10).mean(),
                     "p99_weight": np.quantile(w, .99), "max_weight": w.max()})
ccdf = pd.DataFrame(ccdf_rows)
ccdf.to_csv(OUT / "edge_weight_ccdf.csv", index=False)
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "edge_weight_distribution_summary.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, kind, order, lab in [(axs[0], "form", core[core.expA_form].form.value_counts().index.tolist(), FORM_TR),
                             (axs[1], "makam", core[core.top20_makam].makam.value_counts().index.tolist(), None)]:
    for i, g in enumerate(order):
        x = ccdf[(ccdf.grouping == kind) & (ccdf.group == g)]
        col = CAT[i] if i < 8 else OTHER
        ax.plot(x.weight, x.ccdf_P_W_ge_w, color=col, lw=1.6 if i < 8 else 0.8, alpha=1 if i < 8 else 0.6,
                label=(lab.get(g, g) if lab else g) if i < 8 else ("other groups" if i == 8 else None))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("edge weight w (transition count)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Edge-weight CCDF by {kind} ({'11 forms' if kind == 'form' else '20 makams'}; 8 largest coloured)", loc="left", fontsize=8)
axs[0].set_ylabel("P(W ≥ w), pooled over pieces")
save(fig, "fig21_edge_weight_ccdf", ccdf, "Complementary cumulative distributions of edge weights pooled over all primary networks of each form (left) and makam (right), analogous to Di Marco et al. Fig. 2a. Pooling gives longer pieces more edges.")

# ---------------- 2. reference-aligned R1 UMAP ----------------
R1 = pd.read_csv(D / "R1.csv", index_col=0).reindex(ids)
X = R1.to_numpy(float)                                       # L2-normalised R1, used directly
uc = cfg["umap"]
res = Parallel(n_jobs=min(5, n_workers()))(delayed(lambda s: umap.UMAP(n_neighbors=uc["n_neighbors"], min_dist=uc["min_dist"],
                                                                     metric="euclidean", random_state=s).fit_transform(X))(s) for s in uc["seeds"])
emb = {s: y for s, y in zip(uc["seeds"], res)}
Y = emb[0]
coords = pd.DataFrame({"file_id": ids, "umap1": Y[:, 0], "umap2": Y[:, 1]}).merge(
    core[["makam", "form", "expA_form", "top20_makam", "n_valid_notes"]], left_on="file_id", right_index=True)
coords.to_csv(OUT / "r1_raw_umap_coordinates_seed0.csv", index=False)
qual = [{"seed": s, "trustworthiness_k15": trustworthiness(X, y, n_neighbors=15)} for s, y in emb.items()]
pd.DataFrame(qual).to_csv(OUT / "r1_raw_umap_quality.csv", index=False)
write_json({"input": "L2-normalised R1 (53 bins), no per-feature standardisation", "n_neighbors": uc["n_neighbors"],
            "min_dist": uc["min_dist"], "metric": "euclidean", "seeds": uc["seeds"], "n_pieces": len(ids),
            "umap_version": umap.__version__, "note": "reference study did not report UMAP hyper-parameters; umap-learn defaults used"},
           OUT / "r1_raw_umap_config.json")

# ---------------- 3. centres of mass ----------------
rng = np.random.default_rng(2026)
cent = []
for kind, mask in [("form", "expA_form"), ("makam", "top20_makam")]:
    d = coords[coords[mask]]
    for g, x in d.groupby(kind):
        P = x[["umap1", "umap2"]].to_numpy()
        bs = np.array([P[rng.integers(0, len(P), len(P))].mean(0) for _ in range(1000)])
        cent.append({"grouping": kind, "group": g, "n": len(P), "center_umap1": P[:, 0].mean(), "center_umap2": P[:, 1].mean(),
                     "ci_low_umap1": np.quantile(bs[:, 0], .025), "ci_high_umap1": np.quantile(bs[:, 0], .975),
                     "ci_low_umap2": np.quantile(bs[:, 1], .025), "ci_high_umap2": np.quantile(bs[:, 1], .975)})
cent = pd.DataFrame(cent)
cent.to_csv(OUT / "r1_raw_umap_group_centers.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, kind in zip(axs, ["form", "makam"]):
    ax.scatter(coords.umap1, coords.umap2, s=2, color="#dddddd", edgecolors="none")
    x = cent[cent.grouping == kind]
    ax.errorbar(x.center_umap1, x.center_umap2, xerr=[x.center_umap1 - x.ci_low_umap1, x.ci_high_umap1 - x.center_umap1],
                yerr=[x.center_umap2 - x.ci_low_umap2, x.ci_high_umap2 - x.center_umap2], fmt="o", color=CAT[0], ms=4, capsize=2, lw=0.8)
    for _, r in x.iterrows():
        ax.annotate(FORM_TR.get(r.group, r.group) if kind == "form" else r.group, (r.center_umap1, r.center_umap2),
                    fontsize=7, xytext=(3, 3), textcoords="offset points", color=INK)
    ax.set_xlabel("UMAP 1 (R1, seed 0)"); ax.set_ylabel("UMAP 2")
    ax.set_title(f"Centres of mass by {kind} (bootstrap 95% CI); grey = all pieces", loc="left", fontsize=8)
save(fig, "fig22_r1_umap_centers", cent, "Reference-aligned UMAP of L2-normalised R1 (no standardisation): group centres of mass with bootstrap 95% CIs (cf. Di Marco et al. Fig. 4b). Axes are arbitrary; distances between centres in 2-D are only indicative.")

# ---------------- 4. correlations ----------------
def corr_table(targets: pd.DataFrame, family: str):
    rows = []
    for s, y in emb.items():
        for comp in (0, 1):
            for col in targets.columns:
                v = targets[col].to_numpy(float)
                ok = np.isfinite(v)
                if np.nanstd(v[ok]) == 0:
                    rows.append({"family": family, "seed": s, "component": comp + 1, "variable": col, "r": np.nan, "n": ok.sum()})
                    continue
                r, pv = stats.pearsonr(y[ok, comp], v[ok])
                z, se = np.arctanh(r), 1 / np.sqrt(ok.sum() - 3)
                rows.append({"family": family, "seed": s, "component": comp + 1, "variable": col, "r": r, "p": pv, "n": ok.sum(),
                             "ci_low": np.tanh(z - 1.96 * se), "ci_high": np.tanh(z + 1.96 * se)})
    t = pd.DataFrame(rows)
    t["p_holm_within_seed"] = t.groupby("seed").p.transform(lambda q: holm(q.values))
    agg = t.groupby(["component", "variable"]).agg(abs_r_mean_over_seeds=("r", lambda q: q.abs().mean()),
                                                   abs_r_min=("r", lambda q: q.abs().min()), abs_r_max=("r", lambda q: q.abs().max())).reset_index()
    return t, agg


cm, cm_agg = corr_table(gm[METRICS], "network_metrics")
cr, cr_agg = corr_table(R1, "R1_components")
cm.to_csv(OUT / "umap_metric_correlations.csv", index=False)
cr.to_csv(OUT / "umap_r1_component_correlations.csv", index=False)
cm_agg.to_csv(OUT / "umap_metric_correlations_seed_variation.csv", index=False)
cr_agg.to_csv(OUT / "umap_r1_component_correlations_seed_variation.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 3))
s0 = cm[cm.seed == 0].pivot(index="component", columns="variable", values="r")[METRICS]
im = ax.imshow(s0.values, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(METRICS)), [m.replace("_", " ") for m in METRICS], rotation=40, ha="right")
ax.set_yticks([0, 1], ["UMAP 1", "UMAP 2"]); ax.grid(False)
for i in range(2):
    for j in range(len(METRICS)):
        ax.text(j, i, f"{s0.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="Pearson r (seed 0)")
ax.set_title("R1-UMAP coordinates vs network metrics (cf. Fig. 4c)", loc="left", fontsize=8)
save(fig, "fig23_umap_metric_correlations", cm, "Pearson correlations between reference-aligned R1-UMAP coordinates (seed 0) and the seven network metrics; per-seed values, Fisher 95% CIs and Holm-adjusted p-values in the data file. UMAP axes are arbitrary and can rotate between seeds.")
fig, ax = plt.subplots(figsize=(13, 2.8))
s1 = cr[cr.seed == 0].pivot(index="component", columns="variable", values="r")[list(R1.columns)]
im = ax.imshow(s1.values, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(53), [str(b) for b in range(53)], fontsize=6)
ax.set_yticks([0, 1], ["UMAP 1", "UMAP 2"]); ax.grid(False); ax.set_xlabel("R1 bin: |Δ| mod 53 (koma)")
fig.colorbar(im, ax=ax, label="Pearson r (seed 0)")
ax.set_title("R1-UMAP coordinates vs the 53 interval components (cf. Fig. 4d)", loc="left", fontsize=8)
save(fig, "fig24_umap_r1_component_correlations", cr, "Pearson correlations between reference-aligned R1-UMAP coordinates (seed 0) and the 53 R1 components; blank = constant bin.")
# scatter of the reference-aligned map itself
fig, ax = plt.subplots(figsize=(6.5, 5.5))
tops = core[core.top20_makam].makam.value_counts().index[:7].tolist()
o = coords[~coords.makam.isin(tops)]
ax.scatter(o.umap1, o.umap2, s=3, color=OTHER, alpha=0.4, edgecolors="none", label="Other")
for i, g in enumerate(tops):
    y = coords[coords.makam == g]
    ax.scatter(y.umap1, y.umap2, s=4, color=CAT[i], alpha=0.6, edgecolors="none", label=g)
ax.legend(frameon=False, markerscale=3, fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("Reference-aligned UMAP of L2-normalised R1 (seed 0), 7 largest makams", loc="left", fontsize=8)
save(fig, "fig25_r1_raw_umap_by_makam", coords, "Reference-aligned UMAP of the L2-normalised 53-bin R1 vectors without standardisation (exploratory).")

mf = pd.DataFrame(manifest)
if (F / "figure_manifest.csv").exists():   # keep figures produced by s08
    old = pd.read_csv(F / "figure_manifest.csv")
    mf = pd.concat([old[~old.figure.isin(mf.figure)], mf])
mf.to_csv(F / "figure_manifest.csv", index=False)
print(summ.round(3).to_string())
print(pd.DataFrame(qual))
print(cm[cm.seed == 0][["component", "variable", "r", "ci_low", "ci_high", "p_holm_within_seed"]].round(3).to_string())
print(cm_agg.round(3).to_string())
print(cr_agg.sort_values("abs_r_mean_over_seeds", ascending=False).head(10).round(3).to_string())
