"""UMAP (exploratory), graph2vec (supplementary), quantitative structural similarity.

Similarity statistics are computed in the (transformed) high-dimensional feature spaces,
never on UMAP coordinates.  Usage: python scripts/s06_embeddings_similarity.py [--pilot]
"""
import argparse
import itertools
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.embeddings.graph2vec import graph2vec, wl_document
from src.utils.common import get_logger, load_config, n_workers, p, write_json

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--perm", type=int, default=999)
args = ap.parse_args()
cfg = load_config()
log = get_logger("s06_embeddings")
R = p("results/pilot") if args.pilot else p("results/core")
D = p("results/pilot") if args.pilot else p("data/processed")
uc = cfg["umap"]

corpus = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
core = corpus[corpus.included_core].set_index("file_id")
ids = core.index.to_numpy()
gm = pd.read_csv(R / "graph_metrics.csv").set_index("file_id").reindex(ids)
NETCOLS = ["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy", "global_efficiency",
           "weighted_global_efficiency"]
BL = {"NET": gm[NETCOLS], "R1": pd.read_csv(D / "R1.csv", index_col=0).reindex(ids),
      "R2": pd.read_csv(D / "R2.csv", index_col=0).reindex(ids), "R3": pd.read_csv(D / "R3.csv", index_col=0).reindex(ids)}

# ---------------- graph2vec ----------------
nodes = pd.read_parquet(D / "network_nodes.parquet")
edges = pd.read_parquet(D / "network_edges.parquet")
nodes, edges = nodes[nodes.variant == "primary"], edges[edges.variant == "primary"]
ng = nodes.groupby("file_id").node.apply(list).to_dict()
eg = edges.groupby("file_id")[["src", "dst", "weight"]].apply(lambda x: list(x.itertuples(index=False, name=None))).to_dict()
gc = cfg["graph2vec"]
g2v_status = {}
for var, dp in [("G2V", False), ("G2Vdirpc_exploratory", True)]:
    try:
        docs = {f: wl_document(ng[f], eg.get(f, []), gc["wl_iterations"], directed_pitch=dp) for f in ids}
        emb = graph2vec(docs, gc["dimensions"], gc["epochs"], gc["min_count"], gc["learning_rate"], gc["seed"], 1)
        BL[var] = pd.DataFrame(emb, index=ids, columns=[f"{var}_{i}" for i in range(emb.shape[1])])
        g2v_status[var] = "ok"
    except Exception as e:  # noqa
        g2v_status[var] = repr(e)
        log.error("graph2vec %s failed: %s", var, e)
if "G2V" in BL:
    BL["G2V"].to_csv(R / "graph2vec_embeddings.csv")
    BL["G2Vdirpc_exploratory"].to_csv(R / "graph2vec_directed_pitchclass_exploratory_embeddings.csv")

REPS = {"NET": ["NET"], "R1": ["R1"], "R2": ["R2"], "R3": ["R3"], "R1+R2": ["R1", "R2"], "R1+R3": ["R1", "R3"],
        "R2+R3": ["R2", "R3"], "R1+R2+R3": ["R1", "R2", "R3"]}
if "G2V" in BL:
    REPS["G2V"] = ["G2V"]
    REPS["G2Vdirpc_exploratory"] = ["G2Vdirpc_exploratory"]


def transform(blocks):
    """Unsupervised (transductive, label-free) transform: median-impute, z-score, block weight 1/sqrt(d)."""
    parts = []
    for b in blocks:
        X = BL[b].to_numpy(dtype=float)
        X = SimpleImputer(strategy="median").fit_transform(X)
        X = StandardScaler().fit_transform(X)
        parts.append(X / np.sqrt(X.shape[1]))
    return np.hstack(parts)


XS = {r: transform(b) for r, b in REPS.items()}
import umap  # noqa: E402


def fit_umap(X, nn, md, seed):
    return umap.UMAP(n_neighbors=nn, min_dist=md, metric=uc["metric"], random_state=seed).fit_transform(X)


def knn_sets(Y, k=15):
    nb = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return nb


coords, qual = [], []
jobs = [(r, uc["n_neighbors"], uc["min_dist"], s) for r in REPS for s in uc["seeds"]]
jobs += [(r, nn, md, 0) for r in ["NET", "R1+R2+R3"] for nn in uc["sensitivity_n_neighbors"]
         for md in uc["sensitivity_min_dist"] if not (nn == uc["n_neighbors"] and md == uc["min_dist"])]
res = Parallel(n_jobs=n_workers())(delayed(fit_umap)(XS[r], nn, md, s) for r, nn, md, s in jobs)
emb = {j: y for j, y in zip(jobs, res)}
for (r, nn, md, s), Y in emb.items():
    tw = trustworthiness(XS[r], Y, n_neighbors=15)
    hd = knn_sets(XS[r])
    ld = knn_sets(Y)
    npres = np.mean([len(set(a) & set(b)) / 15 for a, b in zip(hd, ld)])
    qual.append({"representation": r, "n_neighbors": nn, "min_dist": md, "seed": s, "trustworthiness_k15": tw,
                 "knn_preservation_k15": npres})
    if s == 0 and nn == uc["n_neighbors"] and md == uc["min_dist"]:
        coords.append(pd.DataFrame({"file_id": ids, "representation": r, "umap1": Y[:, 0], "umap2": Y[:, 1]}))
# seed stability: mean Jaccard of 2-D kNN sets across seed pairs
for r in REPS:
    sets = [knn_sets(emb[(r, uc["n_neighbors"], uc["min_dist"], s)]) for s in uc["seeds"]]
    jac = [np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(sets[i], sets[j])])
           for i, j in itertools.combinations(range(len(sets)), 2)]
    qual.append({"representation": r, "n_neighbors": uc["n_neighbors"], "min_dist": uc["min_dist"], "seed": "all",
                 "seed_stability_knn_jaccard_mean": np.mean(jac), "seed_stability_knn_jaccard_min": np.min(jac)})
coords = pd.concat(coords)
meta = core[["makam", "form", "usul", "composer", "n_valid_notes", "total_duration", "top20_makam", "expA_form"]]
coords = coords.merge(meta, left_on="file_id", right_index=True).merge(gm[NETCOLS], left_on="file_id", right_index=True)
coords.to_csv(R / "embedding_coordinates.csv", index=False)
pd.DataFrame(qual).to_csv(R / "embedding_quality_metrics.csv", index=False)
pd.DataFrame([{"method": "UMAP", "umap_version": umap.__version__, **{k: str(v) for k, v in uc.items()},
               "fit_population": "core corpus (all included pieces)",
               "preprocessing": "median impute + z-score + block weight 1/sqrt(d)"},
              {"method": "graph2vec", **{k: str(v) for k, v in gc.items()}, "status": str(g2v_status),
               "implementation": "src/embeddings/graph2vec.py (karateclub-equivalent; gensim Doc2Vec PV-DBOW)",
               "discarded_information": "edge direction, edge weights, absolute pitch identity (variant G2V)"}]
             ).to_csv(R / "embedding_configurations.csv", index=False)

# ---------------- quantitative similarity (high-dimensional) ----------------
def permanova_euclid(X, lab, n_perm, seed=0):
    """Euclidean PERMANOVA pseudo-F with label permutations (Anderson 2001)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(lab)
    g = len(uniq)
    N = len(X)
    sst = ((X - X.mean(0)) ** 2).sum()

    def ssw(c):
        s = 0.0
        for k in range(g):
            Z = X[c == k]
            s += ((Z - Z.mean(0)) ** 2).sum()
        return s

    w = ssw(codes)
    F = ((sst - w) / (g - 1)) / (w / (N - g))
    Fp = np.array([((sst - (ww := ssw(rng.permutation(codes)))) / (g - 1)) / (ww / (N - g)) for _ in range(n_perm)])
    return F, (1 + (Fp >= F).sum()) / (n_perm + 1), 1 - w / sst


sim_rows, wb_rows, mk_rows, fm_rows, link_rows = [], [], [], [], []
groups = {"makam_top20": core.top20_makam.to_numpy() & True, "form_expA": core.expA_form.to_numpy() & True}
if args.pilot:
    groups = {"makam_top20": core.makam.isin(core.makam.value_counts().index[:3]).to_numpy(),
              "form_expA": core.form.isin(core.form.value_counts().index[:3]).to_numpy()}
labcol = {"makam_top20": "makam", "form_expA": "form"}
for r, X in XS.items():
    for gname, mask in groups.items():
        Xg = X[mask]
        lab = core[labcol[gname]].to_numpy()[mask]
        F, pF, r2 = permanova_euclid(Xg, lab, args.perm)
        sil = silhouette_score(Xg, lab, metric="euclidean")
        nb = NearestNeighbors(n_neighbors=11).fit(Xg).kneighbors(Xg, return_distance=False)[:, 1:]
        agree = (lab[nb] == lab[:, None]).mean()
        expct = sum((np.sum(lab == l) / len(lab)) * ((np.sum(lab == l) - 1) / (len(lab) - 1)) for l in np.unique(lab))
        km = KMeans(n_clusters=len(np.unique(lab)), n_init=10, random_state=0).fit_predict(Xg)
        Dm = squareform(pdist(Xg))
        same = lab[:, None] == lab[None, :]
        iu = np.triu_indices(len(lab), 1)
        wb_rows.append({"representation": r, "grouping": gname, "n": len(lab), "k_groups": len(np.unique(lab)),
                        "mean_within_dist": Dm[iu][same[iu]].mean(), "mean_between_dist": Dm[iu][~same[iu]].mean(),
                        "within_between_ratio": Dm[iu][same[iu]].mean() / Dm[iu][~same[iu]].mean(),
                        "permanova_pseudoF": F, "permanova_p": pF, "permanova_R2": r2, "silhouette_labels": sil,
                        "knn10_label_agreement": agree, "knn10_agreement_chance": expct,
                        "kmeans_ARI_vs_labels": adjusted_rand_score(lab, km),
                        "kmeans_NMI_vs_labels": normalized_mutual_info_score(lab, km)})
        levels = sorted(np.unique(lab))
        C = np.vstack([Xg[lab == l].mean(0) for l in levels])
        for metric in ["euclidean", "cosine"]:
            Dc = cdist(C, C, metric=metric)
            for (i, a), (j, b) in itertools.product(enumerate(levels), enumerate(levels)):
                (mk_rows if gname == "makam_top20" else fm_rows).append(
                    {"representation": r, "distance": metric, "group_a": a, "group_b": b, "centroid_distance": Dc[i, j]})
            if metric == "euclidean":
                L = linkage(C, method="average", metric="euclidean")
                for step, (a1, a2, dd, cnt) in enumerate(L):
                    link_rows.append({"representation": r, "grouping": gname, "step": step, "a": int(a1), "b": int(a2),
                                      "dist": dd, "count": int(cnt), "leaves": "|".join(levels)})
pd.DataFrame(wb_rows).to_csv(R / "within_between_group_distances.csv", index=False)
pd.DataFrame(mk_rows).to_csv(R / "makam_similarity_matrix.csv", index=False)
pd.DataFrame(fm_rows).to_csv(R / "form_similarity_matrix.csv", index=False)
pd.DataFrame(link_rows).to_csv(R / "centroid_linkages.csv", index=False)

# ---------------- nomenclature-family hypothesis (exploratory; labels from names only) ----------------
fam_rows = []
if not args.pilot:
    top = sorted(core[core.top20_makam].makam.unique())
    def root(m):
        for pref in ["hicaz", "muhayyer", "acem", "kurdili", "huseyni", "ussak", "rast", "segah", "saba"]:
            if m.startswith(pref):
                return pref
        return m
    fam = {m: root(m) for m in top}
    shared = {k for k, v in pd.Series(fam).value_counts().items() if v >= 2}
    mk = pd.DataFrame(mk_rows)
    rng = np.random.default_rng(5)
    for r in REPS:
        dm = mk[(mk.representation == r) & (mk.distance == "euclidean")].pivot(index="group_a", columns="group_b",
                                                                                values="centroid_distance").loc[top, top].to_numpy()
        iu = np.triu_indices(len(top), 1)
        fams = np.array([fam[m] for m in top])

        def stat(fv):
            same = (fv[:, None] == fv[None, :])[iu]
            return dm[iu][same].mean() - dm[iu][~same].mean()
        obs = stat(fams)
        perm = np.array([stat(rng.permutation(fams)) for _ in range(9999)])
        fam_rows.append({"representation": r, "families": str({k: [m for m in top if fam[m] == k] for k in shared}),
                         "n_same_family_pairs": int(((fams[:, None] == fams[None, :])[iu]).sum()),
                         "mean_dist_same_minus_diff": obs, "p_perm_one_sided_less": (1 + (perm <= obs).sum()) / 10000})
pd.DataFrame(fam_rows).to_csv(R / "makam_name_family_test.csv", index=False)
write_json({"graph2vec_status": g2v_status, "n": len(ids)}, R / "embeddings_summary.json")
log.info("done; g2v=%s", g2v_status)
