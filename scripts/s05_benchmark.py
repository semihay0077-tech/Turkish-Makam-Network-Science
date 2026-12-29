"""Representation benchmarking (supervised diagnostic, not the primary objective).

Task 1: top-20 makam classification; Task 2: Experiment-A form classification.
Outer CV: RepeatedStratifiedKFold (5 x 5) [primary] and StratifiedGroupKFold by composer
(5 folds) [composer-disjoint secondary].  Inner: 3-fold GridSearchCV (nested).  All
imputation / scaling / block weighting fitted inside training folds (sklearn Pipeline).

Usage: python scripts/s05_benchmark.py [--pilot] [--reps R1,R2,...] [--tag sens]
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.statistics.inference import holm
from src.utils.common import get_logger, load_config, n_workers, p, write_json

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--reps", default=None)
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_config()
bc = cfg["benchmark"]
log = get_logger("s05_benchmark")
R = p("results/pilot") if args.pilot else p("results/core")
D = p("results/pilot") if args.pilot else p("data/processed")
OUT = R if not args.tag else p("results/sensitivity")
tag = f"_{args.tag}" if args.tag else ""
(OUT / f"confusion_matrices{tag}").mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(R / "corpus_manifest.csv", keep_default_na=False, na_values=[""])
corpus["composer"] = corpus.composer.fillna("")
gm = pd.read_csv(R / "graph_metrics.csv").set_index("file_id")
BLOCKS = {"R1": pd.read_csv(D / "R1.csv", index_col=0), "R2": pd.read_csv(D / "R2.csv", index_col=0),
          "R3": pd.read_csv(D / "R3.csv", index_col=0),
          "R3rel": pd.read_csv(D / "R3_first_note_relative.csv", index_col=0),
          "Usigned": pd.read_csv(D / "U_signed.csv", index_col=0),
          "NET": gm[["n_nodes", "density", "reciprocity", "weighted_reciprocity", "mean_node_entropy",
                     "global_efficiency", "weighted_global_efficiency"]]}
REPS = {"R1": ["R1"], "R2": ["R2"], "R3": ["R3"], "R1+R2": ["R1", "R2"], "R1+R3": ["R1", "R3"],
        "R2+R3": ["R2", "R3"], "R1+R2+R3": ["R1", "R2", "R3"], "NET": ["NET"],
        "NET+R1+R2+R3 (exploratory)": ["NET", "R1", "R2", "R3"]}
if args.reps:
    REPS = {k: k.split("+") for k in args.reps.split(",")}


def block_pipe(cols_by_block):
    trs = []
    for b, cols in cols_by_block.items():
        w = 1 / np.sqrt(len(cols))
        trs.append((b, Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                 ("w", FunctionTransformer(lambda X, w=w: X * w))]), cols))
    return ColumnTransformer(trs)


CLFS = {
    "LogReg": (LogisticRegression(max_iter=3000), {"clf__C": [0.01, 0.1, 1, 10]}),
    "kNN": (KNeighborsClassifier(), {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["distance"]}),
    "SVM_RBF": (SVC(kernel="rbf"), {"clf__C": [1, 10, 100], "clf__gamma": ["scale"]}),
    "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1), {"clf__max_features": ["sqrt"]}),
}
BASE = {"Majority": DummyClassifier(strategy="most_frequent"),
        "StratifiedRandom": DummyClassifier(strategy="stratified", random_state=0)}

TASKS = {"makam_top20": ("makam", corpus.included_core & corpus.top20_makam),
         "form_expA": ("form", corpus.included_core & corpus.expA_form)}
if args.pilot:
    TASKS = {"makam_top20": ("makam", corpus.included_core & corpus.makam.isin(corpus.makam.value_counts().index[:3])),
             "form_expA": ("form", corpus.included_core & corpus.form.isin(corpus.form.value_counts().index[:3]))}


def run_fold(task, rep, clf_name, scheme, rep_i, fold_i, tr, te, X, y, cols_by_block):
    t0 = time.time()
    if clf_name in BASE:
        model = clone(BASE[clf_name]).fit(X.iloc[tr], y[tr])
        best = {}
    else:
        est, grid = CLFS[clf_name]
        pipe = Pipeline([("prep", block_pipe(cols_by_block)), ("clf", clone(est))])
        inner = StratifiedKFold(bc["inner_cv_folds"], shuffle=True, random_state=bc["seed"] + fold_i)
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=inner, n_jobs=1, refit=True)
        gs.fit(X.iloc[tr], y[tr])
        model, best = gs.best_estimator_, gs.best_params_
    pred = model.predict(X.iloc[te])
    return {"task": task, "representation": rep, "classifier": clf_name, "scheme": scheme, "repeat": rep_i,
            "fold": fold_i, "n_train": len(tr), "n_test": len(te),
            "macro_f1": f1_score(y[te], pred, average="macro"), "accuracy": accuracy_score(y[te], pred),
            "balanced_accuracy": balanced_accuracy_score(y[te], pred),
            "weighted_f1": f1_score(y[te], pred, average="weighted"), "best_params": json.dumps(best),
            "seconds": time.time() - t0}, (te, pred)


fold_rows, pred_rows, split_rows = [], [], []
for task, (label, mask) in TASKS.items():
    ids = corpus.loc[mask, "file_id"].to_numpy()
    y = corpus.set_index("file_id").loc[ids, label].to_numpy()
    groups = corpus.set_index("file_id").loc[ids, "composer"].to_numpy()
    groups = np.where(groups == "", np.char.add("anon_", ids.astype(str)), groups)
    nrep = bc["cv_repeats"] if not args.pilot else 1
    nf = bc["cv_folds"] if not args.pilot else 3
    schemes = {"repeated_stratified": list(RepeatedStratifiedKFold(n_splits=nf, n_repeats=nrep,
                                                                   random_state=bc["seed"]).split(ids, y)),
               "composer_disjoint": list(StratifiedGroupKFold(n_splits=nf, shuffle=True,
                                                              random_state=bc["seed"]).split(ids, y, groups))}
    for sch, splits in schemes.items():
        for si, (tr, te) in enumerate(splits):
            for j in te:
                split_rows.append((task, sch, si // nf, si % nf, ids[j]))
    jobs = []
    for rep, blocks in REPS.items():
        X = pd.concat([BLOCKS[b].reindex(ids).add_prefix(f"{b}::") for b in blocks], axis=1)
        cbb = {b: [c for c in X.columns if c.startswith(f"{b}::")] for b in blocks}
        for sch, splits in schemes.items():
            clfs = list(CLFS) + list(BASE) if sch == "repeated_stratified" else ["LogReg", "SVM_RBF"] + list(BASE)
            for clf in clfs:
                if clf in BASE and rep != list(REPS)[0]:
                    continue  # baselines do not depend on the representation
                for si, (tr, te) in enumerate(splits):
                    jobs.append((task, rep if clf not in BASE else "baseline", clf, sch, si // nf, si % nf, tr, te, X, y, cbb))
    log.info("task %s: %d jobs", task, len(jobs))
    t0 = time.time()
    res = Parallel(n_jobs=n_workers(), batch_size=4)(delayed(run_fold)(*j) for j in jobs)
    log.info("task %s finished in %.0fs", task, time.time() - t0)
    for (row, (te, pred)), j in zip(res, jobs):
        fold_rows.append(row)
        if row["scheme"] == "repeated_stratified" and row["classifier"] in ("SVM_RBF", "LogReg", "Majority"):
            for a, b in zip(ids[te], pred):
                pred_rows.append((task, row["representation"], row["classifier"], row["repeat"], row["fold"], a,
                                  y[np.flatnonzero(ids == a)[0]], b))

folds = pd.DataFrame(fold_rows)
folds.to_csv(OUT / f"representation_fold_scores{tag}.csv", index=False)
preds = pd.DataFrame(pred_rows, columns=["task", "representation", "classifier", "repeat", "fold", "file_id",
                                         "true", "pred"])
preds.to_csv(OUT / f"classification_predictions{tag}.csv.gz", index=False, compression="gzip")
pd.DataFrame(split_rows, columns=["task", "scheme", "repeat", "fold", "file_id_test"]).to_csv(
    OUT / f"classification_split_manifest{tag}.csv.gz", index=False, compression="gzip")
folds[["task", "representation", "classifier", "scheme", "repeat", "fold", "best_params", "macro_f1"]].to_csv(
    OUT / f"hyperparameter_search_results{tag}.csv", index=False)


def corrected_ci(x, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t interval for repeated CV."""
    J = len(x)
    m, v = np.mean(x), np.var(x, ddof=1)
    se = np.sqrt((1 / J + n_test / n_train) * v)
    t = stats.t.ppf(0.975, J - 1)
    return m, se, m - t * se, m + t * se


bench = []
for (task, rep, clf, sch), g in folds.groupby(["task", "representation", "classifier", "scheme"]):
    row = {"task": task, "representation": rep, "classifier": clf, "scheme": sch, "n_folds": len(g)}
    for met in ["macro_f1", "accuracy", "balanced_accuracy", "weighted_f1"]:
        m, se, lo, hi = corrected_ci(g[met].to_numpy(), g.n_train.mean(), g.n_test.mean())
        row.update({met: m, f"{met}_se_corrected": se, f"{met}_ci_low": lo, f"{met}_ci_high": hi})
    bench.append(row)
bench = pd.DataFrame(bench)
bench.to_csv(OUT / f"representation_benchmarks{tag}.csv", index=False)

# paired comparisons among the 7 required representations (+NET), primary classifier, primary scheme
comp = []
reqs = [r for r in ["R1", "R2", "R3", "R1+R2", "R1+R3", "R2+R3", "R1+R2+R3", "NET"] if r in REPS]
for task in folds.task.unique():
    for clf in ["SVM_RBF", "LogReg"]:
        f = folds[(folds.task == task) & (folds.classifier == clf) & (folds.scheme == "repeated_stratified")]
        piv = f.pivot_table(index=["repeat", "fold"], columns="representation", values="macro_f1")
        ntr, nte = f.n_train.mean(), f.n_test.mean()
        rows = []
        for a, b in itertools.combinations(reqs, 2):
            if a not in piv or b not in piv:
                continue
            dlt = (piv[a] - piv[b]).to_numpy()
            m, se, lo, hi = corrected_ci(dlt, ntr, nte)
            tstat = m / se if se > 0 else np.nan
            pv = 2 * stats.t.sf(abs(tstat), len(dlt) - 1) if se > 0 else np.nan
            rows.append({"task": task, "classifier": clf, "rep_a": a, "rep_b": b, "mean_diff_macro_f1": m,
                         "se_corrected": se, "ci_low": lo, "ci_high": hi, "t": tstat, "p": pv})
        rows = pd.DataFrame(rows)
        if len(rows):
            rows["p_holm"] = holm(rows.p)
        comp.append(rows)
pd.concat(comp).to_csv(OUT / f"representation_pairwise_comparisons{tag}.csv", index=False)

# per-class metrics & confusion matrices (primary classifier, repeat 0 aggregated)
pc = []
for (task, rep, clf), g in preds[(preds.repeat == 0)].groupby(["task", "representation", "classifier"]):
    labels = sorted(g.true.unique())
    cm = confusion_matrix(g.true, g.pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        OUT / f"confusion_matrices{tag}" / f"cm_{task}_{rep.replace('+', '_').replace(' ', '')}_{clf}.csv")
    pr, rc, f1, sup = precision_recall_fscore_support(g.true, g.pred, labels=labels, zero_division=0)
    for l, a, b, c, s in zip(labels, pr, rc, f1, sup):
        pc.append({"task": task, "representation": rep, "classifier": clf, "class": l, "precision": a,
                   "recall": b, "f1": c, "support": s})
pd.DataFrame(pc).to_csv(OUT / f"per_class_metrics{tag}.csv", index=False)
log.info("benchmark done")
print(bench[(bench.scheme == "repeated_stratified")].pivot_table(index=["task", "representation"],
                                                                columns="classifier", values="macro_f1").round(3))
