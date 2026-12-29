"""Integration tests: synthetic end-to-end parse, CV leakage prevention, grace-policy
sensitivity, output-schema integrity of saved results (skipped when outputs are absent)."""
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics.network_metrics import PRIMARY_METRICS, compute_metrics
from src.networks.build import build_network
from src.preprocessing.parser import parse_file
from src.preprocessing.sequence import extract_sequence
from src.utils.common import p

HDR = "Sira\tKod\tNota53\tNotaAE\tKoma53\tKomaAE\tPay\tPayda\tMs\tLNS\tBas\tSoz1\tOffset\n"


def write_score(tmp_path, lines, name="m--f--u--t--c.txt", enc="cp1254"):
    f = tmp_path / name
    f.write_bytes((HDR + "".join(l + "\n" for l in lines)).encode(enc))
    return f


def test_end_to_end_synthetic(tmp_path):
    rows = ["1\t51\t\t\t0\t0\t4\t4\t0\t0\t114\t\t0",            # usul change (control)
            "2\t9\tLa4\tA4\t305\t305\t1\t4\t500\t95\t96\tşu\t0.25",
            "3\t8\tSi4\tB4\t314\t314\t0\t0\t0\t99\t96\t\t0.25",    # zero-duration grace
            "4\t9\tDo5\tC5\t318\t318\t1\t4\t500\t95\t96\t\t0.5",
            "5\t9\t\t\t-1\t-1\t1\t4\t500\t95\t96\t\t0.75",          # rest
            "6\t9\tLa4\tA4\t305\t305\t1\t4\t500\t95\t96\t\t1",
            "7\t9\tLa4\tA4\t305\t305\t1\t4\t500\t95\t96\t\t1.25"]
    ps = parse_file(write_score(tmp_path, rows))
    assert ps.encoding == "cp1254"
    ss = extract_sequence(ps)
    assert len(ss.segments) == 2 and ss.audit["n_rest_rows"] == 1 and ss.audit["n_grace_zero_rows"] == 1
    net = build_network(ss)
    assert net.nodes.tolist() == [305, 318] and net.edges() == [(305, 318, 1)]
    g = build_network(extract_sequence(ps, grace_policy="include"))
    assert sorted(g.edges()) == [(305, 314, 1), (314, 318, 1)]


def test_missing_column_fails(tmp_path):
    f = tmp_path / "bad.txt"
    f.write_text("Sira\tKod\tNota53\n1\t9\tLa4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        parse_file(f)


def test_cv_preprocessing_fitted_on_train_only():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    X.iloc[80:] += 100.0                              # test rows far away
    pipe = Pipeline([("prep", ColumnTransformer([("s", StandardScaler(), list("abc"))]))])
    pipe.fit(X.iloc[:80])
    mean = pipe.named_steps["prep"].named_transformers_["s"].mean_
    assert np.allclose(mean, X.iloc[:80].mean().values) and (mean < 10).all()


R = p("results/core")


@pytest.mark.dataset
@pytest.mark.skipif(not (R / "graph_metrics.csv").exists(), reason="core results not generated (run_core.py)")
def test_output_schema_and_ranges():
    gm = pd.read_csv(R / "graph_metrics.csv")
    corpus = pd.read_csv(R / "corpus_manifest.csv")
    assert gm.file_id.is_unique and corpus.file_id.is_unique
    assert set(gm.file_id) == set(corpus.loc[corpus.included_core, "file_id"])
    for c in PRIMARY_METRICS + ["weighted_reciprocity"]:
        assert c in gm
    assert gm.n_nodes.min() >= 2
    for c in ["density", "mean_node_entropy", "global_efficiency", "weighted_global_efficiency", "weighted_reciprocity_r"]:
        v = gm[c].dropna()
        assert ((v >= 0) & (v <= 1 + 1e-12)).all(), c
    v = gm.reciprocity.dropna()
    assert ((v >= -1 - 1e-12) & (v <= 1 + 1e-12)).all()
    assert gm.weighted_reciprocity.max() <= 1 + 1e-12
    assert np.isfinite(gm[PRIMARY_METRICS].select_dtypes(float).fillna(0).to_numpy()).all()
    for f, d in [("R1.csv", 53), ("R2.csv", 106), ("R3.csv", 19)]:
        X = pd.read_csv(p("data/processed") / f, index_col=0)
        assert X.shape[1] == d and X.index.is_unique
        if f != "R3.csv":
            n = np.linalg.norm(X.to_numpy(), axis=1)
            assert np.allclose(n[n > 0], 1)


@pytest.mark.dataset
@pytest.mark.skipif(not (R / "null_model_invariant_checks.csv").exists(), reason="null-model results not generated (run_core.py)")
def test_null_invariants_all_draws():
    c = pd.read_csv(R / "null_model_invariant_checks.csv")
    assert (c.n_invariants_ok == c.n_draws).all()
    r = pd.read_csv(R / "null_model_results.csv")
    assert not np.isinf(r.z.dropna()).any()
    inv = r[(r.null == "B") & r.metric.isin(["density", "global_efficiency", "mean_node_entropy", "reciprocity"])]
    assert inv.invariant_equal_observed.all() and inv.z.isna().all()
