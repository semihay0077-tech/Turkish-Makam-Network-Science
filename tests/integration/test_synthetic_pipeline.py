"""Runs the first pipeline stages on artificial scores in a temporary copy of the project."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.utils.common import p
from tests.synthetic import small_plan, write_corpus


def run(root, *args):
    return subprocess.run([sys.executable, *args], cwd=root / "repo", capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, "MAKAM_WORKERS": "1", "MAKAM_WORKSPACE": str(root / "ws")})


def copy_project(base):
    root = base / "repo"
    root.mkdir()
    for d in ["src", "scripts", "configs"]:
        shutil.copytree(p(d), root / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(p("run_core.py"), root)
    return base


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    copy_project(root)
    n = write_corpus(root / "ws", small_plan(60))
    for step in (["s01_provenance_and_audit.py"], ["s02_build_corpus.py"], ["s02b_audit_tables.py"],
                 ["s07b_octave_folding_effects.py"], ["s03a_null_budget_subset.py"], ["s03_null_models.py", "--n", "5"]):
        r = run(root, "scripts/" + step[0], *step[1:])
        assert r.returncode == 0, (step, r.stdout[-1500:], r.stderr[-1500:])
    return root, n


def test_corpus_and_networks(built):
    root, n = built
    c = pd.read_csv(root / "ws/results/core/corpus_manifest.csv")
    assert len(c) == n and c.included_core.all()
    b = pd.read_csv(root / "ws/results/core/graph_metrics_base.csv")
    assert set(b.variant) == {"primary", "selfloop", "octave_folded"} and len(b) == 3 * n
    e = pd.read_parquet(root / "ws/data/processed/network_edges.parquet")
    prim = e[e.variant == "primary"]
    assert (prim.src != prim.dst).all()
    # edge weights of a primary network add up to its non-repeated within-segment transitions
    w = prim.groupby("file_id").weight.sum()
    assert (w == c.set_index("file_id").n_valid_transitions_nonself.loc[w.index]).all()


def test_null_models_and_rho(built):
    root, n = built
    summ = json.loads((root / "ws/results/core/null_run_summary.json").read_text())
    assert summ["invariant_failures"] == 0 and summ["n_files"] == n
    r = pd.read_csv(root / "ws/results/core/null_model_results.csv")
    ent = r[(r.metric == "mean_node_entropy") & (r.null == "B")]
    assert ent.invariant_equal_observed.all() and ent.z.isna().all()
    gm = pd.read_csv(root / "ws/results/core/graph_metrics.csv").set_index("file_id")
    rnm = r[(r.metric == "weighted_reciprocity_r") & (r.null == "B")].set_index("file_id").null_mean
    raw = gm.weighted_reciprocity_r
    assert np.allclose(gm.weighted_reciprocity, (raw - rnm) / (1 - rnm))


def test_null_run_resumes_from_checkpoints(built):
    root, _ = built
    before = (root / "ws/results/core/null_model_results.csv").read_bytes()
    r = run(root, "scripts/s03_null_models.py", "--n", "5")
    assert r.returncode == 0 and "skipping (resume)" in r.stdout
    assert (root / "ws/results/core/null_model_results.csv").read_bytes() == before


def test_missing_dataset_stops_with_instructions(tmp_path):
    copy_project(tmp_path)
    r = run(tmp_path, "run_core.py")
    assert r.returncode != 0 and "scripts/s00_download_data.py" in r.stdout + r.stderr
    assert not (tmp_path / "ws/results").exists()


def test_nothing_is_written_to_the_repository(built):
    root, _ = built
    top = {f.name for f in (root / "repo").iterdir()}
    assert top - {"__pycache__"} == {"src", "scripts", "configs", "run_core.py"}


def test_workspace_inside_repository_is_refused(tmp_path):
    copy_project(tmp_path)
    r = subprocess.run([sys.executable, "run_core.py", "--list"], cwd=tmp_path / "repo", capture_output=True, text=True,
                       env={**os.environ, "MAKAM_WORKSPACE": str(tmp_path / "repo" / "data")})
    assert r.returncode != 0 and "outside the repository" in r.stderr
