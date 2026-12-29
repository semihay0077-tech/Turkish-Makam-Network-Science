"""Regression tests against values generated locally by scripts/s00_golden_audit.py.

The values come from this implementation and from the user's own copy of SymbTr; they are not
distributed.  The tests detect unintended changes in behaviour; they are self-consistency checks."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src.metrics.network_metrics import compute_metrics
from src.networks.build import build_network
from src.preprocessing.parser import parse_file
from src.preprocessing.sequence import extract_sequence
from src.representations.features import all_representations
from src.utils.common import load_config, p

G = p("tests/golden")
EXP = json.loads((G / "golden_expected.json").read_text(encoding="utf-8")) if (G / "golden_expected.json").exists() else {}
TXT = p(load_config()["dataset"]["txt_dir"])
pytestmark = [pytest.mark.dataset, pytest.mark.skipif(
    not EXP or not TXT.exists(), reason="needs SymbTr and locally generated golden files (python run_core.py s00 s01)")]


@pytest.mark.parametrize("fid", sorted(EXP))
def test_golden_regression(fid):
    e = EXP[fid]
    ss = extract_sequence(parse_file(TXT / f"{fid}.txt"))
    net = build_network(ss)
    assert net.nodes.tolist() == e["nodes"]
    assert sorted(map(tuple, net.edges())) == sorted(map(tuple, e["edges"]))
    m = compute_metrics(net.W)
    for k, v in e["metrics"].items():
        assert (v is None and math.isnan(m[k])) or math.isclose(m[k], v, rel_tol=1e-12, abs_tol=1e-15), k
    rep = all_representations(ss)
    assert rep["R1_counts"].tolist() == e["R1_counts"] and rep["R2_counts"].tolist() == e["R2_counts"]


@pytest.mark.parametrize("fid", sorted(EXP))
def test_golden_record_consistency(fid):
    """Transitions listed in the human-readable record reproduce the network edge weights and
    no transition is listed after a BREAK."""
    rec = pd.read_csv(G / "records" / f"{fid}.csv", encoding="utf-8-sig", dtype=str).fillna("")
    cnt = {}
    for t in rec.transition_created:
        if "->" in t:
            a, b = t.split(" ")[0].split("->")
            if a != b:
                cnt[(int(a), int(b))] = cnt.get((int(a), int(b)), 0) + 1
    assert cnt == {(s, d): w for s, d, w in EXP[fid]["edges"]}
    # rests never carry a pitch identity
    assert (rec.loc[rec.row_class == "REST", "pitch_identity_koma53"] == "").all()
