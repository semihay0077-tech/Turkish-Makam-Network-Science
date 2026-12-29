"""Hand-calculable unit tests for parsing, network construction, metrics, nulls and representations."""
import math
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from src.metrics import network_metrics as M
from src.networks.build import build_network
from src.null_models.nulls import (check_invariants, null_a_maslov_sneppen, null_a_outdegree,
                                   null_b_weight_shuffle)
from src.preprocessing.parser import ParsedScore, Row, classify_row
from src.preprocessing.sequence import extract_sequence
from src.representations.features import (R3_NAMES, all_representations, r1_counts, r2_counts,
                                          r3_features, region_bounds)

HDR = "Sira\tKod\tNota53\tNotaAE\tKoma53\tKomaAE\tPay\tPayda\tMs\tLNS\tBas\tSoz1\tOffset".split("\t")


def mk(tokens):
    """tokens: int koma (note, dur 1/4), 'R' rest, 'C' control (tempo), 'G<k>' zero-dur grace,
    ('n', koma, pay, payda) explicit note, 'M' malformed (code 9, zero duration)."""
    ps = ParsedScore("synthetic", "synthetic", "utf-8", 0, HDR)
    for i, t in enumerate(tokens):
        if isinstance(t, tuple):
            r = Row(i + 2, i + 1, 9, "X", str(t[1]), str(t[2]), str(t[3]), "")
        elif t == "R":
            r = Row(i + 2, i + 1, 9, "", "-1", "1", "4", "")
        elif t == "C":
            r = Row(i + 2, i + 1, 52, "", "0", "1", "8", "")
        elif t == "M":
            r = Row(i + 2, i + 1, 9, "X", "300", "0", "0", "")
        elif isinstance(t, str) and t.startswith("G"):
            r = Row(i + 2, i + 1, 8, "X", t[1:], "0", "0", "")
        else:
            r = Row(i + 2, i + 1, 9, "X", str(t), "1", "4", "")
        ps.rows.append(classify_row(r))
    return extract_sequence(ps)


def wmat(net, a, b):
    i = list(net.nodes).index(a)
    j = list(net.nodes).index(b)
    return net.W[i, j]


# ---------------- parsing / segmentation ----------------
def test_rest_breaks_chain():
    net = build_network(mk([300, "R", 310]))
    assert net.n == 2 and net.W.sum() == 0          # A -> rest -> B creates no A->B


def test_control_and_grace_do_not_break_chain():
    net = build_network(mk([300, "C", "G305", 310]))
    assert list(net.nodes) == [300, 310]             # grace (zero duration) is not a node
    assert wmat(net, 300, 310) == 1


def test_malformed_breaks_chain():
    ss = mk([300, "M", 310])
    assert ss.audit["n_malformed_rows"] == 1 and len(ss.segments) == 2
    assert build_network(ss).W.sum() == 0


def test_self_loop_removed_isolated_node_kept():
    net = build_network(mk([300, 300, 300, "R", 320]))
    assert list(net.nodes) == [300, 320] and net.W.sum() == 0
    sl = build_network(mk([300, 300, 300, "R", 320]), "selfloop")
    assert wmat(sl, 300, 300) == 2


def test_octave_resolved_nodes():
    net = build_network(mk([300, 353, 300]))
    assert list(net.nodes) == [300, 353]
    folded = build_network(mk([300, 353, 300]), "octave_folded")
    assert folded.n == 1 and folded.W.sum() == 0


def test_transition_counts():
    net = build_network(mk([1, 2, 1, 2, 3, 2]))
    assert wmat(net, 1, 2) == 2 and wmat(net, 2, 1) == 1 and wmat(net, 2, 3) == 1 and wmat(net, 3, 2) == 1
    assert net.W.sum() == 5


def test_duration_exact():
    ss = mk([("n", 300, 3, 16), ("n", 310, 1, 12)])
    assert ss.notes[0].duration == Fraction(3, 16) and ss.notes[1].duration == Fraction(1, 12)
    assert math.isclose(ss.audit["total_duration"], 3 / 16 + 1 / 12)


# ---------------- metrics on hand-calculable graphs ----------------
def W(n, edges):
    A = np.zeros((n, n), dtype=np.int64)
    for i, j, w in edges:
        A[i, j] = w
    return A


def test_single_node_undefined():
    m = M.compute_metrics(np.zeros((1, 1), dtype=int))
    assert m["n_nodes"] == 1 and math.isnan(m["density"]) and math.isnan(m["global_efficiency"])
    assert math.isnan(m["mean_node_entropy"]) and math.isnan(m["reciprocity"])


def test_two_node_one_edge():
    A = W(2, [(0, 1, 3)])
    assert M.density(A) == 0.5
    assert M.reciprocity_fraction(A) == 0.0
    assert math.isclose(M.reciprocity_gl(A), (0 - 0.5) / 0.5)      # = -1
    assert M.global_efficiency(A) == 0.5                            # (1 + 0)/2
    assert math.isclose(M.weighted_global_efficiency(A), (1 / 3) / 2)
    assert math.isclose(M.weighted_global_efficiency_inverse(A), 3 / 2)


def test_bidirectional_pair_complete_graph():
    A = W(2, [(0, 1, 2), (1, 0, 5)])
    assert M.density(A) == 1.0 and math.isnan(M.reciprocity_gl(A))   # a == 1 -> undefined
    assert math.isclose(M.weighted_reciprocity_r(A), (2 + 2) / 7)
    assert math.isclose(M.weighted_global_efficiency(A), (1 / 2 + 1 / 5) / 2)


def test_directed_path_and_cycle():
    path = W(3, [(0, 1, 1), (1, 2, 1)])
    assert math.isclose(M.global_efficiency(path), (1 + 1 + 0.5) / 6)
    cyc = W(3, [(0, 1, 1), (1, 2, 2), (2, 0, 4)])
    # d01=1,d12=2,d20=4,d02=3,d10=6,d21=5 (weighted lengths)
    exp = (1 + 1 / 2 + 1 / 4 + 1 / 3 + 1 / 6 + 1 / 5) / 6
    assert math.isclose(M.weighted_global_efficiency(cyc), exp)
    assert M.global_efficiency(cyc) == pytest.approx((1 + 1 + 1 + 0.5 + 0.5 + 0.5) / 6)


def test_disconnected_contributes_zero():
    A = W(4, [(0, 1, 1), (2, 3, 1)])
    assert math.isclose(M.global_efficiency(A), 2 / 12)


def test_weighted_asymmetric_reciprocity():
    A = W(3, [(0, 1, 4), (1, 0, 1), (1, 2, 2)])
    assert math.isclose(M.weighted_reciprocity_r(A), 2 / 7)
    r = 2 / 3
    a = 3 / 6
    assert math.isclose(M.reciprocity_gl(A), (r - a) / (1 - a))


def test_entropy_conventions():
    A = W(3, [(0, 1, 1), (0, 2, 3), (1, 0, 5)])          # k = [2, 1, 0]
    p = np.array([0.25, 0.75])
    h0 = -(p * np.log(p)).sum() / math.log(2)
    assert math.isclose(M.mean_node_entropy(A, convention="k2"), h0)
    assert math.isclose(M.mean_node_entropy(A, convention="k1zero"), h0 / 2)
    assert math.isclose(M.mean_node_entropy(A, convention="alln"), h0 / 3)
    U = W(3, [(0, 1, 2), (0, 2, 2)])
    assert math.isclose(M.mean_node_entropy(U, convention="k2"), 1.0)
    assert math.isclose(M.mean_node_entropy(U), 1.0 / 3)          # primary all-node average
    assert math.isclose(M.compute_metrics(A)["mean_node_entropy"], h0 / 3)


def test_efficiency_matches_networkx_independent():
    rng = np.random.default_rng(1)
    for _ in range(25):
        n = rng.integers(2, 12)
        A = (rng.random((n, n)) < 0.3) * rng.integers(1, 6, (n, n))
        np.fill_diagonal(A, 0)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for i, j in zip(*np.nonzero(A)):
            G.add_edge(int(i), int(j), weight=int(A[i, j]))
        for weighted, f in ((False, M.global_efficiency), (True, M.weighted_global_efficiency)):
            s = 0.0
            for i, dd in nx.all_pairs_dijkstra_path_length(G, weight="weight" if weighted else None):
                s += sum(1 / d for j, d in dd.items() if j != i)
            assert math.isclose(f(A), s / (n * (n - 1)), rel_tol=1e-12)
        if A.sum() > 0:
            rnx = nx.overall_reciprocity(G) if G.number_of_edges() else float("nan")
            assert math.isclose(M.reciprocity_fraction(A), rnx)


# ---------------- null models ----------------
@pytest.mark.parametrize("kind,f", [("A", null_a_outdegree), ("B", null_b_weight_shuffle),
                                    ("A_MS", null_a_maslov_sneppen)])
def test_null_invariants(kind, f):
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = rng.integers(3, 15)
        A = (rng.random((n, n)) < 0.35) * rng.integers(1, 9, (n, n))
        np.fill_diagonal(A, 0)
        R = f(A, rng)
        chk = check_invariants(A, R, kind)
        assert chk["all_ok"], chk


def test_null_reproducible_seed():
    A = W(5, [(0, 1, 2), (0, 2, 3), (1, 3, 1), (3, 4, 5), (4, 0, 1)])
    r1 = null_a_outdegree(A, np.random.default_rng(42))
    r2 = null_a_outdegree(A, np.random.default_rng(42))
    assert np.array_equal(r1, r2)


def test_entropy_invariant_under_nulls():
    rng = np.random.default_rng(3)
    A = (rng.random((10, 10)) < 0.4) * rng.integers(1, 9, (10, 10))
    np.fill_diagonal(A, 0)
    for f in (null_a_outdegree, null_b_weight_shuffle):
        assert math.isclose(M.mean_node_entropy(A), M.mean_node_entropy(f(A, rng)))


# ---------------- representations ----------------
def test_r1_r2_dims_and_signs():
    ss = mk([300, 300, 309, 300, 353, 300, 406])
    rep = all_representations(ss)
    assert rep["R1"].shape == (53,) and rep["R2"].shape == (106,) and rep["R3"].shape == (19,)
    d = np.array([0, 9, -9, 53, -53, 106])
    c1 = r1_counts(d)
    assert c1[0] == 4 and c1[9] == 2                              # same-note + exact octaves in bin 0
    c2, same = r2_counts(d)
    assert same == 1 and c2[9] == 1 and c2[53 + 9] == 1 and c2[0] == 2 and c2[53] == 1
    assert math.isclose(np.linalg.norm(rep["R1"]), 1) and math.isclose(np.linalg.norm(rep["R2"]), 1)


def test_zero_vector_not_normalized():
    rep = all_representations(mk([300]))
    assert rep["R1"].sum() == 0 and rep["R2"].sum() == 0


def test_region_split_deterministic():
    assert region_bounds(9) == [(0, 3), (3, 6), (6, 9)]
    assert region_bounds(10) == [(0, 3), (3, 6), (6, 10)]
    assert region_bounds(2) == [(0, 0), (0, 1), (1, 2)]


def test_r3_values():
    ss = mk([("n", 10, 1, 4), ("n", 20, 3, 4), ("n", 20, 1, 4), "R", ("n", 15, 1, 4),
             ("n", 30, 1, 2), ("n", 30, 1, 2)])
    v, flags = r3_features(ss)
    f = dict(zip(R3_NAMES, v))
    # region 1 = notes 0,1 (k 10 d .25, k 20 d .75): wmean = 17.5, wsd = sqrt(.25*56.25+.75*6.25)
    assert math.isclose(f["R3_reg1_wmean_k"], 17.5)
    assert math.isclose(f["R3_reg1_wsd_k"], math.sqrt(0.25 * 56.25 + 0.75 * 6.25))
    # region1 transitions: (0,1)=+10 ; (1,2)=0 -> asc 1/2, desc 0
    assert f["R3_reg1_frac_asc"] == 0.5 and f["R3_reg1_frac_desc"] == 0
    # region2 = notes 2,3: transitions starting at 2 crosses the rest -> excluded; (3,4)=+15
    assert f["R3_reg2_frac_asc"] == 1.0
    assert f["R3_k_first"] == 10 and f["R3_k_last"] == 30 and f["R3_range"] == 20
    assert math.isclose(f["R3_mean_abs_interval"], (10 + 0 + 15 + 0) / 4)
    x = np.arange(6) / 5
    k = np.array([10, 20, 20, 15, 30, 30])
    assert math.isclose(f["R3_slope"], np.polyfit(x, k, 1)[0])
    assert math.isclose(f["R3_total_duration"], 2.5)
    assert math.isclose(f["R3_wcentroid"], (2.5 + 15 + 5 + 3.75 + 15 + 15) / 2.5)


def test_r3_missingness_flags():
    v, flags = r3_features(mk([300]))
    assert flags.get("r3_reg1_empty") and math.isnan(v[0]) and v[2] == 0.0
    assert math.isnan(v[R3_NAMES.index("R3_slope")]) and flags.get("r3_slope_undefined")
