"""Unit tests of the statistical helpers and of the WL documents, on constructed data."""
import math

import numpy as np
import pandas as pd
from scipy import stats

from src.embeddings.graph2vec import wl_document
from src.statistics import inference as I


def test_holm_hand_example_and_nan():
    # sorted p: .01*3=.03, .02*2=.04, .04*1=.04
    out = I.holm([0.04, 0.01, np.nan, 0.02])
    assert np.allclose(out[[0, 1, 3]], [0.04, 0.03, 0.04]) and np.isnan(out[2])


def test_kruskal_epsilon_squared():
    df = pd.DataFrame({"y": [1, 2, 3, 4, 5, 6], "g": list("aaabbb")})
    r = I.kruskal(df, "y", "g")
    # rank sums 6 and 15: H = 12/(6*7) * (36/3 + 225/3) - 3*7 = 27/7
    assert math.isclose(r["H"], 27 / 7) and math.isclose(r["epsilon2"], 27 / 35) and r["n"] == 6


def test_kruskal_single_group_is_undefined():
    r = I.kruskal(pd.DataFrame({"y": [1, 2], "g": ["a", "a"]}), "y", "g")
    assert math.isnan(r["p"])


def test_cliffs_delta_direction_and_ties():
    assert I.cliffs_delta(np.array([4, 5]), np.array([1, 2])) == 1
    assert I.cliffs_delta(np.array([1, 2]), np.array([4, 5])) == -1
    assert I.cliffs_delta(np.array([1, 1]), np.array([1, 1])) == 0
    x, y = np.array([1, 3, 3, 7]), np.array([2, 3, 5])
    brute = np.mean([np.sign(a - b) for a in x for b in y])
    assert math.isclose(I.cliffs_delta(x, y), brute) and math.isclose(I._fast_delta(x, y), brute)


def test_pairwise_mwu_matches_scipy_and_is_seeded():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20), rng.normal(0, 1, 20)],
                       "g": np.repeat(list("abc"), 20)})
    a, b = (I.pairwise_mwu(df, "y", "g", n_boot=50, seed=1) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    ref = stats.mannwhitneyu(df.y[df.g == "a"], df.y[df.g == "b"], alternative="two-sided").pvalue
    assert len(a) == 3 and math.isclose(a.p[0], ref) and (a.p_holm >= a.p).all()


def test_stratified_permutation():
    df = pd.DataFrame({"y": [5, 6, 7, 1, 2, 3, 15, 16, 17, 11, 12, 13, 99], "g": list("aaabbbaaabbba"),
                       "s": ["x"] * 6 + ["y"] * 6 + ["z"]})
    r = I.stratified_perm_diff(df, "y", "g", "a", "b", "s", n_perm=500, seed=1)
    assert r["n_strata"] == 2 and math.isclose(r["weighted_mean_diff"], 4) and r["p_perm"] < 0.05
    assert I.stratified_perm_diff(df[df.s == "z"], "y", "g", "a", "b", "s", 10) == {"n_strata": 0}


def test_model_families():
    assert I.model_family("n_nodes") == "negbin" and I.model_family("density") == "fractional_logit"
    assert I.model_family("mean_node_entropy") == "fractional_logit"
    assert I.model_family("weighted_reciprocity") == "ols_hc3"


def test_interaction_test_is_full_rank_with_empty_cells():
    rng = np.random.default_rng(2)
    cells = [("f1", "m1"), ("f1", "m2"), ("f2", "m1"), ("f2", "m3"), ("f3", "m2"), ("f3", "m3")]
    d = pd.DataFrame([(f, m) for f, m in cells for _ in range(8)], columns=["f", "m"])
    d["log_n"] = rng.normal(5, 1, len(d))
    noise = rng.normal(0, 0.1, len(d))
    d["none"] = noise + 0.1 * d.log_n
    d["inter"] = d.none + 3.0 * ((d.f == "f1") & (d.m == "m1"))
    r = I.interaction_nested_test(d, "inter", "f", "m")
    assert r["cell_model_full_rank"] and r["interaction_df"] == 1 and r["interaction_F_p"] < 1e-6
    assert I.interaction_nested_test(d, "none", "f", "m")["interaction_F"] < r["interaction_F"]


def test_wl_document_ignores_direction_and_weight():
    a = wl_document([1, 2, 3], [(1, 2, 5), (2, 3, 1)], iterations=2)
    b = wl_document([1, 2, 3], [(2, 1, 1), (3, 2, 9)], iterations=2)
    assert a == b and len(a) == 9 and a[:3] == ["1", "2", "1"]
    assert wl_document([10, 63], [], 0, directed_pitch=True) == ["10", "10"]      # Koma53 mod 53
