"""Musical representations R1, R2, R3 and labelled robustness variants.

Notation: k_t absolute Koma53 of sounded note t; within-segment consecutive pairs only;
Delta_t = k_{t+1} - k_t; b_t = |Delta_t| mod 53.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from src.preprocessing.sequence import ScoreSequence

NAN = float("nan")
R1_NAMES = [f"R1_b{b:02d}" for b in range(53)]
R2_NAMES = [f"R2_up_b{b:02d}" for b in range(53)] + [f"R2_down_b{b:02d}" for b in range(53)]
R3_REGIONAL = ["wmean_k", "wsd_k", "frac_asc", "frac_desc"]
R3_NAMES = [f"R3_reg{r + 1}_{f}" for r in range(3) for f in R3_REGIONAL] + [
    "R3_k_first", "R3_k_last", "R3_range", "R3_mean_abs_interval", "R3_slope",
    "R3_total_duration", "R3_wcentroid"]
assert len(R3_NAMES) == 19
UNFOLD_MAX = 106  # two octaves


def _l2(v: np.ndarray) -> np.ndarray:
    s = float(np.sqrt((v.astype(float) ** 2).sum()))
    return v / s if s > 0 else v.astype(float)


def interval_deltas(ss: ScoreSequence) -> np.ndarray:
    return np.array([s[i + 1].koma - s[i].koma for s in ss.segments for i in range(len(s) - 1)], dtype=np.int64)


def r1_counts(deltas: np.ndarray) -> np.ndarray:
    v = np.zeros(53, dtype=np.int64)
    for d in deltas:
        v[abs(int(d)) % 53] += 1
    return v


def r2_counts(deltas: np.ndarray) -> Tuple[np.ndarray, int]:
    v = np.zeros(106, dtype=np.int64)
    same = 0
    for d in deltas:
        d = int(d)
        if d > 0:
            v[d % 53] += 1
        elif d < 0:
            v[53 + (-d) % 53] += 1
        else:
            same += 1
    return v, same


def region_bounds(N: int) -> List[Tuple[int, int]]:
    """Deterministic contiguous thirds: region r = [floor(r*N/3), floor((r+1)*N/3))."""
    b = [(r * N) // 3 for r in range(4)]
    return [(b[r], b[r + 1]) for r in range(3)]


def r3_features(ss: ScoreSequence, relative: bool = False) -> Tuple[np.ndarray, Dict[str, int]]:
    """19-dim automated seyir/contour descriptors.  `relative=True` subtracts k_first from
    every pitch (pitch-location features become transposition-relative)."""
    notes = ss.notes
    N = len(notes)
    flags: Dict[str, int] = {}
    out = np.full(19, np.nan)
    if N == 0:
        flags["r3_empty"] = 1
        return out, flags
    k = np.array([e.koma for e in notes], dtype=float)
    d = np.array([float(e.duration) for e in notes], dtype=float)
    if relative:
        k = k - k[0]
    # segment id of each note, to define within-segment transitions
    seg = np.concatenate([np.full(len(s), i) for i, s in enumerate(ss.segments)])
    trans_ok = seg[:-1] == seg[1:]                     # pair (t, t+1) is within one segment
    delta = k[1:] - k[:-1]
    col = 0
    for r, (a, b) in enumerate(region_bounds(N)):
        if b > a:
            kk, dd = k[a:b], d[a:b]
            sw = dd.sum()
            if sw > 0:
                mu = float((dd * kk).sum() / sw)
                out[col] = mu
                out[col + 1] = float(math.sqrt((dd * (kk - mu) ** 2).sum() / sw))
            else:
                flags[f"r3_reg{r + 1}_zero_duration"] = 1
        else:
            flags[f"r3_reg{r + 1}_empty"] = 1
        # transitions whose first event lies in region r (t in [a, b), t+1 <= N-1)
        idx = np.arange(a, min(b, N - 1))
        idx = idx[trans_ok[idx]] if len(idx) else idx
        if len(idx) > 0:
            out[col + 2] = float((delta[idx] > 0).mean())
            out[col + 3] = float((delta[idx] < 0).mean())
        else:
            out[col + 2] = 0.0
            out[col + 3] = 0.0
            flags[f"r3_reg{r + 1}_no_transitions"] = 1
        col += 4
    out[12] = k[0]
    out[13] = k[-1]
    out[14] = k.max() - k.min()
    wd = delta[trans_ok]
    out[15] = float(np.abs(wd).mean()) if len(wd) else NAN
    if len(wd) == 0:
        flags["r3_no_valid_pairs"] = 1
    if N >= 2:
        x = np.arange(N) / (N - 1)
        xc = x - x.mean()
        out[16] = float((xc * (k - k.mean())).sum() / (xc ** 2).sum())
    else:
        flags["r3_slope_undefined"] = 1
    out[17] = d.sum()
    out[18] = float((d * k).sum() / d.sum()) if d.sum() > 0 else NAN
    return out, flags


def unfolded_signed_hist(deltas: np.ndarray) -> np.ndarray:
    """Robustness: signed interval histogram over [-106, 106] (edge bins absorb larger leaps)."""
    v = np.zeros(2 * UNFOLD_MAX + 1, dtype=np.int64)
    for dd in np.clip(deltas, -UNFOLD_MAX, UNFOLD_MAX):
        v[int(dd) + UNFOLD_MAX] += 1
    return v


def unfolded_abs_hist(deltas: np.ndarray) -> np.ndarray:
    v = np.zeros(UNFOLD_MAX + 1, dtype=np.int64)
    for dd in np.clip(np.abs(deltas), 0, UNFOLD_MAX):
        v[int(dd)] += 1
    return v


def all_representations(ss: ScoreSequence) -> Dict[str, object]:
    deltas = interval_deltas(ss)
    r1c = r1_counts(deltas)
    r2c, same = r2_counts(deltas)
    r3, flags = r3_features(ss)
    r3rel, _ = r3_features(ss, relative=True)
    return {
        "R1": _l2(r1c), "R1_counts": r1c, "R2": _l2(r2c), "R2_counts": r2c, "R2_same_note": same,
        "R3": r3, "R3_flags": flags, "R3rel": r3rel,
        "U_signed": _l2(unfolded_signed_hist(deltas)), "U_abs": _l2(unfolded_abs_hist(deltas)),
        "n_pairs": len(deltas), "n_same": int((deltas == 0).sum()),
        "n_exact_octave_nonzero": int(((deltas != 0) & (deltas % 53 == 0)).sum()),
        "n_octave_spanning": int((np.abs(deltas) >= 53).sum()),
    }
