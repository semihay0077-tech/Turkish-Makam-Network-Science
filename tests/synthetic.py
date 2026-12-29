"""Artificial scores for tests and for the smoke run.

Every score is a seeded random walk over an invented pitch set.  Nothing is taken from SymbTr:
only the public column layout, the event codes and the file-name convention are imitated, and the
makam and form names are used purely as labels.  Results computed from these files have no
musical meaning.
"""
import zipfile
from pathlib import Path

import numpy as np

HEADER = "Sira\tKod\tNota53\tNotaAE\tKoma53\tKomaAE\tPay\tPayda\tMs\tLNS\tBas\tSoz1\tOffset"
FORMS = ["sarki", "turku", "sazsemaisi", "kupe", "pesrev", "aranagme", "beste", "ilahi", "agirsemai",
         "yuruksemai", "fantezi"]
MAKAMS = ["hicaz", "rast", "nihavent", "ussak", "segah", "saba", "huzzam"] + [f"testmakam{i:02d}" for i in range(13)]


def score_text(rng, n_notes, start, steps, extras=True):
    """One score as text: a random walk with occasional rests, controls and ornament rows."""
    rows, k = ["1\t51\t\t\t0\t0\t4\t4\t0\t0\t0\t\t0"], start

    def add(code, name, koma, pay, payda):
        rows.append(f"{len(rows) + 1}\t{code}\t{name}\t{name}\t{koma}\t{koma}\t{pay}\t{payda}\t0\t0\t0\t\t0")

    for i in range(n_notes):
        if extras and rng.random() < 0.03:
            add(9, "", -1, 1, 4)                        # rest
        if extras and rng.random() < 0.02:
            add(8, f"P{k + 4}", k + 4, 0, 0)            # grace note without duration
        add(9, f"P{k}", k, int(rng.integers(1, 4)), int(rng.choice([4, 8, 16])))
        step = int(rng.choice(steps)) * (1 if rng.random() < 0.5 else -1)
        if abs(k + step - start) <= 45:
            k += step
    if extras and rng.random() < 0.1:
        add(9, f"P{k}", k, 0, 0)                        # malformed: note without duration
    return HEADER + "\n" + "\n".join(rows) + "\n"


def small_plan(n=60):
    return [(MAKAMS[i % 4], FORMS[i % 3]) for i in range(n)]


def full_plan():
    """Group sizes that let every stage run (11 forms with n >= 30, 20 makams, crossed cells)."""
    plan = [(m, "sarki") for m in MAKAMS for _ in range(6)]
    for j, f in enumerate(FORMS[1:]):
        plan += [(MAKAMS[i % 4], f) for i in range(20)] + [(MAKAMS[4 + (i + 10 * j) % 16], f) for i in range(10)]
    return plan + [("rast", "taksim"), ("hicaz", "taksim")] + [("rast", "seyir")] * 4


def write_corpus(root: Path, plan, seed=0, n_composers=40) -> int:
    """Write the scores and a matching data/raw/txt_v3.zip under a project root."""
    raw = Path(root) / "data" / "raw"
    txt = raw / "txt_v3" / "txt_v3"
    txt.mkdir(parents=True)
    for i, (makam, form) in enumerate(plan):
        rng = np.random.default_rng([seed, i])
        mi = (MAKAMS.index(makam) if makam in MAKAMS else 0)
        fi = (FORMS.index(form) if form in FORMS else 0)
        steps = [0, 4 + mi % 3, 9, 5 + mi % 5, 13 + mi % 4, 53]
        text = score_text(rng, int(rng.integers(40, 80)) + 12 * fi, 280 + 3 * mi, steps)
        name = f"{makam}--{form}--testusul{i % 5}--synthetic_{i:04d}--composer_{int(rng.integers(n_composers)):02d}.txt"
        (txt / name).write_text(text, encoding="utf-8")
    with zipfile.ZipFile(raw / "txt_v3.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(txt.glob("*.txt")):
            z.write(f, f"txt_v3/{f.name}")
    return len(plan)
