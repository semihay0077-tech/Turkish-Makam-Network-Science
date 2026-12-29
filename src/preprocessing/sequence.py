"""Event-sequence extraction: turns parsed rows into uninterrupted melodic segments.

Rules (see docs/methodology.md):
* NOTE rows are appended to the current segment.
* REST, SEGMENT_BOUNDARY and MALFORMED rows close the current segment (flush).
* CONTROL and GRACE_ZERO rows are skipped without breaking the chain.
* The score boundary closes the last segment.
* SymbTr TXT scores are monophonic (single melodic line, no voice column), so no
  voice separation is required; explicit phrase-boundary code 53 is absent in v3.0, so
  no phrase segmentation is applied (no phrase boundaries are invented).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import List

from .parser import ParsedScore


@dataclass
class NoteEvent:
    koma: int
    nota53: str
    duration: Fraction
    line_no: int
    code: int


@dataclass
class ScoreSequence:
    file_id: str
    segments: List[List[NoteEvent]] = field(default_factory=list)
    audit: dict = field(default_factory=dict)

    @property
    def notes(self) -> List[NoteEvent]:
        return [e for s in self.segments for e in s]


def extract_sequence(ps: ParsedScore, grace_policy: str = "skip") -> ScoreSequence:
    """grace_policy: 'skip' (primary) or 'include' (sensitivity: zero-duration grace
    notes become sounded events with duration 0 - used for network sensitivity only)."""
    segs: List[List[NoteEvent]] = []
    cur: List[NoteEvent] = []
    a = {"n_rows": len(ps.rows), "n_note_rows": 0, "n_rest_rows": 0, "n_control_rows": 0,
         "n_grace_zero_rows": 0, "n_malformed_rows": 0, "n_boundary_rows": 0,
         "n_chain_breaks": 0, "n_transitions_prevented": 0, "sira_monotonic": True}
    last_sira = None
    pending_break = False   # a break occurred since the last note
    for r in ps.rows:
        if r.sira is not None:
            if last_sira is not None and r.sira <= last_sira:
                a["sira_monotonic"] = False
            last_sira = r.sira
        c = r.row_class
        if c == "GRACE_ZERO" and grace_policy == "include" and r.koma53 and r.koma53 > 0:
            a["n_grace_zero_rows"] += 1
            if pending_break and cur:
                segs.append(cur)
                cur = []
            pending_break = False
            cur.append(NoteEvent(r.koma53, r.nota53, Fraction(0), r.line_no, r.code))
            continue
        if c == "NOTE":
            a["n_note_rows"] += 1
            if pending_break and cur:
                segs.append(cur)
                cur = []
                a["n_transitions_prevented"] += 1
            elif pending_break and not cur and segs:
                a["n_transitions_prevented"] += 1
            pending_break = False
            cur.append(NoteEvent(r.koma53, r.nota53, r.duration, r.line_no, r.code))
        elif c in ("REST", "SEGMENT_BOUNDARY", "MALFORMED"):
            key = {"REST": "n_rest_rows", "SEGMENT_BOUNDARY": "n_boundary_rows",
                   "MALFORMED": "n_malformed_rows"}[c]
            a[key] += 1
            if not pending_break:
                a["n_chain_breaks"] += 1
            pending_break = True
        elif c == "CONTROL":
            a["n_control_rows"] += 1
        elif c == "GRACE_ZERO":
            a["n_grace_zero_rows"] += 1
        else:  # pragma: no cover
            raise ValueError(f"unknown row class {c}")
    if cur:
        segs.append(cur)
    ss = ScoreSequence(ps.file_id, segs, a)
    notes = ss.notes
    a["n_notes"] = len(notes)
    a["n_segments"] = len(segs)
    pairs = [(s[i].koma, s[i + 1].koma) for s in segs for i in range(len(s) - 1)]
    a["n_adjacent_pairs"] = len(pairs)
    a["n_repeated_note_pairs"] = sum(1 for x, y in pairs if x == y)
    a["n_octave_multiple_nonzero_pairs"] = sum(1 for x, y in pairs if x != y and (y - x) % 53 == 0)
    a["n_octave_spanning_pairs"] = sum(1 for x, y in pairs if abs(y - x) >= 53)
    a["total_duration"] = float(sum((e.duration for e in notes), Fraction(0)))
    return ss


def adjacent_pairs(ss: ScoreSequence):
    """Within-segment consecutive (k_t, k_{t+1}) pairs, including same-note pairs."""
    return [(s[i].koma, s[i + 1].koma) for s in ss.segments for i in range(len(s) - 1)]
