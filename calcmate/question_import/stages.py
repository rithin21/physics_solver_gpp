"""Splitting a multi-stage motion question into its phases.

"A car accelerates from rest at 3 m/s^2 for 5 s, then travels at that speed
for 10 s, then brakes to rest" -> three phases. Clauses are split at "then",
"after that", "finally", "before ...ing", "until it stops", ";" and a comma
before a motion verb; each phase gets its numbers and flags (constant speed,
ends at rest). Totals stated in the question ("in the first 10 s") become
t_total / s_total.
"""

from __future__ import annotations

import re

from calcmate.question_import.assignment import DECEL

SPLIT = re.compile(r"\b(?:and\s+)?(?:then|after that|after which|and finally|finally|before \w+ing|"
                   r"until (?:it|he|she) (?:stops|comes to rest))\b|;|,\s*(?=(?:and\s+)?(?:it\s+)?(?:travels|moves|"
                   r"continues|coasts|cruises|maintains|keeps|decelerates|brakes|slows|runs|rides|goes)\b)", re.I)
ACCEL_WORD = re.compile(r"accelerat|decelerat|brak|slows?|speeds? up", re.I)
QUESTION = re.compile(r"(?:^|[.?!]\s+)((?:what|how|find|calculate|determine|compute)[^?]*\??)\s*$", re.I)
CONSTANT = re.compile(r"constant (?:speed|velocity)|maintains|cruis|coasts?|at (?:that|this|the same|the resulting|the "
                      r"attained|the reached|its) (?:speed|velocity)|steady|speed it (?:reached|attained|gained)|"
                      r"uniform (?:speed|velocity)|continues at", re.I)
STOPS = re.compile(r"\bstops?\b|to rest|to a stop|to a halt|\bhalts?\b", re.I)
TOTAL = re.compile(r"total|in all|altogether|first\s*$|whole|until\s*$|entire", re.I)


def phase_problem(text: str, found: list[dict]):
    """-> (phases, totals {sym: (value, unit)}) or None if not multi-stage."""
    q = QUESTION.search(text)
    body_end = q.start(1) if q else len(text)
    cuts = [m.start() for m in SPLIT.finditer(text, 0, body_end)]
    if not cuts:
        return None
    bounds = [0, *cuts, body_end]
    phases, totals = [], {}
    for lo, hi in zip(bounds, bounds[1:]):
        clause = text[lo:hi]
        phase: dict = {}
        if CONSTANT.search(clause):
            phase["constant"] = True
        if STOPS.search(clause) and not phase.get("constant"):
            phase["stops"] = True
        for m in found:
            if not lo <= m["span"][0] < hi:
                continue
            if TOTAL.search(m["before"][-25:]):
                totals["t_total" if m["cls"] == "time" else "s_total"] = (m["value"], m["unit"])
                continue
            sym = {"time": "t", "length": "s", "accel": "a"}.get(m["cls"])
            if m["cls"] == "speed":
                sym = "v" if (phase.get("constant") or re.search(r"\b(to|reach\w*|attain\w*)\W+(?:\w+\W+){0,3}$",
                                                                  m["before"])) else "u"
            if sym is None or sym in phase:
                continue
            value = m["value"]
            if sym == "a" and value > 0 and (DECEL.search(clause) or phase.get("stops")):
                value = -value
            phase[sym] = (value, m["unit"])
        speeds = [m for m in found if lo <= m["span"][0] < hi and m["cls"] == "speed"]
        if (speeds and "a" not in phase and not phase.get("stops") and not ACCEL_WORD.search(clause)
                and "from rest" not in clause.lower()):
            phase["constant"] = True  # "then travels at 30 m/s for 5 s"
            if "u" in phase and "v" not in phase:
                phase["v"] = phase.pop("u")
        if set(phase) <= {"stops"} and phase and phases:  # "... until it stops": ends the previous stage
            if not phases[-1].get("constant"):
                phases[-1]["stops"] = True
            continue
        if phase:
            phases.append(phase)
    for m in found:  # totals stated in the question ("in the first 10 s", "a total of 200 m")
        if m["span"][0] >= body_end and m["cls"] in ("time", "length"):
            totals.setdefault("t_total" if m["cls"] == "time" else "s_total", (m["value"], m["unit"]))
    return (phases, totals) if len(phases) >= 2 else None
