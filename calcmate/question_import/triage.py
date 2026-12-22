"""Why a sub-question was not converted: the failure buckets behind
"no assignment reproduced the answer".

``diagnose`` re-runs the assignment search, but records every reading that
solved (not only exact matches), then names the most telling bucket:

  nothing solvable     no reading reached the target at all -> a missing
                       relation/target in the graph, or the numbers were read
                       as the wrong quantities
  compound duration    "13 h 4 min 58 s" is several mentions, not one time
  g = 10               the answer used g = 10 m/s^2 (or 9.81) without saying so
  sign only            the answer is the magnitude of what the solver found
  unit factor          off by 60 / 3.6 / 100 / 1000 ...: a unit read wrong
  close (2.5-10%)      rounding or slightly different data in the answer
  far                  solvable, but no reading comes near: a wrong reading,
                       an unsupported situation, or a wrong dataset answer

Only for building the dataset - nothing here is used by the app.
"""

from __future__ import annotations

import re

from calcmate.question_import.assignment import TARGETS, families_for
from calcmate.question_import.converter import NO_MATCH, Question, _ranked_assignments, convert_row, screen
from calcmate.question_import.solving import reference_solver

MAX_ATTEMPTS = 250
COMPOUND_DURATION = re.compile(r"\d+\s*(?:h|hrs?|hours?)\s*,?\s*\d+\s*(?:min|minutes?)|\d+\s*(?:min|minutes?)\s*,?\s*"
                               r"\d+\s*(?:s|secs?|seconds?)\b", re.I)
UNIT_FACTORS = (60.0, 3600.0, 3.6, 100.0, 1000.0, 1609.344 / 1000, 2.0)


def _ratio(got: float, expected: float) -> float:
    return abs(got - expected) / max(abs(expected), 1e-9)


def _readings(q: Question) -> list[dict]:
    """Every (family, reading, target) the solver could solve, with its value."""
    solver = reference_solver()
    out = []
    for family in families_for(q.row.get("subtopic"), q.text):
        targets = TARGETS[family].get(q.answer_cls, [])
        attempts = 0
        for _, choice in _ranked_assignments(q.found, family):
            for target in targets:
                if any(c[1][0] == target for c in choice):
                    continue
                attempts += 1
                if attempts > MAX_ATTEMPTS:
                    break
                givens = {c[1][0]: (q.found[i]["value"] * c[1][1], q.found[i]["unit"])
                          for i, c in enumerate(choice) if c[1][0]}
                solved = solver.solve(q.text, givens, target)
                if solved is None:
                    continue
                reading = {"family": family, "target": target, "givens": givens, "value": solved.value,
                           "expected": q.expected_si(target), "fired": solved.fired}
                if "g" not in givens and any("free_fall" in f or "projectile" in f for f in solved.fired):
                    with_g = solver.solve(q.text, {**givens, "g": (10.0, "m/s^2")}, target)
                    reading["value_g10"] = with_g.value if with_g else None
                out.append(reading)
            if attempts > MAX_ATTEMPTS:
                break
    return out


def diagnose(row: dict) -> dict | None:
    """None if the row converts; else {"bucket": ..., "detail": ...}."""
    result = convert_row(row)
    if result.get("status") != NO_MATCH["status"]:
        return None
    q = screen(row)
    if isinstance(q, dict):
        return None
    compound = bool(COMPOUND_DURATION.search(q.text))
    readings = _readings(q)
    if not readings:
        bucket = "compound duration" if compound else "nothing solvable"
        return {"bucket": bucket, "detail": f"{len(q.found)} quantities, answer class {q.answer_cls}"}
    best = min(readings, key=lambda r: _ratio(r["value"], r["expected"]))
    best_ratio = _ratio(best["value"], best["expected"])
    detail = {"target": best["target"], "family": best["family"], "got": round(best["value"], 6),
              "expected": round(best["expected"], 6), "off": round(best_ratio, 4)}
    if compound:
        return {"bucket": "compound duration", "detail": detail}
    if any(r.get("value_g10") is not None and _ratio(r["value_g10"], r["expected"]) <= 0.005 for r in readings):
        return {"bucket": "g = 10", "detail": detail}
    if any(_ratio(-r["value"], r["expected"]) <= 0.025 for r in readings):
        return {"bucket": "sign only", "detail": detail}
    for r in readings:
        for f in UNIT_FACTORS:
            if _ratio(r["value"] * f, r["expected"]) <= 0.01 or _ratio(r["value"] / f, r["expected"]) <= 0.01:
                return {"bucket": "unit factor", "detail": {**detail, "factor": f}}
    if best_ratio <= 0.10:
        return {"bucket": "close (2.5-10%)", "detail": detail}
    return {"bucket": "far", "detail": detail}
