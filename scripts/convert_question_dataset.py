"""Convert the free-text kinematics question dataset into schema-v2 cases.

Run:
    python -m scripts.convert_question_dataset                       # defaults below
    python -m scripts.convert_question_dataset --src X.json --out-dir DIR --limit 50

No LLM. For every question with a single numeric answer:
  1. parse the quantities stated in the text (number + unit) and the answer's unit;
  2. propose symbol assignments (u/v/s/..., u0/theta/x/..., omega/alpha/...),
     ranked by cue words around each number ("initial", "reaches", "height of");
  3. solve each with the app's OWN deterministic machinery (ConstraintResolver
     + ForwardChainingSolver, or the calculus engine for a function of time);
  4. keep the case only if the solver reproduces the dataset's answer, and
     only if every best-ranked matching assignment agrees on the recipe
     (otherwise it is ambiguous and skipped).
The exported reasoning_program is the solver's own dependency chain, and
final_answer is the solver's value (converted to the answer's unit), so
`python -m scripts.replay_validate <out>/cases_v2.jsonl` re-derives every case.

Writes <out-dir>/cases_v2.jsonl, splits.json (stratified 70/10/20 by recipe,
question groups kept together) and report.json (skip reasons).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

DEFAULT_SRC = Path(r"g:\My Drive\sem4\gpp\dataset_viewers\final_dataset\kinematics_final.json")
DEFAULT_OUT = Path(r"g:\My Drive\sem4\gpp\gpp_dversion\dataset_export")
MAX_ATTEMPTS = 250   # per family
REL_TOL = 0.025      # g = 9.8 vs an implied 10 alone differs by 2.04%

# ---------------------------------------------------------------- text + units

def normalize_text(text: str) -> str:
    t = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    t = re.sub(r"\\(?:mathrm|text|rm|mathit)\{([^}]*)\}", r"\1", t)
    t = t.replace("$", "").replace("\\,", " ").replace("\\;", " ").replace("\\ ", " ")
    t = re.sub(r"\^\s*\{?\\circ\}?|\\circ|°|º", " deg", t)
    t = re.sub(r"\s*\\times\s*10\^\{?(-?\d+)\}?", r"e\1", t)
    t = re.sub(r"\s*[×x]\s*10\^\{?(-?\d+)\}?", r"e\1", t)
    t = re.sub(r"(\d)\s+e(-?\d+)\b", r"\1e\2", t)
    t = t.replace("²", "^2").replace("³", "^3").replace("\\cdot", "*")
    t = re.sub(r"\s*/\s*", "/", t)              # "rad / s" -> "rad/s"
    t = re.sub(r"\^\{(\d)\}", r"^\1", t)
    return re.sub(r"[ \t]+", " ", t)


# (regex, canonical unit, class). Longest / most specific first.
UNITS = [
    (r"rad/s\^?2|rad/s\*\*2|rad\s*s\^-2", "rad/s^2", "angacc"),
    (r"m/s\^?2|m/s\*\*2|m\s*s\^-2|meters? per second squared|metres? per second squared", "m/s^2", "accel"),
    (r"km/h(?:r|our)?|kmph|kilometers? per hour|kilometres? per hour", "km/h", "speed"),
    (r"km/s", "km/s", "speed"),
    (r"cm/s", "cm/s", "speed"),
    (r"m/min", "m/min", "speed"),
    (r"mph|miles per hour", "mph", "speed"),
    (r"m/s|meters? per second|metres? per second|ms\^-1", "m/s", "speed"),
    (r"rad/s|radians? per second", "rad/s", "angvel"),
    (r"rev/s|rps|revolutions? per second", "rev/s", "angvel"),
    (r"rev/min|rpm|revolutions? per minute", "rpm", "angvel"),
    (r"hz|hertz", "Hz", "freq"),
    (r"rev(?:olution)?s?", "rev", "angle"),
    (r"rad(?:ians?)?", "rad", "angle"),
    (r"deg(?:rees?)?", "deg", "angle"),
    (r"km|kilomet(?:er|re)s?", "km", "length"),
    (r"cm|centimet(?:er|re)s?", "cm", "length"),
    (r"mm|millimet(?:er|re)s?", "mm", "length"),
    (r"m|met(?:er|re)s?", "m", "length"),
    (r"s|secs?|seconds?", "s", "time"),
    (r"min(?:ute)?s?", "min", "time"),
    (r"h|hrs?|hours?", "h", "time"),
]
NUMBER = r"(?<![\w.^])(-?\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?)"
MENTION = re.compile(NUMBER + r"\s*(" + "|".join(f"(?:{u})" for u, _, _ in UNITS) + r")(?![\w^/])", re.I)
UNIT_LOOKUP = [(re.compile(rf"^(?:{u})$", re.I), canon, cls) for u, canon, cls in UNITS]
EXPLICIT = {"t1": "t1", "t2": "t2", "u": "u", "v": "v", "a": "a", "t": "t", "s": "s", "g": "g", "h": "h", "r": "radius",
            "x": "x", "d": "distance", "ω": "omega", "omega": "omega", "α": "alpha", "alpha": "alpha", "θ": "theta"}


def classify_unit(unit: str) -> tuple[str, str] | None:
    u = normalize_text(unit or "").strip().lower().replace(" ", "")
    for pattern, canon, cls in UNIT_LOOKUP:
        if pattern.match(u):
            return canon, cls
    return None


NTH = re.compile(r"\b(\d+)\s*(?:st|nd|rd|th)\s+second", re.I)
FROM_ZERO = re.compile(r"\bfrom\s+0\s+to\s+[\d.]+\s*(m/s|km/h|mph|rad/s|rpm)", re.I)
ZERO_SYMBOL = re.compile(r"\b([uv])\s*=\s*0(?![\d.])(?!\s*(?:m|s|km)\b)")


def mentions(text: str) -> list[dict]:
    out = []
    for m in FROM_ZERO.finditer(text):  # "from 0 to 20 m/s": an initial speed of 0
        unit = classify_unit(m.group(1))
        if unit:
            out.append({"value": 0.0, "unit": unit[0], "cls": unit[1], "before": "initial ", "explicit": "u",
                        "span": m.span()})
    for m in ZERO_SYMBOL.finditer(text):  # "u = 0", "v = 0" (no unit written)
        sym = EXPLICIT.get(m.group(1).lower())
        if sym:
            out.append({"value": 0.0, "unit": {"u": "m/s", "v": "m/s", "a": "m/s^2"}.get(sym, ""), "cls": "speed",
                        "before": "", "explicit": sym, "span": m.span()})
    for m in NTH.finditer(text):  # "the 4th second" = the interval [3 s, 4 s]
        n = float(m.group(1))
        out.append({"value": n - 1, "unit": "s", "cls": "time", "before": "", "explicit": "t1", "span": m.span()})
        out.append({"value": n, "unit": "s", "cls": "time", "before": "", "explicit": "t2", "span": m.span()})
    for m in MENTION.finditer(text):
        unit = m.group(2)
        found = classify_unit(unit)
        if found is None:
            continue
        canon, cls = found
        value = float(m.group(1).replace(",", ""))
        before = text[max(0, m.start() - 45):m.start()].lower()
        explicit = re.search(r"\b([uvatsghrxdωαθ]|omega|alpha)\s*(?:\(\w*\))?\s*=\s*$", before)
        out.append({"value": value, "unit": canon, "cls": cls, "before": before,
                    "explicit": EXPLICIT.get(explicit.group(1)) if explicit else None, "span": m.span()})
    return out


# ---------------------------------------------------------------- symbol candidates

FAMILIES = {
    "suvat": {"speed": ["u", "v", "speed", "avg_v"], "length": ["s", "distance", "h"], "time": ["t", "time"],
              "accel": ["a", "g"]},
    "projectile": {"speed": ["u0", "ux", "u", "v"], "length": ["x", "h", "s"], "time": ["t"],
                   "accel": ["g", "a"], "angle": ["theta"]},
    "circular": {"speed": ["speed"], "length": ["radius", "arc", "distance"], "time": ["period", "t", "time"],
                 "angvel": ["omega", "omega0"], "freq": ["frequency"], "accel": ["a_c", "a_tan", "g"],
                 "angacc": ["alpha"], "angle": ["ang_disp"]},
    "rotational": {"angvel": ["omega0", "omega"], "angacc": ["alpha"], "angle": ["ang_disp"], "time": ["t"],
                   "length": ["radius", "arc"], "speed": ["speed"], "accel": ["a_tan", "a_c"], "freq": ["frequency"]},
    "vectors": {"speed": ["vx", "vy", "v1", "v2"], "length": ["dx", "dy", "separation"], "time": ["t"],
                "angle": ["phi"]},
    "relative": {"speed": ["v1", "v2", "vx", "vy"], "length": ["separation", "dx", "dy"], "time": ["t"]},
}
TARGETS = {
    "suvat": {"speed": ["v", "u", "speed", "avg_v"], "length": ["s", "distance", "h", "s_int"],
              "time": ["t", "time"], "accel": ["a"]},
    "projectile": {"speed": ["u0", "v_res", "ux", "u", "v"], "length": ["x", "s", "h"], "time": ["t"],
                   "angle": ["theta"], "accel": ["a"]},
    "circular": {"speed": ["speed"], "length": ["arc", "radius", "distance"], "time": ["period", "t"],
                 "accel": ["a_c", "a_tan"], "angvel": ["omega", "omega0"], "freq": ["frequency"],
                 "angle": ["ang_disp"], "angacc": ["alpha"]},
    "rotational": {"angvel": ["omega", "omega0"], "angacc": ["alpha"], "angle": ["ang_disp"], "time": ["t"],
                   "length": ["arc", "radius"], "speed": ["speed"], "accel": ["a_tan", "a_c"]},
    "vectors": {"speed": ["v_res", "vx", "vy"], "length": ["d_res", "dx", "dy"], "angle": ["phi"], "time": ["t"]},
    "relative": {"speed": ["relative_speed", "v_res", "v1", "v2"], "time": ["t"], "length": ["separation", "d_res"]},
}
FAMILIES_BY_SUBTOPIC = {
    "distance_displacement": ["suvat", "vectors"],
    "speed_velocity": ["suvat", "vectors", "relative"],
    "motion_basics": ["suvat", "vectors", "circular"],
    "projectile": ["projectile", "suvat"],
    "circular_motion": ["circular", "rotational"],
    "rotational_kinematics": ["rotational", "circular"],
    "vectors": ["vectors"],
    "relative_motion": ["relative", "vectors", "suvat"],
}
CUES = [  # (class, regex on the text just before the number, symbols to move first)
    ("speed", r"(initial|starts?|starting|launched|thrown|projected|fired|kicked|released|moving|travel+ing|going|"
              r"cruising|with a (?:speed|velocity) of|at a (?:speed|velocity) of|from)\W+(?:\w+\W+){0,4}$",
     ["u", "u0", "omega0"]),
    ("speed", r"\b(to|reaches?|attains?|final|becomes?|until|increases? to|decreases? to|slows? to)\W+(?:\w+\W+){0,2}$",
     ["v", "omega"]),
    ("speed", r"(constant|uniform|steady|average)\W+(?:\w+\W+){0,3}$", ["speed", "v"]),
    ("speed", r"(horizontal(?:ly)?)\W+(?:\w+\W+){0,3}$", ["ux", "u0"]),
    ("length", r"(height|tall|high|cliff|tower|building|bridge|roof|table|platform|balcony|drop+ed from)\W+"
               r"(?:\w+\W+){0,4}$", ["h"]),
    ("length", r"(radius)\W+(?:\w+\W+){0,3}$", ["radius"]),
    ("length", r"(apart|between them|separated|ahead|behind)\W+(?:\w+\W+){0,3}$", ["separation"]),
    ("time", r"(period)\W+(?:\w+\W+){0,3}$", ["period"]),
    ("angvel", r"(initial|starts?|from|at)\W+(?:\w+\W+){0,3}$", ["omega0"]),
    ("angvel", r"\b(to|reaches?|final)\W+(?:\w+\W+){0,2}$", ["omega"]),
]
PROJECTILE_WORDS = re.compile(r"projectile|(?:projected|launched|thrown|kicked|fired|hit)\s+at\s+(?:an\s+angle|\d)|"
                              r"above the horizontal|horizontally", re.I)
CIRCULAR_WORDS = re.compile(r"circular|circle|radius|centripetal|orbit|revolution|rpm|\brev\b", re.I)
ROTATION_WORDS = re.compile(r"angular|rad/s|flywheel|wheel|rotat|spin", re.I)
DECEL = re.compile(r"decelerat|retard|brak|slows? down|negative acceleration|slowing")


def candidates(mention: dict, family: str) -> list[tuple[str, float]]:
    """(symbol, value-multiplier) options for one mention, best first."""
    if mention["explicit"]:
        sym = mention["explicit"]
        return [(sym, -1.0 if sym == "a" and DECEL.search(mention["before"]) and mention["value"] > 0 else 1.0)]
    options = list(FAMILIES[family].get(mention["cls"], []))
    if not options:
        return []
    for cls, pattern, first in CUES:
        if cls == mention["cls"] and re.search(pattern, mention["before"]):
            options = [s for s in first if s in options] + [s for s in options if s not in first]
            break
    out: list[tuple[str, float]] = []
    for sym in options:
        if mention["cls"] == "length" and sym == "radius" and "diameter" in mention["before"][-30:]:
            out.append((sym, 0.5))
        elif sym in ("a", "alpha") and mention["value"] > 0:
            # the sign is often stated in words far from the number ("slows from ... at a rate of 0.7")
            out += [(sym, -1.0), (sym, 1.0)] if DECEL.search(mention["before"]) else [(sym, 1.0), (sym, -1.0)]
        elif sym == "u" and "downward" in mention["before"][-30:]:
            out += [(sym, -1.0), (sym, 1.0)]
        else:
            out.append((sym, 1.0))
    return out + [(None, 0.0)]  # the number may be a distractor


# ---------------------------------------------------------------- calculus

FUNC = re.compile(
    r"\b(x|s|y|v|a|position|velocity|acceleration)\s*(?:\(\s*t\s*\))?\s*=\s*"
    r"([-+]?\s*[0-9.]*\s*\*?\s*(?:t|sin|cos|e\^)[0-9t.+\-*/^ ()sincoexp]*?)"
    r"(?=\s*(?:\(?\s*(?:m|meters?|metres?|m/s|m/s\^2)\b\)?|,|;|\.\s|\.$|$|\bfor\b|\bwhere\b|\bwith\b|\bin\b|\band\b|\bfind\b))",
    re.I)
KIND = {"x": "position", "s": "position", "y": "position", "position": "position",
        "v": "velocity", "velocity": "velocity", "a": "acceleration", "acceleration": "acceleration"}
INTERVAL = re.compile(r"(?:from|between)\s*(?:time\s*)?t\s*=\s*(-?[\d.]+)\s*(?:s\b|seconds?)?\s*(?:to|and)\s*(?:t\s*=\s*)?(-?[\d.]+)")
FIRST = re.compile(r"first\s+([\d.]+)\s*(?:s\b|seconds?)")
AT_T = re.compile(r"\bat\s+t\s*=\s*([\d.]+)|\bt\s*=\s*([\d.]+)\s*(?:s\b|seconds?)|\bafter\s+([\d.]+)\s*(?:s\b|seconds?)")


def calculus_problem(text: str) -> tuple[dict[str, str], dict[str, float]] | None:
    from calcmate.reasoning.calculus import parse_function

    m = FUNC.search(text)
    if not m:
        return None
    try:
        expr = parse_function(m.group(2).strip())
    except Exception:  # noqa: BLE001
        return None
    functions = {KIND[m.group(1).lower()]: str(expr)}
    times: dict[str, float] = {}
    rest = text[m.end():]
    interval = INTERVAL.search(rest) or INTERVAL.search(text)
    first = FIRST.search(text)
    if interval:
        times["t1"], times["t2"] = float(interval.group(1)), float(interval.group(2))
    elif first:
        times["t1"], times["t2"] = 0.0, float(first.group(1))
    at = AT_T.search(rest)
    if at and "t1" not in times:  # an interval's own "t = 1 s" is not a separate instant
        times["t"] = float(next(g for g in at.groups() if g))
    return functions, times


# ---------------------------------------------------------------- multi-stage motion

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


# ---------------------------------------------------------------- solving (in worker processes)

_W: dict = {}


def _init() -> None:
    from calcmate.knowledge import load_default_graph
    from calcmate.reasoning.calculus import CalculusSolver
    from calcmate.reasoning.constraints import ConstraintResolver
    from calcmate.reasoning.equation_rules import EquationGate
    from calcmate.reasoning.equation_solver import SympyEquationSolver
    from calcmate.reasoning.forward_chaining import ForwardChainingSolver

    graph = load_default_graph()
    from calcmate.reasoning.multiphase import MultiPhaseSolver

    _W.update(graph=graph, resolver=ConstraintResolver.default(graph), multiphase=MultiPhaseSolver(graph),
              chain=ForwardChainingSolver(SympyEquationSolver(graph), EquationGate()),
              equations=graph.nodes_by_type("equation"), calculus=CalculusSolver())


def _dependency_chain(steps, target):
    needed, kept = {target}, []
    for step in reversed(steps):
        if step.solved_symbol in needed:
            kept.append(step)
            needed.discard(step.solved_symbol)
            needed |= set(step.substitution)
    return list(reversed(kept))


def _solve(text: str, givens: dict[str, tuple[float, str]], target: str, functions=None, phases=None):
    """-> (SI value, chain steps, fired constraint ids, SI quantities) or None."""
    from calcmate.models import ExtractedProblem, Quantity
    from calcmate.reasoning.forward_chaining import derive_reachable
    from calcmate.units import to_si

    quantities = {}
    for sym, (value, unit) in givens.items():
        si, si_unit = to_si(value, unit, sym)
        quantities[sym] = Quantity(sym, si, si_unit, f"{value} {unit}")
    problem = ExtractedProblem(raw_text=text, quantities=quantities, target=target, functions=functions or {},
                               phases=phases or [])
    try:
        state = _W["resolver"].resolve(problem, [])
        problem = replace(problem, quantities=state.quantities)
        if phases:
            steps = _W["multiphase"].solve(problem)
            return steps[-1].raw_value, steps, list(state.fired), state.quantities
        if functions:
            steps = _W["calculus"].solve(problem)
            return steps[-1].raw_value, steps, list(state.fired), state.quantities
        known = set(state.quantities)
        derive_reachable(_W["equations"], known, _W["chain"].gate, set(state.fired), state.quantities)
        if target not in known:
            return None
        steps = _W["chain"].solve(problem, _W["equations"], list(state.fired), [])
    except Exception:  # noqa: BLE001 - any failure: this assignment doesn't solve it
        return None
    chain = _dependency_chain(steps, target)
    if not chain or chain[-1].solved_symbol != target:
        return None  # target was already fixed by a constraint: nothing was solved
    return chain[-1].raw_value, chain, list(state.fired), state.quantities


def _matches(got: float, expected: float) -> bool:
    return abs(got - expected) <= max(REL_TOL * abs(expected), 1e-6)


def _matches_magnitude(got: float, expected: float, target: str, fired: list[str]) -> bool:
    """A downward velocity/displacement quoted as a magnitude ("velocity after
    3 s: 29.4 m/s" for a dropped stone, where the solver says -29.4)."""
    gravity = any("free_fall" in c or "projectile" in c for c in fired)
    return gravity and target in ("v", "s", "u") and got < 0 < expected and _matches(-got, expected)


def convert_row(row: dict) -> dict:
    """-> {"status": "ok", "case": {...}} or {"status": "<skip reason>"}."""
    from calcmate.units import to_si

    if row.get("answer_value") is None:
        return {"status": "no single numeric answer"}
    if row.get("question_format") != "free_response":
        return {"status": "multiple choice / true-false"}
    if row.get("references_missing_figure"):
        return {"status": "needs a missing figure"}
    text = normalize_text(row["question"])
    answer = classify_unit(row.get("answer_unit", ""))
    if answer is None:
        return {"status": "answer unit not kinematic (N, J, %, none...)"}
    answer_unit, answer_cls = answer
    expected_raw = float(row["answer_value"])

    # variable acceleration first
    calc = calculus_problem(text)
    if calc is not None:
        functions, times = calc
        for target in {"length": ["s", "distance", "x"], "speed": ["v", "avg_v", "speed"],
                       "accel": ["a"], "time": ["t"]}.get(answer_cls, []):
            expected = to_si(expected_raw, answer_unit, target)[0]
            solved = _solve(text, {k: (v, "s") for k, v in times.items()}, target, functions)
            if solved and _matches(solved[0], expected):
                return _case(row, text, {k: (v, "s") for k, v in times.items()}, target, answer_unit, solved,
                             functions=functions)
        return {"status": "calculus: no route reproduced the answer"}

    found = mentions(text)
    if not found:
        return {"status": "no quantities with units in the text"}

    staged = phase_problem(text, found)
    if staged is not None:
        phases, totals = staged
        targets = {"length": ["s_total", "s@1", "s@2", f"s@{len(phases)}"],
                   "time": ["t_total", f"t@{len(phases)}", "t@2", "t@1"],
                   "speed": ["speed", "v@1"], "accel": [f"a@{len(phases)}", "a@1"]}.get(answer_cls, [])
        for target in dict.fromkeys(targets):
            expected = to_si(expected_raw, answer_unit, target.split("@")[0])[0]
            solved = _solve(text, totals, target, phases=phases)
            if solved and _matches(solved[0], expected):
                return _case(row, text, totals, target, answer_unit, solved, phases=phases)
    if len(found) > 7:
        return {"status": "too many quantities (likely multi-part)"}
    families = list(FAMILIES_BY_SUBTOPIC.get(row.get("subtopic"), ["suvat"]))
    for family, cue in (("projectile", PROJECTILE_WORDS), ("circular", CIRCULAR_WORDS), ("rotational", ROTATION_WORDS)):
        if cue.search(text) and family not in families:
            families.insert(0, family)  # the wording beats the dataset's (often inferred) subtopic
    for family in families:
        attempts = 0
        targets = TARGETS[family].get(answer_cls, [])
        if not targets:
            continue
        options = [candidates(m, family) for m in found]
        if any(not o for o in options):
            continue
        combos = []
        for choice in itertools.product(*[list(enumerate(o)) for o in options]):
            symbols = [c[1][0] for c in choice if c[1][0]]
            if len(symbols) != len(set(symbols)) or not symbols:
                continue
            combos.append((sum(c[0] for c in choice), choice))
        combos.sort(key=lambda x: x[0])
        best_score, matches = None, []
        for score, choice in combos:
            if best_score is not None and score > best_score:
                break
            for ti, target in enumerate(targets):
                if any(c[1][0] == target for c in choice):
                    continue
                attempts += 1
                if attempts > MAX_ATTEMPTS:
                    break
                givens = {c[1][0]: (found[i]["value"] * c[1][1], found[i]["unit"])
                          for i, c in enumerate(choice) if c[1][0]}
                expected = to_si(expected_raw, answer_unit, target)[0]
                solved = _solve(text, givens, target)
                if solved and (_matches(solved[0], expected) or _matches_magnitude(solved[0], expected, target, solved[2])):
                    best_score = score
                    matches.append((ti, givens, target, solved))
        if matches:
            recipes = {(m[2], tuple(s.equation_node for s in m[3][1])) for m in matches}
            best_target = min(m[0] for m in matches)
            chosen = [m for m in matches if m[0] == best_target]
            if len({(m[2], tuple(s.equation_node for s in m[3][1])) for m in chosen}) > 1:
                return {"status": "ambiguous: several assignments reproduce the answer differently"}
            _, givens, target, solved = chosen[0]
            used = {s for step in solved[1] for s in step.substitution} | {target}
            givens = {k: v for k, v in givens.items() if k in used or k == "g"}
            return _case(row, text, givens, target, answer_unit, solved, n_recipes=len(recipes))
    return {"status": "no assignment reproduced the answer (outside the graph, or extraction miss)"}


def _case(row, text, givens, target, answer_unit, solved, functions=None, n_recipes=1, phases=None) -> dict:
    from calcmate.symbols import UNIT_BY_SYMBOL
    from calcmate.text_patterns import any_phrase_present
    from calcmate.units import convert, to_si

    graph = _W["graph"]
    value_si, chain, fired, quantities = solved
    si_unit = UNIT_BY_SYMBOL.get(target.split("@")[0], "")
    out_unit = answer_unit if convert(1.0, si_unit, answer_unit) is not None else si_unit
    final = convert(value_si, si_unit, out_unit) if out_unit != si_unit else value_si

    graph_constraints = dict(graph.nodes_by_type("constraint"))
    from calcmate.reasoning.constraints import constraint_implies

    used = {s for step in chain for s in step.substitution}
    program = []
    for sym, (value, unit) in givens.items():
        if to_si(value, unit, sym) != (float(value), unit):
            program.append({"op": "convert_units", "symbol": sym, "to": "SI"})
    applied = []
    for cid in fired:
        implied = constraint_implies(graph, cid)
        if not (set(implied) & (used | {target})) and not functions and not (phases and "u" in implied):
            continue
        gid = cid if cid in graph_constraints else next(
            (g for g, a in graph_constraints.items() if a.get("implies") == implied), None)
        if gid and gid not in applied:
            applied.append(gid)
            program.append({"op": "apply_constraint", "constraint": gid})
    laws = []
    for step in chain:
        if step.law_node not in laws:
            laws.append(step.law_node)
    program += [{"op": "identify_law", "law": law} for law in laws]
    if phases:
        laws = ["law_multistage_motion"]
        program = [op for op in program if op["op"] != "identify_law"] + [{"op": "identify_law", "law": laws[0]}]
        program.append({"op": "multiphase", "target": target})
    elif functions:
        program.append({"op": "calculus", "target": target})
    else:
        program += [{"op": "solve_equation", "equation": s.equation_node, "for": s.solved_symbol} for s in chain]
    if out_unit != si_unit:
        program.append({"op": "convert_units", "symbol": target, "to": out_unit})
    program.append({"op": "verify"})

    triggers = sorted({p for gid in applied for p in graph_constraints[gid].get("trigger_phrases", [])
                       if p.lower() in text.lower()})  # verbatim only (replay_validate checks substrings)
    difficulty = {"school": "easy", "high_school": "medium"}.get(row.get("difficulty"), "hard")
    grade = {"school": 7, "high_school": 10, "undergrad": 12, "advanced": 12}.get(row.get("difficulty"), 11)
    case = {
        "case_id": f"ds_{row['id']}",
        "chapter": "kinematics",
        "grade": grade,
        "concept": row.get("subtopic", ""),
        "subconcept": row.get("subtopic", ""),
        "difficulty": difficulty,
        "problem_text": text,
        "givens": {s: {"value": v, "unit": u} for s, (v, u) in givens.items()},
        "target": {"symbol": target, "output_unit": out_unit},
        "trigger_phrases": triggers,
        "reasoning_program": program,
        "final_answer": {"value": round(final, 6), "unit": out_unit},
        "source": {"id": row["id"], "group_id": row.get("group_id", row["id"]), "dataset": row.get("source_dataset"),
                   "origin": row.get("origin"), "dataset_answer": [row["answer_value"], row.get("answer_unit")],
                   "matching_recipes": n_recipes},
    }
    if phases:
        case["phases"] = [{k: ({"value": v[0], "unit": v[1]} if isinstance(v, tuple) else v) for k, v in p.items()}
                          for p in phases]
    if functions:
        case["functions"] = {k: {"expression": v, "unit": {"position": "m", "velocity": "m/s",
                                                           "acceleration": "m/s^2"}[k]} for k, v in functions.items()}
    return {"status": "ok", "case": case}


# ---------------------------------------------------------------- splits

def make_splits(cases: list[dict], seed: int = 13) -> dict:
    from calcmate.cases.corpus import normalize_case
    from calcmate.cases.eval_sets import recipe_key
    from calcmate.knowledge import load_default_graph

    graph = load_default_graph()
    groups: dict[str, list[str]] = defaultdict(list)
    recipe_of_group: dict[str, str] = {}
    for case in cases:
        g = case["source"]["group_id"]
        groups[g].append(case["case_id"])
        recipe_of_group.setdefault(g, recipe_key(normalize_case(case), graph))
    by_recipe: dict[str, list[str]] = defaultdict(list)
    for g, key in recipe_of_group.items():
        by_recipe[key].append(g)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for key in sorted(by_recipe):
        gs = sorted(by_recipe[key])
        rng.shuffle(gs)
        n = len(gs)
        n_test = round(n * 0.2) if n >= 3 else 0
        n_val = round(n * 0.1) if n >= 5 else 0
        for i, g in enumerate(gs):
            part = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            split[part] += groups[g]
    return {k: sorted(v) for k, v in split.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    rows = json.loads(Path(args.src).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    with Pool(args.workers, initializer=_init) as pool:
        results = pool.map(convert_row, rows, chunksize=8)

    cases = [r["case"] for r in results if r["status"] == "ok"]
    skipped = Counter(r["status"] for r in results if r["status"] != "ok")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases_v2.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n",
                                        encoding="utf-8")
    splits = make_splits(cases)
    (out / "splits.json").write_text(json.dumps(splits, indent=1), encoding="utf-8")
    by_subtopic = Counter(c["concept"] for c in cases)
    report = {"source_rows": len(rows), "written": len(cases), "skipped": dict(skipped.most_common()),
              "written_by_subtopic": dict(by_subtopic.most_common()),
              "calculus_cases": sum("functions" in c for c in cases),
              "splits": {k: len(v) for k, v in splits.items()}}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
