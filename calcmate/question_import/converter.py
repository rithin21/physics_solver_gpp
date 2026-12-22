"""One dataset row -> a verified schema-v2 case, or the reason it was skipped.

``convert_row`` screens the row, then tries each *route* in order:

  calculus_route     a function of time in the text (definitive either way)
  (no quantities?)   nothing with a unit to work with -> skipped
  multistage_route   "..., then ..., then ..." motion (falls through if no match)
  (too many?)        > 7 quantities: almost always a multi-part question -> skipped
  assignment_route   propose symbol assignments per family, keep the best-ranked
                     ones the solver reproduces (ok, ambiguous, or falls through)

A route returns a result dict to stop, or None to let the next one try.
Adding a new kind of question = adding a route (Open/Closed).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property
from typing import Callable

from calcmate.question_import.answers import expand_row
from calcmate.question_import.assignment import TARGETS, candidates, families_for
from calcmate.question_import.calculus_text import calculus_problem
from calcmate.question_import.case_builder import build_case
from calcmate.question_import.solving import UNSTATED_G, gravity_used, matches, matches_magnitude, reference_solver
from calcmate.question_import.stages import phase_problem
from calcmate.question_import.symbolic import convert_symbolic
from calcmate.question_import.text import classify_unit, mentions, normalize_text
from calcmate.units import to_si

MAX_ATTEMPTS = 250        # solver calls per symbol family
MAX_QUANTITIES = 7

NO_MATCH = {"status": "no assignment reproduced the answer (outside the graph, or extraction miss)"}
CALCULUS_TARGETS = {"length": ["s", "distance", "x"], "speed": ["v", "avg_v", "speed"], "accel": ["a"], "time": ["t"]}


@dataclass
class Question:
    """A screened row: cleaned text and the answer it must reproduce."""

    row: dict
    text: str
    answer_unit: str
    answer_cls: str
    expected_raw: float

    @cached_property
    def found(self) -> list[dict]:
        return mentions(self.text)

    def expected_si(self, symbol: str) -> float:
        return to_si(self.expected_raw, self.answer_unit, symbol.split("@")[0])[0]


def screen(row: dict) -> Question | dict:
    """A Question to convert, or a skip result."""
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
    return Question(row, text, answer[0], answer[1], float(row["answer_value"]))


# ---------------------------------------------------------------- routes

def calculus_route(q: Question) -> dict | None:
    calc = calculus_problem(q.text)
    if calc is None:
        return None
    functions, times = calc
    givens = {k: (v, "s") for k, v in times.items()}
    solver = reference_solver()
    for target in CALCULUS_TARGETS.get(q.answer_cls, []):
        solved = solver.solve(q.text, givens, target, functions)
        if solved and matches(solved.value, q.expected_si(target)):
            return build_case(q.row, q.text, givens, target, q.answer_unit, solved, solver.graph, functions=functions)
    return {"status": "calculus: no route reproduced the answer"}


def no_quantities_guard(q: Question) -> dict | None:
    return None if q.found else {"status": "no quantities with units in the text"}


def multistage_route(q: Question) -> dict | None:
    staged = phase_problem(q.text, q.found)
    if staged is None:
        return None
    phases, totals = staged
    n = len(phases)
    targets = {"length": ["s_total", "s@1", "s@2", f"s@{n}"], "time": ["t_total", f"t@{n}", "t@2", "t@1"],
               "speed": ["speed", "v@1"], "accel": [f"a@{n}", "a@1"]}.get(q.answer_cls, [])
    solver = reference_solver()
    for target in dict.fromkeys(targets):
        solved = solver.solve(q.text, totals, target, phases=phases)
        if solved and matches(solved.value, q.expected_si(target)):
            return build_case(q.row, q.text, totals, target, q.answer_unit, solved, solver.graph, phases=phases)
    return None


def too_many_quantities_guard(q: Question) -> dict | None:
    return {"status": "too many quantities (likely multi-part)"} if len(q.found) > MAX_QUANTITIES else None


def assignment_route(q: Question) -> dict | None:
    for family in families_for(q.row.get("subtopic"), q.text):
        result = _try_family(q, family)
        if result is not None:
            return result
    return None


ROUTES: list[Callable[[Question], dict | None]] = [
    calculus_route,
    no_quantities_guard,
    multistage_route,
    too_many_quantities_guard,
    assignment_route,
]


def convert_row_all(row: dict, split: bool = True, recover: bool = True, mcq: bool = True,
                    symbolic: bool = True) -> list[dict]:
    """Every sub-question of a row (see answers.expand_row), each converted;
    a question whose answer is a formula goes to symbolic.convert_symbolic.

    -> [{"status": ..., "row": <row id>, ["case": ...]}, ...]; a row with no
    sub-question gives one skip result."""
    subs, reason = expand_row(row, split=split, recover=recover, mcq=mcq)
    if not subs:
        result = convert_symbolic(row) if symbolic and row.get("question_format") == "free_response" else None
        return [{**(result or {"status": reason}), "row": row["id"]}]
    return [{**convert_row(sub), "row": row["id"]} for sub in subs]


def convert_row(row: dict) -> dict:
    """-> {"status": "ok", "case": {...}} or {"status": "<skip reason>"}."""
    question = screen(row)
    if isinstance(question, dict):
        return question
    for route in ROUTES:
        result = route(question)
        if result is not None:
            return result
    return NO_MATCH


# ---------------------------------------------------------------- one symbol family

def _ranked_assignments(found: list[dict], family: str) -> list[tuple[int, tuple]]:
    """Every assignment of candidate symbols to the mentions (no symbol twice),
    best-ranked first (score = sum of each mention's option index)."""
    options = [candidates(m, family) for m in found]
    if any(not o for o in options):
        return []
    combos = []
    for choice in itertools.product(*[list(enumerate(o)) for o in options]):
        symbols = [c[1][0] for c in choice if c[1][0]]
        if len(symbols) != len(set(symbols)) or not symbols:
            continue
        combos.append((sum(c[0] for c in choice), choice))
    combos.sort(key=lambda x: x[0])
    return combos


def _try_family(q: Question, family: str) -> dict | None:
    targets = TARGETS[family].get(q.answer_cls, [])
    if not targets:
        return None
    solver = reference_solver()
    attempts = 0
    best_score, found_matches = None, []
    for score, choice in _ranked_assignments(q.found, family):
        if best_score is not None and score > best_score:
            break  # only the best-ranked level of matching assignments counts
        for target_rank, target in enumerate(targets):
            if any(c[1][0] == target for c in choice):
                continue
            attempts += 1
            if attempts > MAX_ATTEMPTS:
                break
            givens = {c[1][0]: (q.found[i]["value"] * c[1][1], q.found[i]["unit"])
                      for i, c in enumerate(choice) if c[1][0]}
            expected = q.expected_si(target)
            solved = solver.solve(q.text, givens, target)
            if solved and not _reproduces(q, solved, expected, target) and "g" not in givens \
                    and gravity_used(solved.fired):
                # the answer may use g = 10 (or 9.81) without saying so: re-solve with it, same tight match
                for g in UNSTATED_G:
                    alt_givens = {**givens, "g": (g, "m/s^2")}
                    alt = solver.solve(q.text, alt_givens, target)
                    if alt and _reproduces(q, alt, expected, target):
                        givens, solved = alt_givens, alt
                        break
            if solved and _reproduces(q, solved, expected, target):
                best_score = score
                found_matches.append((target_rank, givens, target, solved))
    if not found_matches:
        return None
    return _pick_unambiguous(q, found_matches, solver.graph)


def _reproduces(q: Question, solved, expected: float, target: str) -> bool:
    return (matches(solved.value, expected, solved.fired, q.expected_raw)
            or matches_magnitude(solved.value, expected, target, solved.fired, q.text, q.expected_raw))


def _pick_unambiguous(q: Question, found_matches: list, graph) -> dict:
    def recipe(m) -> tuple:
        return m[2], tuple(s.equation_node for s in m[3].chain)

    n_recipes = len({recipe(m) for m in found_matches})
    best_target = min(m[0] for m in found_matches)
    chosen = [m for m in found_matches if m[0] == best_target]
    if len({recipe(m) for m in chosen}) > 1:
        return {"status": "ambiguous: several assignments reproduce the answer differently"}
    _, givens, target, solved = chosen[0]
    used = {s for step in solved.chain for s in step.substitution} | {target}
    givens = {k: v for k, v in givens.items() if k in used or k == "g"}
    return build_case(q.row, q.text, givens, target, q.answer_unit, solved, graph, n_recipes=n_recipes)
