"""Solving a candidate reading of a question with the app's own machinery.

ReferenceSolver = ConstraintResolver (phase 4a-4c) + the SolvingEngine the
live reasoner would pick (reasoning/engines.py). So a case is only ever
labelled with a recipe the app itself would use.

One instance per worker process (``init_worker``), shared by the routes.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import NamedTuple

from calcmate.knowledge import load_default_graph
from calcmate.models import ExtractedProblem, Quantity, SolutionStep
from calcmate.reasoning.constraints import ConstraintResolver
from calcmate.reasoning.engines import AlgebraicEngine, default_engines, select_engine
from calcmate.units import to_si

REL_TOL = 0.025    # routes that don't report constraints (calculus, multi-stage): as before
PLAIN_TOL = 0.005  # rounding of intermediate values; a looser match let misread givens
                   # through ("13 h 4 min 58 s" read as 13 h 4 min was 0.6% off, a
                   # cliff's 20 m height passed for a 20.2 m range at 2.5%) ...
UNSTATED_G = (10.0, 9.81)  # ... so an answer using g = 10 is re-solved with it, not tolerated
GRAVITY = ("free_fall", "projectile")

Givens = dict[str, tuple[float, str]]  # symbol -> (value, unit as written)


class Solved(NamedTuple):
    value: float                  # SI value of the target
    chain: list[SolutionStep]     # the steps the target depends on
    fired: list[str]              # constraint ids that fired
    quantities: dict[str, Quantity]


class ReferenceSolver:
    def __init__(self, graph=None) -> None:
        self.graph = graph or load_default_graph()
        self.resolver = ConstraintResolver.default(self.graph)
        self.engines = default_engines(self.graph)

    def solve(self, text: str, givens: Givens, target: str, functions=None, phases=None) -> Solved | None:
        """The target's value if this reading of the question is solvable, else None."""
        quantities = {}
        for symbol, (value, unit) in givens.items():
            si, si_unit = to_si(value, unit, symbol)
            quantities[symbol] = Quantity(symbol, si, si_unit, f"{value} {unit}")
        problem = ExtractedProblem(raw_text=text, quantities=quantities, target=target,
                                   functions=functions or {}, phases=phases or [])
        try:
            state = self.resolver.resolve(problem, [])
            problem = replace(problem, quantities=state.quantities)
            engine = select_engine(self.engines, problem)
            steps = engine.solve(problem, list(state.fired), [])
        except Exception:  # noqa: BLE001 - any failure: this reading doesn't solve it
            return None
        if isinstance(engine, AlgebraicEngine):
            steps = dependency_chain(steps, target)
            if not steps or steps[-1].solved_symbol != target:
                return None  # the target was already fixed by a constraint: nothing was solved
        return Solved(steps[-1].raw_value, steps, list(state.fired), state.quantities)


def dependency_chain(steps: list[SolutionStep], target: str) -> list[SolutionStep]:
    needed, kept = {target}, []
    for step in reversed(steps):
        if step.solved_symbol in needed:
            kept.append(step)
            needed.discard(step.solved_symbol)
            needed |= set(step.substitution)
    return list(reversed(kept))


def gravity_used(fired) -> bool:
    return any(g in c for c in fired or () for g in GRAVITY)


def rounding_tolerance(raw: float) -> float:
    """... unless the answer is written coarser: "0.33" can mean 0.3333
    (half a unit in the last written digit, relative; capped at REL_TOL)."""
    text = repr(float(raw))
    decimals = 0 if text.endswith(".0") or "e" in text else len(text.split(".")[1])
    return min(REL_TOL, 0.5 * 10 ** -decimals / max(abs(raw), 1e-9))


def matches(got: float, expected: float, fired=None, raw: float | None = None) -> bool:
    """Within 0.5%, or the rounding of the answer as written (``raw``, in its
    own unit) if that is coarser. ``fired=None`` = a route that doesn't report
    its constraints (calculus / multi-stage): 2.5%, as before."""
    tol = REL_TOL if fired is None else PLAIN_TOL
    if raw is not None:
        tol = max(tol, rounding_tolerance(raw))
    return abs(got - expected) <= max(tol * abs(expected), 1e-6)


DECELERATION = re.compile(r"decelerat|retard|brak|slows?\b|slowing|opposite to (?:the|its) motion|comes? to rest|"
                          r"coming to rest|to a (?:stop|halt)", re.I)


def matches_magnitude(got: float, expected: float, target: str, fired: list[str], text: str = "",
                      raw: float | None = None) -> bool:
    """A signed answer quoted as a magnitude: a downward velocity/displacement
    ("velocity after 3 s: 29.4 m/s" for a dropped stone, where the solver says
    -29.4), or a deceleration ("its deceleration is 2.68 m/s^2" for a = -2.68)."""
    if not got < 0 < expected:
        return False
    if gravity_used(fired) and target in ("v", "s", "u"):
        return matches(-got, expected, fired, raw)
    if target == "a" and DECELERATION.search(text):
        return matches(-got, expected, fired, raw)
    return False


# ---- one solver per worker process

_SOLVER: ReferenceSolver | None = None


def init_worker() -> None:
    global _SOLVER
    _SOLVER = ReferenceSolver()


def reference_solver() -> ReferenceSolver:
    if _SOLVER is None:
        init_worker()
    return _SOLVER
