"""Solving a candidate reading of a question with the app's own machinery.

ReferenceSolver = ConstraintResolver (phase 4a-4c) + the SolvingEngine the
live reasoner would pick (reasoning/engines.py). So a case is only ever
labelled with a recipe the app itself would use.

One instance per worker process (``init_worker``), shared by the routes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

from calcmate.knowledge import load_default_graph
from calcmate.models import ExtractedProblem, Quantity, SolutionStep
from calcmate.reasoning.constraints import ConstraintResolver
from calcmate.reasoning.engines import AlgebraicEngine, default_engines, select_engine
from calcmate.units import to_si

REL_TOL = 0.025  # g = 9.8 vs an implied 10 alone differs by 2.04%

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


def matches(got: float, expected: float) -> bool:
    return abs(got - expected) <= max(REL_TOL * abs(expected), 1e-6)


def matches_magnitude(got: float, expected: float, target: str, fired: list[str]) -> bool:
    """A downward velocity/displacement quoted as a magnitude ("velocity after
    3 s: 29.4 m/s" for a dropped stone, where the solver says -29.4)."""
    gravity = any("free_fall" in c or "projectile" in c for c in fired)
    return gravity and target in ("v", "s", "u") and got < 0 < expected and matches(-got, expected)


# ---- one solver per worker process

_SOLVER: ReferenceSolver | None = None


def init_worker() -> None:
    global _SOLVER
    _SOLVER = ReferenceSolver()


def reference_solver() -> ReferenceSolver:
    if _SOLVER is None:
        init_worker()
    return _SOLVER
