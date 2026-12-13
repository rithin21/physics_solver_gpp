"""Phase 5 solving engines - one Strategy per *shape* of problem.

    AlgebraicEngine     numbers in, graph equations chained (SUVAT, projectile,
                        circular, rotational, vectors, relative motion)
    CalculusEngine      a position/velocity/acceleration given as a function of t
    MultiPhaseEngine    successive stages ("accelerates, then cruises, then brakes")

Every engine answers two questions about a problem whose constraints have
already been resolved (phase 4a-4c):

  * ``solve``     - the numeric SolutionSteps (raises ReasoningError if it can't);
  * ``structure`` - the chain of relations it WOULD use, without computing any
                    numbers. The WL structure maps (calcmate/wl_graph.py) draw
                    this, so "how the app solves it" and "what the map shows"
                    can never drift apart.

``select_engine`` picks the first engine whose ``handles`` is true; the
algebraic engine handles everything and goes last. Adding a new problem shape
means adding an engine here - the reasoner and wl_graph don't change
(Open/Closed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from calcmate.errors import ReasoningError, UnderConstrainedError
from calcmate.models import ExtractedProblem, PhaseTrace, SolutionStep
from calcmate.phases import Phase
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.equation_solver import SympyEquationSolver
from calcmate.reasoning.forward_chaining import ForwardChainingSolver, derive_reachable
from calcmate.symbols import UNIT_BY_SYMBOL

# A stand-in value for "some known number" when only structure matters. The
# one value the EquationGate inspects is whether a is zero, and a stated
# acceleration is non-zero.
PLACEHOLDER_VALUE = 1.0


@dataclass(frozen=True)
class StructuralStep:
    """One relation in a solving chain: ``inputs`` -> ``output`` via ``relation``."""

    relation: str
    law: str
    inputs: frozenset[str]
    output: str


@dataclass(frozen=True)
class StructuralChain:
    steps: list[StructuralStep]
    # names the map should treat as given although they aren't numeric
    # quantities (a function of t, an intermediate phase node)
    extra_given: frozenset[str] = field(default_factory=frozenset)


def dependency_chain(steps: list[StructuralStep], target: str) -> list[StructuralStep]:
    """Only the steps the target depends on, in solving order. If the target
    was never reached, every step is kept (what was understood before getting stuck)."""
    if not any(step.output == target for step in steps):
        return steps
    needed, kept = {target}, []
    for step in reversed(steps):
        if step.output in needed:
            kept.append(step)
            needed.discard(step.output)
            needed |= step.inputs
    return list(reversed(kept))


class SolvingEngine(Protocol):
    def handles(self, problem: ExtractedProblem) -> bool:
        ...

    def solve(self, problem: ExtractedProblem, fired: list[str], trace: list[PhaseTrace]) -> list[SolutionStep]:
        ...

    def structure(self, problem: ExtractedProblem, fired: list[str]) -> StructuralChain:
        ...


# ---------------------------------------------------------------- algebraic

class _RecordingEquationSolver:
    """Stands in for SympyEquationSolver inside ForwardChainingSolver: it
    "solves" every enabled equation with a placeholder number and records
    which equation produced which symbol from which inputs."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.steps: list[StructuralStep] = []

    def solve(self, equation_id: str, attrs: dict, quantities: dict, target: str) -> SolutionStep:
        inputs = frozenset(attrs["symbols"]) - {target}
        law = self.graph.law_of_equation(equation_id)
        self.steps.append(StructuralStep(equation_id, law, inputs, target))
        return SolutionStep(
            equation_node=equation_id, law_node=law, equation=attrs.get("expression", ""),
            substitution={s: 0.0 for s in inputs}, solved_symbol=target,
            value=PLACEHOLDER_VALUE, unit=UNIT_BY_SYMBOL.get(target, ""), raw_value=PLACEHOLDER_VALUE,
        )


class AlgebraicEngine:
    """Forward chaining over the graph's equations (phases 4d + 5)."""

    def __init__(self, graph, gate: EquationGate) -> None:
        self.graph = graph
        self.gate = gate
        self.search = ForwardChainingSolver(SympyEquationSolver(graph), gate)

    def handles(self, problem: ExtractedProblem) -> bool:
        return True  # the default shape; keep this engine last

    def solve(self, problem: ExtractedProblem, fired: list[str], trace: list[PhaseTrace]) -> list[SolutionStep]:
        self._check_reachable(problem, fired, trace)                                            # 4d
        return self.search.solve(problem, self.graph.nodes_by_type("equation"), fired, trace)   # 5

    def structure(self, problem: ExtractedProblem, fired: list[str]) -> StructuralChain:
        # The real forward-chaining loop with the arithmetic stubbed out, so the
        # chain is exactly the equations the solver would pick, in its order.
        recorder = _RecordingEquationSolver(self.graph)
        try:
            ForwardChainingSolver(recorder, self.gate).solve(problem, self.graph.nodes_by_type("equation"), fired, [])
        except ReasoningError:
            pass  # target unreachable: keep whatever was derived before getting stuck
        return StructuralChain(dependency_chain(recorder.steps, problem.target))

    def _check_reachable(self, problem: ExtractedProblem, fired: list[str], trace: list[PhaseTrace]) -> None:
        known = set(problem.quantities)
        derive_reachable(self.graph.nodes_by_type("equation"), known, self.gate, set(fired), problem.quantities)
        if problem.target not in known:
            trace.append(PhaseTrace.blocked(
                Phase.COMPLETENESS_CHECK,
                f"Knowns {sorted(problem.quantities)} cannot determine {problem.target}.",
            ))
            raise UnderConstrainedError(f"Problem is under-constrained for target {problem.target!r}.")
        trace.append(PhaseTrace.ok(Phase.COMPLETENESS_CHECK, f"Known symbols after constraints: {sorted(problem.quantities)}."))


# ---------------------------------------------------------------- calculus

class CalculusEngine:
    """A quantity given as a function of time (``ExtractedProblem.functions``)."""

    def __init__(self) -> None:
        from calcmate.reasoning.calculus import CalculusSolver

        self.solver = CalculusSolver()

    def handles(self, problem: ExtractedProblem) -> bool:
        return bool(problem.functions)

    def solve(self, problem: ExtractedProblem, fired: list[str], trace: list[PhaseTrace]) -> list[SolutionStep]:
        steps = self.solver.solve(problem)
        trace.append(PhaseTrace.ok(
            Phase.SYMPY_SOLVING,
            f"Solved {problem.target} by calculus: {' -> '.join(step.equation_node for step in steps)}.",
        ))
        return steps

    def structure(self, problem: ExtractedProblem, fired: list[str]) -> StructuralChain:
        from calcmate.reasoning.calculus import LAW, plan

        try:
            planned = plan(set(problem.functions), set(problem.quantities), problem.target)
        except ReasoningError:
            planned = []
        steps = [StructuralStep(s.relation, LAW, frozenset(s.inputs), s.output) for s in planned]
        return StructuralChain(steps, extra_given=frozenset(problem.functions))


# ---------------------------------------------------------------- multi-stage

class MultiPhaseEngine:
    """Successive motion stages (``ExtractedProblem.phases``)."""

    def __init__(self, graph) -> None:
        from calcmate.reasoning.multiphase import MultiPhaseSolver

        self.solver = MultiPhaseSolver(graph)

    def handles(self, problem: ExtractedProblem) -> bool:
        return bool(problem.phases)

    def solve(self, problem: ExtractedProblem, fired: list[str], trace: list[PhaseTrace]) -> list[SolutionStep]:
        steps = self.solver.solve(problem)
        trace.append(PhaseTrace.ok(Phase.SYMPY_SOLVING,
                                   f"Solved {problem.target} over {len(problem.phases)} motion phase(s)."))
        return steps

    def structure(self, problem: ExtractedProblem, fired: list[str]) -> StructuralChain:
        """One node per phase (by kind), then the relation producing the target."""
        from calcmate.reasoning.multiphase import LAW, SUVAT, final_relation, phase_kind

        steps = []
        for i, phase in enumerate(problem.phases, 1):
            inputs = frozenset(f"{k}_phase" for k in phase if k in SUVAT)
            steps.append(StructuralStep(f"phase_{phase_kind(phase)}", LAW, inputs, f"phase_{i}"))
        steps.append(StructuralStep(
            final_relation(problem.target), LAW,
            frozenset(f"phase_{i}" for i in range(1, len(problem.phases) + 1)), problem.target,
        ))
        return StructuralChain(steps, extra_given=frozenset(s.output for s in steps[:-1]))


# ---------------------------------------------------------------- selection

def default_engines(graph, gate: EquationGate | None = None) -> list[SolvingEngine]:
    """Most specific first; the algebraic engine accepts anything, so it is last."""
    return [CalculusEngine(), MultiPhaseEngine(graph), AlgebraicEngine(graph, gate or EquationGate())]


def select_engine(engines: list[SolvingEngine], problem: ExtractedProblem) -> SolvingEngine:
    return next(engine for engine in engines if engine.handles(problem))
