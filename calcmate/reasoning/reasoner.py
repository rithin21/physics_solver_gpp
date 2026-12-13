"""Layer 2: the deterministic graph solver (phases 3-7).

PhysicsReasoner is a Facade: ``solve`` reads top-to-bottom as the phases,
and each phase is delegated to one small collaborator:

  3   resolve_domain          (this file)
  4   ConstraintResolver      reasoning/constraints.py
  4d  completeness check      (this file, via derive_reachable)
  5   ForwardChainingSolver   reasoning/forward_chaining.py
      (or CalculusSolver,     reasoning/calculus.py, when a quantity is a function of time)
  6   SolutionPathSelector    reasoning/path_selection.py
  7   DimensionalVerifier     units/verification.py
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.errors import ReasoningError, UnderConstrainedError
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import (
    ExtractedProblem,
    PhaseTrace,
    ReasoningResult,
    RetrievedCase,
    SolutionStep,
    UnitValidation,
)
from calcmate.phases import Phase
from calcmate.reasoning.calculus import CalculusSolver
from calcmate.reasoning.multiphase import MultiPhaseSolver
from calcmate.reasoning.constraints import ConstraintResolver
from calcmate.reasoning.diagnosis import UnsolvableDiagnoser
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.equation_solver import SympyEquationSolver
from calcmate.reasoning.forward_chaining import ForwardChainingSolver, derive_reachable
from calcmate.reasoning.path_selection import SolutionPathSelector
from calcmate.units import DimensionalVerifier, UnitValidator


class PhysicsReasoner:
    def __init__(
        self,
        graph: PhysicsKnowledgeGraph,
        unit_validator: UnitValidator | None = None,
        verifier: DimensionalVerifier | None = None,
        gate: EquationGate | None = None,
    ) -> None:
        self.graph = graph
        self.gate = gate or EquationGate()
        self.verifier = verifier or DimensionalVerifier(unit_validator or UnitValidator())
        self.constraints = ConstraintResolver.default(graph)
        self.search = ForwardChainingSolver(SympyEquationSolver(graph), self.gate)
        self.calculus = CalculusSolver()
        self.multiphase = MultiPhaseSolver(graph)
        self.path_selector = SolutionPathSelector()
        self.diagnoser = UnsolvableDiagnoser(graph, self.gate)

    def solve(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase] | None = None,
    ) -> ReasoningResult:
        trace: list[PhaseTrace] = []
        try:
            equations = self.resolve_domain(problem, trace)                                   # 3
            if problem.functions:                                                             # variable acceleration
                problem, fired, raw_steps = self.solve_calculus(problem, retrieved_cases or [], trace)
            elif problem.phases:                                                              # multi-stage motion
                problem, fired, raw_steps = self.solve_multiphase(problem, retrieved_cases or [], trace)
            else:
                problem, fired = self.resolve_constraints(problem, retrieved_cases or [], trace)  # 4a-4d
                raw_steps = self.search.solve(problem, equations, fired, trace)                   # 5
            steps = self.path_selector.select(raw_steps, trace)                               # 6
            unit_validation = self.validate_units(steps, problem, trace)                      # 7
            if not unit_validation.is_valid:
                raise ReasoningError(unit_validation.message)
        except ReasoningError as exc:
            # Attach the phases that did complete, so the pipeline can show
            # why the graph solver couldn't reach the target.
            exc.phase_trace = trace
            raise
        return ReasoningResult(
            problem=problem,
            constraints_fired=fired,
            steps=steps,
            law_nodes=[step.law_node for step in steps],
            unit_validation=unit_validation,
            phase_trace=trace,
        )

    # ---- phase 3

    def resolve_domain(self, problem: ExtractedProblem, trace: list[PhaseTrace]) -> list[tuple[str, dict]]:
        """Check the problem belongs to this graph's chapter; return its equations."""
        chapter = self.graph.meta["chapter"]
        if problem.domain_hint != chapter:
            raise ReasoningError(f"Domain hint {problem.domain_hint!r} does not match graph chapter {chapter!r}.")
        equations = self.graph.nodes_by_type("equation")
        constraints = self.graph.nodes_by_type("constraint")
        trace.append(PhaseTrace.ok(
            Phase.DOMAIN_RESOLUTION,
            f"Loaded {len(equations)} equations and {len(constraints)} constraints for {chapter}.",
        ))
        return equations

    # ---- phases 4-5 for a function of time

    def solve_calculus(
        self, problem: ExtractedProblem, retrieved_cases: list[RetrievedCase], trace: list[PhaseTrace],
    ) -> tuple[ExtractedProblem, list[str], list[SolutionStep]]:
        """Constraints still come from the wording ("from rest" gives the u an
        integrated acceleration needs); the solving is SymPy calculus."""
        state = self.constraints.resolve(problem, retrieved_cases, trace)
        problem = replace(problem, quantities=state.quantities)
        steps = self.calculus.solve(problem)
        trace.append(PhaseTrace.ok(
            Phase.SYMPY_SOLVING,
            f"Solved {problem.target} by calculus: {' -> '.join(step.equation_node for step in steps)}.",
        ))
        return problem, state.fired, steps

    def solve_multiphase(
        self, problem: ExtractedProblem, retrieved_cases: list[RetrievedCase], trace: list[PhaseTrace],
    ) -> tuple[ExtractedProblem, list[str], list[SolutionStep]]:
        """Wording constraints (e.g. "from rest" -> u of the first phase), then
        each phase by the SUVAT equations, chained by continuity and totals."""
        state = self.constraints.resolve(problem, retrieved_cases, trace)
        problem = replace(problem, quantities=state.quantities)
        steps = self.multiphase.solve(problem)
        trace.append(PhaseTrace.ok(Phase.SYMPY_SOLVING,
                                   f"Solved {problem.target} over {len(problem.phases)} motion phase(s)."))
        return problem, state.fired, steps

    # ---- phase 4

    def resolve_constraints(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase],
        trace: list[PhaseTrace],
    ) -> tuple[ExtractedProblem, list[str]]:
        """4a-4c add implied values; 4d checks the target is now reachable."""
        state = self.constraints.resolve(problem, retrieved_cases, trace)
        constrained = replace(problem, quantities=state.quantities)

        known = set(state.quantities)
        derive_reachable(self.graph.nodes_by_type("equation"), known, self.gate, set(state.fired), state.quantities)
        if problem.target not in known:
            trace.append(PhaseTrace.blocked(
                Phase.COMPLETENESS_CHECK,
                f"Knowns {sorted(state.quantities)} cannot determine {problem.target}.",
            ))
            raise UnderConstrainedError(f"Problem is under-constrained for target {problem.target!r}.")

        trace.append(PhaseTrace.ok(Phase.COMPLETENESS_CHECK, f"Known symbols after constraints: {sorted(state.quantities)}."))
        return constrained, state.fired

    # ---- phase 7

    def validate_units(
        self,
        steps: list[SolutionStep],
        problem: ExtractedProblem,
        trace: list[PhaseTrace],
    ) -> UnitValidation:
        report = self.verifier.verify(steps, problem.quantities)
        trace.append(PhaseTrace(
            phase=Phase.UNIT_VALIDATION,
            status="ok" if report.is_valid else "blocked",
            detail=report.summary(),
        ))
        return report.as_unit_validation()

    # ---- used only when the attempt ends unresolved

    def diagnose_unsolvable(self, problem: ExtractedProblem) -> dict:
        return self.diagnoser.diagnose(problem)
