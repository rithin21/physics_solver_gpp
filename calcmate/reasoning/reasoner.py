"""Layer 2: the deterministic solver (phases 3-7).

PhysicsReasoner is a Facade, and ``solve`` is a Template Method that reads
top-to-bottom as the phases. Each phase is delegated to one collaborator:

  3     resolve_domain           (this file)
  4a-c  ConstraintResolver       reasoning/constraints.py
  4d,5  a SolvingEngine          reasoning/engines.py - chosen by the problem's
                                 shape: algebraic (graph equations), calculus
                                 (a function of t) or multi-stage motion
  6     SolutionPathSelector     reasoning/path_selection.py
  7     DimensionalVerifier      units/verification.py
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.errors import ReasoningError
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
from calcmate.reasoning.constraints import ConstraintResolver
from calcmate.reasoning.diagnosis import UnsolvableDiagnoser
from calcmate.reasoning.engines import SolvingEngine, default_engines, select_engine
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.path_selection import SolutionPathSelector
from calcmate.units import DimensionalVerifier, UnitValidator


class PhysicsReasoner:
    def __init__(
        self,
        graph: PhysicsKnowledgeGraph,
        unit_validator: UnitValidator | None = None,
        verifier: DimensionalVerifier | None = None,
        gate: EquationGate | None = None,
        engines: list[SolvingEngine] | None = None,
    ) -> None:
        self.graph = graph
        self.gate = gate or EquationGate()
        self.verifier = verifier or DimensionalVerifier(unit_validator or UnitValidator())
        self.constraints = ConstraintResolver.default(graph)
        self.engines = engines or default_engines(graph, self.gate)
        self.path_selector = SolutionPathSelector()
        self.diagnoser = UnsolvableDiagnoser(graph, self.gate)

    def solve(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase] | None = None,
    ) -> ReasoningResult:
        trace: list[PhaseTrace] = []
        try:
            self.resolve_domain(problem, trace)                                      # 3
            problem, fired = self.resolve_constraints(problem, retrieved_cases or [], trace)  # 4a-4c
            engine = select_engine(self.engines, problem)
            raw_steps = engine.solve(problem, fired, trace)                         # 4d + 5
            steps = self.path_selector.select(raw_steps, trace)                     # 6
            unit_validation = self.validate_units(steps, problem, trace)            # 7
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

    def resolve_domain(self, problem: ExtractedProblem, trace: list[PhaseTrace]) -> None:
        """Check the problem belongs to this graph's chapter."""
        chapter = self.graph.meta["chapter"]
        if problem.domain_hint != chapter:
            raise ReasoningError(f"Domain hint {problem.domain_hint!r} does not match graph chapter {chapter!r}.")
        equations = self.graph.nodes_by_type("equation")
        constraints = self.graph.nodes_by_type("constraint")
        trace.append(PhaseTrace.ok(
            Phase.DOMAIN_RESOLUTION,
            f"Loaded {len(equations)} equations and {len(constraints)} constraints for {chapter}.",
        ))

    # ---- phase 4a-4c

    def resolve_constraints(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase],
        trace: list[PhaseTrace],
    ) -> tuple[ExtractedProblem, list[str]]:
        """Add the values the wording implies; return the problem with them and the constraints fired."""
        state = self.constraints.resolve(problem, retrieved_cases, trace)
        return replace(problem, quantities=state.quantities), state.fired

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
