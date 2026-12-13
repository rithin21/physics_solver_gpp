"""Phases 5a, 2, 5b, 5c: only after the graph solver failed.

  5a  record why the graph solver stopped
  2   retrieve similar solved cases (deferred until now on purpose)
  5b  borrow a similar case's method
  5c  re-verify the borrowed answer - it gets *more* scrutiny, not less

If nothing passes, ctx.reasoning stays None and the attempt is reported as
unresolved: a wrong answer is worse than no answer here.
"""

from __future__ import annotations

from calcmate.fallback import CaseFallbackSolver
from calcmate.models import PhaseTrace, ReasoningResult
from calcmate.phases import Phase
from calcmate.pipeline.context import SolveContext
from calcmate.retrieval import CaseRetriever, is_voting
from calcmate.units import DimensionalVerifier

TOP_K_CASES = 3


class CaseFallbackStage:
    def __init__(self, retriever: CaseRetriever, fallback_solver: CaseFallbackSolver, verifier: DimensionalVerifier) -> None:
        self.retriever = retriever
        self.fallback_solver = fallback_solver
        self.verifier = verifier

    def run(self, ctx: SolveContext) -> None:
        problem = ctx.problem
        ctx.trace.append(PhaseTrace.blocked(                                                   # 5a
            Phase.GRAPH_SOLVER_FAILED,
            f"Knowledge graph could not solve for {problem.target!r} ({ctx.graph_error}). "
            "Retrieving similar cases to fall back on.",
        ))

        vote = None                                                                            # 2
        if is_voting(self.retriever):
            vote = self.retriever.vote(problem)
            ctx.retrieved_cases = self.retriever.cases_from_vote(vote, top_k=TOP_K_CASES)
            detail = f"Retrieved {len(ctx.retrieved_cases)} similar case(s). {vote.describe()}"
        else:
            ctx.retrieved_cases = self.retriever.retrieve(problem, top_k=TOP_K_CASES)
            detail = f"Retrieved {len(ctx.retrieved_cases)} similar case(s)."
        ctx.trace.append(PhaseTrace.ok(Phase.RETRIEVAL, detail))

        result = self.fallback_solver.solve(problem, ctx.retrieved_cases, ctx.trace, vote=vote)  # 5b
        if result is None:
            return

        report = self.verifier.verify(result.steps, problem.quantities)                       # 5c
        if not report.is_valid:
            ctx.trace.append(PhaseTrace.blocked(
                Phase.CASE_FALLBACK_REJECTED,
                f"Case {result.source_case_id!r} produced an answer that failed verification: {report.summary()}",
            ))
            return

        ctx.fallback_case_id = result.source_case_id
        ctx.reasoning = ReasoningResult(
            problem=problem,
            constraints_fired=result.applied_constraints,
            steps=result.steps,
            law_nodes=[step.law_node for step in result.steps],
            unit_validation=report.final_answer,
            phase_trace=[],
            was_under_constrained=True,
        )
