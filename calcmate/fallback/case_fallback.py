"""Phase 5b: solve by borrowing the method of a similar solved case.

Only engaged after the graph solver fails. CaseFallbackSolver coordinates
three collaborators, each in its own module:

  composing.VoteRecipeComposer   GNN backend: compose a recipe from the vote
  candidates                     which cases to try, in which order
  borrowing.CaseMethodBorrower   try one case's equations (+ implied values
                                 only if the text corroborates them)

The graph stays authoritative whenever it can solve a problem; this is a
safety net, and it always reports which case it used. The answer is then
re-verified by the pipeline (phase 5c).
"""

from __future__ import annotations

from calcmate.cases import load_all_cases
from calcmate.fallback.borrowing import CaseMethodBorrower
from calcmate.fallback.candidates import NEIGHBOURS_PER_SEED, Node2VecCandidates, vote_candidates
from calcmate.fallback.composing import VoteRecipeComposer
from calcmate.fallback.result import FallbackResult
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, PhaseTrace, RetrievedCase
from calcmate.phases import Phase


class CaseFallbackSolver:
    def __init__(
        self,
        graph: PhysicsKnowledgeGraph,
        cases_by_id: dict[str, dict] | None = None,
        assumption_mode: str = "strict",
    ) -> None:
        self.graph = graph
        self.assumption_mode = assumption_mode
        self.cases_by_id = (
            cases_by_id if cases_by_id is not None else {case["case_id"]: case for case in load_all_cases()}
        )
        self.borrower = CaseMethodBorrower(graph)
        self.composer = VoteRecipeComposer(graph, assumption_mode)
        self.node2vec = Node2VecCandidates()

    def solve(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase],
        trace: list[PhaseTrace],
        vote=None,
    ) -> FallbackResult | None:
        if vote is not None:
            composed = self.composer.compose(problem, vote, trace)
            if composed is not None:
                return composed
            candidate_ids = vote_candidates(vote, self.cases_by_id)
        else:
            candidate_ids = self.candidate_case_ids(retrieved_cases)

        for case_id in candidate_ids:
            case = self.cases_by_id[case_id]
            if case.get("unknown") != problem.target:
                continue
            result = self.borrower.try_case(problem, case)
            if result is not None:
                trace.append(PhaseTrace.ok(
                    Phase.CASE_FALLBACK,
                    f"Graph solver could not reach {problem.target!r}; borrowed the method "
                    f"from similar case {case_id!r} instead.",
                ))
                return result

        trace.append(PhaseTrace.blocked(
            Phase.CASE_FALLBACK,
            f"None of {len(candidate_ids)} candidate case(s) could solve target {problem.target!r}.",
        ))
        return None

    def candidate_case_ids(self, retrieved_cases: list[RetrievedCase], expand_top_k: int = NEIGHBOURS_PER_SEED) -> list[str]:
        """Retrieved cases first (already ranked), then the node2vec
        neighbours of the top retrieved cases, without duplicates."""
        return self.node2vec.ordered(retrieved_cases, self.cases_by_id, expand_top_k)
