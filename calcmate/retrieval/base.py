"""The retriever interface and the structural score every backend shares."""

from __future__ import annotations

from typing import Protocol

from calcmate.models import ExtractedProblem, RetrievedCase


class CaseRetriever(Protocol):
    def retrieve(self, problem: ExtractedProblem, top_k: int = 3) -> list[RetrievedCase]:
        ...


class VotingRetriever(CaseRetriever, Protocol):
    """A retriever that can also report a vote over recipe parts (the GNN
    backend). The case fallback uses the vote to compose a recipe."""

    def vote(self, problem: ExtractedProblem):
        ...

    def cases_from_vote(self, vote, top_k: int = 3) -> list[RetrievedCase]:
        ...


def is_voting(retriever: object) -> bool:
    return callable(getattr(retriever, "vote", None)) and callable(getattr(retriever, "cases_from_vote", None))


def structural_score(problem: ExtractedProblem, case: RetrievedCase) -> float:
    """Shared knowns + same target + same domain (one point each)."""
    overlap = len(set(problem.quantities) & case.known_symbols)
    unknown_match = 1 if problem.target == case.unknown else 0
    domain_match = 1 if problem.domain_hint == case.domain else 0
    return float(overlap + unknown_match + domain_match)


# Hybrid score = SEMANTIC_WEIGHT * text similarity + STRUCTURAL_WEIGHT * structure.
SEMANTIC_WEIGHT = 0.7
STRUCTURAL_WEIGHT = 0.3


def hybrid_score(semantic: float, structural: float) -> float:
    return semantic * SEMANTIC_WEIGHT + structural * STRUCTURAL_WEIGHT
