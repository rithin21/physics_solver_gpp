"""Backend "gnn": the case GNN as a retriever.

Ranks cases by the GNN's attention for this question and also exposes the
full vote (``vote``) so the case fallback can compose a recipe from the
voted parts. Needs a trained model (``python -m scripts.train_case_gnn``)
that matches the current case dataset; otherwise construction raises and
the factory falls back to TF-IDF.
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.config import CASE_GNN_PATH
from calcmate.models import ExtractedProblem, RetrievedCase
from calcmate.retrieval.loading import case_from_dict


class GnnCaseRetriever:
    def __init__(self, cases: list[dict], graph=None, path=CASE_GNN_PATH) -> None:
        from calcmate.gnn.voter import CaseVoter
        from calcmate.knowledge import load_default_graph

        self.voter = CaseVoter.load(cases, graph or load_default_graph(), path)
        self._cases = {c["case_id"]: case_from_dict(c) for c in cases}

    def vote(self, problem: ExtractedProblem):
        return self.voter.vote(problem)

    def cases_from_vote(self, vote, top_k: int = 3) -> list[RetrievedCase]:
        return [
            replace(self._cases[n.case_id], score=n.attention,
                    score_breakdown={"attention": n.attention, "wl": n.wl, "semantic": n.semantic})
            for n in vote.neighbours[:top_k]
        ]

    def retrieve(self, problem: ExtractedProblem, top_k: int = 3) -> list[RetrievedCase]:
        return self.cases_from_vote(self.vote(problem), top_k)
