"""Which solved cases the fallback tries, in which order.

* Without a vote: the retrieved cases (already ranked), then the node2vec
  structural neighbours of the top ones - cases solved the same way that
  weren't a direct text match.
* With a GNN vote: the voted neighbours, by attention.
"""

from __future__ import annotations

from calcmate.cases import load_embeddings, nearest_cases
from calcmate.models import RetrievedCase

EXPAND_FROM_TOP = 2      # how many retrieved cases seed the node2vec expansion
NEIGHBOURS_PER_SEED = 5  # node2vec neighbours taken from each seed


class Node2VecCandidates:
    def __init__(self) -> None:
        self._embeddings: dict[str, list[float]] | None = None  # loaded on first use

    def ordered(self, retrieved_cases: list[RetrievedCase], known_ids, expand_top_k: int = NEIGHBOURS_PER_SEED) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()

        def add(case_id: str) -> None:
            if case_id in known_ids and case_id not in seen:
                ordered.append(case_id)
                seen.add(case_id)

        for case in retrieved_cases:
            add(case.case_id)
        embeddings = self._node2vec_embeddings()
        for case in retrieved_cases[:EXPAND_FROM_TOP]:
            for neighbour_id, _similarity in nearest_cases(case.case_id, embeddings, top_k=expand_top_k):
                add(neighbour_id)
        return ordered

    def _node2vec_embeddings(self) -> dict[str, list[float]]:
        if self._embeddings is None:
            self._embeddings = load_embeddings()
        return self._embeddings


def vote_candidates(vote, known_ids) -> list[str]:
    """The GNN's neighbour cases, highest attention first."""
    return [n.case_id for n in vote.neighbours if n.case_id in known_ids]
