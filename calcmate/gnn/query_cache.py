"""Evaluation questions as GNN inputs, computed once per run.

A question's WL histogram and sentence embedding don't depend on which case
pool it is asked against, so they are cached here and reused for every CV
fold, baseline and model.
"""

from __future__ import annotations

import numpy as np

from calcmate.cases.eval_sets import query_to_problem
from calcmate.gnn.features import CaseBank, QueryBatch
from calcmate.gnn.vote import GNNConfig


class QueryCache:
    """WL histograms + sentence embeddings for every eval query, computed
    once per run (they don't depend on the case pool)."""

    def __init__(self, bank: CaseBank, queries: list[dict], cases: list[dict] | None = None) -> None:
        """``cases``: every case the queries come from (default: the bank's)."""
        self.cases = {c["case_id"]: c for c in (cases if cases is not None else bank.cases)}
        self.by_id = {q["query_id"]: q for q in queries}
        problems = [query_to_problem(q) for q in queries]
        histograms, sem = bank.query_inputs(problems)
        self.inputs = {q["query_id"]: (h, sem[i]) for i, (q, h) in enumerate(zip(queries, histograms))}

    def batch(self, bank: CaseBank, query_ids: list[str], leave_self_out: bool, config: GNNConfig) -> QueryBatch:
        queries = [self.by_id[qid] for qid in query_ids]
        exclude = [{q["case_id"]} if leave_self_out else set() for q in queries]
        histograms = [self.inputs[qid][0] for qid in query_ids]
        sem = np.stack([self.inputs[qid][1] for qid in query_ids]) if query_ids else np.zeros((0, bank.sem.shape[1]), "float32")
        return bank.queries([query_to_problem(q) for q in queries], exclude, config.use_wl, config.use_sem,
                            precomputed=(histograms, sem))


def problems_for(cache: QueryCache, query_ids: list[str], bank: CaseBank):
    """(problems, exclude, precomputed) for vote_many; the query's own case is
    always excluded (a no-op when it isn't in the bank)."""
    queries = [cache.by_id[q] for q in query_ids]
    histograms = [cache.inputs[q][0] for q in query_ids]
    sem = np.stack([cache.inputs[q][1] for q in query_ids])
    return [query_to_problem(q) for q in queries], [{q["case_id"]} for q in queries], (histograms, sem)


def query_ids_for(cache: QueryCache, case_ids: set[str], kinds: tuple[str, ...]) -> list[str]:
    return [qid for qid, q in cache.by_id.items() if q["case_id"] in case_ids and q["kind"] in kinds]
