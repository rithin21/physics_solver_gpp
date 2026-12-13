"""Untrained voters the GNN is compared against: similarity-weighted kNN over
the same neighbour sets, and any CaseRetriever (e.g. TF-IDF) as a voter."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from calcmate.cases.eval_sets import query_to_problem
from calcmate.gnn.features import CaseBank, QueryBatch
from calcmate.gnn.parts import case_parts
from calcmate.gnn.query_cache import QueryCache
from calcmate.gnn.vote import GNNConfig
from calcmate.gnn.voter import Neighbour, Vote


def similarity_votes(bank: CaseBank, cache: QueryCache, query_ids: list[str], w_wl: float, w_sem: float,
                     temperature: float = 10.0, hard: bool = False) -> list[Vote]:
    """Untrained kNN: attention = softmax(temperature * (w_wl*wl + w_sem*sem))
    over the same neighbour sets the GNN sees; ``hard`` = 1-nearest-neighbour."""
    config = GNNConfig(use_wl=w_wl > 0, use_sem=w_sem > 0)
    batch = cache.batch(bank, query_ids, leave_self_out=True, config=config)
    sim = w_wl * batch.nbr_wl + w_sem * batch.nbr_sem
    sim = np.where(batch.mask, sim, -np.inf)
    if hard:
        attention = np.zeros_like(sim)
        attention[np.arange(len(sim)), sim.argmax(1)] = 1.0
    else:
        e = np.exp(temperature * (sim - sim.max(1, keepdims=True)))
        attention = e / e.sum(1, keepdims=True)
    return votes_from_attention(bank, batch, attention)


def retriever_votes(bank: CaseBank, cache: QueryCache, query_ids: list[str], retriever, k: int = 10) -> list[Vote]:
    """Any CaseRetriever (e.g. TF-IDF) as a voter: its scores, normalised."""
    out = []
    parts = {c["case_id"]: case_parts(c, bank.graph) for c in bank.cases}
    for qid in query_ids:
        query = cache.by_id[qid]
        found = [c for c in retriever.retrieve(query_to_problem(query), top_k=k + 1) if c.case_id != query["case_id"]][:k]
        total = sum(max(c.score, 0.0) for c in found) or 1.0
        scores: dict[str, float] = defaultdict(float)
        neighbours = []
        for c in found:
            w = max(c.score, 0.0) / total
            neighbours.append(Neighbour(c.case_id, w, 0.0, 0.0))
            for p in parts.get(c.case_id, []):
                scores[p] += w
        out.append(Vote(neighbours, dict(scores), bank.vocab.constraint_ids))
    return out


def votes_from_attention(bank: CaseBank, batch: QueryBatch, attention: np.ndarray) -> list[Vote]:
    votes = np.einsum("qk,qkp->qp", attention, bank.parts[batch.nbr])
    out = []
    for q in range(len(batch)):
        order = np.argsort(-attention[q], kind="stable")
        neighbours = [Neighbour(bank.case_ids[batch.nbr[q, j]], float(attention[q, j]),
                                float(batch.nbr_wl[q, j]), float(batch.nbr_sem[q, j])) for j in order if batch.mask[q, j]]
        out.append(Vote(neighbours, {t: float(votes[q, i]) for i, t in enumerate(bank.vocab.tokens) if votes[q, i] > 0},
                        bank.vocab.constraint_ids))
    return out
