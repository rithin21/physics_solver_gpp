"""Turning cases and questions into GNN inputs.

``CaseBank`` holds everything per case (WL histogram, WL vector, semantic
vector, recipe parts) plus the WL case graph. ``CaseBank.queries`` turns
questions into the query-side tensors, including each question's
neighbour cases. Training, evaluation and the live retriever all go
through here, so a question is featurised the same way everywhere.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from calcmate.cases.wl_case_graph import DEFAULT_K, knn_adjacency, query_neighbours
from calcmate.embeddings import (
    SemanticEncoder,
    WLIndex,
    case_histogram,
    case_semantic_vectors,
    query_histogram,
    structural_vectors,
)
from calcmate.gnn.parts import PartVocabulary
from calcmate.models import ExtractedProblem
from calcmate.retrieval.loading import case_from_dict


@dataclass
class QueryBatch:
    wl: np.ndarray        # (Q, wl_dim)
    sem: np.ndarray       # (Q, sem_dim)
    nbr: np.ndarray       # (Q, K) case indices (padded with 0)
    mask: np.ndarray      # (Q, K) bool
    nbr_wl: np.ndarray    # (Q, K) WL kernel
    nbr_sem: np.ndarray   # (Q, K) semantic cosine

    def __len__(self) -> int:
        return self.wl.shape[0]


class CaseBank:
    def __init__(self, cases: list[dict], graph, vocab: PartVocabulary, encoder: SemanticEncoder | None = None,
                 histograms: list[Counter] | None = None, semantic: np.ndarray | None = None,
                 k: int = DEFAULT_K) -> None:
        self.cases = cases
        self.graph = graph
        self.vocab = vocab
        self.k = k
        self.encoder = encoder or SemanticEncoder()
        self.case_ids = [c["case_id"] for c in cases]
        self.histograms = histograms if histograms is not None else [
            case_histogram(case_from_dict(c), graph) for c in cases
        ]
        self.wl = structural_vectors(self.histograms)
        self.sem = semantic if semantic is not None else case_semantic_vectors(cases, self.encoder)
        self.parts = vocab.multi_hot(cases, graph)
        self.wl_index = WLIndex(self.histograms)
        self.wl_sim = self.wl_index.pairwise()
        self.sem_sim = self.sem @ self.sem.T
        self.adjacency = knn_adjacency(self.wl_sim, k)

    def subset(self, indices: list[int]) -> "CaseBank":
        """The same bank restricted to some cases (a training pool)."""
        sub = CaseBank.__new__(CaseBank)
        sub.cases = [self.cases[i] for i in indices]
        sub.graph, sub.vocab, sub.k, sub.encoder = self.graph, self.vocab, self.k, self.encoder
        sub.case_ids = [self.case_ids[i] for i in indices]
        sub.histograms = [self.histograms[i] for i in indices]
        sub.wl, sub.sem, sub.parts = self.wl[indices], self.sem[indices], self.parts[indices]
        sub.wl_index = WLIndex(sub.histograms)
        sub.wl_sim = self.wl_sim[np.ix_(indices, indices)]
        sub.sem_sim = self.sem_sim[np.ix_(indices, indices)]
        sub.adjacency = knn_adjacency(sub.wl_sim, self.k)
        return sub

    # ---- queries

    def query_inputs(self, problems: list[ExtractedProblem]) -> tuple[list[Counter], np.ndarray]:
        histograms = [query_histogram(p, self.graph) for p in problems]
        sem = self.encoder.encode([p.raw_text for p in problems])
        return histograms, sem

    def queries(self, problems: list[ExtractedProblem], exclude: list[set[str]] | None = None,
                use_wl: bool = True, use_sem: bool = True,
                precomputed: tuple[list[Counter], np.ndarray] | None = None) -> QueryBatch:
        histograms, sem = precomputed if precomputed is not None else self.query_inputs(problems)
        wl_sim = self.wl_index.kernel(histograms)
        sem_sim = sem @ self.sem.T
        index_of = {cid: i for i, cid in enumerate(self.case_ids)}
        rows: list[list[int]] = []
        for q in range(len(histograms)):
            skip = {index_of[c] for c in (exclude[q] if exclude else set()) if c in index_of}
            sims = ([wl_sim[q]] if use_wl else []) + ([sem_sim[q]] if use_sem else [])
            rows.append(query_neighbours(sims, self.k, skip))
        width = max(1, max(len(r) for r in rows))
        nbr = np.zeros((len(rows), width), dtype="int64")
        mask = np.zeros((len(rows), width), dtype=bool)
        for q, r in enumerate(rows):
            nbr[q, :len(r)] = r
            mask[q, :len(r)] = True
        take = np.arange(len(rows))[:, None]
        return QueryBatch(
            wl=structural_vectors(histograms), sem=sem.astype("float32"), nbr=nbr, mask=mask,
            nbr_wl=np.where(mask, wl_sim[take, nbr], 0.0).astype("float32"),
            nbr_sem=np.where(mask, sem_sim[take, nbr], 0.0).astype("float32"),
        )
