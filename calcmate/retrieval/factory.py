"""Pick a retriever backend by name (Factory).

Any backend that fails to load degrades to InMemoryCaseRetriever, so a
missing optional dependency never stops the server from starting. The
"gnn" backend degrades to TF-IDF first (with a warning saying why - usually
a missing or stale model: run `python -m scripts.train_case_gnn`).
"""

from __future__ import annotations

import warnings

from calcmate.retrieval.base import CaseRetriever
from calcmate.retrieval.faiss_retriever import FaissCaseRetriever
from calcmate.retrieval.memory import InMemoryCaseRetriever
from calcmate.retrieval.tfidf import TfidfCaseRetriever


def create_retriever(backend: str, cases: list[dict]) -> CaseRetriever:
    if backend == "memory":
        return InMemoryCaseRetriever()
    if backend == "gnn":
        try:
            from calcmate.retrieval.gnn import GnnCaseRetriever  # torch is only imported for this backend

            return GnnCaseRetriever(cases)
        except Exception as exc:  # noqa: BLE001 - any load failure falls back
            warnings.warn(f"GNN retriever unavailable ({exc}); falling back to TF-IDF.", RuntimeWarning, stacklevel=2)
    try:
        if backend == "faiss":
            return FaissCaseRetriever()
        return TfidfCaseRetriever(cases=cases)  # default, including unknown names
    except Exception:  # noqa: BLE001 - any load failure falls back
        return InMemoryCaseRetriever()
