"""Phase 2: find solved cases similar to a problem (only after the graph fails).

Backends (chosen by create_retriever / CALCMATE_RETRIEVAL_BACKEND):
  tfidf  - TfidfCaseRetriever (default)
  faiss  - FaissCaseRetriever (optional dependencies, loaded on construction)
  memory - InMemoryCaseRetriever (tests / fallback)
  gnn    - GnnCaseRetriever (case GNN vote; needs scripts.train_case_gnn, else TF-IDF)
"""

from calcmate.retrieval.base import CaseRetriever, VotingRetriever, hybrid_score, is_voting, structural_score
from calcmate.retrieval.factory import create_retriever
from calcmate.retrieval.faiss_retriever import FaissCaseRetriever
from calcmate.retrieval.loading import case_from_dict, case_to_text, load_cases_dir, load_cases_jsonl
from calcmate.retrieval.memory import InMemoryCaseRetriever
from calcmate.retrieval.tfidf import TfidfCaseRetriever

__all__ = [
    "CaseRetriever",
    "FaissCaseRetriever",
    "InMemoryCaseRetriever",
    "TfidfCaseRetriever",
    "VotingRetriever",
    "case_from_dict",
    "case_to_text",
    "create_retriever",
    "hybrid_score",
    "is_voting",
    "load_cases_dir",
    "load_cases_jsonl",
    "structural_score",
]
