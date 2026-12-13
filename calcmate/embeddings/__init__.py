"""Node features for the case graph: structural (WL) + semantic (sentence model)."""

from calcmate.embeddings.fusion import fixed_fusion, make_fusion_encoder
from calcmate.embeddings.semantic import SEM_DIM, SemanticEncoder, case_semantic_vectors
from calcmate.embeddings.structural import (
    WL_DIM,
    WLIndex,
    case_histogram,
    query_histogram,
    structural_vectors,
)

__all__ = [
    "SEM_DIM",
    "WL_DIM",
    "SemanticEncoder",
    "WLIndex",
    "case_histogram",
    "case_semantic_vectors",
    "fixed_fusion",
    "make_fusion_encoder",
    "query_histogram",
    "structural_vectors",
]
