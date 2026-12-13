"""Semantic embedding: what the problem text *says*, from a sentence model.

The model loads lazily (it is only needed by the GNN backend and its
scripts) and case embeddings are cached on disk keyed by case_id.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calcmate.config import DEFAULT_EMBEDDING_MODEL, SEMANTIC_EMBEDDINGS_PATH

SEM_DIM = 384  # all-MiniLM-L6-v2


class SemanticEncoder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised sentence embeddings, one row per text."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


def _ids_path(path: Path) -> Path:
    return path.with_suffix(".ids.json")


def case_semantic_vectors(
    cases: list[dict],
    encoder: SemanticEncoder | None = None,
    path: Path = SEMANTIC_EMBEDDINGS_PATH,
) -> np.ndarray:
    """Embeddings for ``cases`` (in order), reusing the on-disk cache for any
    case whose id and text are unchanged, and refreshing the cache."""
    cached: dict[str, np.ndarray] = {}
    if path.exists() and _ids_path(path).exists():
        keys = json.loads(_ids_path(path).read_text(encoding="utf-8"))
        matrix = np.load(path)
        cached = {key: matrix[i] for i, key in enumerate(keys)}

    keys = [f"{c['case_id']}::{c['problem_text']}" for c in cases]
    missing = [i for i, key in enumerate(keys) if key not in cached]
    if missing:
        encoder = encoder or SemanticEncoder()
        fresh = encoder.encode([cases[i]["problem_text"] for i in missing])
        for row, i in enumerate(missing):
            cached[keys[i]] = fresh[row]
        matrix = np.stack([cached[key] for key in keys])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, matrix)
        _ids_path(path).write_text(json.dumps(keys), encoding="utf-8")
    return np.stack([cached[key] for key in keys]).astype("float32")
