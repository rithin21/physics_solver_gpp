"""Structural embedding: a problem's WL structure map as a vector.

Two views of the same thing:
  * ``WLIndex`` - exact WL kernel (cosine over WL histograms) between a query
    and every case, via one sparse matrix product;
  * ``structural_vectors`` - fixed-size feature-hashed vectors
    (``calcmate.wl.wl_vector``), the GNN's structural input.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from calcmate.wl import wl_histogram, wl_vector
from calcmate.wl_graph import case_to_wl_graph, query_to_wl_graph

WL_DIM = 512


def case_histogram(case, graph) -> Counter:
    return wl_histogram(*case_to_wl_graph(case, graph))


def query_histogram(problem, graph) -> Counter:
    return wl_histogram(*query_to_wl_graph(problem, graph))


def structural_vectors(histograms: list[Counter], dim: int = WL_DIM) -> np.ndarray:
    """L2-normalised feature-hashed WL vectors, one row per histogram."""
    return np.stack([wl_vector(h, dim) for h in histograms]).astype("float32")


class WLIndex:
    """Exact WL kernel between queries and a fixed set of case histograms."""

    def __init__(self, histograms: list[Counter]) -> None:
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.preprocessing import normalize

        self._vectorizer = DictVectorizer()
        self._normalize = normalize
        self.matrix = normalize(self._vectorizer.fit_transform([dict(h) for h in histograms]))

    def kernel(self, histograms: list[Counter]) -> np.ndarray:
        """``(len(histograms), n_cases)`` WL kernel values in [0, 1]."""
        queries = self._normalize(self._vectorizer.transform([dict(h) for h in histograms]))
        return np.asarray((queries @ self.matrix.T).todense(), dtype="float32")

    def pairwise(self) -> np.ndarray:
        return np.asarray((self.matrix @ self.matrix.T).todense(), dtype="float32")
