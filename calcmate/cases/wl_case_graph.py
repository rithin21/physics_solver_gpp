"""The case graph the GNN runs on: cases linked to their WL-nearest cases.

Nodes are cases; each case gets an edge to its top-k cases by WL kernel
(structure-map similarity), weighted by the kernel value, then the edge set
is made symmetric. A new question is not added to the stored graph: it is
linked to its own top-k cases at query time (``query_neighbours``), so no
retraining is needed for new questions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calcmate.config import WL_CASE_GRAPH_PATH

DEFAULT_K = 10


def knn_adjacency(similarity: np.ndarray, k: int = DEFAULT_K, extra: np.ndarray | None = None,
                  extra_k: int = 0) -> np.ndarray:
    """Symmetric weighted adjacency from a square similarity matrix.

    ``extra`` optionally adds each node's top-``extra_k`` neighbours under a
    second similarity (e.g. semantic) - an ablation switch. Self-loops are
    excluded here; the GAT adds its own.
    """
    n = similarity.shape[0]
    adjacency = np.zeros((n, n), dtype="float32")

    def add(sim: np.ndarray, kk: int) -> None:
        if kk <= 0:
            return
        masked = sim.copy()
        np.fill_diagonal(masked, -np.inf)
        top = np.argpartition(-masked, min(kk, n - 1) - 1, axis=1)[:, :kk]
        rows = np.repeat(np.arange(n), top.shape[1])
        cols = top.ravel()
        adjacency[rows, cols] = np.maximum(adjacency[rows, cols], np.clip(similarity[rows, cols], 1e-3, None))

    add(similarity, k)
    if extra is not None:
        add(extra, extra_k)
    return np.maximum(adjacency, adjacency.T)


def query_neighbours(similarities: list[np.ndarray], k: int = DEFAULT_K, exclude: set[int] | None = None) -> list[int]:
    """Union of the top-k cases under each similarity row (best first),
    skipping ``exclude`` (e.g. the query's own case during evaluation)."""
    exclude = exclude or set()
    chosen: list[int] = []
    for row in similarities:
        order = np.argsort(-row, kind="stable")
        taken = 0
        for index in order:
            if taken == k:
                break
            if int(index) in exclude:
                continue
            taken += 1
            if int(index) not in chosen:
                chosen.append(int(index))
    return chosen


def save_case_graph(case_ids: list[str], adjacency: np.ndarray, path: Path = WL_CASE_GRAPH_PATH) -> None:
    rows, cols = np.nonzero(np.triu(adjacency))
    edges = [[case_ids[i], case_ids[j], round(float(adjacency[i, j]), 4)] for i, j in zip(rows, cols)]
    path.write_text(json.dumps({"nodes": case_ids, "edges": edges}), encoding="utf-8")


def load_case_graph(path: Path = WL_CASE_GRAPH_PATH) -> tuple[list[str], np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = data["nodes"]
    index = {cid: i for i, cid in enumerate(ids)}
    adjacency = np.zeros((len(ids), len(ids)), dtype="float32")
    for a, b, w in data["edges"]:
        adjacency[index[a], index[b]] = adjacency[index[b], index[a]] = w
    return ids, adjacency
