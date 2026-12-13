"""The trained case GNN at runtime: question -> neighbour votes.

``CaseVoter.vote(problem)`` returns the neighbour cases with their attention
weights and the vote for every recipe part. It never solves anything; the
composer (``calcmate.gnn.compose``) and the case fallback do that.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from calcmate.config import CASE_GNN_PATH
from calcmate.gnn.features import CaseBank
from calcmate.gnn.parts import PartVocabulary, case_parts
from calcmate.models import ExtractedProblem


@dataclass(frozen=True)
class Neighbour:
    case_id: str
    attention: float
    wl: float
    semantic: float


@dataclass(frozen=True)
class Vote:
    neighbours: list[Neighbour]            # by attention, highest first
    part_scores: dict[str, float]          # part token -> vote in [0, 1]
    constraint_ids: dict[str, list[str]]   # meaning token -> constraint ids expressing it

    def top_parts(self, prefix: str, n: int = 3) -> list[tuple[str, float]]:
        parts = [(t, s) for t, s in self.part_scores.items() if t.startswith(prefix) and s > 0]
        return sorted(parts, key=lambda kv: -kv[1])[:n]

    def describe(self) -> str:
        """One line for the phase trace."""
        cons = ", ".join(f"{t[2:]} ({s:.2f})" for t, s in self.top_parts("c:")) or "none"
        eqs = ", ".join(f"{t[2:]} ({s:.2f})" for t, s in self.top_parts("e:")) or "none"
        nbrs = ", ".join(f"{n.case_id} ({n.attention:.2f})" for n in self.neighbours[:3])
        return f"GNN vote - constraints: {cons}; equations: {eqs}; top neighbours (attention): {nbrs}."


def corpus_hash(cases: list[dict], graph) -> str:
    payload = sorted((c["case_id"], c.get("problem_text", ""), case_parts(c, graph)) for c in cases)
    return hashlib.sha1(json.dumps(payload).encode()).hexdigest()[:16]


class CaseVoter:
    def __init__(self, bank: CaseBank, model) -> None:
        self.bank = bank
        self.model = model.eval()
        import torch

        with torch.no_grad():
            self._case_h = model.case_embeddings(
                torch.from_numpy(bank.wl), torch.from_numpy(bank.sem), torch.from_numpy(bank.adjacency)
            )

    def vote(self, problem: ExtractedProblem) -> Vote:
        return self.vote_many([problem])[0]

    def vote_many(self, problems: list[ExtractedProblem], exclude: list[set[str]] | None = None,
                  precomputed=None) -> list[Vote]:
        import torch

        c = self.model.config
        batch = self.bank.queries(problems, exclude, c.use_wl, c.use_sem, precomputed)
        with torch.no_grad():
            votes, attention = self.model.vote(
                self._case_h, torch.from_numpy(self.bank.parts), torch.from_numpy(batch.wl),
                torch.from_numpy(batch.sem), torch.from_numpy(batch.nbr), torch.from_numpy(batch.mask),
                torch.from_numpy(batch.nbr_wl), torch.from_numpy(batch.nbr_sem),
            )
        out: list[Vote] = []
        for q in range(len(batch)):
            neighbours = [
                Neighbour(self.bank.case_ids[batch.nbr[q, j]], float(attention[q, j]),
                          float(batch.nbr_wl[q, j]), float(batch.nbr_sem[q, j]))
                for j in np.argsort(-attention[q].numpy(), kind="stable") if batch.mask[q, j]
            ]
            scores = {t: float(votes[q, i]) for i, t in enumerate(self.bank.vocab.tokens) if votes[q, i] > 0}
            out.append(Vote(neighbours, scores, self.bank.vocab.constraint_ids))
        return out

    # ---- persistence

    def save(self, path: Path = CASE_GNN_PATH, extra: dict | None = None) -> None:
        import torch

        torch.save({
            "config": asdict(self.model.config),
            "state_dict": self.model.state_dict(),
            "case_ids": self.bank.case_ids,
            "corpus_hash": corpus_hash(self.bank.cases, self.bank.graph),
            "histograms": [dict(h) for h in self.bank.histograms],
            "vocab": self.bank.vocab.tokens,
            "extra": extra or {},
        }, path)

    @classmethod
    def load(cls, cases: list[dict], graph, path: Path = CASE_GNN_PATH) -> "CaseVoter":
        """Load a trained model for this exact case pool. Raises if the model
        was trained on a different corpus (retrain with scripts.train_case_gnn)."""
        import torch

        from calcmate.gnn.vote import CaseGNN, GNNConfig

        blob = torch.load(path, map_location="cpu", weights_only=False)
        by_id = {c["case_id"]: c for c in cases}
        missing = [cid for cid in blob["case_ids"] if cid not in by_id]
        if missing:
            raise ValueError(f"{path.name} was trained on cases not in the corpus (e.g. {missing[:3]}); retrain it.")
        pool = [by_id[cid] for cid in blob["case_ids"]]
        if corpus_hash(pool, graph) != blob["corpus_hash"]:
            raise ValueError(f"{path.name} is stale: the case dataset changed since training; retrain it.")
        vocab = PartVocabulary(pool, graph)
        if vocab.tokens != blob["vocab"]:
            raise ValueError(f"{path.name} has a different part vocabulary; retrain it.")
        config = GNNConfig(**blob["config"])
        bank = CaseBank(pool, graph, vocab, histograms=[Counter(h) for h in blob["histograms"]], k=config.k)
        model = CaseGNN(config)
        model.load_state_dict(blob["state_dict"])
        voter = cls(bank, model)
        voter.training_info = blob.get("extra", {})
        return voter
