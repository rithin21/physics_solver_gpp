"""Training the case GNN.

Training signal - leave-self-out voting: every pool case is asked as a
question (clean, with a given dropped, and paraphrased) with *itself*
removed from its neighbours, and the attention vote over the remaining
neighbours must reproduce the case's recipe parts (binary cross-entropy
per part).

Related modules: query_cache (question inputs), baselines (kNN / retriever
voters), metrics (score_votes).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from calcmate.gnn.features import CaseBank, QueryBatch
from calcmate.gnn.metrics import score_votes
from calcmate.gnn.parts import PartVocabulary
from calcmate.gnn.query_cache import QueryCache, problems_for
from calcmate.gnn.vote import CaseGNN, GNNConfig
from calcmate.gnn.voter import CaseVoter

DEFAULT_KIND_WEIGHTS = {"clean": 3.0, "drop_given": 1.0, "paraphrase": 1.0}


def _tensors(batch: QueryBatch):
    return [torch.from_numpy(x) for x in (batch.wl, batch.sem, batch.nbr, batch.mask, batch.nbr_wl, batch.nbr_sem)]


@dataclass
class TrainResult:
    model: CaseGNN
    history: list[tuple[int, float, float | None]]  # (epoch, train loss, val parts-exact)
    best_epoch: int


def train_gnn(bank: CaseBank, cache: QueryCache, train_ids: list[str], config: GNNConfig,
              epochs: int = 150, lr: float = 3e-3, weight_decay: float = 1e-4, seed: int = 0,
              val: tuple[CaseBank, list[str]] | None = None, eval_every: int = 10,
              kind_weights: dict[str, float] | None = None) -> TrainResult:
    """``kind_weights`` scales each query's loss by its kind (default: clean
    questions count 3x, so robustness on corrupted questions isn't bought
    with accuracy on clean ones). Early stopping uses the mean of the
    per-kind parts-exact scores, so no kind dominates by sheer count."""
    kind_weights = kind_weights or DEFAULT_KIND_WEIGHTS
    torch.manual_seed(seed)
    model = CaseGNN(config)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    case_by_id = {c["case_id"]: c for c in bank.cases}
    batch = cache.batch(bank, train_ids, leave_self_out=True, config=config)
    labels = torch.from_numpy(bank.vocab.multi_hot([case_by_id[cache.by_id[q]["case_id"]] for q in train_ids], bank.graph))
    weights = torch.tensor([kind_weights.get(cache.by_id[q]["kind"], 1.0) for q in train_ids])[:, None]
    tensors = _tensors(batch)
    case_wl, case_sem = torch.from_numpy(bank.wl), torch.from_numpy(bank.sem)
    adjacency, parts = torch.from_numpy(bank.adjacency), torch.from_numpy(bank.parts)

    history, best, best_state, best_epoch = [], -1.0, None, epochs
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        h = model.case_embeddings(case_wl, case_sem, adjacency)
        votes, _ = model.vote(h, parts, *tensors)
        loss = torch.nn.functional.binary_cross_entropy(votes.clamp(1e-4, 1 - 1e-4), labels, weight=weights)
        loss.backward()
        opt.step()
        score = None
        if val is not None and (epoch % eval_every == 0 or epoch == epochs):
            vbank, vids = val
            voter = CaseVoter(vbank, model)
            per_kind = []
            for kind in sorted({cache.by_id[q]["kind"] for q in vids}):
                kids = [q for q in vids if cache.by_id[q]["kind"] == kind]
                per_kind.append(score_votes(voter.vote_many(*problems_for(cache, kids, vbank)), cache, kids, vbank)["parts_exact"])
            score = sum(per_kind) / len(per_kind)
            model.train()
            if score > best:
                best, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append((epoch, float(loss.detach()), score))
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model.eval(), history, best_epoch)


def pool_bank(full: CaseBank, case_ids: set[str]) -> CaseBank:
    """A bank of just these cases, with the part vocabulary rebuilt from them."""
    indices = [i for i, cid in enumerate(full.case_ids) if cid in case_ids]
    sub = full.subset(indices)
    sub.vocab = PartVocabulary(sub.cases, full.graph)
    sub.parts = sub.vocab.multi_hot(sub.cases, full.graph)
    return sub
