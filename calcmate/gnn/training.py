"""Training and scoring the case GNN (used by scripts/train_case_gnn.py and
scripts/evaluate_case_graph.py).

Training signal - leave-self-out voting: every pool case is asked as a
question (clean, with a given dropped, and paraphrased) with *itself*
removed from its neighbours, and the attention vote over the remaining
neighbours must reproduce the case's recipe parts (binary cross-entropy
per part).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from calcmate.cases.eval_sets import query_to_problem, recipe_key
from calcmate.gnn.features import CaseBank, QueryBatch
from calcmate.gnn.parts import PartVocabulary, case_parts
from calcmate.gnn.vote import CaseGNN, GNNConfig
from calcmate.gnn.voter import CaseVoter, Neighbour, Vote

VOTE_THRESHOLD = 0.5
DEFAULT_KIND_WEIGHTS = {"clean": 3.0, "drop_given": 1.0, "paraphrase": 1.0}


# ---------------------------------------------------------------- query inputs

class QueryCache:
    """WL histograms + sentence embeddings for every eval query, computed
    once per run (they don't depend on the case pool)."""

    def __init__(self, bank: CaseBank, queries: list[dict], cases: list[dict] | None = None) -> None:
        """``cases``: every case the queries come from (default: the bank's)."""
        self.cases = {c["case_id"]: c for c in (cases if cases is not None else bank.cases)}
        self.by_id = {q["query_id"]: q for q in queries}
        problems = [query_to_problem(q) for q in queries]
        histograms, sem = bank.query_inputs(problems)
        self.inputs = {q["query_id"]: (h, sem[i]) for i, (q, h) in enumerate(zip(queries, histograms))}

    def batch(self, bank: CaseBank, query_ids: list[str], leave_self_out: bool, config: GNNConfig) -> QueryBatch:
        queries = [self.by_id[qid] for qid in query_ids]
        exclude = [{q["case_id"]} if leave_self_out else set() for q in queries]
        histograms = [self.inputs[qid][0] for qid in query_ids]
        sem = np.stack([self.inputs[qid][1] for qid in query_ids]) if query_ids else np.zeros((0, bank.sem.shape[1]), "float32")
        return bank.queries([query_to_problem(q) for q in queries], exclude, config.use_wl, config.use_sem,
                            precomputed=(histograms, sem))


def _tensors(batch: QueryBatch):
    return [torch.from_numpy(x) for x in (batch.wl, batch.sem, batch.nbr, batch.mask, batch.nbr_wl, batch.nbr_sem)]


# ---------------------------------------------------------------- training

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
                per_kind.append(score_votes(voter.vote_many(*_problems(cache, kids, vbank)), cache, kids, vbank)["parts_exact"])
            score = sum(per_kind) / len(per_kind)
            model.train()
            if score > best:
                best, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append((epoch, float(loss.detach()), score))
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model.eval(), history, best_epoch)


def _problems(cache: QueryCache, query_ids: list[str], bank: CaseBank):
    """(problems, exclude, precomputed) for vote_many; the query's own case is
    always excluded (a no-op when it isn't in the bank)."""
    queries = [cache.by_id[q] for q in query_ids]
    histograms = [cache.inputs[q][0] for q in query_ids]
    sem = np.stack([cache.inputs[q][1] for q in query_ids])
    return [query_to_problem(q) for q in queries], [{q["case_id"]} for q in queries], (histograms, sem)


# ---------------------------------------------------------------- baselines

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
    return _votes_from_attention(bank, batch, attention)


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


def _votes_from_attention(bank: CaseBank, batch: QueryBatch, attention: np.ndarray) -> list[Vote]:
    votes = np.einsum("qk,qkp->qp", attention, bank.parts[batch.nbr])
    out = []
    for q in range(len(batch)):
        order = np.argsort(-attention[q], kind="stable")
        neighbours = [Neighbour(bank.case_ids[batch.nbr[q, j]], float(attention[q, j]),
                                float(batch.nbr_wl[q, j]), float(batch.nbr_sem[q, j])) for j in order if batch.mask[q, j]]
        out.append(Vote(neighbours, {t: float(votes[q, i]) for i, t in enumerate(bank.vocab.tokens) if votes[q, i] > 0},
                        bank.vocab.constraint_ids))
    return out


# ---------------------------------------------------------------- scoring

def score_votes(votes: list[Vote], cache: QueryCache, query_ids: list[str], bank: CaseBank) -> dict[str, float]:
    """recipe@1      the recipe with the most attention mass is the right one
    parts_exact      parts voted >= 0.5 are exactly the case's parts
    cue_recall       (paraphrases that hid a constraint) every hidden
                     constraint meaning got a vote >= 0.5"""
    graph = bank.graph
    case_of = {c["case_id"]: c for c in bank.cases}
    recipe_cache: dict[str, str] = {}

    def recipe_of(case: dict) -> str:
        if case["case_id"] not in recipe_cache:
            recipe_cache[case["case_id"]] = recipe_key(case, graph)
        return recipe_cache[case["case_id"]]

    all_cases = cache.cases  # the query's own case may be outside the bank
    hits = Counter()
    n_cue = 0
    for vote, qid in zip(votes, query_ids):
        query = cache.by_id[qid]
        case = all_cases[query["case_id"]]
        mass: dict[str, float] = defaultdict(float)
        for n in vote.neighbours:
            mass[recipe_of(case_of[n.case_id])] += n.attention
        if mass and max(mass, key=mass.get) == recipe_of(case):
            hits["recipe@1"] += 1
        truth = set(case_parts(case, graph))
        voted = {t for t, s in vote.part_scores.items() if s >= VOTE_THRESHOLD}
        hits["parts_exact"] += voted == truth
        if query.get("cue_lost"):
            n_cue += 1
            hidden = {t for t in truth if t.startswith("c:")}
            hits["cue_recall"] += all(vote.part_scores.get(t, 0.0) >= VOTE_THRESHOLD for t in hidden)
    n = max(len(query_ids), 1)
    return {"n": len(query_ids), "recipe@1": hits["recipe@1"] / n, "parts_exact": hits["parts_exact"] / n,
            "cue_recall": hits["cue_recall"] / n_cue if n_cue else float("nan"), "n_cue": n_cue}


def query_ids_for(cache: QueryCache, case_ids: set[str], kinds: tuple[str, ...]) -> list[str]:
    return [qid for qid, q in cache.by_id.items() if q["case_id"] in case_ids and q["kind"] in kinds]


def pool_bank(full: CaseBank, case_ids: set[str]) -> CaseBank:
    """A bank of just these cases, with the part vocabulary rebuilt from them."""
    indices = [i for i, cid in enumerate(full.case_ids) if cid in case_ids]
    sub = full.subset(indices)
    sub.vocab = PartVocabulary(sub.cases, full.graph)
    sub.parts = sub.vocab.multi_hot(sub.cases, full.graph)
    return sub
