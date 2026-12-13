"""How good a set of votes is, per question kind."""

from __future__ import annotations

from collections import Counter, defaultdict

from calcmate.cases.eval_sets import recipe_key
from calcmate.gnn.features import CaseBank
from calcmate.gnn.parts import case_parts
from calcmate.gnn.query_cache import QueryCache
from calcmate.gnn.voter import Vote

VOTE_THRESHOLD = 0.5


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
