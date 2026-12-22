"""Train / val / test split of the converted cases: stratified by recipe,
70 / 10 / 20, with a question's variants (same group_id) kept together.

``pinned`` ({case_id: part}, e.g. an earlier export's splits) keeps those
cases where they were, so a grown dataset's test fold still contains the old
one and results stay comparable; new groups fill each recipe up to 70/10/20."""

from __future__ import annotations

import random
from collections import defaultdict

from calcmate.cases.corpus import normalize_case
from calcmate.cases.eval_sets import recipe_key
from calcmate.knowledge import load_default_graph


def make_splits(cases: list[dict], seed: int = 13, pinned: dict[str, str] | None = None) -> dict:
    graph = load_default_graph()
    groups: dict[str, list[str]] = defaultdict(list)
    recipe_of_group: dict[str, str] = {}
    for case in cases:
        g = case["source"]["group_id"]
        groups[g].append(case["case_id"])
        recipe_of_group.setdefault(g, recipe_key(normalize_case(case), graph))
    by_recipe: dict[str, list[str]] = defaultdict(list)
    for g, key in recipe_of_group.items():
        by_recipe[key].append(g)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    pinned_part = {g: next((pinned[c] for c in ids if c in pinned), None) for g, ids in groups.items()} if pinned else {}
    for key in sorted(by_recipe):
        gs = sorted(by_recipe[key])
        rng.shuffle(gs)
        n = len(gs)
        n_test = round(n * 0.2) if n >= 3 else 0
        n_val = round(n * 0.1) if n >= 5 else 0
        if pinned_part:
            fixed = [g for g in gs if pinned_part.get(g)]
            for g in fixed:
                split[pinned_part[g]] += groups[g]
            n_test -= sum(pinned_part[g] == "test" for g in fixed)
            n_val -= sum(pinned_part[g] == "val" for g in fixed)
            gs = [g for g in gs if not pinned_part.get(g)]
            n_test, n_val = max(n_test, 0), max(n_val, 0)
        for i, g in enumerate(gs):
            part = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            split[part] += groups[g]
    return {k: sorted(v) for k, v in split.items()}
