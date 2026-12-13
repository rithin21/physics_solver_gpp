"""Train / val / test split of the converted cases: stratified by recipe,
70 / 10 / 20, with a question's variants (same group_id) kept together."""

from __future__ import annotations

import random
from collections import defaultdict

from calcmate.cases.corpus import normalize_case
from calcmate.cases.eval_sets import recipe_key
from calcmate.knowledge import load_default_graph


def make_splits(cases: list[dict], seed: int = 13) -> dict:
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
    for key in sorted(by_recipe):
        gs = sorted(by_recipe[key])
        rng.shuffle(gs)
        n = len(gs)
        n_test = round(n * 0.2) if n >= 3 else 0
        n_val = round(n * 0.1) if n >= 5 else 0
        for i, g in enumerate(gs):
            part = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            split[part] += groups[g]
    return {k: sorted(v) for k, v in split.items()}
