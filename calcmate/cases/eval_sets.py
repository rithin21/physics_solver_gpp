"""Frozen evaluation data for case retrieval / the case GNN.

  * splits: a stratified (by canonical recipe) held-out test fold plus five
    cross-validation folds over the rest, so every model is compared on the
    same cases;
  * queries: every case as a question, in three forms -
      clean       the case's own text and knowns
      drop_given  one known removed (an extraction that missed a value)
      paraphrase  constraint cue phrases reworded so the app's trigger
                  phrases no longer fire ("maximum height" -> "highest point")

Built by ``python -m scripts.build_eval_sets`` into ``data/eval/``.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from calcmate.cases.corpus import case_recipe, known_symbol_set
from calcmate.config import CASE_DIR, DATA_DIR
from calcmate.models import ExtractedProblem, Quantity
from calcmate.reasoning.constraints import ConstraintResolver
from calcmate.symbols import UNIT_BY_SYMBOL

EVAL_DIR = DATA_DIR / "eval"  # not under data/cases: tools glob that for case files
SPLITS_PATH = EVAL_DIR / "splits.json"
QUERIES_PATH = EVAL_DIR / "queries.jsonl"

N_FOLDS = 5
TEST_FRACTION = 0.2
SEED = 13

# Cue phrase -> a rewording the trigger phrases don't match. Longest first,
# so "starts from rest" is rewritten before the bare "from rest".
PARAPHRASES: list[tuple[str, str]] = [
    # replacements must stay OUTSIDE the graph's trigger phrases and meta rules
    ("decelerates to a stop", "slows until it halts"),
    ("decelerates to rest", "slows until it halts"),
    ("brakes to a stop", "brakes until it halts"),
    ("comes to a stop", "halts"),
    ("comes to rest", "halts"),
    ("starts from rest", "starts off motionless"),
    ("from rest", "while motionless"),
    ("maximum height", "apex"),
    ("thrown upward", "sent skyward"),
    ("thrown up", "sent skyward"),
    ("free fall", "unpowered descent"),
    ("dropped", "let go"),
    ("constant speed", "unchanging pace"),
    ("uniform motion", "unchanging pace"),
    ("towards each other", "head-on"),
    ("approaching each other", "head-on"),
    ("opposite directions", "contrary directions"),
    ("same direction", "one behind the other"),
    ("catches up", "draws level"),
    ("catch up", "draw level"),
]


def recipe_key(case: dict, graph) -> str:
    """A canonical recipe as a readable string: ``v|eq_v_u_at|u=0``."""
    unknown, equations, meanings = case_recipe(case, graph)
    parts = ",".join(sorted(f"{s}={v:g}" for s, v in meanings))
    return f"{unknown}|{'+'.join(equations)}|{parts}"


# ---------------------------------------------------------------- splits

def build_splits(cases: list[dict], graph, seed: int = SEED, test_ids: set[str] | None = None) -> dict:
    """``test_ids`` fixes the test fold (e.g. a dataset's own test split);
    otherwise ~20% of each recipe is held out."""
    rng = random.Random(seed)
    by_recipe: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        by_recipe[recipe_key(case, graph)].append(case["case_id"])

    test: list[str] = []
    rest: list[str] = []
    for key in sorted(by_recipe):
        ids = sorted(by_recipe[key])
        rng.shuffle(ids)
        # A recipe needs >= 3 cases before one is held out: the rest must
        # still be able to teach it.
        if test_ids is not None:
            test += [cid for cid in ids if cid in test_ids]
            rest += [cid for cid in ids if cid not in test_ids]
            continue
        n_test = round(len(ids) * TEST_FRACTION) if len(ids) >= 3 else 0
        test += ids[:n_test]
        rest += ids[n_test:]

    folds: list[list[str]] = [[] for _ in range(N_FOLDS)]
    position = 0
    rest_by_recipe: dict[str, list[str]] = defaultdict(list)
    recipe_of = {cid: key for key, ids in by_recipe.items() for cid in ids}
    for cid in rest:
        rest_by_recipe[recipe_of[cid]].append(cid)
    for key in sorted(rest_by_recipe):  # round-robin keeps every fold stratified
        for cid in rest_by_recipe[key]:
            folds[position % N_FOLDS].append(cid)
            position += 1
    return {"seed": seed, "test": sorted(test), "folds": [sorted(f) for f in folds], "recipe": recipe_of}


# ---------------------------------------------------------------- queries

def _paraphrase(text: str) -> str:
    out = text
    for phrase, replacement in PARAPHRASES:
        out = re.sub(rf"\b{re.escape(phrase)}\b", replacement, out, flags=re.IGNORECASE)
    return out


def _givens(case: dict) -> dict[str, dict]:
    stated = case.get("givens") or {}
    return {
        s: {"value": stated.get(s, {}).get("value"), "unit": stated.get(s, {}).get("unit", UNIT_BY_SYMBOL.get(s, ""))}
        for s in sorted(known_symbol_set(case))
    }


def build_queries(cases: list[dict], graph, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    resolver = ConstraintResolver.default(graph)
    queries: list[dict] = []
    for case in cases:
        base = {
            "case_id": case["case_id"],
            "target": case["unknown"],
            "final_answer": case.get("final_answer") or {},
            # multi-stage / calculus structure travels with every form of the question
            "phases": case.get("phases") or [],
            "functions": case.get("functions") or {},
        }
        givens = _givens(case)
        queries.append({**base, "query_id": f"{case['case_id']}#clean", "kind": "clean",
                        "problem_text": case["problem_text"], "givens": givens})

        if len(givens) >= 2:
            dropped = rng.choice(sorted(givens))
            queries.append({**base, "query_id": f"{case['case_id']}#drop_{dropped}", "kind": "drop_given",
                            "problem_text": case["problem_text"],
                            "givens": {s: g for s, g in givens.items() if s != dropped}, "dropped": dropped})

        reworded = _paraphrase(case["problem_text"])
        if reworded != case["problem_text"]:
            before = resolver.resolve(query_to_problem({"problem_text": case["problem_text"], "givens": givens,
                                                        "target": case["unknown"]}), []).fired
            after = resolver.resolve(query_to_problem({"problem_text": reworded, "givens": givens,
                                                       "target": case["unknown"]}), []).fired
            queries.append({**base, "query_id": f"{case['case_id']}#paraphrase", "kind": "paraphrase",
                            "problem_text": reworded, "givens": givens,
                            # True when rewording really hid a constraint from the app.
                            "cue_lost": sorted(set(before) - set(after))})
    return queries


def query_to_problem(query: dict) -> ExtractedProblem:
    """A query as the extraction stage would hand it on (values in their
    stated units; flat-schema cases have no values, so 1.0 stands in)."""
    quantities = {}
    for symbol, given in (query.get("givens") or {}).items():
        value = given.get("value")
        quantities[symbol] = Quantity(
            symbol, float(value) if value is not None else 1.0,
            given.get("unit") or UNIT_BY_SYMBOL.get(symbol, ""), query["problem_text"],
        )
    phases = [{k: ((v["value"], v["unit"]) if isinstance(v, dict) else v) for k, v in p.items()}
              for p in query.get("phases") or []]
    functions = {k: (v.get("expression", "") if isinstance(v, dict) else v)
                 for k, v in (query.get("functions") or {}).items()}
    return ExtractedProblem(raw_text=query["problem_text"], quantities=quantities, target=query["target"],
                            phases=phases, functions=functions)


# ---------------------------------------------------------------- io

def load_cases_arg(paths: list[str] | None) -> list[dict]:
    """Cases from ``--cases`` arguments (files and/or directories of
    *.jsonl); none given means the app's own corpus."""
    from calcmate.cases.corpus import load_all_cases

    if not paths:
        return load_all_cases()
    files = [Path(p) for p in paths if Path(p).is_file()]
    dirs = [Path(p) for p in paths if Path(p).is_dir()]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"--cases path(s) not found: {missing}")
    return load_all_cases(paths=files, directories=dirs)


def save_eval_sets(splits: dict, queries: list[dict], directory: Path = EVAL_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    directory = Path(directory)
    (directory / SPLITS_PATH.name).write_text(json.dumps(splits, indent=1), encoding="utf-8")
    (directory / QUERIES_PATH.name).write_text(
        "\n".join(json.dumps(q, sort_keys=True) for q in queries) + "\n", encoding="utf-8"
    )


def load_eval_sets(directory: Path = EVAL_DIR) -> tuple[dict, list[dict]]:
    directory = Path(directory)
    splits = json.loads((directory / SPLITS_PATH.name).read_text(encoding="utf-8"))
    queries = [json.loads(line) for line in (directory / QUERIES_PATH.name).read_text(encoding="utf-8").splitlines() if line.strip()]
    return splits, queries
