"""Freeze the evaluation splits and query sets.

Run:  python -m scripts.build_eval_sets
      python -m scripts.build_eval_sets --cases path/to/cases.jsonl --splits path/to/splits.json --out-dir path/to/eval
Re-run after the case dataset changes. ``--splits`` (``{"train": [...], "val": [...],
"test": [...]}``) fixes the test fold to the dataset's own test split; train+val are
divided into 5 stratified CV folds.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from calcmate.cases.eval_sets import EVAL_DIR, build_queries, build_splits, load_cases_arg, save_eval_sets
from calcmate.knowledge import load_default_graph


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", help="case files/directories (default: the app corpus)")
    ap.add_argument("--splits", help="external splits.json with a 'test' list")
    ap.add_argument("--out-dir", default=str(EVAL_DIR))
    args = ap.parse_args()

    graph = load_default_graph()
    cases = load_cases_arg(args.cases)
    test_ids = None
    if args.splits:
        external = json.loads(Path(args.splits).read_text(encoding="utf-8"))
        known = {c["case_id"] for c in cases}
        test_ids = set(external.get("test", [])) & known
        print(f"external split: test {len(test_ids)} (of {len(external.get('test', []))} listed)")
    splits = build_splits(cases, graph, test_ids=test_ids)
    queries = build_queries(cases, graph)
    save_eval_sets(splits, queries, Path(args.out_dir))

    print(f"{len(cases)} cases, {len(set(splits['recipe'].values()))} recipes")
    print(f"test fold: {len(splits['test'])}   cv folds: {[len(f) for f in splits['folds']]}")
    kinds = Counter(q["kind"] for q in queries)
    lost = sum(1 for q in queries if q["kind"] == "paraphrase" and q["cue_lost"])
    print(f"queries: {dict(kinds)}   paraphrases that hide a constraint from the app: {lost}")
    print(f"written to {args.out_dir}")


if __name__ == "__main__":
    main()
