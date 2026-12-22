"""Convert the free-text kinematics question dataset into schema-v2 cases.

Run:
    python -m scripts.convert_question_dataset                       # defaults below
    python -m scripts.convert_question_dataset --src X.json --out-dir DIR --limit 50

No LLM. Each row first becomes its sub-questions (question_import/answers.py:
the dataset's answer_value; else the number in the answer text; a multi-part
question becomes one sub-question per part). For every sub-question:
  1. parse the quantities stated in the text (number + unit) and the answer's unit;
  2. propose symbol assignments (u/v/s/..., u0/theta/x/..., omega/alpha/...),
     ranked by cue words around each number ("initial", "reaches", "height of");
  3. solve each with the app's OWN deterministic machinery (ConstraintResolver
     + ForwardChainingSolver, or the calculus engine for a function of time);
  4. keep the case only if the solver reproduces the dataset's answer, and
     only if every best-ranked matching assignment agrees on the recipe
     (otherwise it is ambiguous and skipped).
The exported reasoning_program is the solver's own dependency chain, and
final_answer is the solver's value (converted to the answer's unit), so
`python -m scripts.replay_validate <out>/cases_v2.jsonl` re-derives every case.

The logic lives in calcmate/question_import/; this file is only the CLI.

Writes <out-dir>/cases_v2.jsonl, splits.json (stratified 70/10/20 by recipe,
question groups kept together; --pin-splits keeps an earlier export's cases in
their split) and report.json (skip reasons). --no-recover / --no-split / --no-mcq turn the
answer-text recovery / multi-part splitting / multiple choice off (to measure each step).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from calcmate.question_import import convert_row_all, init_worker, make_splits

DEFAULT_SRC = Path(r"g:\My Drive\sem4\gpp\dataset_viewers\final_dataset\kinematics_final.json")
DEFAULT_OUT = Path(r"g:\My Drive\sem4\gpp\gpp_dversion\dataset_export")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-recover", action="store_true", help="only use the dataset's answer_value (the 614-case run)")
    ap.add_argument("--no-split", action="store_true", help="don't split multi-part questions")
    ap.add_argument("--no-mcq", action="store_true", help="skip multiple-choice questions")
    ap.add_argument("--no-symbolic", action="store_true", help="skip formula answers (\"express a in terms of u, d\")")
    ap.add_argument("--pin-splits", help="an earlier export's splits.json: keep those cases in their split")
    args = ap.parse_args()

    rows = json.loads(Path(args.src).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    convert = partial(convert_row_all, split=not args.no_split, recover=not args.no_recover, mcq=not args.no_mcq,
                      symbolic=not args.no_symbolic)
    with Pool(args.workers, initializer=init_worker) as pool:
        results = [r for per_row in pool.map(convert, rows, chunksize=8) for r in per_row]

    cases = [r["case"] for r in results if r["status"] == "ok"]
    skipped = Counter(r["status"] for r in results if r["status"] != "ok")
    rows_used = {r["row"] for r in results if r["status"] == "ok"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases_v2.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n",
                                        encoding="utf-8")
    pinned = None
    if args.pin_splits:
        pinned = {cid: part for part, ids in json.loads(Path(args.pin_splits).read_text(encoding="utf-8")).items()
                  for cid in ids}
    splits = make_splits(cases, pinned=pinned)
    (out / "splits.json").write_text(json.dumps(splits, indent=1), encoding="utf-8")
    by_subtopic = Counter(c["concept"] for c in cases)
    report = {"source_rows": len(rows), "rows_used": len(rows_used), "written": len(cases),
              "by_answer_source": dict(Counter(c["source"].get("answer_source", "answer_value") for c in cases)),
              "skipped": dict(skipped.most_common()),
              "written_by_subtopic": dict(by_subtopic.most_common()),
              "calculus_cases": sum("functions" in c for c in cases),
              "splits": {k: len(v) for k, v in splits.items()}}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
