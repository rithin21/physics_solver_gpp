"""Convert the free-text kinematics question dataset into schema-v2 cases.

Run:
    python -m scripts.convert_question_dataset                       # defaults below
    python -m scripts.convert_question_dataset --src X.json --out-dir DIR --limit 50

No LLM. For every question with a single numeric answer:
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
question groups kept together) and report.json (skip reasons).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from calcmate.question_import import convert_row, init_worker, make_splits

DEFAULT_SRC = Path(r"g:\My Drive\sem4\gpp\dataset_viewers\final_dataset\kinematics_final.json")
DEFAULT_OUT = Path(r"g:\My Drive\sem4\gpp\gpp_dversion\dataset_export")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    rows = json.loads(Path(args.src).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    with Pool(args.workers, initializer=init_worker) as pool:
        results = pool.map(convert_row, rows, chunksize=8)

    cases = [r["case"] for r in results if r["status"] == "ok"]
    skipped = Counter(r["status"] for r in results if r["status"] != "ok")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases_v2.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n",
                                        encoding="utf-8")
    splits = make_splits(cases)
    (out / "splits.json").write_text(json.dumps(splits, indent=1), encoding="utf-8")
    by_subtopic = Counter(c["concept"] for c in cases)
    report = {"source_rows": len(rows), "written": len(cases), "skipped": dict(skipped.most_common()),
              "written_by_subtopic": dict(by_subtopic.most_common()),
              "calculus_cases": sum("functions" in c for c in cases),
              "splits": {k: len(v) for k, v in splits.items()}}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
