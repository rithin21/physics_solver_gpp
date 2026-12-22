"""Bucket the sub-questions the converter could not reproduce, by reason.

Run:
    python -m scripts.triage_conversion                      # all rows
    python -m scripts.triage_conversion --limit 200 --out ../dataset_export_steps/triage

Writes <out>/triage.jsonl (one line per failed sub-question: id, bucket,
detail, question, answer) and prints the bucket counts. See
calcmate/question_import/triage.py for what each bucket means.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from calcmate.question_import import init_worker
from calcmate.question_import.answers import expand_row
from calcmate.question_import.triage import diagnose
from scripts.convert_question_dataset import DEFAULT_SRC


def _diagnose_row(row: dict) -> list[dict]:
    subs, _ = expand_row(row)
    out = []
    for sub in subs:
        found = diagnose(sub)
        if found is not None:
            out.append({"id": sub["id"], **found, "subtopic": sub.get("subtopic"), "question": sub["question"],
                        "answer": [sub.get("answer_value"), sub.get("answer_unit")],
                        "answer_source": sub.get("answer_source", "answer_value")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(Path(DEFAULT_SRC).parents[2] / "gpp_dversion" / "dataset_export_steps" / "triage"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    rows = json.loads(Path(args.src).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    with Pool(args.workers, initializer=init_worker) as pool:
        failed = [f for per_row in pool.map(_diagnose_row, rows, chunksize=4) for f in per_row]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "triage.jsonl").write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in failed) + "\n",
                                      encoding="utf-8")
    counts = Counter(f["bucket"] for f in failed)
    by_source = Counter((f["bucket"], f["answer_source"]) for f in failed)
    print(f"{len(failed)} sub-questions not reproduced")
    for bucket, n in counts.most_common():
        split = ", ".join(f"{src} {m}" for (b, src), m in sorted(by_source.items()) if b == bucket)
        print(f"  {bucket:22s} {n:5d}   ({split})")


if __name__ == "__main__":
    main()
