"""Train the case GNN (GAT over the WL case graph, attention kNN voting).

Run:
    python -m scripts.build_eval_sets          # once, or after the case dataset changes
    python -m scripts.train_case_gnn           # CV report + model trained on every non-test case
    python -m scripts.train_case_gnn --ablations
    python -m scripts.train_case_gnn --deploy  # final model on ALL cases (for the server)

Writes data/cases/case_gnn.pt and data/cases/wl_case_graph.json. Retrain after the case dataset changes.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from calcmate.cases.eval_sets import EVAL_DIR, load_cases_arg, load_eval_sets
from calcmate.cases.wl_case_graph import save_case_graph
from calcmate.config import CASE_GNN_PATH, WL_CASE_GRAPH_PATH
from calcmate.gnn.features import CaseBank
from calcmate.gnn.parts import PartVocabulary
from calcmate.gnn.baselines import similarity_votes
from calcmate.gnn.metrics import score_votes
from calcmate.gnn.query_cache import QueryCache, problems_for, query_ids_for
from calcmate.gnn.training import pool_bank, train_gnn
from calcmate.gnn.vote import GNNConfig
from calcmate.gnn.voter import CaseVoter
from calcmate.knowledge import load_default_graph

KINDS = ("clean", "drop_given", "paraphrase")


def fmt(m: dict) -> str:
    return f"recipe@1 {m['recipe@1']:.3f}  parts {m['parts_exact']:.3f}  cue {m['cue_recall']:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prior-init", type=float, default=30.0, help="initial weight of the similarity prior in attention")
    ap.add_argument("--ablations", action="store_true", help="also cross-validate the ablation variants")
    ap.add_argument("--deploy", action="store_true", help="train the saved model on ALL cases, test fold included")
    ap.add_argument("--output", default=str(CASE_GNN_PATH))
    ap.add_argument("--cases", nargs="*", help="case files/directories (default: the app corpus)")
    ap.add_argument("--eval-dir", default=str(EVAL_DIR), help="from scripts.build_eval_sets")
    ap.add_argument("--graph-output", default=str(WL_CASE_GRAPH_PATH))
    args = ap.parse_args()

    t0 = time.time()
    graph = load_default_graph()
    cases = load_cases_arg(args.cases)
    splits, queries = load_eval_sets(Path(args.eval_dir))
    full = CaseBank(cases, graph, PartVocabulary(cases, graph), k=args.k)
    cache = QueryCache(full, queries)
    print(f"features ready: {len(cases)} cases, {len(queries)} queries ({time.time() - t0:.0f}s)")

    variants = {"gnn": GNNConfig(k=args.k, prior_init=args.prior_init)}
    if args.ablations:
        variants |= {
            "gnn-no-gat": GNNConfig(k=args.k, use_gat=False),
            "gnn-wl-only": GNNConfig(k=args.k, use_sem=False),
            "gnn-sem-only": GNNConfig(k=args.k, use_wl=False),
        }
    baselines = {
        "1-NN WL": dict(w_wl=1.0, w_sem=0.0, hard=True),
        "kNN WL": dict(w_wl=1.0, w_sem=0.0),
        "kNN semantic": dict(w_wl=0.0, w_sem=1.0),
        "kNN fused (0.5/0.5)": dict(w_wl=0.5, w_sem=0.5),
    }

    # ---- 5-fold CV on the non-test cases
    results: dict[str, dict[str, list[dict]]] = {}
    best_epochs = []
    for f, fold in enumerate(splits["folds"]):
        pool_ids = {cid for g, other in enumerate(splits["folds"]) if g != f for cid in other}
        pool = pool_bank(full, pool_ids)
        train_q = query_ids_for(cache, pool_ids, KINDS)
        for name, kw in baselines.items():
            for kind in KINDS:
                vids = query_ids_for(cache, set(fold), (kind,))
                results.setdefault(name, {}).setdefault(kind, []).append(
                    score_votes(similarity_votes(pool, cache, vids, **kw), cache, vids, pool))
        for name, config in variants.items():
            val_ids = query_ids_for(cache, set(fold), KINDS)
            res = train_gnn(pool, cache, train_q, config, epochs=args.epochs, seed=args.seed, val=(pool, val_ids))
            if name == "gnn":
                best_epochs.append(res.best_epoch)
            voter = CaseVoter(pool, res.model)
            for kind in KINDS:
                vids = query_ids_for(cache, set(fold), (kind,))
                results.setdefault(name, {}).setdefault(kind, []).append(
                    score_votes(voter.vote_many(*problems_for(cache, vids, pool)), cache, vids, pool))
        print(f"fold {f + 1}/5 done ({time.time() - t0:.0f}s)")

    print("\n5-fold CV (mean over folds)")
    for kind in KINDS:
        print(f"  [{kind}]")
        for name, per_kind in results.items():
            ms = per_kind[kind]
            mean = {k: statistics.fmean(m[k] for m in ms if m[k] == m[k]) if any(m[k] == m[k] for m in ms) else float("nan")
                    for k in ("recipe@1", "parts_exact", "cue_recall")}
            print(f"    {name:<22} {fmt(mean)}")

    # ---- final model
    epochs = int(statistics.median(best_epochs)) if best_epochs else args.epochs
    final_ids = {c["case_id"] for c in cases} if args.deploy else {
        cid for fold in splits["folds"] for cid in fold}
    pool = pool_bank(full, final_ids)
    res = train_gnn(pool, cache, query_ids_for(cache, final_ids, KINDS), variants["gnn"], epochs=epochs, seed=args.seed)
    CaseVoter(pool, res.model).save(Path(args.output), extra={
        "trained_on": "all" if args.deploy else "non-test", "epochs": epochs, "k": args.k})
    save_case_graph(pool.case_ids, pool.adjacency, Path(args.graph_output))
    print(f"\nsaved {args.output} and {args.graph_output}: trained on {'ALL' if args.deploy else 'non-test'} cases "
          f"({len(final_ids)}), {epochs} epochs ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
