"""Evaluate the case GNN against the kNN / TF-IDF baselines.

Run (after scripts.build_eval_sets and scripts.train_case_gnn):
    python -m scripts.evaluate_case_graph
    python -m scripts.evaluate_case_graph --skip-e2e

  A  retrieval on the held-out TEST fold (the saved model never saw it):
     recipe@1, parts-exact, hidden-constraint recall - per query kind
  B  novel recipes (leave-one-recipe-out): all cases of a recipe are removed
     from the case bank, and the composer must rebuild exactly that recipe
     from parts other recipes use. Uses the saved model's weights (they hold
     nothing recipe-specific; the removed cases are absent from the bank).
  C  end-to-end through the real pipeline, schema-v2 questions (they carry
     values and the recorded answer): correct / WRONG / unresolved for
     TF-IDF vs GNN-strict vs GNN-flagged. Each question's own case is
     removed from the case pool first, so nothing can borrow its answer.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from collections import Counter, defaultdict

os.environ["CALCMATE_USE_DSPY_NARRATOR"] = "0"  # deterministic, no network

from calcmate.cases.corpus import case_recipe  # noqa: E402
from calcmate.cases.eval_sets import EVAL_DIR, load_cases_arg, load_eval_sets, query_to_problem, recipe_key  # noqa: E402
from calcmate.config import CASE_GNN_PATH, Settings  # noqa: E402
from calcmate.gnn.compose import RecipeComposer  # noqa: E402
from calcmate.gnn.baselines import retriever_votes, similarity_votes  # noqa: E402
from calcmate.gnn.metrics import score_votes  # noqa: E402
from calcmate.gnn.query_cache import QueryCache, problems_for, query_ids_for  # noqa: E402
from calcmate.gnn.training import pool_bank  # noqa: E402
from calcmate.gnn.voter import CaseVoter  # noqa: E402
from calcmate.knowledge import load_default_graph  # noqa: E402
from calcmate.models import ExtractedProblem  # noqa: E402
from calcmate.pipeline import CalcMatePipeline  # noqa: E402
from calcmate.reasoning.constraints import constraint_implies  # noqa: E402
from calcmate.retrieval import TfidfCaseRetriever  # noqa: E402
from calcmate.units import convert  # noqa: E402

KINDS = ("clean", "drop_given", "paraphrase")
TOLERANCE = 0.02


def fmt(m: dict) -> str:
    cue = f"{m['cue_recall']:.3f} (n={m['n_cue']})" if m["n_cue"] else "  -  "
    return f"n={m['n']:<4} recipe@1 {m['recipe@1']:.3f}  parts {m['parts_exact']:.3f}  hidden-constraint recall {cue}"


# ---------------------------------------------------------------- A

def section_a(voter: CaseVoter, cache: QueryCache, test_ids: set[str]) -> None:
    print("\n[A] retrieval on the held-out test fold")
    bank = voter.bank
    tfidf = TfidfCaseRetriever(cases=bank.cases)
    for kind in KINDS:
        qids = query_ids_for(cache, test_ids, (kind,))
        rows = {
            "1-NN WL": similarity_votes(bank, cache, qids, 1.0, 0.0, hard=True),
            "kNN WL": similarity_votes(bank, cache, qids, 1.0, 0.0),
            "kNN semantic": similarity_votes(bank, cache, qids, 0.0, 1.0),
            "kNN fused 0.5/0.5": similarity_votes(bank, cache, qids, 0.5, 0.5),
            "TF-IDF (current)": retriever_votes(bank, cache, qids, tfidf),
            "GNN": voter.vote_many(*problems_for(cache, qids, bank)),
        }
        print(f"  [{kind}]")
        for name, votes in rows.items():
            print(f"    {name:<18} {fmt(score_votes(votes, cache, qids, bank))}")


# ---------------------------------------------------------------- B

def _composed_recipe(recipe, graph) -> tuple:
    used = {s for eq in recipe.chain for s in dict(graph.nodes_by_type("equation"))[eq]["symbols"]}
    meanings = frozenset(
        (s, float(v)) for cid in recipe.applied_constraints for s, v in constraint_implies(graph, cid).items() if s in used
    )
    return tuple(recipe.chain), meanings


def section_b(voter: CaseVoter, cache: QueryCache, cases: list[dict], graph) -> None:
    print("\n[B] novel recipes: leave-one-recipe-out (composer must rebuild a recipe no remaining case has)")
    by_recipe: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        by_recipe[recipe_key(case, graph)].append(case)
    composers = {m: RecipeComposer(graph, mode=m) for m in ("strict", "flagged")}
    tally: dict[str, Counter] = defaultdict(Counter)
    pool_ids = set(voter.bank.case_ids)
    for key, members in sorted(by_recipe.items()):
        member_ids = {c["case_id"] for c in members}
        bank = pool_bank(voter.bank, pool_ids - member_ids)
        sub_voter = CaseVoter(bank, voter.model)
        for kind in ("clean", "paraphrase"):
            qids = query_ids_for(cache, member_ids, (kind,))
            if not qids:
                continue
            votes = sub_voter.vote_many(*problems_for(cache, qids, bank))
            for qid, vote in zip(qids, votes):
                query = cache.by_id[qid]
                case = next(c for c in members if c["case_id"] == query["case_id"])
                _, eqs, meanings = case_recipe(case, graph)
                truth = (tuple(eqs), meanings)
                problem = query_to_problem(query)
                t = tally[kind]
                t["n"] += 1
                for mode, composer in composers.items():
                    recipe = composer.compose(problem, vote.part_scores, vote.constraint_ids)
                    if recipe is None:
                        t[f"{mode}: none"] += 1
                    elif _composed_recipe(recipe, graph) == truth:
                        t[f"{mode}: rebuilt" + (" (with assumptions)" if recipe.assumptions else " (text alone)")] += 1
                    else:
                        t[f"{mode}: different recipe"] += 1
    for kind, t in tally.items():
        print(f"  [{kind}] queries: {t.pop('n')}")
        for k in sorted(t):
            print(f"    {k:<40} {t[k]}")


# ---------------------------------------------------------------- C

class _Replay:
    """Extractor replaying one query's givens (in their stated units)."""

    query: dict = {}

    def extract(self, text: str) -> ExtractedProblem:
        return query_to_problem({**self.query, "problem_text": text})


class _LeaveOut:
    """Wraps a retriever so the query's own case is never returned."""

    def __init__(self, inner, voter: CaseVoter | None = None) -> None:
        self.inner, self.voter, self.exclude = inner, voter, ""
        if voter is not None:
            self.vote = self._vote
            self.cases_from_vote = inner.cases_from_vote

    def _vote(self, problem):
        return self.voter.vote_many([problem], exclude=[{self.exclude}])[0]

    def retrieve(self, problem, top_k: int = 3):
        return [c for c in self.inner.retrieve(problem, top_k + 1) if c.case_id != self.exclude][:top_k]


def _expected(query: dict) -> float | None:
    """The recorded answer, in the unit the question asks for (the pipeline
    converts its answer to that unit in phase 7b)."""
    value = (query.get("final_answer") or {}).get("value")
    return None if value is None else float(value)


def section_c(cases: list[dict], cache: QueryCache, test_ids: set[str], model_path: Path) -> None:
    print("\n[C] end-to-end pipeline (schema-v2 questions, own case removed from the pool)")
    from calcmate.retrieval.gnn import GnnCaseRetriever

    by_id = {c["case_id"]: c for c in cases}
    queries = [q for q in cache.by_id.values() if "givens" in by_id[q["case_id"]] and _expected(q) is not None
               and all(g.get("value") is not None for g in q["givens"].values())]
    gnn = GnnCaseRetriever(cases, path=model_path)
    setups = {
        "TF-IDF (current)": (_LeaveOut(TfidfCaseRetriever(cases=cases)), "strict"),
        "GNN strict": (_LeaveOut(gnn, gnn.voter), "strict"),
        "GNN flagged": (_LeaveOut(gnn, gnn.voter), "flagged"),
    }
    for name, (retriever, mode) in setups.items():
        extractor = _Replay()
        pipeline = CalcMatePipeline(extractor=extractor, retriever=retriever,
                                    settings=Settings(gnn_assumption_mode=mode, use_dspy_narrator=False))
        solver = pipeline.components.fallback_solver
        full_pool = dict(solver.cases_by_id)
        results: dict[tuple[str, bool], Counter] = defaultdict(Counter)
        wrong_examples = []
        for query in queries:
            extractor.query = query
            retriever.exclude = query["case_id"]
            solver.cases_by_id = {k: v for k, v in full_pool.items() if k != query["case_id"]}
            try:
                solution = pipeline.solve(query["problem_text"])
            except Exception as exc:  # noqa: BLE001 - a crash is a result
                outcome = "error"
                wrong_examples.append(f"{query['query_id']}: {type(exc).__name__}: {exc}")
            else:
                expected = _expected(query)
                got = solution.answer_value
                expected_unit = (query.get("final_answer") or {}).get("unit", "")
                if got is not None and solution.answer_unit != expected_unit:  # same value, other unit (m vs km)
                    converted = convert(got, solution.answer_unit, expected_unit)
                    got = converted if converted is not None else got
                if solution.was_unresolved:
                    outcome = "unresolved"
                elif got is not None and abs(got - expected) <= TOLERANCE * max(abs(expected), 1e-9):
                    outcome = "correct (fallback)" if solution.fallback_case_id else "correct (graph solver)"
                elif got is not None and abs(got - expected) <= 0.03 * max(abs(expected), 1e-9) + 5e-5:
                    outcome = "near"  # within 3%: g = 9.8 vs a stated 10, or 4-dp display rounding
                else:
                    outcome = "WRONG"
                    wrong_examples.append(f"{query['query_id']}: got {got} {solution.answer_unit}, expected {expected:g} "
                                          f"{(query.get('final_answer') or {}).get('unit', '')}"
                                          + (f" via {solution.fallback_case_id}" if solution.fallback_case_id else ""))
            for scope in (False, True):
                if not scope or query["case_id"] in test_ids:
                    results[(query["kind"], scope)][outcome] += 1
        print(f"  {name}")
        for kind in KINDS:
            for scope in (False, True):
                r = results[(kind, scope)]
                n = sum(r.values())
                if not n:
                    continue
                label = f"{kind}{' (test fold)' if scope else ''}"
                print(f"    {label:<24} n={n:<4} graph {r['correct (graph solver)']:<4} fallback {r['correct (fallback)']:<4} "
                      f"WRONG {r['WRONG']:<3} near(<=3%) {r['near']:<3} unresolved {r['unresolved']:<4} errors {r['error']}")
        for line in wrong_examples[:12]:
            print(f"      ! {line}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-novel", action="store_true")
    ap.add_argument("--cases", nargs="*", help="case files/directories (default: the app corpus)")
    ap.add_argument("--eval-dir", default=str(EVAL_DIR))
    ap.add_argument("--model", default=str(CASE_GNN_PATH))
    args = ap.parse_args()
    t0 = time.time()
    graph = load_default_graph()
    cases = load_cases_arg(args.cases)
    splits, queries = load_eval_sets(Path(args.eval_dir))
    voter = CaseVoter.load(cases, graph, Path(args.model))
    trained_on = getattr(voter, "training_info", {}).get("trained_on")
    test_ids = set(splits["test"])
    if trained_on != "non-test" or test_ids & set(voter.bank.case_ids):
        print("WARNING: the saved model was trained on test-fold cases; section A is not a held-out score. "
              "Retrain without --deploy for evaluation.")
    cache = QueryCache(voter.bank, queries, cases)
    print(f"ready ({time.time() - t0:.0f}s): model trained on {trained_on}, {len(voter.bank.case_ids)} cases")
    section_a(voter, cache, test_ids)
    if not args.skip_novel:
        section_b(voter, cache, cases, graph)
        print(f"  ({time.time() - t0:.0f}s)")
    if not args.skip_e2e:
        section_c(cases, cache, test_ids, Path(args.model))
    print(f"\ndone ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
