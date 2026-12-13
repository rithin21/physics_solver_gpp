# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

CalcMate is a neuro-symbolic physics tutor prototype for kinematics: straight-line SUVAT and relative motion, plus (added 2026-12-11) projectiles, 2D vector resultants, rotational kinematics, uniform circular motion, multi-stage motion and variable acceleration (calculus). The core design principle: **LLM involvement is narrowly boxed to two boundaries (extraction and narration); all physics reasoning, equation solving, unit handling, and validation is deterministic and inspectable code.** Never let an LLM call decide which equation to use, what a constraint implies, or what the numeric answer is — that logic belongs in `calcmate/reasoning/` and the knowledge graph.

## Commands

```powershell
# Install
pip install -r requirements.txt

# Run the server (needs GROQ_API_KEY; see .env)
python -m uvicorn calcmate.server:app --reload
# then open http://127.0.0.1:8000  (or run the React dev server: cd frontend; npm run dev -> :5173)

# Run all tests (fake extractor is injected, no network/API key needed)
python -m unittest discover -s tests

# Run a single test file / case
python -m unittest tests.test_reasoning
python -m unittest tests.test_reasoning.ReasoningTests.test_max_height_uses_graph_constraints_and_third_equation

# Score the reasoning half against the v2 corpus (no LLM)
python -m scripts.evaluate_pipeline
# Replay every v2 case's reasoning program through the VM
python -m scripts.replay_validate

# Regenerate / validate the case dataset
python -m scripts.generate_kinematics_cases
python -m scripts.validate_dataset

# Rebuild the FAISS index (only used when CALCMATE_RETRIEVAL_BACKEND=faiss)
python -m scripts.build_case_index

# Retrain node2vec structural embeddings (after the case dataset changes)
python -m scripts.train_node2vec

# Extend the knowledge graph (idempotent; projectile/vector/rotational/circular/calculus/multi-stage packages)
python -m scripts.extend_graph_2d_rotational_calculus

# Convert the free-text question dataset into verified v2 cases (no LLM; keeps a case only
# if the deterministic solver reproduces the dataset's answer) -> ../dataset_export/
python -m scripts.convert_question_dataset
python -m scripts.replay_validate "../dataset_export/cases_v2.jsonl"

# Case GNN (retrieval backend "gnn") - after the case dataset changes:
python -m scripts.build_eval_sets            # frozen splits + query sets -> data/eval/
python -m scripts.train_case_gnn             # 5-fold CV report + model on non-test cases (add --ablations)
python -m scripts.evaluate_case_graph        # held-out retrieval, novel recipes, end-to-end vs TF-IDF
python -m scripts.train_case_gnn --deploy    # final model on ALL cases, for the server

# Frontend type-check (noEmit, safe to run any time)
cd frontend; npx tsc -b
```

Scripts under `scripts/` must be run as modules (`python -m scripts.foo`), not as bare script paths — otherwise `calcmate` doesn't resolve as an importable package.

Environment variables — all read in one place, `calcmate/config.py` (`Settings.from_env()`), after `server.py` loads `.env`:
- `GROQ_API_KEY` — required for the real DSPy extractor/narrator; tests avoid this via fixture extractors.
- `GROQ_MODEL` — defaults to `llama-3.1-8b-instant` (no longer available on Groq for this key; `.env` sets `qwen/qwen3.8-27b`).
- `GROQ_API_BASE`, `GROQ_MAX_TOKENS` — Groq endpoint and token budget.
- `CALCMATE_RETRIEVAL_BACKEND` — `tfidf` (default), `faiss`, `memory`, or `gnn` (needs `data/cases/case_gnn.pt` matching the current case dataset; otherwise warns and uses TF-IDF).
- `CALCMATE_GNN_ASSUMPTIONS` — `gnn` backend only. `strict` (default): a voted constraint is used only if the text has its trigger phrase. `flagged`: a well-backed voted constraint may be used as an explicit assumption, listed as `ASSUMED` in the 5b trace.
- `CALCMATE_USE_DSPY_NARRATOR` — set `0` to force the deterministic template narrator.
- `CALCMATE_REASONING_MODEL`, `CALCMATE_USE_LLM_REASONING` — only for `calcmate/experimental/`.

## Code map

```text
calcmate/
  pipeline/pipeline.py      CalcMatePipeline.solve() - START HERE
  pipeline/factory.py       composition root: builds every default component
  pipeline/context.py       SolveContext - the state passed between stages
  pipeline/stages/*.py      one class per stage, each with run(ctx)
  phases.py                 every phase-name string, in run order
  models.py                 frozen dataclasses passed between phases
  errors.py                 every exception (all subclass ValueError -> HTTP 400)
  config.py                 every env var and data path
  symbols.py                UNIT_BY_SYMBOL, SYMBOL_DIMENSIONS, symbol aliases
  text_patterns.py          inflection-tolerant phrase -> regex
  extraction/               phase 1   llm_extractor -> normalizer -> recovery rules
  reasoning/                phases 3-7 reasoner (facade/template method) + one module per step
  reasoning/engines.py      SolvingEngine strategies (Algebraic / Calculus / MultiPhase): solve() + structure()
  reasoning/calculus.py     variable acceleration: ExtractedProblem.functions (x/v/a as a function of t) -> SymPy diff/integrate/roots
  reasoning/multiphase.py   multi-stage motion: ExtractedProblem.phases -> SUVAT per phase + continuity + totals
  reasoning/program_executor.py  reasoning-program VM; one handler per opcode in ProgramExecutor.OPS
  retrieval/                phase 2   tfidf / faiss / memory / gnn + factory
  fallback/                 phase 5b  CaseFallbackSolver (coordinator) + candidates / borrowing / composing
  narration/                phase 8   Narrator chain (LLM -> template), unresolved text
  units/                    conversion (1b, 7b), validation + verification (7, 5c)
  knowledge/                PhysicsKnowledgeGraph
  cases/                    corpus loading (both schemas), case_recipe(), eval sets, similarity graph, node2vec, WL case graph
  wl_graph.py, wl.py        problem/case -> WL structure map (built by the app's own constraint + chaining code) -> WL kernel
  embeddings/               node features: structural (WL) + semantic (sentence model) + fusion
  gnn/                      case GNN: GAT (gat.py), attention kNN vote on recipe parts (vote.py), deterministic RecipeComposer (compose.py),
                            voter.py (runtime), training.py / query_cache.py / baselines.py / metrics.py (offline)
  question_import/          free-text dataset -> verified v2 cases (text, assignment, stages, calculus_text, solving, case_builder, converter routes, splits)
  persistence/              AttemptLogger (phase 9), AttemptStore (API analytics)
  llm/                      build_lm / build_program / parse_json_object
  experimental/             LLM planner + LLM fallback - NOT wired into the pipeline
  server.py                 FastAPI routes
frontend/src/
  pages/Solver.tsx          page shell; state in hooks/useSolverTurns.ts
  components/solver/        AnswerCard, Explanation, UnresolvedExplanation, GraphTrace, TraversalView, ...
  lib/api/                  types.ts (mirrors Solution.to_jsonable) + client.ts
  lib/presentation.ts       node id / symbol / unit -> display text
  lib/narration.ts          LLM narration -> clean display lines
  lib/diagnosis.ts          helpers over an unresolved Diagnosis
```

## Architecture: the nine-phase pipeline

`CalcMatePipeline.solve()` in `calcmate/pipeline/pipeline.py` reads top-to-bottom as the phases. Phase names are constants in `calcmate/phases.py`; their string values are part of the API (the frontend and tests read them) and must not change.

1. **Extraction** (`pipeline/stages/extraction_stage.py` → `extraction/`) — Layer 1, LLM-facing. `DSPyPhysicsExtractor` asks the LLM for raw facts only (`knowns_raw`, `units`, `source_text`, `unknown_hint`, `domain_hint`, `matched_trigger_phrases`); the prompt is in `extraction/prompt.py` and forbids solving, choosing equations, or inferring hidden physics (e.g. v=0 at max height — that's a graph constraint's job). `ExtractionNormalizer` (`extraction/normalizer.py`) then turns the JSON into an `ExtractedProblem`: resolve the target (`extraction/target.py`), read knowns (preferring the unit quoted in `source_text` over the LLM's separate `units` claim), run the recovery rules (`extraction/recovery.py`: shorthand `t=5s`, a dropped duration, symbol-family reconciliation), and add grade 6/7 trigger phrases.
2. **1b. SI normalization** (same stage) — Converts every known into SI with `units.to_si` *before* anything solves.
3. **Retrieval** (`retrieval/`) — **Deferred**: only runs if the graph solver fails (see 5a). Backends behind the `CaseRetriever` protocol, chosen by `retrieval.create_retriever`: `TfidfCaseRetriever` (default), `FaissCaseRetriever`, `InMemoryCaseRetriever`, `GnnCaseRetriever` (`retrieval/gnn.py`, a `VotingRetriever`). Any load failure falls back to in-memory (`gnn` falls back to TF-IDF first).
4. **Domain + constraint resolution** (`reasoning/reasoner.py`, `reasoning/constraints.py`) — `PhysicsReasoner` is a facade over the reasoning steps. Domain check against the graph's chapter, then `ConstraintResolver` runs three constraint sources in order: (4a) `TriggerPhraseConstraints` — graph constraints whose trigger phrase is in the raw text; (4b) `CaseSuggestedConstraints` — retrieved-case constraints, accepted only if corroborated by the text (empty on the first attempt since nothing is retrieved yet); (4c) `MetaRuleConstraints` — free fall → a = −9.8, "from rest" → u = 0. (4d) `derive_reachable` (`reasoning/forward_chaining.py`) checks the target is reachable, else `UnderConstrainedError`.
5. **SymPy solving** (`reasoning/forward_chaining.py`, `reasoning/equation_solver.py`) — `ForwardChainingSolver` repeatedly solves equations with exactly one unknown (20-pass cap). `EquationGate` (`reasoning/equation_rules.py`) applies the physics rules that block an equation in the wrong situation (`RequiresConstraintRule` for time-of-flight, `UniformMotionOnlyRule` for `s = v*t` - also blocked when a distinct initial velocity exists, `ReturnsToLaunchHeightRule` for time-of-flight when the object lands elsewhere or is launched horizontally). `choose_physical_root` picks the physical root (real roots only - no real root is a `ContradictionError`; `t` prefers > 0). Two alternative phase-5 engines are chosen by the problem's shape: `reasoning/calculus.py` when `ExtractedProblem.functions` is set (graph `calculus_relation` nodes) and `reasoning/multiphase.py` when `ExtractedProblem.phases` is set (graph `multiphase_relation` nodes). A stated `g` makes gravity constraints imply `a = -g` (`ConstraintState.apply`).
   - **5a. Graph solver failed** (`pipeline/stages/case_fallback_stage.py`) — Any `ReasoningError` from phases 3–7 is recorded on the context (with the partial trace) and triggers phase 2 retrieval.
   - **5b. Case fallback** (`fallback/case_fallback.py`) — Borrows the equation + implied values of a similar case (retrieved cases plus their node2vec neighbours, `cases/node2vec.py`). Implied values are only borrowed when the text corroborates the case's constraints. Reports `Solution.fallback_case_id`. With the `gnn` backend the retriever also returns a *vote* over recipe parts (constraints by meaning, equations); `gnn/compose.py` first builds a recipe from it with the real `ConstraintResolver` + `ForwardChainingSolver` (possibly a chain no case has), keeps only candidates that verify and that agree with the vote, then falls back to the voted cases. The GNN never produces a number.
   - **5c. Fallback verification** — the borrowed answer gets the full dimensional verification; failing it means unresolved.
   - **5d. Unresolved** (`pipeline/stages/result_stage.py`) — no verified answer: `answer_value=None`, plus a diagnosis (`reasoning/diagnosis.py`) and a deterministic explanation (`narration/unresolved.py`). A wrong answer is worse than no answer.
6. **Path reconstruction** (`reasoning/path_selection.py`) — only the step that solves the target is presented; intermediate derivations are dropped. (Institution overlays were removed on 2026-11-29; the behaviour kept is the former NCERT default.)
7. **Unit validation** (`units/verification.py`) — `DimensionalVerifier`: every equation dimensionally balanced, every substitution unit-consistent, final answer passes `UnitValidator`. Failure raises `ReasoningError` → fallback.
   - **7b. Output unit conversion** (`pipeline/stages/output_unit_stage.py`) — converts the already-verified SI answer to the unit the question asked for (`units.parse_requested_unit`), from the full-precision `raw_value`. Never re-derives it.
8. **Narration** (`narration/narrator.py`) — Layer 3. `Narrator` is a chain: `LLMNarration` (if a key is set and the DSPy narrator is enabled) then `TemplateNarration`. The LLM gets only the verified payload (`narration/payload.py`); its text is rejected if it fails `is_faithful`, and any LLM exception also falls through to the template — narration can never fail a request.
9. **Output + logging** (`pipeline/stages/logging_stage.py`) — records an `AttemptLog` through the `AttemptLogger` protocol (`NoopAttemptLogger` today; `PostgresAttemptLogger` defines the contract, see `schema/postgres.sql`).

Adding a new *shape* of problem = a new `SolvingEngine` in `reasoning/engines.py` (it supplies both `solve` and `structure`, so the WL maps follow automatically) + any graph relations it needs. Diagrams of all of this: `docs/ARCHITECTURE.md`.

Every phase appends a `PhaseTrace` (use `PhaseTrace.ok/blocked/skipped`) to `SolveContext.trace`, which becomes `Solution.phase_trace`.

## Key data structures

- **Knowledge graph** (`knowledge/graph.py`, data in `data/kinematics_graph.json`): a `networkx.MultiDiGraph` loaded from strict `{meta, nodes, edges}` JSON. Node types include `equation` (`expression`, `symbols`) and `constraint` (`trigger_phrases`, `implies`).
- **Case dataset** (`cases/corpus.py`, `load_all_cases`): merges and de-duplicates (by `case_id`) the flat-schema files and the schema-v2 directory (`data/cases/kinematics/`), normalizing v2 cases to the flat shape. Loaded once in `pipeline/factory.py` and shared by the retriever and the fallback solver, so "similar case" means the same thing at every stage.
- **Node2vec embeddings** (`data/cases/node2vec_embeddings.json`, `cases/node2vec.py`): structural similarity over `cases/similarity_graph.py`, independent of text embeddings. Transductive — only used to expand from a retrieval seed.
- **Canonical symbols/units** (`calcmate/symbols.py`): `UNIT_BY_SYMBOL` is the single ground-truth SI-unit table for SUVAT symbols (`u, v, a, t, s`), the grade 6/7 symbols (`speed, distance, time`), and the relative-motion symbols.
- **Regex-based matching, not string lists** (`calcmate/text_patterns.py`): trigger phrases, symbol aliases, and target detection compile into inflection-tolerant regexes. Add the base form to `symbols.py` or `extraction/vocabulary.py` — do not hand-write a new regex.

## Working on this codebase

- Equation/constraint semantics live in `data/kinematics_graph.json`, not in Python.
- New accepted phrasing → extend the sets in `calcmate/symbols.py` or `calcmate/extraction/vocabulary.py`.
- New LLM extraction failure mode → add a rule class to `extraction/recovery.py` and to `DEFAULT_RECOVERY_RULES`.
- New "this equation doesn't apply here" physics rule → add a rule class to `reasoning/equation_rules.py` and to `DEFAULT_RULES`.
- New pipeline step → a new stage class in `pipeline/stages/`, built in `pipeline/factory.py`, called from `CalcMatePipeline.solve()`; add its phase name to `phases.py`.
- Case dataset changes (`data/cases/*.jsonl`) → re-run `python -m scripts.validate_dataset`, `python -m scripts.train_node2vec` for the structural-neighbour fallback, and the case-GNN commands above (`build_eval_sets`, then `train_case_gnn --deploy`); a stale `case_gnn.pt` is refused at load.
- Compare recipes with `cases.corpus.case_recipe()` (constraints by meaning, only those feeding the equations), never by raw constraint ids - `meta_from_rest_u_zero` and `constraint_from_rest` are the same recipe.
- Tests inject fixture extractors (see `FixtureExtractor` in `tests/test_reasoning.py`) so they never need `GROQ_API_KEY` or network access. Extraction normalization is tested directly through `ExtractionNormalizer().normalize(text, data)`.
- If `Solution.to_jsonable()` changes, update `frontend/src/lib/api/types.ts` to match.
