"""Phase 5b: solve by borrowing the method of a similar solved case.

Only engaged after the graph solver fails. Candidates are the retrieved
cases first, then each top case's node2vec structural neighbours (cases
that weren't a direct text match but are solved the same way).

With the GNN backend there is a vote over recipe parts: the solver first
tries to *compose* a recipe from it (calcmate.gnn.compose - the app's own
constraint resolution and forward chaining, so the recipe may be one no
case has), then borrows from the voted neighbour cases in attention order
instead of the node2vec expansion. A case
lends its equation and, if this problem's text corroborates them, its
implied values. The graph stays authoritative whenever it can solve a
problem; this is a safety net, and it always reports which case it used.
The borrowed answer is then re-verified by the pipeline (phase 5c).
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from calcmate.cases import load_all_cases, load_embeddings, nearest_cases
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, PhaseTrace, RetrievedCase, SolutionStep
from calcmate.phases import Phase
from calcmate.reasoning.equation_rules import RequiresConstraintRule
from calcmate.reasoning.equation_solver import SYMPY_SYMBOLS, parse_equation
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.text_patterns import any_phrase_present

EXPAND_FROM_TOP = 2      # how many retrieved cases seed the node2vec expansion
NEIGHBOURS_PER_SEED = 5  # node2vec neighbours taken from each seed


@dataclass(frozen=True)
class FallbackResult:
    steps: list[SolutionStep]
    source_case_id: str
    applied_constraints: list[str]
    # GNN composition only: the equation chain built, and the voted
    # constraints used beyond what the text states (flagged mode).
    composed_chain: tuple[str, ...] = ()
    assumptions: tuple = ()


class CaseFallbackSolver:
    def __init__(
        self,
        graph: PhysicsKnowledgeGraph,
        cases_by_id: dict[str, dict] | None = None,
        assumption_mode: str = "strict",
    ) -> None:
        self.graph = graph
        self.assumption_mode = assumption_mode
        self._composer = None  # built on first GNN vote
        self.cases_by_id = (
            cases_by_id if cases_by_id is not None else {case["case_id"]: case for case in load_all_cases()}
        )
        self._embeddings: dict[str, list[float]] | None = None  # loaded on first use

    def solve(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase],
        trace: list[PhaseTrace],
        vote=None,
    ) -> FallbackResult | None:
        if vote is not None:
            composed = self._compose(problem, vote, trace)
            if composed is not None:
                return composed
            candidate_ids = [n.case_id for n in vote.neighbours if n.case_id in self.cases_by_id]
        else:
            candidate_ids = self.candidate_case_ids(retrieved_cases)
        for case_id in candidate_ids:
            case = self.cases_by_id[case_id]
            if case.get("unknown") != problem.target:
                continue
            result = self._try_case(problem, case)
            if result is not None:
                trace.append(PhaseTrace.ok(
                    Phase.CASE_FALLBACK,
                    f"Graph solver could not reach {problem.target!r}; borrowed the method "
                    f"from similar case {case_id!r} instead.",
                ))
                return result

        trace.append(PhaseTrace.blocked(
            Phase.CASE_FALLBACK,
            f"None of {len(candidate_ids)} candidate case(s) could solve target {problem.target!r}.",
        ))
        return None

    def candidate_case_ids(self, retrieved_cases: list[RetrievedCase], expand_top_k: int = NEIGHBOURS_PER_SEED) -> list[str]:
        """Retrieved cases first (already ranked), then the node2vec
        neighbours of the top retrieved cases, without duplicates."""
        ordered: list[str] = []
        seen: set[str] = set()

        def add(case_id: str) -> None:
            if case_id in self.cases_by_id and case_id not in seen:
                ordered.append(case_id)
                seen.add(case_id)

        for case in retrieved_cases:
            add(case.case_id)
        embeddings = self._node2vec_embeddings()
        for case in retrieved_cases[:EXPAND_FROM_TOP]:
            for neighbour_id, _similarity in nearest_cases(case.case_id, embeddings, top_k=expand_top_k):
                add(neighbour_id)
        return ordered

    # ---- composing a recipe from a GNN vote

    def _compose(self, problem: ExtractedProblem, vote, trace: list[PhaseTrace]) -> FallbackResult | None:
        from calcmate.gnn.compose import RecipeComposer

        if self._composer is None:
            self._composer = RecipeComposer(self.graph, mode=self.assumption_mode)
        recipe = self._composer.compose(problem, vote.part_scores, vote.constraint_ids)
        if recipe is None:
            trace.append(PhaseTrace.blocked(
                Phase.CASE_FALLBACK,
                f"Could not compose a verified recipe from the GNN vote ({self.assumption_mode} mode); "
                "trying the voted cases' own methods.",
            ))
            return None
        detail = f"Composed a recipe from the GNN vote: {' -> '.join(recipe.chain)}"
        if recipe.assumptions:
            detail += "; ASSUMED (not stated in the text): " + ", ".join(
                f"{a.symbol} = {a.value:g} via {a.constraint_id} (vote {a.vote:.2f})" for a in recipe.assumptions
            )
        trace.append(PhaseTrace.ok(Phase.CASE_FALLBACK, detail + "."))
        source = vote.neighbours[0].case_id if vote.neighbours else "gnn_vote"
        return FallbackResult(
            steps=recipe.steps,
            source_case_id=source,
            applied_constraints=recipe.applied_constraints,
            composed_chain=tuple(recipe.chain),
            assumptions=tuple(recipe.assumptions),
        )

    # ---- trying one case

    def _try_case(self, problem: ExtractedProblem, case: dict) -> FallbackResult | None:
        quantities = {symbol: quantity.value for symbol, quantity in problem.quantities.items()}
        applied_constraints: list[str] = []

        # A borrowed case may only inject its implied values if THIS problem's
        # text independently supports the constraints behind them. Otherwise
        # "an object moves for 5 s, how far?" matches a free-fall case on
        # {t}->s alone, and borrowing its u=0 / a=-9.8 returns a confident
        # -122.5 m for a problem that never mentions falling.
        implied_values = case.get("implied_values") or {}
        if implied_values:
            if not self._constraints_corroborated(problem, case.get("constraints_fired") or []):
                return None
            for symbol, value in implied_values.items():
                quantities.setdefault(symbol, float(value))
            applied_constraints = list(case.get("constraints_fired") or [])

        target = problem.target
        for equation_id in case.get("equations_used") or []:
            step = self._try_equation(problem, equation_id, quantities, target)
            if step is not None:
                return FallbackResult(steps=[step], source_case_id=case["case_id"], applied_constraints=applied_constraints)
        return None

    def _try_equation(
        self, problem: ExtractedProblem, equation_id: str, quantities: dict[str, float], target: str
    ) -> SolutionStep | None:
        attrs = self._equation_attrs(equation_id)
        if attrs is None:
            return None
        # An equation only valid under a specific constraint must not become
        # usable just because a similar case happened to use it.
        required = RequiresConstraintRule.required_constraints(equation_id)
        if required and not any(self._constraints_corroborated(problem, [c]) for c in required):
            return None
        symbols = set(attrs["symbols"])
        if target not in symbols:
            return None
        known_symbols = symbols - {target}
        if not known_symbols.issubset(quantities):
            return None

        value = self._solve_for(attrs["expression"], quantities, target)
        if value is None:
            return None
        return SolutionStep(
            equation_node=equation_id,
            law_node=self.graph.law_of_equation(equation_id),
            equation=attrs["expression"],
            # Equation's own symbol order, so the output is the same every run
            # (iterating the set directly varied with Python's hash seed).
            substitution={symbol: quantities[symbol] for symbol in attrs["symbols"] if symbol in known_symbols},
            solved_symbol=target,
            value=round(value, 4),
            unit=UNIT_BY_SYMBOL.get(target, ""),
            # Full precision, so phase 7b converts the exact value rather than
            # the 4-dp display value (13.3333 m/s -> 47.9999 km/h otherwise).
            raw_value=float(value),
        )

    def _constraints_corroborated(self, problem: ExtractedProblem, constraint_ids: list[str]) -> bool:
        """Every constraint must have one of its trigger phrases in the text."""
        if not constraint_ids:
            return False
        raw_text = problem.raw_text.lower()
        for constraint_id in constraint_ids:
            try:
                attrs = self.graph.node(constraint_id)
            except KeyError:
                return False
            if not any_phrase_present(attrs.get("trigger_phrases", []), raw_text):
                return False
        return True

    def _equation_attrs(self, equation_id: str) -> dict | None:
        try:
            attrs = self.graph.node(equation_id)
        except KeyError:
            return None
        return attrs if attrs.get("type") == "equation" else None

    @staticmethod
    def _solve_for(expression: str, quantities: dict[str, float], target: str) -> float | None:
        if target not in SYMPY_SYMBOLS:
            return None
        equation = parse_equation(expression)
        substitutions = {
            SYMPY_SYMBOLS[symbol]: value
            for symbol, value in quantities.items()
            if symbol in SYMPY_SYMBOLS and symbol != target
        }
        try:
            roots = sp.solve(equation.subs(substitutions), SYMPY_SYMBOLS[target])
        except Exception:  # noqa: BLE001
            return None

        numeric = [float(root) for root in roots if root.is_number]
        if not numeric:
            return None
        # Legacy root rule for borrowed answers: only a final velocity is
        # forced non-negative (the graph solver's rule is broader).
        if target == "v" and len(numeric) > 1:
            positive = [root for root in numeric if root >= 0]
            return positive[0] if positive else numeric[0]
        return numeric[0]

    def _node2vec_embeddings(self) -> dict[str, list[float]]:
        if self._embeddings is None:
            self._embeddings = load_embeddings()
        return self._embeddings
