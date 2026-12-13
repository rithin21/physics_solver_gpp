"""Borrowing one similar case's method: its equation(s) and, only if this
problem's text corroborates the constraints behind them, its implied values."""

from __future__ import annotations

import sympy as sp

from calcmate.fallback.result import FallbackResult
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, SolutionStep
from calcmate.reasoning.equation_rules import RequiresConstraintRule
from calcmate.reasoning.equation_solver import SYMPY_SYMBOLS, parse_equation
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.text_patterns import any_phrase_present


class CaseMethodBorrower:
    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def try_case(self, problem: ExtractedProblem, case: dict) -> FallbackResult | None:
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
