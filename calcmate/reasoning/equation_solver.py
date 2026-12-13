"""Solve one graph equation for one symbol with SymPy.

Shared by the graph solver (phase 5) and the case fallback (phase 5b);
the program VM keeps its own copy because it replays recorded programs
with slightly different root semantics.
"""

from __future__ import annotations

import sympy as sp

from calcmate.errors import ContradictionError, UnderConstrainedError
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import Quantity, SolutionStep
from calcmate.symbols import CANONICAL_SYMBOLS, UNIT_BY_SYMBOL

SYMPY_SYMBOLS: dict[str, sp.Symbol] = {name: sp.Symbol(name) for name in CANONICAL_SYMBOLS}

# Symbols whose value cannot be negative when a quadratic hands back a +/-
# pair. Elapsed time is never negative; the speed symbols are magnitudes as
# this corpus phrases them. Deliberately excludes "s" and "a", whose signs
# carry real physical meaning (displacement below the launch point, downward
# acceleration) and must survive untouched.
NON_NEGATIVE_SYMBOLS = {
    "t", "time", "u", "v", "speed", "avg_v", "v1", "v2", "relative_speed",
    # magnitudes in the projectile / circular / rotational / vector families
    "u0", "ux", "v_res", "d_res", "radius", "period", "frequency", "omega0", "omega", "arc", "h",
    # a launch angle is taken in [0, 90] degrees, so the smallest non-negative root
    "theta",
}


def parse_equation(expression: str) -> sp.Eq:
    """"v = u + a*t" -> a SymPy equation over the canonical symbols."""
    left, right = expression.split("=")
    return sp.Eq(
        sp.sympify(left.strip(), locals=SYMPY_SYMBOLS),
        sp.sympify(right.strip(), locals=SYMPY_SYMBOLS),
    )


def choose_physical_root(symbol: str, roots: list) -> float:
    """Pick the physically meaningful root of a quadratic.

    The second and third equations of motion are quadratic, so SymPy returns
    a +/- pair and taking roots[0] lands on the negative one about half the
    time ("t = -8 s"). ``t`` and the speeds take the smallest non-negative
    root; signed symbols (``s``, ``a``) keep the first root.
    """
    # Complex roots ("the ball never reaches that height") are not physical;
    # with none real the problem has no solution rather than a crash.
    numeric = [float(value) for value in roots if getattr(value, "is_real", True)]
    if not numeric:
        raise ContradictionError(f"No real value of {symbol!r} satisfies the equation.")
    if len(numeric) <= 1:
        return numeric[0]
    if symbol in NON_NEGATIVE_SYMBOLS:
        non_negative = [value for value in numeric if value >= 0]
        # t = 0 is the trivial root of "when is it back at the start?"
        positive = [value for value in non_negative if value > 1e-9]
        if positive:
            return min(positive)
        if non_negative:
            return min(non_negative)
    return numeric[0]


class SympyEquationSolver:
    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def solve(self, equation_id: str, attrs: dict, quantities: dict[str, Quantity], target: str) -> SolutionStep:
        """Solve ``equation_id`` for ``target`` using the known ``quantities``.

        Raises UnderConstrainedError when a needed known is missing or the
        result is still symbolic, ContradictionError when there is no root.
        """
        known_symbols = set(attrs["symbols"]) - {target}
        if not known_symbols.issubset(quantities):
            raise UnderConstrainedError(f"{equation_id} lacks required knowns.")

        substitutions = {
            SYMPY_SYMBOLS[symbol]: quantity.value
            for symbol, quantity in quantities.items()
            if symbol in known_symbols
        }
        roots = sp.solve(parse_equation(attrs["expression"]).subs(substitutions), SYMPY_SYMBOLS[target])
        if not roots:
            raise ContradictionError(f"Could not solve {equation_id}.")

        numeric_roots = [root for root in roots if root.is_number]
        if not numeric_roots:
            raise UnderConstrainedError(f"{equation_id} produced symbolic roots.")

        value = choose_physical_root(target, numeric_roots)
        return SolutionStep(
            equation_node=equation_id,
            law_node=self.graph.law_of_equation(equation_id),
            equation=attrs["expression"],
            substitution={str(symbol): float(value) for symbol, value in substitutions.items()},
            solved_symbol=target,
            value=round(value, 4),
            unit=UNIT_BY_SYMBOL.get(target, ""),
            raw_value=float(value),
        )
