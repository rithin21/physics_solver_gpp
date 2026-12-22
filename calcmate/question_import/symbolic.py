"""Symbolic questions: "Express the deceleration in terms of u and d" -> a = u^2/(2d).

There is no number to reproduce, so the formula is checked instead: its letters
are mapped to the solver's symbols, the question is solved by the app's own
machinery at two different sets of test values, and the case is kept only if
the solver agrees with the formula at both (two random points agreeing is the
standard numeric test that two expressions are equal).

The case records the solver's recipe with the first set of test values as its
givens, and the dataset's formula in ``source.dataset_answer``. Such a case
teaches the case GNN a recipe; it is not a numeric question the app is asked.
"""

from __future__ import annotations

import itertools
import re

import sympy
from sympy.parsing.sympy_parser import (convert_xor, function_exponentiation, implicit_application,
                                        implicit_multiplication, parse_expr, split_symbols_custom,
                                        standard_transformations)

from calcmate.question_import.case_builder import build_case
from calcmate.question_import.solving import reference_solver
from calcmate.symbols import UNIT_BY_SYMBOL

CUE = re.compile(r"in terms of|\bexpress|\bderive|expression for|show that|obtain (?:an|the) (?:expression|relation)",
                 re.I)
# a letter in a formula -> the solver symbols it may stand for, most likely first
LETTERS = {
    "u": ["u", "u0"], "v": ["v", "u", "speed"], "a": ["a"], "t": ["t"], "T": ["t", "period"],
    "s": ["s", "distance"], "d": ["s", "distance", "h"], "x": ["s", "x"], "h": ["h", "s"], "H": ["h", "s"],
    "R": ["x", "radius"], "r": ["radius"], "g": ["g"], "θ": ["theta"], "theta": ["theta"],
    "ω": ["omega"], "omega": ["omega"], "α": ["alpha"], "alpha": ["alpha"],
}
# two sets of test values (SI), chosen so that no two are equal or simply related
TEST_VALUES = [
    {"u": 7.3, "u0": 7.3, "v": 2.9, "speed": 2.9, "a": 1.7, "t": 3.1, "period": 3.1, "s": 4.3, "distance": 4.3, "h": 4.3,
     "x": 4.3, "radius": 2.3, "g": 9.8, "theta": 0.61, "omega": 1.9, "alpha": 0.7},
    {"u": 11.9, "u0": 11.9, "v": 5.3, "speed": 5.3, "a": 2.3, "t": 4.7, "period": 4.7, "s": 6.1, "distance": 6.1,
     "h": 6.1, "x": 6.1, "radius": 3.7, "g": 9.8, "theta": 0.83, "omega": 2.6, "alpha": 1.1},
]
_FORMULA = re.compile(r"(?<![\w/])(?P<lhs>[A-Za-zθωα][A-Za-z0-9_]{0,2}²?)\s*=\s*(?P<rhs>[^=;,\n]+?)\s*(?:[.;,\n]|$)")
_NAMES = {"theta", "omega", "alpha", "pi", "sqrt", "sin", "cos", "tan"}
_TRANSFORMS = standard_transformations + (split_symbols_custom(lambda name: name not in _NAMES),
                                          implicit_multiplication, implicit_application, function_exponentiation,
                                          convert_xor)  # "ut" -> u*t, but "theta" stays one symbol
REL_TOL = 1e-6
_PROSE = re.compile(r"\s+(?!(?:sqrt|sin|cos|tan)\b)[A-Za-z]{3,}\b|\s+(?:is|in|at|on|by|to|as|if|so|or)\b")


def _clean(expr: str) -> str:
    t = expr.replace("²", "^2").replace("³", "^3").replace("½", "(1/2)").replace("√", "sqrt").replace("×", "*")
    t = t.replace("−", "-").replace("·", "*").replace("π", "pi").replace("θ", "theta").replace("ω", "omega")
    t = re.sub(r"\b(sin|cos|tan)\s*(\d*)\s*(theta|omega|alpha|[a-z])\b", lambda m: f"{m.group(1)}({m.group(2) or 1}*{m.group(3)})", t.replace("α", "alpha"))
    return t.strip()  # "sin2θ" -> sin(2*theta)


def final_formula(answer: str) -> tuple[str, sympy.Expr] | None:
    """The answer's last "X = <expression in letters>" (no numbers but small constants)."""
    return _last_formula(answer)


DERIVE = re.compile(r"\bderive|show that|prove", re.I)
# a formula introduced as a premise: "... by eliminating t from v = u + at and s = ..."
PREMISE = re.compile(r"\b(?:from|using|starting with|with|of|definition|given|and)\s*(?:the\s+)?(?:equations?\s+)?\(?$",
                     re.I)


def asked_formula(question: str, answer: str) -> tuple[str, sympy.Expr] | None:
    """The formula a question asks for. "Derive v² = u² + 2as" / "Show that
    t = √(2H/g)": only the one the question states - a derivation's answer is
    a chain of steps, so its last "x = ..." is often a step. "Express a in
    terms of u and d": the answer's final formula."""
    if DERIVE.search(question):
        stated = [f for start, f in _formulas(question) if not PREMISE.search(question[max(0, start - 40):start])]
        return stated[0] if stated else None
    found = _formulas(answer)
    return found[-1][1] if found else None


def _last_formula(text: str) -> tuple[str, sympy.Expr] | None:
    found = _formulas(text)
    return found[-1][1] if found else None


def _formulas(text: str) -> list[tuple[int, tuple[str, sympy.Expr]]]:
    """Every parseable "X = <letters>" in ``text``: (position, (lhs, expression))."""
    out = []
    for m in _FORMULA.finditer(text or ""):
        rhs = _clean(_PROSE.split(m.group("rhs"))[0])  # "u + at from the definition" -> "u + at"
        if not re.search(r"[A-Za-z]", rhs) or re.search(r"\d+\.\d|\d{3,}", rhs):
            continue
        try:
            expr = parse_expr(rhs, transformations=_TRANSFORMS, evaluate=True)
        except Exception:  # noqa: BLE001 - not a formula
            continue
        if expr.free_symbols:
            lhs = _clean(m.group("lhs"))
            if lhs.endswith("^2"):  # "v² = u² + 2as" -> v = sqrt(u² + 2as)
                lhs, expr = lhs[:-2], sympy.sqrt(expr)
            out.append((m.start(), (lhs, expr)))
    return out


def _mappings(lhs: str, letters: list[str]):
    """Every assignment of formula letters to distinct solver symbols, likeliest first."""
    options = [LETTERS.get(x) for x in [lhs] + letters]
    if any(o is None for o in options):
        return
    for combo in itertools.product(*options):
        if len(set(combo)) == len(combo):
            yield combo[0], dict(zip(letters, combo[1:]))


def convert_symbolic(row: dict) -> dict | None:
    """{"status": "ok", "case": ...} if the formula is reproduced, a skip dict if
    it is a symbolic question that isn't, None if it isn't a symbolic question."""
    if not CUE.search(row.get("question") or ""):
        return None
    found = asked_formula(row["question"], row.get("answer") or "")
    if found is None:
        return None
    lhs, expr = found
    letters = sorted(str(s) for s in expr.free_symbols)
    solver = reference_solver()
    for target, mapping in _mappings(lhs, letters):
        results = []
        for values in TEST_VALUES:
            givens = {sym: (values[sym], UNIT_BY_SYMBOL.get(sym, "")) for sym in mapping.values()}
            expected = float(expr.subs({sympy.Symbol(x): values[sym] for x, sym in mapping.items()}))
            solved = solver.solve(row["question"], givens, target)
            if solved is None or not abs(abs(solved.value) - abs(expected)) <= REL_TOL * max(abs(expected), 1e-9):
                break
            results.append((givens, solved))
        if len(results) == len(TEST_VALUES):
            givens, solved = results[0]
            sub = {**row, "answer_value": f"{lhs} = {expr}", "answer_unit": UNIT_BY_SYMBOL.get(target, ""),
                   "answer_source": "symbolic", "source_row": row["id"], "part": None}
            return build_case(sub, row["question"], givens, target, UNIT_BY_SYMBOL.get(target, ""), solved,
                              solver.graph)
    return {"status": "symbolic: the solver doesn't reproduce the formula"}
