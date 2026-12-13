"""Variable acceleration: kinematics when position, velocity or acceleration
is given as a *function of time* ("x(t) = 4t^3 - 12t^2 + 9t").

Deterministic SymPy calculus over the graph's ``calculus_relation`` nodes
(law_variable_acceleration), kept separate from the algebraic forward
chaining because a function is not a number to substitute:

  calc_velocity_from_position       v(t) = dx/dt
  calc_acceleration_from_velocity   a(t) = dv/dt
  calc_velocity_from_acceleration   v(t) = u + integral of a dt   (needs u: given, or "from rest")
  calc_position_from_velocity       x(t) = x0 + integral of v dt  (x0 = 0: positions are measured from the start)
  calc_evaluate_at_time             f(t) at an instant
  calc_displacement_over_interval   s = integral of v over [t1, t2]
  calc_distance_over_interval       distance = integral of |v|, split where v changes sign
  calc_average_velocity             avg_v = s / (t2 - t1)
  calc_average_speed                speed = distance / (t2 - t1)
  calc_time_velocity_zero           first t > 0 with v(t) = 0

``plan`` decides which relations a problem needs from what is given and what
is asked (the same plan drives the live solver, the reasoning-program VM and
the WL structure map); ``execute`` runs it.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from calcmate.errors import ContradictionError, UnderConstrainedError
from calcmate.models import ExtractedProblem, SolutionStep
from calcmate.symbols import UNIT_BY_SYMBOL

T = sp.Symbol("t")
LAW = "law_variable_acceleration"
KINDS = ("position", "velocity", "acceleration")
UNIT_OF_KIND = {"position": "m", "velocity": "m/s", "acceleration": "m/s^2"}
# what each target symbol means when a function is given
EVALUATED = {"x": "position", "v": "velocity", "a": "acceleration", "speed": "velocity", "u": "velocity"}
# (speed with an interval but no instant = average speed over the interval; see plan)
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def parse_function(text: str) -> sp.Expr:
    """"3t^2 - 12t + 9" / "3*t**2-12*t+9" / "A sin(wt)" -> a SymPy expression in t.
    Only ``t`` may be free: a formula with an unknown constant can't be evaluated."""
    cleaned = (text or "").replace("−", "-").replace("–", "-").replace("·", "*").replace("²", "^2").replace("³", "^3")
    expr = parse_expr(cleaned, local_dict={"t": T, "e": sp.E, "pi": sp.pi}, transformations=_TRANSFORMS)
    extra = expr.free_symbols - {T}
    if extra:
        raise UnderConstrainedError(f"Function {text!r} has unknown constants {sorted(map(str, extra))}.")
    return expr


@dataclass(frozen=True)
class CalcStep:
    relation: str           # calculus_relation id
    inputs: tuple[str, ...]  # function kinds / quantity symbols it reads
    output: str             # function kind or quantity symbol it produces


def plan(functions: set[str], known: set[str], target: str) -> list[CalcStep]:
    """The calculus relations that take ``functions`` + numeric ``known`` to ``target``.
    Raises UnderConstrainedError when the target can't be reached."""
    have = set(functions)
    steps: list[CalcStep] = []

    def need(kind: str) -> None:
        if kind in have:
            return
        if kind == "velocity":
            if "position" in have:
                steps.append(CalcStep("calc_velocity_from_position", ("position",), "velocity"))
            elif "acceleration" in have and "u" in known:
                steps.append(CalcStep("calc_velocity_from_acceleration", ("acceleration", "u"), "velocity"))
            else:
                raise UnderConstrainedError("Velocity function needs a position function, or acceleration plus u.")
        elif kind == "acceleration":
            need("velocity")
            steps.append(CalcStep("calc_acceleration_from_velocity", ("velocity",), "acceleration"))
        elif kind == "position":
            need("velocity")
            steps.append(CalcStep("calc_position_from_velocity", ("velocity",), "position"))
        have.add(kind)

    interval = ("t1", "t2") if {"t1", "t2"} <= known else ("t",) if "t" in known else None
    if target in EVALUATED and target != "u" and not (target == "speed" and "t" not in known):
        if "t" not in known:
            raise UnderConstrainedError(f"Need the instant t to evaluate {target}.")
        need(EVALUATED[target])
        steps.append(CalcStep("calc_evaluate_at_time", (EVALUATED[target], "t"), target))
    elif target == "u":
        need("velocity")
        steps.append(CalcStep("calc_evaluate_at_time", ("velocity",), "u"))
    elif target == "speed" and interval is not None and "t" not in known:  # average speed over an interval
        need("velocity")
        steps.append(CalcStep("calc_distance_over_interval", ("velocity", *interval), "distance"))
        steps.append(CalcStep("calc_average_speed", ("distance", *interval), "speed"))
    elif target in ("s", "distance", "avg_v"):
        if interval is None:
            raise UnderConstrainedError(f"Need a time interval for {target}.")
        need("velocity")
        if target == "distance":
            steps.append(CalcStep("calc_distance_over_interval", ("velocity", *interval), "distance"))
        else:
            steps.append(CalcStep("calc_displacement_over_interval", ("velocity", *interval), "s"))
            if target == "avg_v":
                steps.append(CalcStep("calc_average_velocity", ("s", *interval), "avg_v"))
    elif target == "t":
        need("velocity")
        steps.append(CalcStep("calc_time_velocity_zero", ("velocity",), "t"))
    else:
        raise UnderConstrainedError(f"No calculus route to {target!r}.")
    return steps


def execute(steps: list[CalcStep], functions: dict[str, sp.Expr], values: dict[str, float]) -> list[SolutionStep]:
    """Run a plan. ``functions``: kind -> expression in t (SI); ``values``: SI numbers."""
    fns = dict(functions)
    vals = dict(values)
    out: list[SolutionStep] = []

    def step(relation: str, equation: str, symbol: str, value, subs: dict[str, float]) -> None:
        value = float(value)
        vals[symbol] = value
        out.append(SolutionStep(
            equation_node=relation, law_node=LAW, equation=equation, substitution=subs,
            solved_symbol=symbol, value=round(value, 4), unit=UNIT_BY_SYMBOL.get(symbol, ""), raw_value=value,
        ))

    for s in steps:
        if s.relation == "calc_velocity_from_position":
            fns["velocity"] = sp.diff(fns["position"], T)
        elif s.relation == "calc_acceleration_from_velocity":
            fns["acceleration"] = sp.diff(fns["velocity"], T)
        elif s.relation == "calc_velocity_from_acceleration":
            fns["velocity"] = vals["u"] + sp.integrate(fns["acceleration"], (T, 0, T))
        elif s.relation == "calc_position_from_velocity":
            fns["position"] = sp.integrate(fns["velocity"], (T, 0, T))
        elif s.relation == "calc_evaluate_at_time":
            kind = s.inputs[0]
            at = vals.get("t", 0.0) if s.output != "u" else 0.0
            value = fns[kind].subs(T, at)
            if s.output == "speed":
                value = abs(value)
            step(s.relation, f"{s.output} = {kind}(t) = {sp.sstr(fns[kind])} at t = {at:g}", s.output,
                 sp.N(value), {"t": at})
        elif s.relation == "calc_displacement_over_interval":
            a, b = _interval(s, vals)
            value = sp.integrate(fns["velocity"], (T, a, b))
            step(s.relation, f"s = integral of v(t) = {sp.sstr(fns['velocity'])} dt from {a:g} to {b:g}", "s",
                 sp.N(value), {"t1": a, "t2": b})
        elif s.relation == "calc_average_speed":
            a, b = _interval(s, vals)
            step(s.relation, f"speed = distance / (t2 - t1) = {vals['distance']:g} / {b - a:g}", "speed",
                 vals["distance"] / (b - a), {"distance": vals["distance"], "t1": a, "t2": b})
        elif s.relation == "calc_average_velocity":
            a, b = _interval(s, vals)
            if b == a:
                raise ContradictionError("Zero-length interval.")
            step(s.relation, f"avg_v = s / (t2 - t1) = {vals['s']:g} / {b - a:g}", "avg_v",
                 vals["s"] / (b - a), {"s": vals["s"], "t1": a, "t2": b})
        elif s.relation == "calc_distance_over_interval":
            a, b = _interval(s, vals)
            v = fns["velocity"]
            cuts = _sign_changes(v, a, b)
            points = [a, *cuts, b]
            value = sum(abs(sp.N(sp.integrate(v, (T, p, q)))) for p, q in zip(points, points[1:]))
            turning = f" (turning at t = {', '.join(f'{c:g}' for c in cuts)})" if cuts else ""
            step(s.relation, f"distance = integral of |v(t)| = |{sp.sstr(v)}| dt from {a:g} to {b:g}{turning}",
                 "distance", value, {"t1": a, "t2": b})
        elif s.relation == "calc_time_velocity_zero":
            roots = _positive_zeros(fns["velocity"])
            if not roots:
                raise ContradictionError("Velocity never becomes zero for t > 0.")
            step(s.relation, f"v(t) = {sp.sstr(fns['velocity'])} = 0", "t", roots[0], {})
        else:
            raise UnderConstrainedError(f"Unknown calculus relation {s.relation!r}.")
    return out


def _interval(s: CalcStep, vals: dict[str, float]) -> tuple[float, float]:
    if "t1" in s.inputs:
        return float(vals["t1"]), float(vals["t2"])
    return 0.0, float(vals["t"])


def _sign_changes(expr: sp.Expr, a: float, b: float, samples: int = 4000) -> list[float]:
    """Times in (a, b) where expr changes sign: a dense scan, then bisection.
    Numeric on purpose - sympy.solve only returns principal roots of
    periodic functions, which would miss later turning points."""
    f = sp.lambdify(T, expr, "math")
    xs = [a + (b - a) * i / samples for i in range(samples + 1)]
    ys = [float(f(x)) for x in xs]
    cuts = []
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 == 0 and a < x0 < b:
            cuts.append(x0)
        elif y0 * y1 < 0:
            lo, hi = x0, x1
            for _ in range(80):
                mid = (lo + hi) / 2
                if float(f(lo)) * float(f(mid)) <= 0:
                    hi = mid
                else:
                    lo = mid
            cuts.append((lo + hi) / 2)
    return sorted(set(round(c, 12) for c in cuts))


def _positive_zeros(expr: sp.Expr) -> list[float]:
    """t > 0 with expr(t) = 0, smallest first (exact roots when SymPy finds them)."""
    try:
        exact = [float(r) for r in sp.solve(sp.Eq(expr, 0), T) if getattr(r, "is_real", False) and float(r) > 1e-12]
    except (NotImplementedError, TypeError):
        exact = []
    if exact:
        return sorted(exact)
    return [c for c in _sign_changes(expr, 0.0, 1000.0, samples=100000) if c > 1e-12]


class CalculusSolver:
    """Phase 5 for problems with a function of time (``ExtractedProblem.functions``)."""

    def solve(self, problem: ExtractedProblem) -> list[SolutionStep]:
        functions = {kind: parse_function(text) for kind, text in problem.functions.items() if kind in KINDS}
        if not functions:
            raise UnderConstrainedError("No position/velocity/acceleration function given.")
        values = {symbol: q.value for symbol, q in problem.quantities.items()}
        steps = plan(set(functions), set(values), problem.target)
        return execute(steps, functions, values)
