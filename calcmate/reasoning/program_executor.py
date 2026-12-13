"""Reasoning-program VM (used by scripts/replay_validate.py, not by the live pipeline).

Executes a ``reasoning_program`` (the opcode list defined in the dataset schema)
op-by-op against the knowledge graph, using Pint for unit conversion and SymPy
for equation solving. It is the deterministic engine that (a) replays dataset
cases to prove each program reproduces its ``final_answer`` and (b) will later
back the live planner->execute path.

Opcodes: identify_law, convert_units, apply_constraint, solve_equation, calculus, multiphase, verify.

The VM reads all physics knowledge (SI units, dimensions, equation expressions,
constraint implications) from the graph -- no hard-coded per-symbol tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from calcmate.knowledge import PhysicsKnowledgeGraph, load_default_graph
from calcmate.units import convert

from calcmate.symbols import CANONICAL_SYMBOLS

# SymPy symbols the kinematics equations may reference: every canonical
# symbol (was a hard-coded 8-symbol list that silently missed avg_v, v1, ...).
_SYMPY_LOCALS = {name: sp.Symbol(name) for name in CANONICAL_SYMBOLS}


class ExecError(Exception):
    """A reasoning program could not be executed (invalid op, missing known, ...)."""


@dataclass
class ExecResult:
    ok: bool
    computed_value: float | None
    computed_unit: str | None
    error: str | None = None
    trace: list[str] = field(default_factory=list)


class ProgramExecutor:
    def __init__(self, graph: PhysicsKnowledgeGraph | None = None) -> None:
        self.graph = graph or load_default_graph()
        self.si_unit: dict[str, str] = {}
        for _, attrs in self.graph.nodes_by_type("quantity"):
            symbol = attrs.get("symbol")
            if symbol:
                self.si_unit[symbol] = attrs.get("unit", "")
        self._laws = {node_id for node_id, _ in self.graph.nodes_by_type("law")}
        self._equations = {node_id: attrs for node_id, attrs in self.graph.nodes_by_type("equation")}
        self._constraints = {node_id: attrs for node_id, attrs in self.graph.nodes_by_type("constraint")}

    def execute(self, case: dict[str, Any], tolerance: float = 0.01) -> ExecResult:
        """Run a case's program; compare the resulting target value to final_answer."""
        state: dict[str, dict[str, Any]] = {}
        trace: list[str] = []

        for symbol, quantity in case.get("givens", {}).items():
            state[symbol] = {"value": float(quantity["value"]), "unit": quantity.get("unit", "")}
        # variable acceleration: functions of t (SI), consumed by "calculus" ops
        self._functions = {kind: spec["expression"] for kind, spec in (case.get("functions") or {}).items()}
        # multi-stage motion: phases (symbol -> {value, unit}, plus constant/stops flags)
        self._phases = case.get("phases") or []

        target = case.get("target", {})
        target_symbol = target.get("symbol")

        try:
            for op in case.get("reasoning_program", []):
                self._step(op, state, trace)
        except ExecError as exc:
            return ExecResult(False, None, None, str(exc), trace)

        if target_symbol not in state:
            return ExecResult(False, None, None, f"target {target_symbol!r} was never solved", trace)

        computed = state[target_symbol]
        expected = case.get("final_answer", {})
        try:
            expected_value = float(expected["value"])
        except (KeyError, TypeError, ValueError):
            return ExecResult(False, round(computed["value"], 4), computed["unit"], "case has no numeric final_answer.value", trace)
        expected_unit = expected.get("unit", "")

        if not self._unit_match(computed["unit"], expected_unit):
            return ExecResult(
                False, round(computed["value"], 4), computed["unit"],
                f"unit mismatch: computed {computed['unit']!r} vs final_answer {expected_unit!r}", trace,
            )

        if abs(computed["value"] - expected_value) > max(tolerance, 0.005 * abs(expected_value)):
            return ExecResult(
                False, round(computed["value"], 4), computed["unit"],
                f"value mismatch: computed {round(computed['value'], 4)} vs final_answer {expected_value}", trace,
            )

        return ExecResult(True, round(computed["value"], 4), computed["unit"], None, trace)

    def _step(self, op: dict[str, Any], state: dict[str, dict[str, Any]], trace: list[str]) -> None:
        name = op.get("op")
        if name == "identify_law":
            law = op.get("law")
            if law not in self._laws:
                raise ExecError(f"identify_law references unknown law {law!r}")
            trace.append(f"identify_law {law}")

        elif name == "apply_constraint":
            constraint_id = op.get("constraint")
            if constraint_id not in self._constraints:
                raise ExecError(f"apply_constraint references unknown constraint {constraint_id!r}")
            implies = self._constraints[constraint_id].get("implies", {})
            for symbol, value in implies.items():
                if symbol == "a" and float(value) == -9.8 and "g" in state:  # stated g wins (as in the live solver)
                    g = state["g"]
                    g_si = convert(g["value"], g["unit"], self.si_unit.get("g", "m/s^2"))
                    value = -abs(g_si if g_si is not None else g["value"])
                state[symbol] = {"value": float(value), "unit": self.si_unit.get(symbol, "")}
            trace.append(f"apply_constraint {constraint_id} -> {implies}")

        elif name == "convert_units":
            symbol = op.get("symbol")
            to = op.get("to")
            if symbol not in state:
                raise ExecError(f"convert_units on symbol {symbol!r} which is not known yet")
            to_unit = self.si_unit.get(symbol, "") if to == "SI" else to
            current = state[symbol]
            new_value = convert(current["value"], current["unit"], to_unit)
            if new_value is None:
                raise ExecError(f"convert_units cannot convert {symbol} from {current['unit']!r} to {to_unit!r}")
            state[symbol] = {"value": new_value, "unit": to_unit}
            trace.append(f"convert_units {symbol} {current['unit']}->{to_unit} = {new_value:g}")

        elif name == "solve_equation":
            equation_id = op.get("equation")
            for_symbol = op.get("for")
            if equation_id not in self._equations:
                raise ExecError(f"solve_equation references unknown equation {equation_id!r}")
            value = self._solve(equation_id, for_symbol, state)
            state[for_symbol] = {"value": value, "unit": self.si_unit.get(for_symbol, "")}
            trace.append(f"solve_equation {equation_id} for {for_symbol} = {value:g}")

        elif name == "calculus":
            self._calculus(op, state, trace)

        elif name == "multiphase":
            self._multiphase(op, state, trace)

        elif name == "verify":
            trace.append("verify")

        else:
            raise ExecError(f"unknown op {name!r}")

    def _multiphase(self, op: dict[str, Any], state: dict[str, dict[str, Any]], trace: list[str]) -> None:
        """{"op": "multiphase", "target": "s_total"}: solve the case's phases
        with reasoning/multiphase.py (SUVAT per phase, continuity, totals)."""
        from calcmate.models import ExtractedProblem, Quantity
        from calcmate.reasoning.multiphase import MultiPhaseSolver

        target = op.get("target")
        phases = [{k: ((v["value"], v["unit"]) if isinstance(v, dict) else v) for k, v in p.items()} for p in self._phases]
        quantities = {s: Quantity(s, e["value"], e["unit"], "state") for s, e in state.items()
                      if s in ("u", "t_total", "s_total")}
        try:
            steps = MultiPhaseSolver(self.graph).solve(
                ExtractedProblem(raw_text="", quantities=quantities, target=target, phases=phases))
        except Exception as exc:  # noqa: BLE001
            raise ExecError(f"multiphase for {target!r} failed: {exc}") from exc
        base = target.split("@")[0]
        state[target] = {"value": steps[-1].raw_value, "unit": self.si_unit.get(base, "")}
        trace.append(f"multiphase {len(phases)} phase(s) -> {target} = {steps[-1].raw_value:g}")

    def _calculus(self, op: dict[str, Any], state: dict[str, dict[str, Any]], trace: list[str]) -> None:
        """{"op": "calculus", "target": "s"}: plan + run the calculus relations
        (reasoning/calculus.py) from the case's functions and the SI state."""
        from calcmate.reasoning.calculus import execute, parse_function, plan

        relations = {node_id for node_id, _ in self.graph.nodes_by_type("calculus_relation")}
        target = op.get("target")
        functions = {kind: parse_function(text) for kind, text in self._functions.items()}
        values = {symbol: entry["value"] for symbol, entry in state.items()}
        try:
            steps = plan(set(functions), set(values), target)
            for step in steps:
                if step.relation not in relations:
                    raise ExecError(f"calculus relation {step.relation!r} is not in the graph")
            solved = execute(steps, functions, values)
        except ExecError:
            raise
        except Exception as exc:  # noqa: BLE001 - any calculus failure is an execution failure
            raise ExecError(f"calculus for {target!r} failed: {exc}") from exc
        for step in solved:
            state[step.solved_symbol] = {"value": step.raw_value, "unit": self.si_unit.get(step.solved_symbol, "")}
        trace.append(f"calculus {' -> '.join(s.relation for s in steps)} = {solved[-1].raw_value:g}")

    def _solve(self, equation_id: str, for_symbol: str, state: dict[str, dict[str, Any]]) -> float:
        attrs = self._equations[equation_id]
        symbols = list(attrs["symbols"])
        if for_symbol not in symbols:
            raise ExecError(f"{equation_id} does not contain symbol {for_symbol!r}")
        knowns = [symbol for symbol in symbols if symbol != for_symbol]
        missing = [symbol for symbol in knowns if symbol not in state]
        if missing:
            raise ExecError(f"{equation_id}: cannot solve for {for_symbol!r}, missing knowns {missing}")

        left_text, right_text = attrs["expression"].split("=", 1)
        equation = sp.Eq(
            sp.sympify(left_text.strip(), locals=_SYMPY_LOCALS),
            sp.sympify(right_text.strip(), locals=_SYMPY_LOCALS),
        )
        substitutions = {_SYMPY_LOCALS[symbol]: state[symbol]["value"] for symbol in knowns}
        roots = sp.solve(equation.subs(substitutions), _SYMPY_LOCALS[for_symbol])
        reals = [float(root) for root in roots if root.is_real]
        if not reals:
            raise ExecError(f"{equation_id}: no real solution for {for_symbol!r}")
        non_negative = [value for value in reals if value >= 0]
        positive = [value for value in non_negative if value > 1e-9]  # as the live solver: t = 0 is the trivial root
        return min(positive) if positive else min(non_negative) if non_negative else reals[0]

    def _unit_match(self, actual: str, expected: str) -> bool:
        if (actual or "").strip() == (expected or "").strip():
            return True
        # Accept equivalent spellings (m/s == meter/second) but NOT different units
        # (m/s != km/h): a genuine unit is a factor-1.0 conversion of the other.
        factor = convert(1.0, actual, expected)
        return factor is not None and abs(factor - 1.0) < 1e-9
