"""Reasoning-program VM (used by scripts/replay_validate.py, not by the live pipeline).

Executes a ``reasoning_program`` (the opcode list defined in the dataset schema)
op-by-op against the knowledge graph, using Pint for unit conversion and SymPy
for equation solving. It is the deterministic engine that (a) replays dataset
cases to prove each program reproduces its ``final_answer`` and (b) will later
back the live planner->execute path.

Each opcode is one handler method, registered in ``ProgramExecutor.OPS``
(Command pattern): adding an opcode is adding a method and a table entry.

  identify_law      the law must exist in the graph
  convert_units     a known into SI (or into the answer's unit)
  apply_constraint  set what a graph constraint implies (a stated g wins over 9.8)
  solve_equation    solve one graph equation for one symbol
  calculus          plan + run calculus relations over the case's ``functions``
  multiphase        solve the case's ``phases`` (multi-stage motion)
  verify            no-op marker

The VM reads all physics knowledge (SI units, dimensions, equation expressions,
constraint implications) from the graph -- no hard-coded per-symbol tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import sympy as sp

from calcmate.knowledge import PhysicsKnowledgeGraph, load_default_graph
from calcmate.symbols import CANONICAL_SYMBOLS
from calcmate.units import convert

# SymPy symbols the kinematics equations may reference: every canonical symbol.
_SYMPY_LOCALS = {name: sp.Symbol(name) for name in CANONICAL_SYMBOLS}

State = dict[str, dict[str, Any]]  # symbol -> {"value": float, "unit": str}


class ExecError(Exception):
    """A reasoning program could not be executed (invalid op, missing known, ...)."""


@dataclass
class ExecResult:
    ok: bool
    computed_value: float | None
    computed_unit: str | None
    error: str | None = None
    trace: list[str] = field(default_factory=list)


@dataclass
class _Run:
    """Everything one case's execution reads and writes."""

    state: State
    trace: list[str]
    functions: dict[str, str]  # calculus: kind -> expression in t (SI)
    phases: list[dict]         # multi-stage motion


class ProgramExecutor:
    def __init__(self, graph: PhysicsKnowledgeGraph | None = None) -> None:
        self.graph = graph or load_default_graph()
        self.si_unit: dict[str, str] = {
            attrs["symbol"]: attrs.get("unit", "")
            for _, attrs in self.graph.nodes_by_type("quantity") if attrs.get("symbol")
        }
        self._laws = {node_id for node_id, _ in self.graph.nodes_by_type("law")}
        self._equations = dict(self.graph.nodes_by_type("equation"))
        self._constraints = dict(self.graph.nodes_by_type("constraint"))
        self._calculus_relations = {node_id for node_id, _ in self.graph.nodes_by_type("calculus_relation")}
        self.OPS: dict[str, Callable[[dict, _Run], None]] = {
            "identify_law": self._identify_law,
            "convert_units": self._convert_units,
            "apply_constraint": self._apply_constraint,
            "solve_equation": self._solve_equation,
            "calculus": self._calculus,
            "multiphase": self._multiphase,
            "verify": lambda op, run: run.trace.append("verify"),
        }

    # ---- running a case

    def execute(self, case: dict[str, Any], tolerance: float = 0.01) -> ExecResult:
        """Run a case's program; compare the resulting target value to final_answer."""
        run = _Run(
            state={s: {"value": float(q["value"]), "unit": q.get("unit", "")} for s, q in case.get("givens", {}).items()},
            trace=[],
            functions={kind: spec["expression"] for kind, spec in (case.get("functions") or {}).items()},
            phases=case.get("phases") or [],
        )
        try:
            for op in case.get("reasoning_program", []):
                handler = self.OPS.get(op.get("op"))
                if handler is None:
                    raise ExecError(f"unknown op {op.get('op')!r}")
                handler(op, run)
        except ExecError as exc:
            return ExecResult(False, None, None, str(exc), run.trace)
        return self._check_answer(case, run, tolerance)

    def _check_answer(self, case: dict[str, Any], run: _Run, tolerance: float = 0.01) -> ExecResult:
        target_symbol = case.get("target", {}).get("symbol")
        if target_symbol not in run.state:
            return ExecResult(False, None, None, f"target {target_symbol!r} was never solved", run.trace)

        computed = run.state[target_symbol]
        value, unit = round(computed["value"], 4), computed["unit"]
        expected = case.get("final_answer", {})
        try:
            expected_value = float(expected["value"])
        except (KeyError, TypeError, ValueError):
            return ExecResult(False, value, unit, "case has no numeric final_answer.value", run.trace)
        expected_unit = expected.get("unit", "")

        if not self._unit_match(unit, expected_unit):
            return ExecResult(False, value, unit, f"unit mismatch: computed {unit!r} vs final_answer {expected_unit!r}",
                              run.trace)
        if abs(computed["value"] - expected_value) > max(tolerance, 0.005 * abs(expected_value)):
            return ExecResult(False, value, unit, f"value mismatch: computed {value} vs final_answer {expected_value}",
                              run.trace)
        return ExecResult(True, value, unit, None, run.trace)

    # ---- op handlers

    def _identify_law(self, op: dict, run: _Run) -> None:
        law = op.get("law")
        if law not in self._laws:
            raise ExecError(f"identify_law references unknown law {law!r}")
        run.trace.append(f"identify_law {law}")

    def _apply_constraint(self, op: dict, run: _Run) -> None:
        constraint_id = op.get("constraint")
        if constraint_id not in self._constraints:
            raise ExecError(f"apply_constraint references unknown constraint {constraint_id!r}")
        implies = self._constraints[constraint_id].get("implies", {})
        for symbol, value in implies.items():
            if symbol == "a" and float(value) == -9.8 and "g" in run.state:  # stated g wins (as in the live solver)
                g = run.state["g"]
                g_si = convert(g["value"], g["unit"], self.si_unit.get("g", "m/s^2"))
                value = -abs(g_si if g_si is not None else g["value"])
            run.state[symbol] = {"value": float(value), "unit": self.si_unit.get(symbol, "")}
        run.trace.append(f"apply_constraint {constraint_id} -> {implies}")

    def _convert_units(self, op: dict, run: _Run) -> None:
        symbol, to = op.get("symbol"), op.get("to")
        if symbol not in run.state:
            raise ExecError(f"convert_units on symbol {symbol!r} which is not known yet")
        to_unit = self.si_unit.get(symbol, "") if to == "SI" else to
        current = run.state[symbol]
        new_value = convert(current["value"], current["unit"], to_unit)
        if new_value is None:
            raise ExecError(f"convert_units cannot convert {symbol} from {current['unit']!r} to {to_unit!r}")
        run.state[symbol] = {"value": new_value, "unit": to_unit}
        run.trace.append(f"convert_units {symbol} {current['unit']}->{to_unit} = {new_value:g}")

    def _solve_equation(self, op: dict, run: _Run) -> None:
        equation_id, for_symbol = op.get("equation"), op.get("for")
        if equation_id not in self._equations:
            raise ExecError(f"solve_equation references unknown equation {equation_id!r}")
        value = self._solve(equation_id, for_symbol, run.state)
        run.state[for_symbol] = {"value": value, "unit": self.si_unit.get(for_symbol, "")}
        run.trace.append(f"solve_equation {equation_id} for {for_symbol} = {value:g}")

    def _calculus(self, op: dict, run: _Run) -> None:
        """{"op": "calculus", "target": "s"}: plan + run the calculus relations
        (reasoning/calculus.py) from the case's functions and the SI state."""
        from calcmate.reasoning.calculus import execute, parse_function, plan

        target = op.get("target")
        functions = {kind: parse_function(text) for kind, text in run.functions.items()}
        values = {symbol: entry["value"] for symbol, entry in run.state.items()}
        try:
            steps = plan(set(functions), set(values), target)
            unknown = [step.relation for step in steps if step.relation not in self._calculus_relations]
            if unknown:
                raise ExecError(f"calculus relation {unknown[0]!r} is not in the graph")
            solved = execute(steps, functions, values)
        except ExecError:
            raise
        except Exception as exc:  # noqa: BLE001 - any calculus failure is an execution failure
            raise ExecError(f"calculus for {target!r} failed: {exc}") from exc
        for step in solved:
            run.state[step.solved_symbol] = {"value": step.raw_value, "unit": self.si_unit.get(step.solved_symbol, "")}
        run.trace.append(f"calculus {' -> '.join(s.relation for s in steps)} = {solved[-1].raw_value:g}")

    def _multiphase(self, op: dict, run: _Run) -> None:
        """{"op": "multiphase", "target": "s_total"}: solve the case's phases
        with reasoning/multiphase.py (SUVAT per phase, continuity, totals)."""
        from calcmate.models import ExtractedProblem, Quantity
        from calcmate.reasoning.multiphase import MultiPhaseSolver

        target = op.get("target")
        phases = [{k: ((v["value"], v["unit"]) if isinstance(v, dict) else v) for k, v in p.items()} for p in run.phases]
        quantities = {s: Quantity(s, e["value"], e["unit"], "state") for s, e in run.state.items()
                      if s in ("u", "t_total", "s_total")}
        try:
            steps = MultiPhaseSolver(self.graph).solve(
                ExtractedProblem(raw_text="", quantities=quantities, target=target, phases=phases))
        except Exception as exc:  # noqa: BLE001
            raise ExecError(f"multiphase for {target!r} failed: {exc}") from exc
        run.state[target] = {"value": steps[-1].raw_value, "unit": self.si_unit.get(target.split("@")[0], "")}
        run.trace.append(f"multiphase {len(phases)} phase(s) -> {target} = {steps[-1].raw_value:g}")

    # ---- helpers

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
