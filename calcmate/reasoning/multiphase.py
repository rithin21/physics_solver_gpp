"""Multi-stage motion: "accelerates from rest at 3 m/s^2 for 5 s, then travels
at that speed for 10 s, then brakes to rest at 2 m/s^2 - total distance?".

Each phase is ordinary uniform-acceleration motion, solved with the graph's
own SUVAT equations (SympyEquationSolver + EquationGate); the stages are tied
together by the graph's ``multiphase_relation`` nodes (law_multistage_motion):

  phase_continuity     v of phase k = u of phase k+1 (no jumps in velocity)
  phase_total_time     t_total = t_1 + ... + t_n      (also fills one missing t_k)
  phase_total_distance s_total = s_1 + ... + s_n      (also fills one missing s_k)
  phase_average_speed  speed = s_total / t_total

A phase is a dict symbol -> (value, unit) over u, v, a, t, s, plus the flags
"constant": True (a = 0) and "stops": True (v = 0). ``ExtractedProblem.phases``
holds them; targets are "s_total", "t_total", "speed" (average over the whole
motion) or a single phase's quantity written "<symbol>@<k>" (k from 1).
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.errors import UnderConstrainedError
from calcmate.models import ExtractedProblem, Quantity, SolutionStep
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.equation_solver import SympyEquationSolver
from calcmate.reasoning.forward_chaining import ForwardChainingSolver
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.units import to_si

LAW = "law_multistage_motion"
SUVAT = ("u", "v", "a", "t", "s")
PHASE_EQUATIONS = ("eq_v_u_at", "eq_s_ut_half_at2", "eq_v2_u2_2as", "eq_s_vt")
MAX_PASSES = 10


def phase_si(phase: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for symbol in SUVAT:
        if symbol in phase:
            value, unit = phase[symbol]
            out[symbol] = to_si(float(value), unit, symbol)[0]
    if phase.get("constant"):
        out.setdefault("a", 0.0)
        # a constant-speed leg at its own stated speed: u = v (legs may then
        # differ in speed, e.g. "40 km/h for 15 min, then 60 km/h for 15 min")
        if "v" in out:
            out.setdefault("u", out["v"])
        elif "u" in out:
            out.setdefault("v", out["u"])
    if phase.get("stops"):
        out.setdefault("v", 0.0)
    return out


# the multiphase_relation that produces each whole-motion target
FINAL_RELATION = {"s_total": "phase_total_distance", "t_total": "phase_total_time", "speed": "phase_average_speed"}


def phase_kind(phase: dict) -> str:
    """"constant" (a = 0), "stops" (ends at rest) or "accelerating"."""
    return "constant" if phase.get("constant") else "stops" if phase.get("stops") else "accelerating"


def final_relation(target: str) -> str:
    """The relation that yields ``target`` ("s_total" -> phase_total_distance; "s@2" -> phase_continuity)."""
    return FINAL_RELATION.get(parse_target(target)[0], "phase_continuity")


def parse_target(target: str) -> tuple[str, int | None]:
    if "@" in target:
        symbol, k = target.split("@", 1)
        return symbol, int(k)
    return target, None


class MultiPhaseSolver:
    def __init__(self, graph) -> None:
        self.graph = graph
        equations = dict(graph.nodes_by_type("equation"))
        self.equations = [(e, equations[e]) for e in PHASE_EQUATIONS if e in equations]
        self.chain = ForwardChainingSolver(SympyEquationSolver(graph), EquationGate())

    def solve(self, problem: ExtractedProblem) -> list[SolutionStep]:
        if not problem.phases:
            raise UnderConstrainedError("No motion phases given.")
        phases = [phase_si(p) for p in problem.phases]
        totals = {k: q.value for k, q in problem.quantities.items() if k in ("t_total", "s_total")}
        if phases and "u" in problem.quantities and "u" not in phases[0]:
            phases[0]["u"] = problem.quantities["u"].value  # "from rest" etc. apply to the first phase
        steps: list[SolutionStep] = []
        target, k = parse_target(problem.target)

        def record(relation: str, equation: str, symbol: str, value: float, subs: dict) -> None:
            unit = UNIT_BY_SYMBOL.get(symbol, UNIT_BY_SYMBOL.get(symbol.split("_")[0], ""))
            steps.append(SolutionStep(relation, LAW, equation, subs, symbol, round(value, 4), unit, value))

        for _ in range(MAX_PASSES):
            progress = False
            for i, phase in enumerate(phases):  # continuity both ways
                if i + 1 < len(phases):
                    nxt = phases[i + 1]
                    if "v" in phase and "u" not in nxt:
                        nxt["u"] = phase["v"]
                        record("phase_continuity", f"u_{i + 2} = v_{i + 1}", f"u_{i + 2}", phase["v"], {})
                        progress = True
                    elif "u" in nxt and "v" not in phase:
                        phase["v"] = nxt["u"]
                        record("phase_continuity", f"v_{i + 1} = u_{i + 2}", f"v_{i + 1}", nxt["u"], {})
                        progress = True
            for total, part in (("t_total", "t"), ("s_total", "s")):  # a total fixes one missing part
                missing = [i for i, p in enumerate(phases) if part not in p]
                if total in totals and len(missing) == 1:
                    i = missing[0]
                    value = totals[total] - sum(p[part] for j, p in enumerate(phases) if j != i)
                    phases[i][part] = value
                    record("phase_total_time" if part == "t" else "phase_total_distance",
                           f"{part}_{i + 1} = {total} - (other phases)", f"{part}_{i + 1}", value, {total: totals[total]})
                    progress = True
            for i, phase in enumerate(phases):  # each phase: plain SUVAT
                unknown = [s for s in SUVAT if s not in phase]
                if not unknown or len(phase) < 3:
                    continue
                for symbol in unknown:
                    try:
                        solved = self._solve_phase(phase, symbol)
                    except Exception:  # noqa: BLE001 - not solvable yet with this phase's knowns
                        continue
                    for step in solved:
                        if step.solved_symbol not in phase:
                            phase[step.solved_symbol] = step.raw_value
                            steps.append(replace(step, solved_symbol=f"{step.solved_symbol}_{i + 1}",
                                                 substitution={f"{s}_{i + 1}": v for s, v in step.substitution.items()}))
                            progress = True
            if self._reached(target, k, phases, totals):
                break
            if not progress:
                break

        value = self._target_value(target, k, phases, totals)
        if value is None:
            raise UnderConstrainedError(f"Phases don't determine {problem.target!r}.")
        if k is not None:
            relation, equation = "phase_continuity", f"{target}_{k} (phase {k})"
        elif target == "s_total":
            relation, equation = "phase_total_distance", " + ".join(f"s_{i + 1}" for i in range(len(phases))) + " = s_total"
        elif target == "t_total":
            relation, equation = "phase_total_time", " + ".join(f"t_{i + 1}" for i in range(len(phases))) + " = t_total"
        else:
            relation, equation = "phase_average_speed", "speed = s_total / t_total"
        steps.append(SolutionStep(relation, LAW, equation, {}, problem.target if k is None else target,
                                  round(value, 4), UNIT_BY_SYMBOL.get(target if k is None else target, ""), value))
        return steps

    def _solve_phase(self, phase: dict[str, float], symbol: str) -> list[SolutionStep]:
        quantities = {s: Quantity(s, v, UNIT_BY_SYMBOL[s], "phase") for s, v in phase.items()}
        problem = ExtractedProblem(raw_text="", quantities=quantities, target=symbol)
        steps = self.chain.solve(problem, self.equations, [], [])
        return [st for st in steps]

    @staticmethod
    def _target_value(target: str, k: int | None, phases: list[dict], totals: dict) -> float | None:
        if k is not None:
            return phases[k - 1].get(target) if 0 < k <= len(phases) else None
        s_sum = sum(p["s"] for p in phases) if all("s" in p for p in phases) else totals.get("s_total")
        t_sum = sum(p["t"] for p in phases) if all("t" in p for p in phases) else totals.get("t_total")
        if target == "s_total":
            return s_sum
        if target == "t_total":
            return t_sum
        if target == "speed" and s_sum is not None and t_sum:
            return s_sum / t_sum
        return None

    def _reached(self, target, k, phases, totals) -> bool:
        return self._target_value(target, k, phases, totals) is not None
