"""Problems, solved cases and solver results -> labelled graphs for WL similarity.

Every graph is drawn by the same builder (`_draw`) from the same ingredients
the real pipeline produces, so a query and a case that the app would treat
the same way get the same graph:

  * constraints come from the app's own ConstraintResolver (phase 4a-4c),
    and what each constraint implies from `constraint_implies`;
  * the equation chain comes from the app's own `derive_reachable` with the
    real EquationGate (phase 4d), pruned to the steps the target depends on.

Graph vocabulary
  nodes  q:<sym>   "given:<sym>" / "implied:<sym>" / "derived:<sym>"  (+ "*" on the target)
         eq:<i>    equation id          law:<i>  law id
         c:<cid>   "implies:<sym>=<value>,..."  (labelled by meaning, not by id,
                   so a graph constraint and a meta rule that say the same
                   thing - e.g. a = -9.8 - look the same)
  edges  q -input_of-> eq,  eq -produces-> q,  eq -expressed_as-> law,  c -implies-> q
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from calcmate.errors import ReasoningError
from calcmate.models import ExtractedProblem, Quantity, SolutionStep
from calcmate.reasoning.constraints import ConstraintResolver, constraint_implies
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.forward_chaining import ForwardChainingSolver
from calcmate.symbols import UNIT_BY_SYMBOL

Nodes = dict[str, str]   # node id -> label used for WL colouring
Edges = list[tuple[str, str, str]]  # (source id, target id, edge type)

# Flat-schema cases record which symbols are known but not their values.
# Only the *structure* matters here; the one value the EquationGate looks at
# is whether a is zero, and a stated acceleration is non-zero.
PLACEHOLDER_VALUE = 1.0


@dataclass(frozen=True)
class _Step:
    equation: str
    law: str
    inputs: frozenset[str]
    solved: str


class _StructuralSolver:
    """Stands in for SympyEquationSolver inside ForwardChainingSolver: it
    "solves" every enabled equation with a placeholder number and records
    which equation produced which symbol from which inputs."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.steps: list[_Step] = []

    def solve(self, equation_id: str, attrs: dict, quantities: dict, target: str) -> SolutionStep:
        inputs = frozenset(attrs["symbols"]) - {target}
        law = self.graph.law_of_equation(equation_id)
        self.steps.append(_Step(equation_id, law, inputs, target))
        unit = UNIT_BY_SYMBOL.get(target, "")
        return SolutionStep(
            equation_node=equation_id, law_node=law, equation=attrs.get("expression", ""),
            substitution={s: 0.0 for s in inputs}, solved_symbol=target,
            value=PLACEHOLDER_VALUE, unit=unit, raw_value=PLACEHOLDER_VALUE,
        )


def _constraint_label(implied: dict[str, float]) -> str:
    return "implies:" + ",".join(f"{s}={float(v):g}" for s, v in sorted(implied.items()))


def _prune(steps: list[_Step], target: str) -> list[_Step]:
    """Keep only the steps the target depends on (walking back from the target).
    If the target was never reached, keep everything derived: that is what
    the app understood before it got stuck."""
    if not any(s.solved == target for s in steps):
        return steps
    needed, kept = {target}, []
    for step in reversed(steps):
        if step.solved in needed:
            kept.append(step)
            needed.discard(step.solved)
            needed |= step.inputs
    return list(reversed(kept))


def _draw(
    target: str,
    given: set[str],
    implied_by: dict[str, str],                # symbol -> constraint id that set it
    constraints: dict[str, dict[str, float]],  # constraint id -> what it implies
    steps: list[_Step],
) -> tuple[Nodes, Edges]:
    nodes: Nodes = {}
    edges: Edges = []
    derived = {s.solved for s in steps}

    def qty(sym: str) -> str:
        if sym in derived:
            origin = "derived"
        elif sym in implied_by:
            origin = "implied"
        elif sym in given:
            origin = "given"
        else:
            origin = "derived"  # e.g. an unreached target
        nodes[f"q:{sym}"] = f"{origin}:{sym}{'*' if sym == target else ''}"
        return f"q:{sym}"

    for i, step in enumerate(steps):
        eq, law = f"eq:{i}", f"law:{i}"
        nodes[eq] = step.equation
        nodes[law] = step.law
        edges.append((eq, law, "expressed_as"))
        for sym in sorted(step.inputs):
            edges.append((qty(sym), eq, "input_of"))
        edges.append((eq, qty(step.solved), "produces"))
    qty(target)

    # A constraint is drawn only if a value it set is used in the chain.
    for cid, implied in constraints.items():
        hits = [s for s in implied if implied_by.get(s) == cid and f"q:{s}" in nodes]
        if hits:
            nodes[f"c:{cid}"] = _constraint_label(implied)
            for sym in hits:
                edges.append((f"c:{cid}", f"q:{sym}", "implies"))
    return nodes, edges


# ---- the shared builder: what the app's reasoning makes of a problem

def problem_to_wl_graph(problem: ExtractedProblem, graph, gate: EquationGate | None = None) -> tuple[Nodes, Edges]:
    """ExtractedProblem -> graph, using the app's phase-4 constraint resolution
    and phase-4d equation selection. No numbers are computed, so this also
    works for problems the numeric solver fails on."""
    gate = gate or EquationGate()
    state = ConstraintResolver.default(graph).resolve(problem, [])
    fired = list(state.fired)
    implied_by = {s: q.source_text for s, q in state.quantities.items() if q.source_text in fired}
    given = set(state.quantities) - set(implied_by)
    constraints = {cid: constraint_implies(graph, cid) for cid in fired}

    if problem.phases:  # multi-stage motion: one node per phase, then the total
        from calcmate.reasoning.multiphase import LAW as PHASE_LAW, parse_target

        steps = []
        for i, phase in enumerate(problem.phases, 1):
            kind = "constant" if phase.get("constant") else "stops" if phase.get("stops") else "accelerating"
            inputs = frozenset(f"{k}_phase" for k in phase if k in ("u", "v", "a", "t", "s"))
            steps.append(_Step(f"phase_{kind}", PHASE_LAW, inputs, f"phase_{i}"))
        base, _ = parse_target(problem.target)
        final = {"s_total": "phase_total_distance", "t_total": "phase_total_time", "speed": "phase_average_speed"}
        steps.append(_Step(final.get(base, "phase_continuity"), PHASE_LAW,
                           frozenset(f"phase_{i}" for i in range(1, len(problem.phases) + 1)), problem.target))
        return _draw(problem.target, given | {s.solved for s in steps[:-1]}, implied_by, constraints, steps)

    if problem.functions:  # variable acceleration: the calculus plan is the chain
        from calcmate.reasoning.calculus import LAW, plan

        given |= set(problem.functions)
        try:
            calc = plan(set(problem.functions), set(state.quantities), problem.target)
        except ReasoningError:
            calc = []
        steps = [_Step(s.relation, LAW, frozenset(s.inputs), s.output) for s in calc]
        return _draw(problem.target, given, implied_by, constraints, steps)

    # Run the real forward-chaining loop, with arithmetic stubbed out, so the
    # chain is exactly the equations the solver would pick, in its order.
    recorder = _StructuralSolver(graph)
    problem = replace(problem, quantities=state.quantities)
    try:
        ForwardChainingSolver(recorder, gate).solve(problem, graph.nodes_by_type("equation"), fired, [])
    except ReasoningError:
        pass  # target unreachable: keep whatever was derived before getting stuck
    steps = recorder.steps

    constraints = {cid: constraint_implies(graph, cid) for cid in fired}
    return _draw(problem.target, given, implied_by, constraints, _prune(steps, problem.target))


def query_to_wl_graph(problem: ExtractedProblem, graph) -> tuple[Nodes, Edges]:
    """The query side of retrieval: what the app understood of the problem."""
    return problem_to_wl_graph(problem, graph)


def case_to_wl_graph(case, graph) -> tuple[Nodes, Edges]:
    """RetrievedCase -> graph by running the app's reasoning on the case's own
    text, so cases and queries are drawn the same way.

    If the app can't reach the case's unknown from its text, the case's
    stored recipe (equations_used + constraints_fired) is drawn instead."""
    problem = ExtractedProblem(
        raw_text=case.problem_text,
        quantities={
            s: Quantity(s, PLACEHOLDER_VALUE, UNIT_BY_SYMBOL.get(s, ""), case.problem_text)
            for s in case.known_symbols
        },
        target=case.unknown,
        domain_hint=getattr(case, "domain", "kinematics") or "kinematics",
        functions=dict(getattr(case, "functions", {}) or {}),
        phases=list(getattr(case, "phases", []) or []),
    )
    nodes, edges = problem_to_wl_graph(problem, graph)
    if any(kind == "produces" and dst == f"q:{case.unknown}" for _, dst, kind in edges):
        return nodes, edges
    return _recipe_to_wl_graph(case, graph)


def _recipe_to_wl_graph(case, graph) -> tuple[Nodes, Edges]:
    """Draw a case from its stored recipe, in the same style as everything else."""
    constraints: dict[str, dict[str, float]] = {}
    implied_by: dict[str, str] = {}
    for cid in case.constraints_fired:
        implied = constraint_implies(graph, cid)
        if not implied:  # id neither in the graph nor a meta rule
            implied = {s: v for s, v in case.implied_values.items() if s not in implied_by}
        constraints[cid] = implied
        for sym in implied:
            implied_by.setdefault(sym, cid)
    given = set(case.known_symbols) - set(implied_by)

    symbols_of = dict(graph.nodes_by_type("equation"))
    known = given | set(implied_by)
    steps: list[_Step] = []
    last = len(case.equations_used) - 1
    for i, eq_id in enumerate(case.equations_used):
        syms = set(symbols_of.get(eq_id, {}).get("symbols", []))
        unknown = syms - known
        solved = case.unknown if i == last or not unknown else sorted(unknown)[0]
        steps.append(_Step(eq_id, graph.law_of_equation(eq_id), frozenset(syms - {solved}), solved))
        known.add(solved)
    return _draw(case.unknown, given, implied_by, constraints, _prune(steps, case.unknown))


def result_to_wl_graph(result) -> tuple[Nodes, Edges]:
    """ReasoningResult / Solution -> graph of the steps the solver presented."""
    problem = result.problem
    fired = getattr(result, "applied_constraints", None)
    if fired is None:
        fired = result.constraints_fired
    fired = list(fired)
    quantities = problem.quantities
    implied_by = {s: q.source_text for s, q in quantities.items() if q.source_text in fired}
    given = {s for s, q in quantities.items() if s not in implied_by and q.source_text != "derived"}
    constraints = {
        cid: {s: getattr(quantities[s], "value", 0.0) for s, c in implied_by.items() if c == cid}
        for cid in fired
    }
    steps = [
        _Step(st.equation_node, st.law_node, frozenset(st.substitution), st.solved_symbol)
        for st in result.steps
    ]
    return _draw(problem.target, given, implied_by, constraints, _prune(steps, problem.target))
