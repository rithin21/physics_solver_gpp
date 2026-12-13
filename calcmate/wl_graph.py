"""Problems, solved cases and solver results -> labelled graphs for WL similarity.

This module only *draws* (`_draw`). What a problem's chain looks like comes
from the same objects that solve it:

  * constraints - the app's ConstraintResolver (phase 4a-4c), labelled by what
    they imply (`constraint_implies`);
  * the chain   - the SolvingEngine that would solve the problem
    (reasoning/engines.py: algebraic, calculus or multi-stage), via its
    ``structure`` method - no numbers are computed.

So a query and a case that the app would treat the same way get the same graph.

Graph vocabulary
  nodes  q:<sym>   "given:<sym>" / "implied:<sym>" / "derived:<sym>"  (+ "*" on the target)
         eq:<i>    relation id (equation / calculus / phase relation)    law:<i>  law id
         c:<cid>   "implies:<sym>=<value>,..."  (labelled by meaning, not by id,
                   so a graph constraint and a meta rule that say the same
                   thing - e.g. a = -9.8 - look the same)
  edges  q -input_of-> eq,  eq -produces-> q,  eq -expressed_as-> law,  c -implies-> q
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.models import ExtractedProblem, Quantity
from calcmate.reasoning.constraints import ConstraintResolver, constraint_implies
from calcmate.reasoning.engines import (
    PLACEHOLDER_VALUE,
    StructuralStep,
    default_engines,
    dependency_chain,
    select_engine,
)
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.symbols import UNIT_BY_SYMBOL

Nodes = dict[str, str]   # node id -> label used for WL colouring
Edges = list[tuple[str, str, str]]  # (source id, target id, edge type)


def _constraint_label(implied: dict[str, float]) -> str:
    return "implies:" + ",".join(f"{s}={float(v):g}" for s, v in sorted(implied.items()))


def _draw(
    target: str,
    given: set[str],
    implied_by: dict[str, str],                # symbol -> constraint id that set it
    constraints: dict[str, dict[str, float]],  # constraint id -> what it implies
    steps: list[StructuralStep],
) -> tuple[Nodes, Edges]:
    nodes: Nodes = {}
    edges: Edges = []
    derived = {s.output for s in steps}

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
        nodes[eq] = step.relation
        nodes[law] = step.law
        edges.append((eq, law, "expressed_as"))
        for sym in sorted(step.inputs):
            edges.append((qty(sym), eq, "input_of"))
        edges.append((eq, qty(step.output), "produces"))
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
    """ExtractedProblem -> graph: the app's constraint resolution, then the
    chain the solving engine for this problem's shape would use."""
    state = ConstraintResolver.default(graph).resolve(problem, [])
    fired = list(state.fired)
    implied_by = {s: q.source_text for s, q in state.quantities.items() if q.source_text in fired}
    given = set(state.quantities) - set(implied_by)
    constraints = {cid: constraint_implies(graph, cid) for cid in fired}

    constrained = replace(problem, quantities=state.quantities)
    chain = select_engine(default_engines(graph, gate), constrained).structure(constrained, fired)
    return _draw(problem.target, given | chain.extra_given, implied_by, constraints, chain.steps)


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
    steps: list[StructuralStep] = []
    last = len(case.equations_used) - 1
    for i, eq_id in enumerate(case.equations_used):
        syms = set(symbols_of.get(eq_id, {}).get("symbols", []))
        unknown = syms - known
        solved = case.unknown if i == last or not unknown else sorted(unknown)[0]
        steps.append(StructuralStep(eq_id, graph.law_of_equation(eq_id), frozenset(syms - {solved}), solved))
        known.add(solved)
    return _draw(case.unknown, given, implied_by, constraints, dependency_chain(steps, case.unknown))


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
        StructuralStep(st.equation_node, st.law_node, frozenset(st.substitution), st.solved_symbol)
        for st in result.steps
    ]
    return _draw(problem.target, given, implied_by, constraints, dependency_chain(steps, problem.target))
