"""Phase 4: add the values the problem's *wording* implies.

"Starts from rest" means u = 0; "maximum height" means v = 0. Those values
are never stated as numbers, so they come from constraints. Three sources
are consulted in a fixed order, each its own Strategy:

  4a TriggerPhraseConstraints  - graph constraints whose trigger phrase is in the text
  4b CaseSuggestedConstraints  - constraints a similar solved case used (corroborated)
  4c MetaRuleConstraints       - built-in fallbacks (free fall -> a = -9.8, ...)

Every source only ever fires on evidence in the problem's *raw text*, never
on the LLM's self-reported trigger list: a hallucinated phrase would
otherwise silently override a correctly extracted value.
"""

from __future__ import annotations

from typing import Protocol

from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, PhaseTrace, Quantity, RetrievedCase
from calcmate.phases import Phase
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.text_patterns import any_phrase_present, compile_phrase_set


class ConstraintState:
    """The known quantities plus the ordered list of constraints that fired."""

    def __init__(self, quantities: dict[str, Quantity]) -> None:
        self.quantities = dict(quantities)
        self.fired: list[str] = []

    def apply(self, constraint_id: str, implied: dict[str, float], override: bool = False) -> None:
        """Set each implied value (only if unknown, unless ``override``).

        A constraint is recorded as fired only when it changed something.
        Implied quantities carry the constraint id as their ``source_text``,
        which is how narration later tells "given" from "implied".
        """
        changed = False
        for symbol, value in implied.items():
            # "take g = 10 m/s^2": a gravity constraint uses the stated g
            if symbol == "a" and float(value) == -9.8 and "g" in self.quantities:
                value = -abs(self.quantities["g"].value)
            if symbol not in self.quantities or override:
                self.quantities[symbol] = Quantity(symbol, float(value), UNIT_BY_SYMBOL.get(symbol, ""), constraint_id)
                changed = True
        if changed and constraint_id not in self.fired:
            self.fired.append(constraint_id)


class ConstraintSource(Protocol):
    phase: str

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        ...

    def describe(self, count: int, total_fired: int) -> str:
        ...


class TriggerPhraseConstraints:
    """4a: every graph constraint whose trigger phrase occurs in the text."""

    phase = Phase.TRIGGER_CONSTRAINTS

    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        raw_text = problem.raw_text.lower()
        for node_id, attrs in self.graph.nodes_by_type("constraint"):
            if any_phrase_present(attrs.get("trigger_phrases", []), raw_text):
                state.apply(node_id, attrs.get("implies", {}), override=True)

    def describe(self, count: int, total_fired: int) -> str:
        return f"Fired {total_fired} graph trigger constraints."


class CaseSuggestedConstraints:
    """4b: constraints used by a strongly similar retrieved case.

    Symbol/domain overlap alone is a weak signal (any "s from u" problem
    resembles the max-height case), so a case's constraint is only accepted
    when that constraint's own trigger phrase is also in this problem's text.
    In practice that makes this layer a subset of 4a; it is kept so the
    corroboration rule is explicit and traceable.
    """

    phase = Phase.CASE_CONSTRAINTS
    MIN_SCORE = 2

    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        current_signature = set(problem.quantities)
        raw_text = problem.raw_text.lower()
        graph_constraints = {node_id for node_id, _ in self.graph.nodes_by_type("constraint")}
        for case in retrieved_cases:
            if case.score < self.MIN_SCORE or case.unknown != problem.target:
                continue
            if not current_signature & case.known_symbols:
                continue
            for constraint_id in case.constraints_fired:
                if constraint_id not in graph_constraints:
                    continue
                attrs = self.graph.node(constraint_id)
                if any_phrase_present(attrs.get("trigger_phrases", []), raw_text):
                    state.apply(constraint_id, attrs.get("implies", {}))

    def describe(self, count: int, total_fired: int) -> str:
        return f"Accepted {count} retrieved-case constraint suggestions."


class MetaRuleConstraints:
    """4c: built-in rules for wording the graph has no constraint node for."""

    phase = Phase.META_RULES

    # Base phrasings; compiled so "dropping", "started from rest" also match.
    FREE_FALL = compile_phrase_set([
        "free fall", "thrown upward", "thrown up", "dropped",
        "thrown vertically", "vertically upward", "vertically upwards", "straight up", "straight upward",
        "projected upward", "projected vertically", "launched upward", "launched vertically", "fired upward",
        "fired vertically", "tossed upward", "tossed up", "falls freely", "falling freely", "freely falling",
    ])
    FROM_REST = compile_phrase_set(["from rest", "dropped"])

    # What each built-in rule implies - the meta-rule counterpart of a graph
    # constraint's "implies" attribute (see constraint_implies()).
    IMPLIES: dict[str, dict[str, float]] = {
        "meta_free_fall_a_minus_g": {"a": -9.8},
        "meta_from_rest_u_zero": {"u": 0.0},
    }

    # Wording that says the velocity changes. Fires a marker constraint that
    # implies no value; equation_rules.UniformMotionOnlyRule then keeps
    # s = v*t out ("accelerates uniformly to 20 m/s in 10 s" is not 20*10).
    CHANGING_VELOCITY = compile_phrase_set(["accelerat", "decelerat", "brak", "speeds up", "slows down", "slows to",
                                            "retard"])

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        text = problem.raw_text.lower()
        if self.CHANGING_VELOCITY.search(text) and "meta_changing_velocity" not in state.fired:
            state.fired.append("meta_changing_velocity")
        if self.FREE_FALL.search(text):
            state.apply("meta_free_fall_a_minus_g", self.IMPLIES["meta_free_fall_a_minus_g"], override=True)
        if "u" not in state.quantities and self.FROM_REST.search(text):
            state.apply("meta_from_rest_u_zero", self.IMPLIES["meta_from_rest_u_zero"])

    def describe(self, count: int, total_fired: int) -> str:
        return f"Applied {count} fallback constraints."


def constraint_implies(graph: PhysicsKnowledgeGraph, constraint_id: str) -> dict[str, float]:
    """What a constraint id implies, whether it is a graph constraint node or
    a built-in meta rule. Unknown ids imply nothing."""
    if constraint_id in MetaRuleConstraints.IMPLIES:
        return dict(MetaRuleConstraints.IMPLIES[constraint_id])
    try:
        return dict(graph.node(constraint_id).get("implies", {}))
    except KeyError:
        return {}


class ConstraintResolver:
    """Runs the constraint sources in order and records one trace line each."""

    def __init__(self, sources: list[ConstraintSource]) -> None:
        self.sources = sources

    @classmethod
    def default(cls, graph: PhysicsKnowledgeGraph) -> "ConstraintResolver":
        return cls([TriggerPhraseConstraints(graph), CaseSuggestedConstraints(graph), MetaRuleConstraints()])

    def resolve(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase],
        trace: list[PhaseTrace] | None = None,
    ) -> ConstraintState:
        state = ConstraintState(problem.quantities)
        for source in self.sources:
            before = len(state.fired)
            source.apply(problem, state, retrieved_cases)
            if trace is not None:
                trace.append(PhaseTrace.ok(source.phase, source.describe(len(state.fired) - before, len(state.fired))))
        return state
