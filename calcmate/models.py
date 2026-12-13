"""Plain data that flows between the pipeline's phases.

No behaviour lives here beyond JSON serialisation: every class is a frozen
dataclass, so a value handed to the next phase can never be mutated behind
the previous phase's back.

Flow:  ExtractedProblem -> ReasoningResult -> Solution
       (with PhaseTrace entries recorded along the way)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Quantity:
    symbol: str
    value: float
    unit: str
    source_text: str


@dataclass(frozen=True)
class ExtractedProblem:
    raw_text: str
    quantities: dict[str, Quantity]
    target: str
    trigger_phrases: list[str] = field(default_factory=list)
    domain_hint: str = "kinematics"
    # Variable acceleration: a quantity given as a function of time, by kind
    # ("position" | "velocity" | "acceleration") -> expression in t, in SI
    # ("3*t**2 - 12*t + 9"). Solved by reasoning/calculus.py, not by the
    # algebraic forward chaining.
    functions: dict[str, str] = field(default_factory=dict)
    # Multi-stage motion: one dict per phase, symbol -> (value, unit) over
    # u, v, a, t, s, plus flags "constant" (a = 0) and "stops" (v = 0).
    # Solved by reasoning/multiphase.py.
    phases: list[dict] = field(default_factory=list)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "target": self.target,
            "domain_hint": self.domain_hint,
            "trigger_phrases": self.trigger_phrases,
            "functions": dict(self.functions),
            "phases": [dict(p) for p in self.phases],
            "quantities": {
                key: {
                    "symbol": quantity.symbol,
                    "value": quantity.value,
                    "unit": quantity.unit,
                    "source_text": quantity.source_text,
                }
                for key, quantity in self.quantities.items()
            },
        }


@dataclass(frozen=True)
class SolutionStep:
    equation_node: str
    law_node: str
    equation: str
    substitution: dict[str, float]
    solved_symbol: str
    value: float
    unit: str
    # Full-precision value before display rounding; used for downstream unit
    # conversion so the conversion does not inherit 4-dp rounding error.
    raw_value: float | None = None


@dataclass(frozen=True)
class RetrievedCase:
    case_id: str
    problem_text: str
    known_symbols: set[str]
    unknown: str
    domain: str
    constraints_fired: list[str]
    implied_values: dict[str, float]
    equations_used: list[str]
    law_nodes: list[str]
    score: float
    solution_steps: list[str] = field(default_factory=list)
    final_answer: dict[str, Any] = field(default_factory=dict)
    # The gold opcode program (schema-v2 cases only). Preserved so
    # scripts/replay_validate.py can re-execute the case through the
    # reasoning-program VM; flat-schema cases leave it empty.
    reasoning_program: list[dict[str, Any]] = field(default_factory=list)
    # Optional decomposition of ``score`` into its hybrid components, populated
    # by retrievers that fuse semantic and structural signals.
    score_breakdown: dict[str, float] = field(default_factory=dict)
    # Variable-acceleration cases: function kind -> expression in t (SI).
    functions: dict[str, str] = field(default_factory=dict)
    # Multi-stage cases: phases as in ExtractedProblem.phases.
    phases: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class UnitValidation:
    expected_unit: str
    actual_unit: str
    is_valid: bool
    message: str


@dataclass(frozen=True)
class PhaseTrace:
    """One line of the solve's audit trail. ``phase`` is a calcmate.phases.Phase value."""

    phase: str
    status: str  # "ok" | "blocked" | "skipped"
    detail: str

    @classmethod
    def ok(cls, phase: str, detail: str) -> "PhaseTrace":
        return cls(phase=phase, status="ok", detail=detail)

    @classmethod
    def blocked(cls, phase: str, detail: str) -> "PhaseTrace":
        return cls(phase=phase, status="blocked", detail=detail)

    @classmethod
    def skipped(cls, phase: str, detail: str) -> "PhaseTrace":
        return cls(phase=phase, status="skipped", detail=detail)


@dataclass(frozen=True)
class ReasoningResult:
    """A verified answer path, from the graph solver or a borrowed case."""

    problem: ExtractedProblem
    constraints_fired: list[str]
    steps: list[SolutionStep]
    law_nodes: list[str]
    unit_validation: UnitValidation
    phase_trace: list[PhaseTrace]
    was_under_constrained: bool = False
    was_contradiction: bool = False


@dataclass(frozen=True)
class AttemptLog:
    problem_text: str
    law_nodes_used: list[str]
    constraints_fired: list[str]
    was_under_constrained: bool
    was_contradiction: bool
    was_unresolved: bool = False


@dataclass(frozen=True)
class Solution:
    problem: ExtractedProblem
    applied_constraints: list[str]
    steps: list[SolutionStep]
    answer_symbol: str
    # None when the attempt ended unresolved: no verified answer was produced,
    # and no unverified number is substituted in its place.
    answer_value: float | None
    answer_unit: str
    law_nodes: list[str]
    narration: str
    retrieved_cases: list[RetrievedCase] = field(default_factory=list)
    unit_validation: UnitValidation | None = None
    phase_trace: list[PhaseTrace] = field(default_factory=list)
    was_under_constrained: bool = False
    was_contradiction: bool = False
    was_unresolved: bool = False
    fallback_case_id: str | None = None
    # Set only on unresolved attempts: the graph traversal explaining what
    # was known and what each candidate equation was missing.
    diagnosis: dict[str, Any] | None = None

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "extraction": self.problem.to_jsonable(),
            "applied_constraints": self.applied_constraints,
            "steps": [
                {
                    "equation_node": step.equation_node,
                    "law_node": step.law_node,
                    "equation": step.equation,
                    "substitution": step.substitution,
                    "solved_symbol": step.solved_symbol,
                    "value": step.value,
                    "unit": step.unit,
                }
                for step in self.steps
            ],
            "answer": {
                "symbol": self.answer_symbol,
                "value": self.answer_value,
                "unit": self.answer_unit,
            },
            "law_nodes": self.law_nodes,
            "narration": self.narration,
            "retrieved_cases": [
                {
                    "case_id": case.case_id,
                    "score": case.score,
                    "constraints_fired": case.constraints_fired,
                    "equations_used": case.equations_used,
                    "law_nodes": case.law_nodes,
                }
                for case in self.retrieved_cases
            ],
            "unit_validation": None
            if self.unit_validation is None
            else {
                "expected_unit": self.unit_validation.expected_unit,
                "actual_unit": self.unit_validation.actual_unit,
                "is_valid": self.unit_validation.is_valid,
                "message": self.unit_validation.message,
            },
            "phase_trace": [
                {"phase": item.phase, "status": item.status, "detail": item.detail}
                for item in self.phase_trace
            ],
            "was_under_constrained": self.was_under_constrained,
            "was_contradiction": self.was_contradiction,
            "was_unresolved": self.was_unresolved,
            "fallback_case_id": self.fallback_case_id,
            "diagnosis": self.diagnosis,
        }
