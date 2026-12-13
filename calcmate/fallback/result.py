"""What a successful phase-5b fallback hands back to the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from calcmate.models import SolutionStep


@dataclass(frozen=True)
class FallbackResult:
    steps: list[SolutionStep]
    source_case_id: str
    applied_constraints: list[str]
    # GNN composition only: the equation chain built, and the voted
    # constraints used beyond what the text states (flagged mode).
    composed_chain: tuple[str, ...] = ()
    assumptions: tuple = ()
