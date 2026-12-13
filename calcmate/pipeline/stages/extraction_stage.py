"""Phases 1 and 1b: read the problem, then convert every known into SI."""

from __future__ import annotations

from dataclasses import replace

from calcmate.extraction import Extractor
from calcmate.models import ExtractedProblem, PhaseTrace, Quantity
from calcmate.phases import Phase
from calcmate.pipeline.context import SolveContext
from calcmate.units import to_si


class ExtractionStage:
    def __init__(self, extractor: Extractor) -> None:
        self.extractor = extractor

    def run(self, ctx: SolveContext) -> None:
        problem = self.extractor.extract(ctx.text)#fn1
        ctx.trace.append(PhaseTrace.ok(
            Phase.EXTRACTION,
            f"Extracted knowns {sorted(problem.quantities)} and target {problem.target}.",
        ))
        ctx.problem = self._to_si(problem, ctx.trace)#fn2

    @staticmethod
    def _to_si(problem: ExtractedProblem, trace: list[PhaseTrace]) -> ExtractedProblem:
        """Every graph equation is in SI. Substituting "300 km / 5 h" as
        300/5 would be numerically wrong while still carrying the symbol's SI
        label ("m/s"), so inputs are converted before anything solves.

        An unrecognised unit is left as-is; phase 7 verification then flags
        the mismatch instead of it being silently treated as SI.
        """
        converted: dict[str, Quantity] = {}
        notes: list[str] = []
        for symbol, quantity in problem.quantities.items():
            si_value, si_unit = to_si(quantity.value, quantity.unit, symbol)
            if si_unit == quantity.unit and si_value == quantity.value:
                converted[symbol] = quantity
                continue
            converted[symbol] = replace(quantity, value=si_value, unit=si_unit)
            notes.append(f"{symbol}: {quantity.value:g} {quantity.unit} -> {si_value:g} {si_unit}")

        trace.append(PhaseTrace.ok(
            Phase.SI_NORMALIZATION,
            "Converted to SI: " + "; ".join(notes) if notes else "All knowns were already in SI.",
        ))
        return replace(problem, quantities=converted)
