"""Turns the LLM's raw extraction JSON into a clean ExtractedProblem.

Deterministic and LLM-free, so it is unit-testable on its own. Steps, in
order (see ``normalize``):

  1. target       - which symbol is asked for         (extraction/target.py)
  2. quantities   - read knowns from the JSON          (this file)
  3. recovery     - repair dropped/mislabelled knowns  (extraction/recovery.py)
  4. triggers     - LLM phrases + grade 6/7 wording    (this file)
"""

from __future__ import annotations

from typing import Any

from calcmate.errors import ExtractionError
from calcmate.extraction.parsing import normalize_symbol, quantity_from_quote, resolve_unit
from calcmate.extraction.recovery import DEFAULT_RECOVERY_RULES, QuantityRecoveryRule
from calcmate.extraction.target import resolve_target
from calcmate.extraction.vocabulary import GRADE_6_7_TRIGGER_PATTERNS, SUPPORTED_SYMBOLS
from calcmate.models import ExtractedProblem, Quantity
from calcmate.symbols import UNIT_BY_SYMBOL


class ExtractionNormalizer:
    def __init__(self, recovery_rules: list[QuantityRecoveryRule] | None = None) -> None:
        self.recovery_rules = recovery_rules if recovery_rules is not None else DEFAULT_RECOVERY_RULES

    def normalize(self, text: str, data: dict[str, Any]) -> ExtractedProblem:
        # 1. target
        target = resolve_target(text, str(data.get("unknown_hint") or data.get("target") or ""))
        if target not in SUPPORTED_SYMBOLS:
            raise ExtractionError(f"Unsupported or missing target symbol: {target!r}")

        # 2. quantities the LLM reported
        quantities = self._read_knowns_raw(data)
        quantities.update(self._read_quantity_list(data))

        # 3. repair what the LLM dropped or mislabelled
        for rule in self.recovery_rules:
            quantities = rule.apply(text, target, quantities)

        # 4. trigger phrases
        return ExtractedProblem(
            raw_text=text,
            quantities=quantities,
            target=target,
            trigger_phrases=self._trigger_phrases(text, data),
            domain_hint=str(data.get("domain_hint", "kinematics")).strip().lower() or "kinematics",
            functions=self._read_functions(data),
            phases=self._read_phases(data),
        )

    @staticmethod
    def _read_phases(data: dict[str, Any]) -> list[dict]:
        """``phases_raw``: [{"a": [3, "m/s^2"], "t": [5, "s"]}, {"t": [10, "s"], "constant": true}, ...]."""
        phases = []
        for raw in data.get("phases_raw") or []:
            phase: dict = {}
            for key, value in (raw or {}).items():
                if key in ("constant", "stops"):
                    phase[key] = bool(value)
                elif key in ("u", "v", "a", "t", "s") and isinstance(value, (list, tuple)) and len(value) == 2:
                    phase[key] = (float(value[0]), str(value[1]))
            if phase:
                phases.append(phase)
        return phases if len(phases) >= 2 else []

    @staticmethod
    def _read_functions(data: dict[str, Any]) -> dict[str, str]:
        """``functions_raw``: {"position"|"velocity"|"acceleration": "4t^3 - 12t^2"}.
        Kept only if it parses as a function of t alone (calculus.parse_function)."""
        from calcmate.reasoning.calculus import KINDS, parse_function

        out: dict[str, str] = {}
        for kind, text in (data.get("functions_raw") or {}).items():
            kind = str(kind).strip().lower()
            if kind in KINDS and text:
                try:
                    out[kind] = str(parse_function(str(text)))
                except Exception as exc:  # noqa: BLE001 - an unparseable formula is an extraction failure
                    raise ExtractionError(f"Could not read the {kind} function {text!r}: {exc}") from exc
        return out

    # ---- step 2: reading quantities

    def _read_knowns_raw(self, data: dict[str, Any]) -> dict[str, Quantity]:
        """The prompt's format: ``knowns_raw`` + ``units`` + ``source_text`` maps."""
        quantities: dict[str, Quantity] = {}
        if "knowns_raw" not in data:
            return quantities

        units = data.get("units", {})
        source_text = data.get("source_text", {})
        for symbol, value in data.get("knowns_raw", {}).items():
            normalized_symbol = str(symbol).strip().lower()
            if normalized_symbol not in SUPPORTED_SYMBOLS:
                continue
            quote = str(source_text.get(symbol, ""))
            claimed_unit = str(units.get(symbol, UNIT_BY_SYMBOL.get(normalized_symbol, "")))
            quantities[normalized_symbol] = Quantity(
                symbol=normalized_symbol,
                value=float(value),
                unit=resolve_unit(claimed_unit, quote),
                source_text=quote,
            )

        # The LLM sometimes quotes a value in source_text but forgets to add
        # it to knowns_raw (source_text["t"] = "6 s", no knowns_raw["t"]).
        # Recover it from the quote instead of reporting under-constrained.
        for symbol, quote in source_text.items():
            normalized_symbol = normalize_symbol(str(symbol))
            if normalized_symbol not in SUPPORTED_SYMBOLS or normalized_symbol in quantities:
                continue
            recovered = quantity_from_quote(normalized_symbol, str(quote))
            if recovered is not None:
                quantities[normalized_symbol] = recovered
        return quantities

    def _read_quantity_list(self, data: dict[str, Any]) -> dict[str, Quantity]:
        """Alternative format: ``quantities: [{symbol, value, unit, source_text}]``."""
        quantities: dict[str, Quantity] = {}
        for item in data.get("quantities", []):
            symbol = str(item.get("symbol", "")).strip().lower()
            if symbol not in SUPPORTED_SYMBOLS:
                continue
            try:
                value = float(item["value"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ExtractionError(f"Invalid quantity for {symbol!r}: {item}") from exc
            quote = str(item.get("source_text", ""))
            quantities[symbol] = Quantity(
                symbol=symbol,
                value=value,
                unit=resolve_unit(str(item.get("unit", "")), quote),
                source_text=quote,
            )
        return quantities

    # ---- step 4: trigger phrases

    def _trigger_phrases(self, text: str, data: dict[str, Any]) -> list[str]:
        raw = data.get("matched_trigger_phrases", data.get("trigger_phrases", []))
        triggers = [str(phrase).strip().lower() for phrase in raw if str(phrase).strip()]

        # Grade 6/7 uniform-motion wording is added whenever it is in the text.
        seen = set(triggers)
        lowered_text = text.lower()
        for phrase, pattern in GRADE_6_7_TRIGGER_PATTERNS:
            if phrase not in seen and pattern.search(lowered_text):
                triggers.append(phrase)
                seen.add(phrase)
        return triggers
