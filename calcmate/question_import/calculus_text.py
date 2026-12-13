"""Spotting a function of time in a question ("v(t) = 3t^2 - 4t + 5 m/s")
and the instant or interval it is asked about."""

from __future__ import annotations

import re

FUNC = re.compile(
    r"\b(x|s|y|v|a|position|velocity|acceleration)\s*(?:\(\s*t\s*\))?\s*=\s*"
    r"([-+]?\s*[0-9.]*\s*\*?\s*(?:t|sin|cos|e\^)[0-9t.+\-*/^ ()sincoexp]*?)"
    r"(?=\s*(?:\(?\s*(?:m|meters?|metres?|m/s|m/s\^2)\b\)?|,|;|\.\s|\.$|$|\bfor\b|\bwhere\b|\bwith\b|\bin\b|\band\b|\bfind\b))",
    re.I)
KIND = {"x": "position", "s": "position", "y": "position", "position": "position",
        "v": "velocity", "velocity": "velocity", "a": "acceleration", "acceleration": "acceleration"}
INTERVAL = re.compile(r"(?:from|between)\s*(?:time\s*)?t\s*=\s*(-?[\d.]+)\s*(?:s\b|seconds?)?\s*(?:to|and)\s*(?:t\s*=\s*)?(-?[\d.]+)")
FIRST = re.compile(r"first\s+([\d.]+)\s*(?:s\b|seconds?)")
AT_T = re.compile(r"\bat\s+t\s*=\s*([\d.]+)|\bt\s*=\s*([\d.]+)\s*(?:s\b|seconds?)|\bafter\s+([\d.]+)\s*(?:s\b|seconds?)")


def calculus_problem(text: str) -> tuple[dict[str, str], dict[str, float]] | None:
    from calcmate.reasoning.calculus import parse_function

    m = FUNC.search(text)
    if not m:
        return None
    try:
        expr = parse_function(m.group(2).strip())
    except Exception:  # noqa: BLE001
        return None
    functions = {KIND[m.group(1).lower()]: str(expr)}
    times: dict[str, float] = {}
    rest = text[m.end():]
    interval = INTERVAL.search(rest) or INTERVAL.search(text)
    first = FIRST.search(text)
    if interval:
        times["t1"], times["t2"] = float(interval.group(1)), float(interval.group(2))
    elif first:
        times["t1"], times["t2"] = 0.0, float(first.group(1))
    at = AT_T.search(rest)
    if at and "t1" not in times:  # an interval's own "t = 1 s" is not a separate instant
        times["t"] = float(next(g for g in at.groups() if g))
    return functions, times
