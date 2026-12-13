"""Loading the solved-case dataset (both schemas) into one flat shape.

Two case schemas exist in the corpus. The flat one states its structure
directly (``known_symbols``/``unknown``/``equations_used``/
``constraints_fired``); the v2 one states it as a ``reasoning_program`` of
opcodes, with knowns under ``givens`` and the target under ``target``.

Every consumer downstream - the node2vec similarity graph, the TF-IDF
retriever, and CaseFallbackSolver - reads the flat fields, so v2 cases are
converted once here (Adapter) and "structurally similar case" means the same
thing across both corpora.
"""

from __future__ import annotations

import json
from pathlib import Path

from calcmate.config import FLAT_CASE_PATHS, V2_CASE_DIRS


def normalize_case(data: dict) -> dict:
    """Bring a schema-v2 case up to the flat shape; flat cases pass through.

    ``reasoning_program`` is kept untouched so scripts/replay_validate.py can
    still execute v2 cases through the VM.
    """
    if "reasoning_program" not in data and "givens" not in data:
        return data

    program = data.get("reasoning_program", []) or []
    givens = data.get("givens", {}) or {}
    target = data.get("target", {}) or {}

    normalized = dict(data)
    normalized.setdefault("domain", data.get("chapter", "kinematics"))
    normalized["known_symbols"] = sorted(givens)
    normalized["unknown"] = target.get("symbol", "")
    normalized["equations_used"] = [op["equation"] for op in program if op.get("op") == "solve_equation"]
    if any(op.get("op") == "multiphase" for op in program):
        # one part per phase kind, plus the relation that produces the target
        kinds = ["phase_constant" if p.get("constant") else "phase_stops" if p.get("stops") else "phase_accelerating"
                 for p in data.get("phases") or []]
        symbol = target.get("symbol", "").split("@")[0]
        final = {"s_total": "phase_total_distance", "t_total": "phase_total_time", "speed": "phase_average_speed"}
        normalized["equations_used"] += kinds + [final.get(symbol, "phase_continuity")]
    if any(op.get("op") == "calculus" for op in program):
        # the calculus relations the case's functions + target need, as recipe parts
        from calcmate.reasoning.calculus import plan

        known = set(givens) | {"u"}  # u may come from a constraint ("from rest"); parts only
        try:
            normalized["equations_used"] += [s.relation for s in plan(set(data.get("functions") or {}), known,
                                                                      target.get("symbol", ""))]
        except Exception:  # noqa: BLE001 - an unplannable case keeps the ops it states
            pass
    normalized["constraints_fired"] = [op["constraint"] for op in program if op.get("op") == "apply_constraint"]
    normalized["law_nodes"] = [op["law"] for op in program if op.get("op") == "identify_law"]
    # v2 states constraints by id and lets the graph supply what they imply,
    # so there is no per-case implied-value map to carry over.
    normalized.setdefault("implied_values", {})
    return normalized


def load_all_cases(paths: list[Path] | None = None, directories: list[Path] | None = None) -> list[dict]:
    """Every case across both corpora, de-duplicated by case_id (first wins),
    all in the flat shape."""
    cases: dict[str, dict] = {}

    def ingest(path: Path) -> None:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                data = normalize_case(json.loads(line))
                cases.setdefault(data["case_id"], data)

    for path in FLAT_CASE_PATHS if paths is None else paths:
        if path.exists():
            ingest(path)
    for directory in V2_CASE_DIRS if directories is None else directories:
        if directory.is_dir():
            for path in sorted(directory.glob("*.jsonl")):
                ingest(path)
    return list(cases.values())


def known_symbol_set(case: dict) -> set[str]:
    """Bare symbols of a case's knowns. Older records store "symbol=value"."""
    return {str(raw).split("=")[0].strip() for raw in case.get("known_symbols", []) or []}


Recipe = tuple[str, tuple[str, ...], frozenset[tuple[str, float]]]


def case_recipe(case: dict, graph) -> Recipe:
    """A case's solution recipe with constraints compared by *meaning*.

    ``(unknown, equations_used, {(symbol, implied value), ...})`` - so
    ``meta_from_rest_u_zero`` and ``constraint_from_rest`` (both u = 0) give
    the same recipe.

    Only constraints that feed the recipe's equations count: "constant speed"
    (a = 0) on an ``s = v*t`` problem changes nothing about how it is solved.
    A constraint id nothing knows about keeps its id as its meaning, so it
    never silently matches something else.
    """
    from calcmate.reasoning.constraints import constraint_implies  # avoid an import cycle

    equations = tuple(case.get("equations_used") or [])
    symbols_of = dict(graph.nodes_by_type("equation"))
    used = {s for eq in equations for s in symbols_of.get(eq, {}).get("symbols", [])}

    meanings: set[tuple[str, float]] = set()
    for constraint_id in case.get("constraints_fired") or []:
        implied = constraint_implies(graph, constraint_id)
        if not implied:
            meanings.add((constraint_id, float("nan")))
        meanings |= {(symbol, float(value)) for symbol, value in implied.items() if symbol in used}
    return (case.get("unknown", ""), equations, frozenset(meanings))
