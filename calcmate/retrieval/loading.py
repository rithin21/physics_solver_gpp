"""Case records (dicts from JSONL) -> RetrievedCase objects."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from calcmate.cases import known_symbol_set, normalize_case
from calcmate.models import RetrievedCase


def case_from_dict(data: dict) -> RetrievedCase:
    """Build a RetrievedCase from either corpus schema."""
    data = normalize_case(data)
    return RetrievedCase(
        case_id=data["case_id"],
        problem_text=data.get("problem_text", ""),
        known_symbols=known_symbol_set(data),
        unknown=data.get("unknown", ""),
        domain=data.get("domain", data.get("chapter", "")),
        constraints_fired=list(data.get("constraints_fired", []) or []),
        implied_values=dict(data.get("implied_values", {}) or {}),
        equations_used=list(data.get("equations_used", []) or []),
        law_nodes=list(data.get("law_nodes", []) or []),
        score=float(data.get("score", 0.0)),
        solution_steps=list(data.get("solution_steps", []) or []),
        final_answer=dict(data.get("final_answer", {}) or {}),
        reasoning_program=list(data.get("reasoning_program", []) or []),
        functions={kind: (spec.get("expression", "") if isinstance(spec, dict) else str(spec))
                   for kind, spec in (data.get("functions") or {}).items()},
        phases=[{k: ((v["value"], v["unit"]) if isinstance(v, dict) else v) for k, v in p.items()}
                for p in (data.get("phases") or [])],
    )


def load_cases_jsonl(path: Path | str) -> list[RetrievedCase]:
    cases: list[RetrievedCase] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            cases.append(case_from_dict(json.loads(line)))
    return cases


def load_cases_dir(directory: Path | str) -> list[RetrievedCase]:
    """Every ``*.jsonl`` file in a chapter case directory, concatenated."""
    cases: list[RetrievedCase] = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        cases.extend(load_cases_jsonl(path))
    return cases


def case_to_text(case: RetrievedCase | dict) -> str:
    """The text the FAISS retriever embeds for one case."""
    data = asdict(case) if isinstance(case, RetrievedCase) else dict(case)
    return " | ".join([
        f"problem: {data.get('problem_text', '')}",
        f"knowns: {sorted(data.get('known_symbols', []))}",
        f"unknown: {data.get('unknown', '')}",
        f"domain: {data.get('domain', '')}",
        f"constraints: {data.get('constraints_fired', [])}",
        f"equations: {data.get('equations_used', [])}",
        f"laws: {data.get('law_nodes', [])}",
    ])
