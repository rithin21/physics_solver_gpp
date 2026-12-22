"""A solved reading of a question -> a schema-v2 case.

The reasoning_program is the solver's own chain (so replay_validate can
re-derive it), and final_answer is the solver's value converted to the
answer's unit - never the dataset's number.
"""

from __future__ import annotations

from calcmate.question_import.solving import Givens, Solved
from calcmate.reasoning.constraints import constraint_implies
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.units import convert, to_si


def build_case(row: dict, text: str, givens: Givens, target: str, answer_unit: str, solved: Solved,
               graph, functions=None, n_recipes: int = 1, phases=None) -> dict:
    """{"status": "ok", "case": <schema-v2 case>} for a reading the solver reproduced."""
    value_si, chain, fired, quantities = solved
    si_unit = UNIT_BY_SYMBOL.get(target.split("@")[0], "")
    out_unit = answer_unit if convert(1.0, si_unit, answer_unit) is not None else si_unit
    final = convert(value_si, si_unit, out_unit) if out_unit != si_unit else value_si

    graph_constraints = dict(graph.nodes_by_type("constraint"))
    used = {s for step in chain for s in step.substitution}
    program = []
    for sym, (value, unit) in givens.items():
        if to_si(value, unit, sym) != (float(value), unit):
            program.append({"op": "convert_units", "symbol": sym, "to": "SI"})
    applied = []
    for cid in fired:
        implied = constraint_implies(graph, cid)
        if not (set(implied) & (used | {target})) and not functions and not (phases and "u" in implied):
            continue
        gid = cid if cid in graph_constraints else next(
            (g for g, a in graph_constraints.items() if a.get("implies") == implied), None)
        if gid and gid not in applied:
            applied.append(gid)
            program.append({"op": "apply_constraint", "constraint": gid})
    laws = []
    for step in chain:
        if step.law_node not in laws:
            laws.append(step.law_node)
    program += [{"op": "identify_law", "law": law} for law in laws]
    if phases:
        laws = ["law_multistage_motion"]
        program = [op for op in program if op["op"] != "identify_law"] + [{"op": "identify_law", "law": laws[0]}]
        program.append({"op": "multiphase", "target": target})
    elif functions:
        program.append({"op": "calculus", "target": target})
    else:
        program += [{"op": "solve_equation", "equation": s.equation_node, "for": s.solved_symbol} for s in chain]
    if out_unit != si_unit:
        program.append({"op": "convert_units", "symbol": target, "to": out_unit})
    program.append({"op": "verify"})

    triggers = sorted({p for gid in applied for p in graph_constraints[gid].get("trigger_phrases", [])
                       if p.lower() in text.lower()})  # verbatim only (replay_validate checks substrings)
    difficulty = {"school": "easy", "high_school": "medium"}.get(row.get("difficulty"), "hard")
    grade = {"school": 7, "high_school": 10, "undergrad": 12, "advanced": 12}.get(row.get("difficulty"), 11)
    case = {
        "case_id": f"ds_{row['id']}",
        "chapter": "kinematics",
        "grade": grade,
        "concept": row.get("subtopic", ""),
        "subconcept": row.get("subtopic", ""),
        "difficulty": difficulty,
        "problem_text": text,
        "givens": {s: {"value": v, "unit": u} for s, (v, u) in givens.items()},
        "target": {"symbol": target, "output_unit": out_unit},
        "trigger_phrases": triggers,
        "reasoning_program": program,
        "final_answer": {"value": round(final, 6), "unit": out_unit},
        "source": {"id": row["id"], "group_id": row.get("group_id", row["id"]), "dataset": row.get("source_dataset"),
                   "origin": row.get("origin"), "dataset_answer": [row["answer_value"], row.get("answer_unit")],
                   "matching_recipes": n_recipes},
    }
    if row.get("answer_source"):  # recovered from the answer text / one part of a multi-part question
        case["source"].update({"row": row["source_row"], "answer_source": row["answer_source"], "part": row.get("part")})
    if phases:
        case["phases"] = [{k: ({"value": v[0], "unit": v[1]} if isinstance(v, tuple) else v) for k, v in p.items()}
                          for p in phases]
    if functions:
        case["functions"] = {k: {"expression": v, "unit": {"position": "m", "velocity": "m/s",
                                                           "acceleration": "m/s^2"}[k]} for k, v in functions.items()}
    return {"status": "ok", "case": case}
