"""Where a row's answer(s) come from, and how one row becomes several questions.

A row is converted once per *sub-question*. ``expand_row`` decides them:

  answer_value     the dataset's own parsed number            (one sub-question,
                                                               exactly as before)
  answer text      "≈ 31.9 meters" with answer_value empty     (answer-text recovery)
  labeled parts    "(a) ... (b) ..." in the question, matched  (multi-part splitting)
                   to "(a)"/"a."/"a)" segments of the answer,
                   or to the answer's values in order
  multiple choice  the chosen option's value ("D. 12 seconds")   (MCQ)
  unlabeled parts  "How far ... and how long ...?": one         (multi-part splitting)
                   sub-question per answer value, against the
                   whole question text

Nothing here decides that an answer is right: every sub-question still has to
be reproduced by the deterministic solver (converter.convert_row), so a
mis-read number only ever costs a case, never adds a wrong one.

Answer values that merely restate a given ("Knowns: a = 2.40 m/s^2, ...") are
dropped, and the same quantity written in two units ("34.689 m/s = 124.88
km/h") counts once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from calcmate.question_import.text import MENTION, classify_unit, normalize_text
from calcmate.units import convert

SI_BY_CLASS = {"length": "m", "time": "s", "speed": "m/s", "accel": "m/s^2", "angle": "rad",
               "angvel": "rad/s", "angacc": "rad/s^2", "freq": "Hz"}
SAME_TOL = 0.01          # two values within 1% (in SI) are the same quantity
MAX_PARTS = 8

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_SCI_SUPERSCRIPT = re.compile(r"\s*[×x]\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
_SCI_PAREN = re.compile(r"\s*[×x]\s*10\^\(\s*([-\u2212]?\d+)\s*\)")   # "6.67 × 10^(−3)"

# "(a)" / "(ii)" in a question; "(a)", "a.", "a)" at the start of an answer segment
_ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
_LETTERS = list("abcdefgh")
_Q_MARK = re.compile(r"\((?P<l>[a-h]|i{1,3}|iv|vi{0,3})\)")
_A_MARK = re.compile(r"(?:^|(?<=[\s;,.]))\(?(?P<l>[a-h]|i{1,3}|iv|vi{0,3})[.)](?=\s|$)", re.M)

# what a (sub-)question asks for -> unit class, by cue words
_ASKS = [
    ("angacc", r"angular acceleration"),
    ("angvel", r"angular (?:speed|velocity)|\brpm\b|revolutions? per"),
    ("angle", r"angle|angular displacement|how many (?:revolutions|rotations|turns|radians)"),
    ("freq", r"frequency"),
    ("accel", r"accelerat|decelerat|retardation"),
    ("time", r"how long|\btime\b|when\b|seconds? (?:does|will|did)"),
    ("length", r"how far|how high|distance|displacement|height|range|length|how deep|position"),
    ("speed", r"speed|velocity|how fast"),
]


@dataclass(frozen=True)
class AnswerQuantity:
    value: float
    unit: str
    cls: str
    si: float


def answer_quantities(text: str) -> list[AnswerQuantity]:
    """Every number-with-a-kinematic-unit in ``text``, in order."""
    t = _SCI_SUPERSCRIPT.sub(lambda m: "e" + m.group(1).translate(_SUPERSCRIPT), text or "")
    t = normalize_text(_SCI_PAREN.sub(lambda m: "e" + m.group(1).replace("\u2212", "-"), t))
    out = []
    for m in MENTION.finditer(t):
        found = classify_unit(m.group(2))
        if found is None:
            continue
        unit, cls = found
        value = float(m.group(1).replace(",", ""))
        si = convert(value, unit, SI_BY_CLASS[cls]) if unit != SI_BY_CLASS[cls] else value
        out.append(AnswerQuantity(value, unit, cls, value if si is None else si))
    return out


def _same(a: AnswerQuantity, b: AnswerQuantity) -> bool:
    return a.cls == b.cls and abs(a.si - b.si) <= SAME_TOL * max(abs(a.si), abs(b.si), 1e-9)


def distinct(quantities: list[AnswerQuantity], question_text: str = "") -> list[AnswerQuantity]:
    """Drop restated givens and repeats (incl. the same value in another unit)."""
    givens = answer_quantities(question_text) if question_text else []
    out: list[AnswerQuantity] = []
    for q in quantities:
        if any(_same(q, g) for g in givens):
            continue
        if any(_same(q, o) for o in out):
            continue
        out.append(q)
    return out


def asked_class(text: str) -> str | None:
    """The unit class a question asks for, from its wording (None if unclear).

    Only the asking part counts: the last sentence / clause with a question
    cue, so "a car accelerates ... how far does it go?" asks for a length."""
    tail = re.split(r"(?<=[.!])\s+", text.strip())[-1].lower()
    hits = [cls for cls, pattern in _ASKS if re.search(pattern, tail)]
    return hits[0] if hits else None


# ---------------------------------------------------------------- splitting

def _sequence(labels: list[str]) -> list[str] | None:
    """The labels if they run a, b, c... (or i, ii, iii...) from the start."""
    for series in (_LETTERS, _ROMAN):
        if labels and labels == series[:len(labels)]:
            return labels
    return None


def question_parts(question: str) -> tuple[str, list[tuple[str, str]]] | None:
    """(stem, [(label, part text), ...]) for an "(a) ... (b) ..." question."""
    marks = list(_Q_MARK.finditer(question))
    labels = _sequence([m.group("l") for m in marks])
    if not labels or len(labels) < 2 or len(labels) > MAX_PARTS:
        return None
    stem = question[:marks[0].start()].strip()
    parts = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(question)
        parts.append((m.group("l"), question[m.end():end].strip()))
    return stem, parts


def answer_segments(answer: str) -> dict[str, str] | None:
    """{label: segment} for an answer written "(a) ... (b) ..." or "a. ...; b. ..."."""
    marks = list(_A_MARK.finditer(answer))
    labels = _sequence([m.group("l") for m in marks])
    if not labels or len(labels) < 2:
        return None
    return {m.group("l"): answer[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(answer))]
            for i, m in enumerate(marks)}


def _pick(quantities: list[AnswerQuantity], asks: str | None) -> AnswerQuantity | None:
    """The one value that answers a (sub-)question, or None if unclear."""
    if asks is not None:
        quantities = [q for q in quantities if q.cls == asks]
    return quantities[0] if len(quantities) == 1 else None


def _sub_row(row: dict, suffix: str, question: str, q: AnswerQuantity, source: str, part: str | None) -> dict:
    return {**row, "id": f"{row['id']}{suffix}", "group_id": row.get("group_id", row["id"]), "question": question,
            "answer_value": q.value, "answer_unit": q.unit, "answer_source": source, "part": part,
            "source_row": row["id"]}


def _labeled(row: dict, question: str, answer: str) -> tuple[list[dict], str]:
    stem, parts = question_parts(question)
    segments = answer_segments(answer)
    if segments is None:
        # an unlabeled answer: its values in order, one per part
        values = distinct(answer_quantities(answer), question)
        if not values:
            return [], "multi-part: no part has a clear numeric answer"
        if len(values) != len(parts):  # can't pair them up: each value against the whole question
            return _unlabeled(row, question, values)
        chosen = dict(zip((label for label, _ in parts), values))
    else:
        chosen = {}
        for label, text in parts:
            if label in segments:
                pick = _pick(distinct(answer_quantities(segments[label]), question), asked_class(text))
                if pick is not None:
                    chosen[label] = pick
    subs = [_sub_row(row, f"_{label}", f"{stem} {text}".strip(), chosen[label], "split_labeled", label)
            for label, text in parts if label in chosen]
    return subs, ("" if subs else "multi-part: no part has a clear numeric answer")


def _unlabeled(row: dict, question: str, values: list[AnswerQuantity]) -> tuple[list[dict], str]:
    """One sub-question per answer value, each against the whole question text.

    Which part a value answers is left to the solver: a sub-question is kept
    only for a reading that reproduces that value ("max height 11.5 m; time to
    top 1.53 s; total flight 3.06 s" -> three checks against the same text)."""
    if len(values) > MAX_PARTS:
        return [], "multi-part: too many answer values"
    subs = [_sub_row(row, f"_p{i + 1}", question, v, "split_unlabeled", f"p{i + 1}") for i, v in enumerate(values)]
    return subs, ""


_OPTION_LETTER = re.compile(r"^\s*\(?[A-Ja-j][.)]\s*")


def as_free_response(row: dict) -> dict | None:
    """A multiple-choice row whose chosen option is a value ("D. 12 seconds")
    as a free-response row with that answer; None for anything else."""
    if row.get("question_format") != "mcq":
        return None
    answer = _OPTION_LETTER.sub("", (row.get("answer") or "").strip())
    if not answer_quantities(answer):
        return None
    return {**row, "question_format": "free_response", "answer": answer, "options": [], "from_mcq": True}


def expand_row(row: dict, split: bool = True, recover: bool = True, mcq: bool = True) -> tuple[list[dict], str]:
    """(sub-question rows, skip reason if there are none).

    A row with ``answer_value`` is returned unchanged (one sub-question), so
    the cases it produced before are produced again byte for byte."""
    if mcq and (converted := as_free_response(row)) is not None:
        subs, reason = expand_row(converted, split, recover, mcq=False)
        return [{**s, "answer_source": "mcq" + ("_" + s["answer_source"] if s.get("answer_source") else ""),
                 "source_row": s.get("source_row", row["id"])} for s in subs], reason
    if row.get("answer_value") is not None:
        return [row], ""
    answer = (row.get("answer") or "").strip()
    if not answer:
        return [], "no answer in the dataset"
    if row.get("question_format") != "free_response":
        return [], "multiple choice / true-false"
    if not recover:
        return [], "no single numeric answer"
    question = row["question"]
    if question_parts(question) is not None or answer_segments(answer) is not None:
        if not split:
            return [], "multi-part (splitting off)"
        if question_parts(question) is not None:
            return _labeled(row, question, answer)
        segments = answer_segments(answer)
        values = [v for seg in segments.values() for v in distinct(answer_quantities(seg), question)[:1]]
        return _unlabeled(row, question, distinct(values))
    values = distinct(answer_quantities(answer), question)
    if not values:
        return [], "no number in the answer (conceptual / qualitative)"
    if len(values) == 1:
        return [_sub_row(row, "", question, values[0], "answer_text", None)], ""
    if not split:
        return [], "multi-part (splitting off)"
    return _unlabeled(row, question, values)
