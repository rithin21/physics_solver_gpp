"""Reading a question's text: cleaning it, and finding each stated quantity
(a number with a unit) together with the words just before it.

A *mention* is a dict: value, unit (canonical spelling), cls (length / time /
speed / accel / angle / angvel / angacc / freq), before (the ~45 characters
preceding the number, for cue words), explicit (a symbol written in the text,
"u = 5 m/s"), span.
"""

from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    t = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    t = re.sub(r"\\(?:mathrm|text|rm|mathit)\{([^}]*)\}", r"\1", t)
    t = t.replace("$", "").replace("\\,", " ").replace("\\;", " ").replace("\\ ", " ")
    t = re.sub(r"\^\s*\{?\\circ\}?|\\circ|°|º", " deg", t)
    t = re.sub(r"\s*\\times\s*10\^\{?(-?\d+)\}?", r"e\1", t)
    t = re.sub(r"\s*[×x]\s*10\^\{?(-?\d+)\}?", r"e\1", t)
    t = re.sub(r"(\d)\s+e(-?\d+)\b", r"\1e\2", t)
    t = t.replace("²", "^2").replace("³", "^3").replace("\\cdot", "*")
    t = re.sub(r"\s*/\s*", "/", t)              # "rad / s" -> "rad/s"
    t = re.sub(r"\^\{(\d)\}", r"^\1", t)
    return re.sub(r"[ \t]+", " ", t)


# (regex, canonical unit, class). Longest / most specific first.
UNITS = [
    (r"rad/s\^?2|rad/s\*\*2|rad\s*s\^-2", "rad/s^2", "angacc"),
    (r"m/s\^?2|m/s\*\*2|m\s*s\^-2|meters? per second squared|metres? per second squared", "m/s^2", "accel"),
    (r"km/h(?:r|our)?|kmph|kilometers? per hour|kilometres? per hour", "km/h", "speed"),
    (r"km/s", "km/s", "speed"),
    (r"cm/s", "cm/s", "speed"),
    (r"m/min", "m/min", "speed"),
    (r"mph|miles per hour", "mph", "speed"),
    (r"m/s|meters? per second|metres? per second|ms\^-1", "m/s", "speed"),
    (r"rad/s|radians? per second", "rad/s", "angvel"),
    (r"rev/s|rps|revolutions? per second", "rev/s", "angvel"),
    (r"rev/min|rpm|revolutions? per minute", "rpm", "angvel"),
    (r"hz|hertz", "Hz", "freq"),
    (r"rev(?:olution)?s?", "rev", "angle"),
    (r"rad(?:ians?)?", "rad", "angle"),
    (r"deg(?:rees?)?", "deg", "angle"),
    (r"km|kilomet(?:er|re)s?", "km", "length"),
    (r"cm|centimet(?:er|re)s?", "cm", "length"),
    (r"mm|millimet(?:er|re)s?", "mm", "length"),
    (r"m|met(?:er|re)s?", "m", "length"),
    (r"s|secs?|seconds?", "s", "time"),
    (r"min(?:ute)?s?", "min", "time"),
    (r"h|hrs?|hours?", "h", "time"),
]
NUMBER = r"(?<![\w.^])(-?\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?)"
MENTION = re.compile(NUMBER + r"\s*(" + "|".join(f"(?:{u})" for u, _, _ in UNITS) + r")(?![\w^/])", re.I)
UNIT_LOOKUP = [(re.compile(rf"^(?:{u})$", re.I), canon, cls) for u, canon, cls in UNITS]
EXPLICIT = {"t1": "t1", "t2": "t2", "u": "u", "v": "v", "a": "a", "t": "t", "s": "s", "g": "g", "h": "h", "r": "radius",
            "x": "x", "d": "distance", "ω": "omega", "omega": "omega", "α": "alpha", "alpha": "alpha", "θ": "theta"}


def classify_unit(unit: str) -> tuple[str, str] | None:
    spaced = re.sub(r"\s+", " ", normalize_text(unit or "").strip().lower())
    for u in (spaced.replace(" ", ""), spaced):  # "m / s" -> "m/s"; "meters per second" keeps its spaces
        for pattern, canon, cls in UNIT_LOOKUP:
            if pattern.match(u):
                return canon, cls
    return None


NTH = re.compile(r"\b(\d+)\s*(?:st|nd|rd|th)\s+second", re.I)
FROM_ZERO = re.compile(r"\bfrom\s+0\s+to\s+[\d.]+\s*(m/s|km/h|mph|rad/s|rpm)", re.I)
ZERO_SYMBOL = re.compile(r"\b([uv])\s*=\s*0(?![\d.])(?!\s*(?:m|s|km)\b)")


def mentions(text: str) -> list[dict]:
    out = []
    for m in FROM_ZERO.finditer(text):  # "from 0 to 20 m/s": an initial speed of 0
        unit = classify_unit(m.group(1))
        if unit:
            out.append({"value": 0.0, "unit": unit[0], "cls": unit[1], "before": "initial ", "explicit": "u",
                        "span": m.span()})
    for m in ZERO_SYMBOL.finditer(text):  # "u = 0", "v = 0" (no unit written)
        sym = EXPLICIT.get(m.group(1).lower())
        if sym:
            out.append({"value": 0.0, "unit": {"u": "m/s", "v": "m/s", "a": "m/s^2"}.get(sym, ""), "cls": "speed",
                        "before": "", "explicit": sym, "span": m.span()})
    for m in NTH.finditer(text):  # "the 4th second" = the interval [3 s, 4 s]
        n = float(m.group(1))
        out.append({"value": n - 1, "unit": "s", "cls": "time", "before": "", "explicit": "t1", "span": m.span()})
        out.append({"value": n, "unit": "s", "cls": "time", "before": "", "explicit": "t2", "span": m.span()})
    for m in MENTION.finditer(text):
        unit = m.group(2)
        found = classify_unit(unit)
        if found is None:
            continue
        canon, cls = found
        value = float(m.group(1).replace(",", ""))
        before = text[max(0, m.start() - 45):m.start()].lower()
        explicit = re.search(r"\b([uvatsghrxdωαθ]|omega|alpha)\s*(?:\(\w*\))?\s*=\s*$", before)
        out.append({"value": value, "unit": canon, "cls": cls, "before": before,
                    "explicit": EXPLICIT.get(explicit.group(1)) if explicit else None, "span": m.span()})
    return _join_durations(text, out)


SECONDS_PER = {"h": 3600.0, "min": 60.0, "s": 1.0}
_DURATION_GAP = re.compile(r"^[\s,]*(?:and\s+)?$", re.I)


def _join_durations(text: str, found: list[dict]) -> list[dict]:
    """"13 h 4 min 58 s" is one duration, not three: adjacent time mentions in
    falling units (h > min > s) become a single time in seconds."""
    out: list[dict] = []
    for m in found:
        prev = out[-1] if out else None
        if (prev is not None and m["cls"] == "time" and prev["cls"] == "time"
                and m["unit"] in SECONDS_PER and prev.get("parts_unit") in SECONDS_PER
                and SECONDS_PER[m["unit"]] < SECONDS_PER[prev["parts_unit"]]
                and _DURATION_GAP.match(text[prev["span"][1]:m["span"][0]])):
            prev["value"] = prev["value"] + m["value"] * SECONDS_PER[m["unit"]]
            prev.update(unit="s", parts_unit=m["unit"], span=(prev["span"][0], m["span"][1]))
            continue
        m = dict(m)
        if m["cls"] == "time" and m["unit"] in SECONDS_PER:
            m["parts_unit"] = m["unit"]
            if m["unit"] != "s" and _next_is_smaller_time(text, m, found):
                m["value"], m["unit"] = m["value"] * SECONDS_PER[m["unit"]], "s"
        out.append(m)
    for m in out:
        m.pop("parts_unit", None)
    return out


def _next_is_smaller_time(text: str, m: dict, found: list[dict]) -> bool:
    later = [n for n in found if n["span"][0] >= m["span"][1]]
    if not later:
        return False
    n = later[0]
    return (n["cls"] == "time" and n["unit"] in SECONDS_PER and SECONDS_PER[n["unit"]] < SECONDS_PER[m["unit"]]
            and bool(_DURATION_GAP.match(text[m["span"][1]:n["span"][0]])))
