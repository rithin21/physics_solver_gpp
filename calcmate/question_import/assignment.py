"""Which symbol could each mentioned number be?

Questions are tried against *families* of symbols (plain SUVAT, projectile,
circular, rotational, vectors, relative motion). Within a family, cue words
before a number reorder its options ("initial ... 20 m/s" -> u first,
"... to 20 m/s" -> v first). The candidates are only proposals: a candidate
assignment is kept only if the deterministic solver reproduces the answer.
"""

from __future__ import annotations

import re

FAMILIES = {
    "suvat": {"speed": ["u", "v", "speed", "avg_v"], "length": ["s", "distance", "h"], "time": ["t", "time"],
              "accel": ["a", "g"]},
    "projectile": {"speed": ["u0", "ux", "u", "v"], "length": ["x", "h", "s"], "time": ["t"],
                   "accel": ["g", "a"], "angle": ["theta"]},
    "circular": {"speed": ["speed"], "length": ["radius", "arc", "distance"], "time": ["period", "t", "time"],
                 "angvel": ["omega", "omega0"], "freq": ["frequency"], "accel": ["a_c", "a_tan", "g"],
                 "angacc": ["alpha"], "angle": ["ang_disp"]},
    "rotational": {"angvel": ["omega0", "omega"], "angacc": ["alpha"], "angle": ["ang_disp"], "time": ["t"],
                   "length": ["radius", "arc"], "speed": ["speed"], "accel": ["a_tan", "a_c"], "freq": ["frequency"]},
    "vectors": {"speed": ["vx", "vy", "v1", "v2"], "length": ["dx", "dy", "separation"], "time": ["t"],
                "angle": ["phi"]},
    "relative": {"speed": ["v1", "v2", "vx", "vy"], "length": ["separation", "dx", "dy"], "time": ["t"]},
}
TARGETS = {
    "suvat": {"speed": ["v", "u", "speed", "avg_v"], "length": ["s", "distance", "h", "s_int"],
              "time": ["t", "time"], "accel": ["a"]},
    "projectile": {"speed": ["u0", "v_res", "ux", "u", "v"], "length": ["x", "s", "h"], "time": ["t"],
                   "angle": ["theta"], "accel": ["a"]},
    "circular": {"speed": ["speed"], "length": ["arc", "radius", "distance"], "time": ["period", "t"],
                 "accel": ["a_c", "a_tan"], "angvel": ["omega", "omega0"], "freq": ["frequency"],
                 "angle": ["ang_disp"], "angacc": ["alpha"]},
    "rotational": {"angvel": ["omega", "omega0"], "angacc": ["alpha"], "angle": ["ang_disp"], "time": ["t"],
                   "length": ["arc", "radius"], "speed": ["speed"], "accel": ["a_tan", "a_c"]},
    "vectors": {"speed": ["v_res", "vx", "vy"], "length": ["d_res", "dx", "dy"], "angle": ["phi"], "time": ["t"]},
    "relative": {"speed": ["relative_speed", "v_res", "v1", "v2"], "time": ["t"], "length": ["separation", "d_res"]},
}
FAMILIES_BY_SUBTOPIC = {
    "distance_displacement": ["suvat", "vectors"],
    "speed_velocity": ["suvat", "vectors", "relative"],
    "motion_basics": ["suvat", "vectors", "circular"],
    "projectile": ["projectile", "suvat"],
    "circular_motion": ["circular", "rotational"],
    "rotational_kinematics": ["rotational", "circular"],
    "vectors": ["vectors"],
    "relative_motion": ["relative", "vectors", "suvat"],
}
CUES = [  # (class, regex on the text just before the number, symbols to move first)
    ("speed", r"(initial|starts?|starting|launched|thrown|projected|fired|kicked|released|moving|travel+ing|going|"
              r"cruising|with a (?:speed|velocity) of|at a (?:speed|velocity) of|from)\W+(?:\w+\W+){0,4}$",
     ["u", "u0", "omega0"]),
    ("speed", r"\b(to|reaches?|attains?|final|becomes?|until|increases? to|decreases? to|slows? to)\W+(?:\w+\W+){0,2}$",
     ["v", "omega"]),
    ("speed", r"(constant|uniform|steady|average)\W+(?:\w+\W+){0,3}$", ["speed", "v"]),
    ("speed", r"(horizontal(?:ly)?)\W+(?:\w+\W+){0,3}$", ["ux", "u0"]),
    ("length", r"(height|tall|high|cliff|tower|building|bridge|roof|table|platform|balcony|drop+ed from)\W+"
               r"(?:\w+\W+){0,4}$", ["h"]),
    ("length", r"(radius)\W+(?:\w+\W+){0,3}$", ["radius"]),
    ("length", r"(apart|between them|separated|ahead|behind)\W+(?:\w+\W+){0,3}$", ["separation"]),
    ("time", r"(period)\W+(?:\w+\W+){0,3}$", ["period"]),
    ("angvel", r"(initial|starts?|from|at)\W+(?:\w+\W+){0,3}$", ["omega0"]),
    ("angvel", r"\b(to|reaches?|final)\W+(?:\w+\W+){0,2}$", ["omega"]),
]
PROJECTILE_WORDS = re.compile(r"projectile|(?:projected|launched|thrown|kicked|fired|hit)\s+at\s+(?:an\s+angle|\d)|"
                              r"above the horizontal|horizontally", re.I)
CIRCULAR_WORDS = re.compile(r"circular|circle|radius|centripetal|orbit|revolution|rpm|\brev\b", re.I)
ROTATION_WORDS = re.compile(r"angular|rad/s|flywheel|wheel|rotat|spin", re.I)
DECEL = re.compile(r"decelerat|retard|brak|slows? down|negative acceleration|slowing")


def candidates(mention: dict, family: str) -> list[tuple[str, float]]:
    """(symbol, value-multiplier) options for one mention, best first."""
    if mention["explicit"]:
        sym = mention["explicit"]
        return [(sym, -1.0 if sym == "a" and DECEL.search(mention["before"]) and mention["value"] > 0 else 1.0)]
    options = list(FAMILIES[family].get(mention["cls"], []))
    if not options:
        return []
    for cls, pattern, first in CUES:
        if cls == mention["cls"] and re.search(pattern, mention["before"]):
            options = [s for s in first if s in options] + [s for s in options if s not in first]
            break
    out: list[tuple[str, float]] = []
    for sym in options:
        if mention["cls"] == "length" and sym == "radius" and "diameter" in mention["before"][-30:]:
            out.append((sym, 0.5))
        elif sym in ("a", "alpha") and mention["value"] > 0:
            # the sign is often stated in words far from the number ("slows from ... at a rate of 0.7")
            out += [(sym, -1.0), (sym, 1.0)] if DECEL.search(mention["before"]) else [(sym, 1.0), (sym, -1.0)]
        elif sym == "u" and "downward" in mention["before"][-30:]:
            out += [(sym, -1.0), (sym, 1.0)]
        else:
            out.append((sym, 1.0))
    return out + [(None, 0.0)]  # the number may be a distractor


def families_for(subtopic: str | None, text: str) -> list[str]:
    """The dataset's (often inferred) subtopic, with families the wording clearly signals tried first."""
    families = list(FAMILIES_BY_SUBTOPIC.get(subtopic, ["suvat"]))
    for family, cue in (("projectile", PROJECTILE_WORDS), ("circular", CIRCULAR_WORDS), ("rotational", ROTATION_WORDS)):
        if cue.search(text) and family not in families:
            families.insert(0, family)
    return families
