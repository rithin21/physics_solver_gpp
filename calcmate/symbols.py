"""The physics symbols CalcMate understands: their SI unit, their dimension,
and the plain-English names an LLM or a student may use for them.

This is the single ground-truth table for symbols. Add a new symbol here
first; extraction, solving, and verification all read from it.
"""

from __future__ import annotations

import re

from calcmate.text_patterns import compile_phrase_set

# SUVAT symbols (u, v, a, t, s) plus the plain grade 6/7 quantities
# (speed, distance, time) that the graph also models as standalone nodes,
# plus average-velocity, vertical-projectile-time-of-flight, and two-body
# relative-motion symbols (see data/kinematics_graph.json: eq_avg_velocity,
# eq_time_of_flight, eq_relative_speed, eq_meeting_time).
UNIT_BY_SYMBOL = {
    "u": "m/s",
    "v": "m/s",
    "a": "m/s^2",
    "t": "s",
    "s": "m",
    "speed": "m/s",
    "distance": "m",
    "time": "s",
    "avg_v": "m/s",
    "v1": "m/s",
    "v2": "m/s",
    "relative_speed": "m/s",
    "direction": "",
    "separation": "m",
    # --- projectile motion (law_projectile_motion). The vertical component
    # reuses u, v, s, a, t; these add the launch and horizontal side.
    "u0": "m/s",            # launch speed (magnitude)
    "theta": "rad",         # launch angle above the horizontal
    "ux": "m/s",            # horizontal velocity component (constant)
    "x": "m",               # horizontal displacement / range (position, for calculus)
    "h": "m",               # height fallen (>= 0); s = -h
    # --- 2D vectors / resultants (law_vector_resultant)
    "vx": "m/s", "vy": "m/s", "v_res": "m/s",     # velocity components + resultant
    "dx": "m", "dy": "m", "d_res": "m",           # displacement components + resultant
    "phi": "rad",                                 # direction of a resultant from +x
    # --- rotational kinematics (law_rotational_kinematics), mirrors SUVAT
    "omega0": "rad/s", "omega": "rad/s", "alpha": "rad/s^2", "ang_disp": "rad",
    # --- uniform circular motion (law_circular_motion); tangential speed is `speed`
    "radius": "m", "period": "s", "frequency": "Hz",
    "a_c": "m/s^2",         # centripetal acceleration
    "a_tan": "m/s^2",       # tangential acceleration
    "arc": "m",             # arc length travelled along the circle
    # --- variable acceleration (calculus, law_variable_acceleration): the
    # function itself lives in ExtractedProblem.functions; these are the
    # interval end points it is evaluated between.
    "t1": "s", "t2": "s",
    # a stated gravitational acceleration ("take g = 10 m/s^2"); gravity
    # constraints then imply a = -g instead of -9.8 (reasoning/constraints.py)
    "g": "m/s^2",
    "s_int": "m",           # displacement during [t1, t2] (e.g. "in the 4th second")
    # multi-stage motion totals (reasoning/multiphase.py)
    "s_total": "m", "t_total": "s",
}
CANONICAL_SYMBOLS = set(UNIT_BY_SYMBOL)

# Pint-parseable canonical dimension for every symbol that can appear in a
# graph equation. Used by calcmate.units.verification.DimensionalVerifier to check
# that each equation is dimensionally balanced (LHS dimension == RHS
# dimension) and that every substituted quantity carries a dimensionally
# consistent unit. Kept as a separate table from UNIT_BY_SYMBOL because a
# *dimension* check must accept any compatible unit ("km" for a length),
# while UNIT_BY_SYMBOL names the one canonical SI unit we solve in.
SYMBOL_DIMENSIONS = {
    "u": "meter/second",
    "v": "meter/second",
    "a": "meter/second**2",
    "t": "second",
    "s": "meter",
    "speed": "meter/second",
    "distance": "meter",
    "time": "second",
    "avg_v": "meter/second",
    "v1": "meter/second",
    "v2": "meter/second",
    "relative_speed": "meter/second",
    "separation": "meter",
    # A relative-direction factor (+1 opposite, -1 same) is a pure number.
    "direction": "dimensionless",
    "u0": "meter/second", "theta": "radian", "ux": "meter/second", "x": "meter", "h": "meter",
    "vx": "meter/second", "vy": "meter/second", "v_res": "meter/second",
    "dx": "meter", "dy": "meter", "d_res": "meter", "phi": "radian",
    "omega0": "radian/second", "omega": "radian/second", "alpha": "radian/second**2", "ang_disp": "radian",
    "radius": "meter", "period": "second", "frequency": "1/second",
    "a_c": "meter/second**2", "a_tan": "meter/second**2", "arc": "meter",
    "t1": "second", "t2": "second",
    "g": "meter/second**2",
    "s_int": "meter",
    "s_total": "meter", "t_total": "second",
}

# Base accepted spellings for each canonical symbol. These no longer need to
# enumerate every surface variant (plural, hyphenation, verb tense) - they
# are compiled into tolerant regex patterns below via SYMBOL_ALIAS_PATTERNS.
SYMBOL_ALIASES: dict[str, set[str]] = {
    "u": {
        "initial_velocity", "initial velocity",
        "vi", "v_i",
    },
    "v": {
        "velocity",
        "final_velocity", "final velocity",
        "vf", "v_f",
    },
    "a": {
        "acceleration",
    },
    "t": {
        "elapsed time",
        "travel time",
        "duration",
    },
    "s": {
        "distance travelled",
        "distance traveled",
        "total distance",
        "displacement",
    },
    "speed": {
        "avg speed", "average speed",
    },
    "distance": {
        "d",
    },
    "time": set(),
    "avg_v": {
        "average velocity", "mean velocity",
    },
    "v1": {
        "velocity of the first object", "first object's velocity",
        "speed of the first object", "v_1", "va",
    },
    "v2": {
        "velocity of the second object", "second object's velocity",
        "speed of the second object", "v_2", "vb",
    },
    "relative_speed": {
        "relative velocity", "relative speed",
    },
    "direction": set(),
    "separation": {
        "distance apart", "initial distance apart", "initial separation",
        "gap between them", "distance between them",
    },
    "u0": {"launch speed", "launch velocity", "initial speed of the projectile", "muzzle velocity", "projection speed"},
    "theta": {"launch angle", "angle of projection", "angle above the horizontal", "elevation angle"},
    "ux": {"horizontal velocity", "horizontal component of velocity", "horizontal speed"},
    "x": {"range", "horizontal distance", "horizontal displacement", "how far horizontally"},
    "h": {"height fallen", "drop height", "height of the cliff", "height of the building", "height of the table"},
    "vx": {"x component of velocity", "x-component of velocity", "eastward velocity"},
    "vy": {"y component of velocity", "y-component of velocity", "northward velocity"},
    "v_res": {"resultant velocity", "resultant speed", "net velocity", "speed relative to the ground"},
    "dx": {"x component of displacement", "eastward displacement"},
    "dy": {"y component of displacement", "northward displacement"},
    "d_res": {"resultant displacement", "net displacement", "magnitude of the displacement"},
    "phi": {"direction of the resultant", "angle of the resultant", "heading"},
    "omega0": {"initial angular velocity", "initial angular speed"},
    "omega": {"angular velocity", "angular speed", "final angular velocity", "final angular speed"},
    "alpha": {"angular acceleration"},
    "ang_disp": {"angular displacement", "angle turned", "angle rotated", "number of revolutions"},
    "radius": {"radius", "r"},
    "period": {"time period", "period of revolution", "period of rotation"},
    "frequency": {"frequency", "revolutions per second"},
    "a_c": {"centripetal acceleration", "radial acceleration"},
    "a_tan": {"tangential acceleration"},
    "arc": {"arc length", "distance along the circle"},
    "t1": set(),
    "t2": set(),
    "g": {"acceleration due to gravity", "gravitational acceleration", "acceleration of gravity"},
    "s_int": {"distance covered in the nth second", "displacement in the nth second"},
    "s_total": {"total distance", "total distance travelled", "total distance traveled", "distance in total"},
    "t_total": {"total time", "total time taken"},
}

# One compiled regex per canonical symbol, matching the symbol itself plus
# any of its aliases (with spacing/inflection tolerance). Used instead of
# exact set-membership checks so phrasing variants aren't silently missed.
SYMBOL_ALIAS_PATTERNS: dict[str, "re.Pattern[str]"] = {
    canonical: compile_phrase_set(aliases | {canonical})
    for canonical, aliases in SYMBOL_ALIASES.items()
}
