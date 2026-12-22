"""One-off, idempotent: add projectile, vector, rotational, circular-motion and
variable-acceleration (calculus) knowledge to data/kinematics_graph.json.

Run:  python -m scripts.extend_graph_2d_rotational_calculus
Re-running changes nothing (nodes/edges already present are skipped).
Everything follows the graph's existing patterns:
  concept -contains-> law -expressed_as-> equation -involves-> quantity -unit_of-> unit
  equation -applicable_when-> constraint (informational, except where
  calcmate/reasoning/equation_rules.py gates an equation on it)
Calculus relations are a separate node type ("calculus_relation"), so the
algebraic forward-chaining solver never tries to substitute numbers into a
derivative; calcmate/reasoning/calculus.py executes them.
"""

from __future__ import annotations

import json

from calcmate.config import KNOWLEDGE_GRAPH_PATH

UNITS = [
    ("unit_rad", "rad", "radian"),
    ("unit_rad_per_s", "rad/s", "radian per second"),
    ("unit_rad_per_s2", "rad/s^2", "radian per second squared"),
    ("unit_hz", "Hz", "hertz"),
]
UNIT_ID = {"m/s": "unit_m_per_s", "m/s^2": "unit_m_per_s2", "m": "unit_m", "s": "unit_s",
           "rad": "unit_rad", "rad/s": "unit_rad_per_s", "rad/s^2": "unit_rad_per_s2", "Hz": "unit_hz"}

QUANTITIES = [  # symbol, name, unit
    ("u0", "launch speed", "m/s"),
    ("theta", "launch angle", "rad"),
    ("ux", "horizontal velocity component", "m/s"),
    ("x", "horizontal displacement (range) / position", "m"),
    ("h", "height fallen", "m"),
    ("vx", "velocity x-component", "m/s"),
    ("vy", "velocity y-component", "m/s"),
    ("v_res", "resultant velocity magnitude", "m/s"),
    ("dx", "displacement x-component", "m"),
    ("dy", "displacement y-component", "m"),
    ("d_res", "resultant displacement magnitude", "m"),
    ("phi", "direction of a resultant", "rad"),
    ("omega0", "initial angular velocity", "rad/s"),
    ("omega", "angular velocity", "rad/s"),
    ("alpha", "angular acceleration", "rad/s^2"),
    ("ang_disp", "angular displacement", "rad"),
    ("radius", "radius", "m"),
    ("period", "period", "s"),
    ("frequency", "frequency", "Hz"),
    ("a_c", "centripetal acceleration", "m/s^2"),
    ("a_tan", "tangential acceleration", "m/s^2"),
    ("arc", "arc length", "m"),
    ("t1", "interval start time", "s"),
    ("t2", "interval end time", "s"),
    ("g", "stated gravitational acceleration", "m/s^2"),
    ("s_int", "displacement during an interval [t1, t2]", "m"),
    ("s_total", "total distance over all motion phases", "m"),
    ("t_total", "total time over all motion phases", "s"),
]

CONCEPTS = [
    ("concept_projectile_motion", "Projectile motion"),
    ("concept_vectors", "Vectors and resultants"),
    ("concept_rotational_motion", "Rotational kinematics"),
    ("concept_circular_motion", "Uniform circular motion"),
    ("concept_variable_acceleration", "Variable acceleration (calculus)"),
    ("concept_multistage_motion", "Multi-stage motion"),
]

LAWS = [  # id, name, concept
    ("law_projectile_motion", "Projectile motion: independent horizontal and vertical motion", "concept_projectile_motion"),
    ("law_vector_resultant", "Vector components and resultants", "concept_vectors"),
    ("law_rotational_kinematics", "Rotational kinematics at constant angular acceleration", "concept_rotational_motion"),
    ("law_circular_motion", "Uniform circular motion", "concept_circular_motion"),
    ("law_variable_acceleration", "Kinematics with time-varying acceleration", "concept_variable_acceleration"),
    ("law_multistage_motion", "Motion in successive uniform-acceleration phases", "concept_multistage_motion"),
]

EQUATIONS = [  # id, name, expression, symbols, law, applicable_when
    ("eq_interval_displacement", "Displacement during an interval at constant acceleration (e.g. in the nth second)",
     "s_int = u*(t2 - t1) + a*(t2**2 - t1**2)/2", ["s_int", "u", "a", "t1", "t2"],
     "law_kinematics_uniform_acceleration", []),
    ("eq_vertical_velocity_component", "Vertical launch velocity component", "u = u0*sin(theta)",
     ["u", "u0", "theta"], "law_projectile_motion", []),
    ("eq_horizontal_velocity_component", "Horizontal launch velocity component", "ux = u0*cos(theta)",
     ["ux", "u0", "theta"], "law_projectile_motion", []),
    ("eq_x_vt", "Horizontal motion at constant velocity", "x = ux*t",
     ["x", "ux", "t"], "law_projectile_motion", []),
    ("eq_projectile_speed", "Speed from horizontal and vertical velocity", "v_res = sqrt(ux**2 + v**2)",
     ["v_res", "ux", "v"], "law_projectile_motion", []),
    ("eq_drop_displacement", "Height fallen is downward displacement", "s = -h",
     ["s", "h"], "law_projectile_motion", []),
    ("eq_velocity_resultant", "Resultant of perpendicular velocities", "v_res = sqrt(vx**2 + vy**2)",
     ["v_res", "vx", "vy"], "law_vector_resultant", []),
    ("eq_velocity_direction", "Direction of a resultant velocity", "phi = atan(vy/vx)",
     ["phi", "vy", "vx"], "law_vector_resultant", []),
    ("eq_displacement_resultant", "Resultant of perpendicular displacements", "d_res = sqrt(dx**2 + dy**2)",
     ["d_res", "dx", "dy"], "law_vector_resultant", []),
    ("eq_displacement_direction", "Direction of a resultant displacement", "phi = atan(dy/dx)",
     ["phi", "dy", "dx"], "law_vector_resultant", []),
    ("eq_dx_vx_t", "x-displacement at constant x-velocity", "dx = vx*t",
     ["dx", "vx", "t"], "law_vector_resultant", []),
    ("eq_dy_vy_t", "y-displacement at constant y-velocity", "dy = vy*t",
     ["dy", "vy", "t"], "law_vector_resultant", []),
    ("eq_omega_omega0_alpha_t", "First rotational equation", "omega = omega0 + alpha*t",
     ["omega", "omega0", "alpha", "t"], "law_rotational_kinematics", ["constraint_angular_from_rest"]),
    ("eq_ang_disp_omega0_t_alpha_t2", "Second rotational equation", "ang_disp = omega0*t + alpha*t**2/2",
     ["ang_disp", "omega0", "t", "alpha"], "law_rotational_kinematics", ["constraint_angular_from_rest"]),
    ("eq_omega2_omega02_2_alpha_ang_disp", "Third rotational equation", "omega**2 = omega0**2 + 2*alpha*ang_disp",
     ["omega", "omega0", "alpha", "ang_disp"], "law_rotational_kinematics", ["constraint_angular_comes_to_rest"]),
    ("eq_ang_disp_avg_omega", "Angular displacement from average angular velocity", "ang_disp = (omega0 + omega)*t/2",
     ["ang_disp", "omega0", "omega", "t"], "law_rotational_kinematics", []),
    ("eq_tangential_speed", "Tangential speed", "speed = omega*radius",
     ["speed", "omega", "radius"], "law_circular_motion", []),
    ("eq_centripetal_accel", "Centripetal acceleration", "a_c = speed**2/radius",
     ["a_c", "speed", "radius"], "law_circular_motion", []),
    ("eq_centripetal_accel_omega", "Centripetal acceleration from angular speed", "a_c = omega**2*radius",
     ["a_c", "omega", "radius"], "law_circular_motion", []),
    ("eq_omega_period", "Angular speed from period", "omega = 2*pi/period",
     ["omega", "period"], "law_circular_motion", []),
    ("eq_omega_frequency", "Angular speed from frequency", "omega = 2*pi*frequency",
     ["omega", "frequency"], "law_circular_motion", []),
    ("eq_period_frequency", "Period and frequency", "period = 1/frequency",
     ["period", "frequency"], "law_circular_motion", []),
    ("eq_speed_period", "Speed around a circle from its period", "speed = 2*pi*radius/period",
     ["speed", "radius", "period"], "law_circular_motion", []),
    ("eq_tangential_accel", "Tangential acceleration", "a_tan = alpha*radius",
     ["a_tan", "alpha", "radius"], "law_circular_motion", []),
    ("eq_arc_length", "Arc length", "arc = radius*ang_disp",
     ["arc", "radius", "ang_disp"], "law_circular_motion", []),
]

CONSTRAINTS = [  # id, name, trigger_phrases, implies
    ("constraint_returns_to_start", "Back at the starting point: zero displacement",
     ["returns to the starting point", "returns to its starting point", "back to the starting point",
      "back to its starting point", "returns to the point of projection", "back to its initial position",
      "returns to its initial position", "returns to the thrower", "back to the thrower's hand"],
     {"s": 0}),
    ("constraint_projectile_a_minus_g", "A projectile accelerates downward at g",
     ["projectile", "above the horizontal", "angle of projection", "thrown at an angle", "launched at an angle",
      "kicked at an angle", "fired at an angle", "projected at an angle", "thrown horizontally",
      "launched horizontally", "fired horizontally", "kicked horizontally", "projected horizontally",
      "rolls off", "horizontally from"],
     {"a": -9.8}),
    ("constraint_horizontal_launch_theta_zero", "A horizontal launch has zero launch angle",
     ["thrown horizontally", "launched horizontally", "fired horizontally", "kicked horizontally",
      "projected horizontally", "rolls off", "horizontally from"],
     {"theta": 0}),
    ("constraint_angular_from_rest", "Rotation starting from rest has zero initial angular velocity",
     ["starts from rest", "from rest", "initially at rest", "starting from rest"],
     {"omega0": 0}),
    ("constraint_angular_comes_to_rest", "Rotation that stops has zero final angular velocity",
     ["comes to rest", "comes to a stop", "stops rotating", "stops spinning", "coasts to a stop"],
     {"omega": 0}),
    ("constraint_constant_angular_speed", "Constant angular speed means zero angular acceleration",
     ["constant angular speed", "constant angular velocity", "uniform angular velocity",
      "uniform circular motion", "constant rate"],
     {"alpha": 0}),
]

CALCULUS_RELATIONS = [  # id, name, operation, from, to
    ("calc_velocity_from_position", "Velocity is the time derivative of position", "differentiate", "position", "velocity"),
    ("calc_acceleration_from_velocity", "Acceleration is the time derivative of velocity", "differentiate", "velocity", "acceleration"),
    ("calc_velocity_from_acceleration", "Velocity is u plus the time integral of acceleration", "integrate", "acceleration", "velocity"),
    ("calc_position_from_velocity", "Position is x0 plus the time integral of velocity", "integrate", "velocity", "position"),
    ("calc_evaluate_at_time", "Evaluate a function of time at an instant", "evaluate", "function", "value"),
    ("calc_displacement_over_interval", "Displacement is the definite integral of velocity", "definite_integral", "velocity", "displacement"),
    ("calc_distance_over_interval", "Distance is the integral of speed |v|, split at turning points", "total_variation", "velocity", "distance"),
    ("calc_average_velocity", "Average velocity is displacement over elapsed time", "divide", "displacement", "average_velocity"),
    ("calc_average_speed", "Average speed is distance over elapsed time", "divide", "distance", "average_speed"),
    ("calc_time_velocity_zero", "The particle is momentarily at rest where v(t) = 0", "solve_zero", "velocity", "time"),
]


MULTIPHASE_RELATIONS = [  # id, name
    ("phase_continuity", "Velocity is continuous: v of one phase is u of the next"),
    ("phase_total_time", "Total time is the sum of the phase times"),
    ("phase_total_distance", "Total distance is the sum of the phase distances"),
    ("phase_average_speed", "Average speed is total distance over total time"),
]


# Extra wording for EXISTING constraints (merged into their trigger_phrases).
TRIGGER_ADDITIONS = {
    "constraint_from_rest": ["initially at rest", "from a standstill", "starting from rest", "starts at rest",
                             "body at rest", "object at rest", "particle at rest", "car at rest", "is at rest initially",
                             "released from rest", "accelerates from rest"],
    "constraint_comes_to_rest": ["stopping distance", "coming to rest", "come to rest", "brought to rest",
                                 "brought to a stop", "comes to a halt", "comes to a complete stop", "until it stops",
                                 "before stopping", "stops completely", "stops after", "stops in", "stops within",
                                 "and stops", "then stops", "comes to a stop", "to a halt", "halts"],
    "constraint_max_height_v_zero": ["how high", "highest point", "highest position", "peak height",
                                     "top of its flight", "top of its path", "maximum altitude", "greatest height"],
    "constraint_returns_to_start": ["return to the ground", "returns to the ground", "back to the ground",
                                    "lands back", "back to the same level"],
}


def main() -> None:
    data = json.loads(KNOWLEDGE_GRAPH_PATH.read_text(encoding="utf-8"))
    ids = {n["id"] for n in data["nodes"]}
    edges = {(e["from"], e["to"], e["type"]) for e in data["edges"]}
    added_nodes = added_edges = 0

    def node(n: dict) -> None:
        nonlocal added_nodes
        if n["id"] not in ids:
            data["nodes"].append(n)
            ids.add(n["id"])
            added_nodes += 1

    def edge(a: str, b: str, kind: str) -> None:
        nonlocal added_edges
        if (a, b, kind) not in edges:
            data["edges"].append({"from": a, "to": b, "type": kind})
            edges.add((a, b, kind))
            added_edges += 1

    for uid, symbol, name in UNITS:
        node({"id": uid, "type": "unit", "symbol": symbol, "name": name})
    for symbol, name, unit in QUANTITIES:
        node({"id": f"quantity_{symbol}", "type": "quantity", "symbol": symbol, "name": name, "unit": unit})
        edge(f"quantity_{symbol}", UNIT_ID[unit], "unit_of")
    for cid, name in CONCEPTS:
        node({"id": cid, "type": "concept", "name": name})
        edge("chapter_kinematics_1d", cid, "contains")
    for lid, name, concept in LAWS:
        node({"id": lid, "type": "law", "name": name})
        edge(concept, lid, "contains")
    for cid, name, triggers, implies in CONSTRAINTS:
        node({"id": cid, "type": "constraint", "name": name, "trigger_phrases": triggers, "implies": implies})
    for eid, name, expression, symbols, law, when in EQUATIONS:
        node({"id": eid, "type": "equation", "name": name, "expression": expression, "symbols": symbols})
        edge(law, eid, "expressed_as")
        for symbol in symbols:
            edge(eid, f"quantity_{symbol}", "involves")
        for constraint in when:
            edge(eid, constraint, "applicable_when")
    for rid, name, operation, source, target in CALCULUS_RELATIONS:
        node({"id": rid, "type": "calculus_relation", "name": name, "operation": operation, "from": source, "to": target})
        edge("law_variable_acceleration", rid, "expressed_as")
    changed = 0
    for n in data["nodes"]:
        extra = [p for p in TRIGGER_ADDITIONS.get(n["id"], []) if p not in n.get("trigger_phrases", [])]
        if extra:
            n["trigger_phrases"] = n.get("trigger_phrases", []) + extra
            changed += len(extra)
    if changed:
        print(f"merged {changed} trigger phrases into existing constraints")
    for rid, name in MULTIPHASE_RELATIONS:
        node({"id": rid, "type": "multiphase_relation", "name": name})
        edge("law_multistage_motion", rid, "expressed_as")
    for eq in ("eq_v_u_at", "eq_s_ut_half_at2", "eq_v2_u2_2as", "eq_s_vt"):  # each phase is plain SUVAT
        edge("law_multistage_motion", eq, "expressed_as")
    # existing time-of-flight equation also applies to angled projectiles
    edge("eq_time_of_flight", "constraint_projectile_a_minus_g", "applicable_when")
    edge("law_projectile_motion", "eq_time_of_flight", "expressed_as")

    lines = ['{', '  "meta": ' + json.dumps(data["meta"], indent=4).replace("\n}", "\n  }") + ",", '  "nodes": [']
    lines += [f"    {json.dumps(n, ensure_ascii=False)}," for n in data["nodes"]]
    lines[-1] = lines[-1].rstrip(",")
    lines += ["  ],", '  "edges": [']
    lines += [f"    {json.dumps(e, ensure_ascii=False)}," for e in data["edges"]]
    lines[-1] = lines[-1].rstrip(",")
    lines += ["  ]", "}", ""]
    KNOWLEDGE_GRAPH_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"added {added_nodes} nodes, {added_edges} edges -> {KNOWLEDGE_GRAPH_PATH}")


if __name__ == "__main__":
    main()
