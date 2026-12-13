"""When is a graph equation allowed to be used?

Pattern: Specification. Each rule answers one question ("is this equation
physically valid here?"); EquationGate combines them with AND. Most
equations of motion are general identities and pass every rule; the rules
exist for the few that only hold under a specific physical situation.
To add a restriction, write a rule class and add it to DEFAULT_RULES.
"""

from __future__ import annotations

from typing import Protocol

from calcmate.models import Quantity


class EquationRule(Protocol):
    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        ...


class RequiresConstraintRule:
    """An equation that only holds when one of specific constraints fired.

    Most "applicable_when" edges in the graph are informational (eq_v_u_at ->
    constraint_from_rest just documents a common scenario). eq_time_of_flight
    is the genuine exception: it assumes a projectile returning to its launch
    height under gravity. Left ungated, it fires on any problem where u and a
    happen to be known and fabricates a bogus "t".
    """

    # equation -> constraints any ONE of which must have fired
    REQUIRED_CONSTRAINTS: dict[str, tuple[str, ...]] = {
        "eq_time_of_flight": ("constraint_free_fall_upward_a_minus_g", "constraint_projectile_a_minus_g"),
    }

    @classmethod
    def required_constraints(cls, equation_id: str) -> tuple[str, ...]:
        return cls.REQUIRED_CONSTRAINTS.get(equation_id, ())

    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        required = self.required_constraints(equation_id)
        return not required or any(c in fired_constraints for c in required)


class ReturnsToLaunchHeightRule:
    """``t = -2*u/a`` is the time to come back to the launch height.

    It is wrong when the projectile lands somewhere else - a known non-zero
    vertical displacement (launched from a cliff) - and degenerate when the
    vertical launch velocity is zero (thrown horizontally: it would give
    t = 0 and a range of 0).
    """

    EQUATIONS = {"eq_time_of_flight"}

    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        if equation_id not in self.EQUATIONS:
            return True
        quantities = quantities or {}
        s, u, h = quantities.get("s"), quantities.get("u"), quantities.get("h")
        if (s is not None and s.value != 0) or (h is not None and h.value != 0):
            return False  # lands above/below the launch point (e.g. thrown up from a 50 m tower)
        return not (u is not None and u.value == 0)


class UniformMotionOnlyRule:
    """``s = v*t`` holds only at constant velocity (a = 0).

    Left ungated it also matches accelerated problems, where v is the FINAL
    velocity - and since the solver commits to the first equation that reaches
    the target, it wins the race against the correct one. Worst case a
    constraint already set v=0 ("comes to rest") and it returns s = 0 m.
    """

    EQUATIONS = {"eq_s_vt"}

    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        if equation_id not in self.EQUATIONS:
            return True
        quantities = quantities or {}
        acceleration = quantities.get("a")
        if acceleration is not None and acceleration.value != 0:
            return False
        if "meta_changing_velocity" in fired_constraints and not (acceleration is not None and acceleration.value == 0):
            return False  # the wording says the velocity changes
        # A separate initial velocity (incl. u = 0 "from rest") means the
        # velocity changes - unless it provably doesn't (a = 0, or u == v).
        # "From rest to 20 m/s in 10 s, how far?" must not become 20*10.
        initial, final = quantities.get("u"), quantities.get("v")
        if initial is not None and not (acceleration is not None and acceleration.value == 0):
            return final is not None and final.value == initial.value
        return True


DEFAULT_RULES: list[EquationRule] = [RequiresConstraintRule(), UniformMotionOnlyRule(), ReturnsToLaunchHeightRule()]


class EquationGate:
    """True only when every rule allows the equation."""

    def __init__(self, rules: list[EquationRule] | None = None) -> None:
        self.rules = rules if rules is not None else DEFAULT_RULES

    def allows(
        self,
        equation_id: str,
        fired_constraints: set[str],
        quantities: dict[str, Quantity] | None = None,
    ) -> bool:
        return all(rule.allows(equation_id, fired_constraints, quantities) for rule in self.rules)
