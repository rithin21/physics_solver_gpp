"""The one shared Pint registry, plus the loose-unit -> Pint spelling table.

Building a ``pint.UnitRegistry`` is slow and every unit-aware component
needs one, so it is created once, lazily, and shared (Singleton). When Pint
is not installed ``get_registry()`` returns None and callers degrade to
string comparisons instead of crashing.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

# Loose unit strings (as extraction and the graph write them) -> Pint names.
PINT_ALIASES = {
    "m/s^2": "meter/second**2",
    "m/s2": "meter/second**2",
    "m/s**2": "meter/second**2",
    "m/s": "meter/second",
    "km/h": "kilometer/hour",
    "kmph": "kilometer/hour",
    "km/hr": "kilometer/hour",
    "km/min": "kilometer/minute",
    "m/min": "meter/minute",
    "cm/s": "centimeter/second",
    "cm/min": "centimeter/minute",
    "km/s": "kilometer/second",
    "m/day": "meter/day",
    "km/day": "kilometer/day",
    "km": "kilometer",
    "cm": "centimeter",
    "mm": "millimeter",
    "m": "meter",
    "s": "second",
    "sec": "second",
    "min": "minute",
    "h": "hour",
    "hr": "hour",
    "day": "day",
    # angles and rotation (projectile, rotational, circular motion)
    "rad": "radian",
    "radian": "radian",
    "radians": "radian",
    "deg": "degree",
    "degree": "degree",
    "degrees": "degree",
    "°": "degree",
    "rad/s": "radian/second",
    "rad/s**2": "radian/second**2",
    "rad/s2": "radian/second**2",
    "rev": "revolution",
    "revs": "revolution",
    "revolution": "revolution",
    "revolutions": "revolution",
    # Pint has no "rpm"; it is an angular speed here (-> rad/s via 2*pi/60).
    # Not for `frequency` (Hz): Pint's revolution is 2*pi rad, so rpm -> Hz
    # would be off by 2*pi.
    "rpm": "revolution/minute",
    "rev/min": "revolution/minute",
    "rev/s": "revolution/second",
    "rps": "revolution/second",
    "hz": "hertz",
    "1/s": "1/second",
}


@lru_cache(maxsize=1)
def get_registry() -> Any | None:
    try:
        import pint
    except ImportError:
        return None
    return pint.UnitRegistry()


def to_pint(unit: str) -> str:
    """"m/s^2" -> "meter/second**2"; unknown spellings pass through."""
    normalized = (unit or "").strip().lower().replace("^", "**")
    return PINT_ALIASES.get(normalized, normalized)
