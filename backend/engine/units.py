"""
Units Module

One place for reading BOQ units and quantities. A unit that is not listed here
is reported as unknown, so callers can flag the row instead of guessing.
"""

import re
from typing import Any, Optional, Tuple

# canonical unit -> (what it measures, how many base units it equals, spellings)
# Base units: volume = cum, area = sqm, mass = kg, length = m
# Spellings are lower case without spaces, dots, hyphens or underscores.
_UNITS = {
    "cum": ("volume", 1.0, "cum cumt cumtr cmt cbm m3 m^3 m³ cubicmeter cubicmetre cubicmeters cubicmetres cubicmtr cubicm"),
    "cft": ("volume", 0.0283168466, "cft cuft ft3 ft^3 ft³ cubicfeet cubicfoot cubicft"),
    "litre": ("volume", 0.001, "litre litres liter liters ltr ltrs lit"),
    "sqm": ("area", 1.0, "sqm sqmt sqmtr sqmeter sqmetre sqmeters sqmetres smt m2 m^2 m² squaremeter squaremetre squaremeters squaremetres squaremt squaremtr squarem"),
    "sqft": ("area", 0.09290304, "sqft sft ft2 ft^2 ft² squarefeet squarefoot squareft"),
    "sqyd": ("area", 0.83612736, "sqyd sqyds sqyard sqyards squareyard squareyards"),
    "kg": ("mass", 1.0, "kg kgs kilo kilos kilogram kilograms"),
    "quintal": ("mass", 100.0, "quintal quintals qtl qtls"),
    # In Indian BOQs "ton" is used for the metric tonne.
    "MT": ("mass", 1000.0, "mt mts t ton tons tonne tonnes metricton metrictons metrictonne metrictonnes"),
    "Rmt": ("length", 1.0, "rmt rmts rm rmtr runningm runningmeter runningmetre runningmeters runningmetres runningmtr"),
    "m": ("length", 1.0, "m mtr mtrs meter meters metre metres"),
    "Rft": ("length", 0.3048, "rft runningfeet runningfoot runningft"),
}
_ALIASES = {alias: name for name, (_, _, aliases) in _UNITS.items() for alias in aliases.split()}


def canonical_unit(unit: Any) -> Optional[str]:
    """Return the canonical spelling of a unit, or None if it is not recognised."""
    key = re.sub(r"[\s.\-_]", "", str(unit or "").lower())
    return _ALIASES.get(key)


def convert(quantity: float, unit: Any) -> Tuple[Optional[str], float]:
    """
    Convert a quantity to its base unit.

    Returns (dimension, quantity in base units). The dimension is None when the
    unit is not recognised.
    """
    name = canonical_unit(unit)
    if name is None:
        return None, 0.0
    dimension, factor, _ = _UNITS[name]
    return dimension, quantity * factor


def parse_quantity(value: Any) -> Optional[float]:
    """Read a quantity such as 42, "1,250.50" or "1,25,000". None if it is not a number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return number if number == number and abs(number) != float("inf") else None
