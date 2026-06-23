import re
from .base import BaseCalculator
from ..types import CarbonResult
from ..coefficients import (
    PLASTER_MIX_TABLE, PLASTER_DEFAULT_THICKNESS, PLASTER_DEFAULT_RATIO,
    EMISSION_FACTORS,
)

_THICK_RE = re.compile(r'(\d+)\s*mm', re.IGNORECASE)
_RATIO_RE = re.compile(r'1\s*:\s*(\d)', re.IGNORECASE)
_VALID_THICKNESSES = {"10", "12", "15", "20"}
_VALID_RATIOS = {"1:4", "1:6"}


def _extract_thickness(material: str, metadata: dict) -> str:
    for src in (str(metadata.get("thickness", "")), material, str(metadata.get("grade", ""))):
        m = _THICK_RE.search(src)
        if m and m.group(1) in _VALID_THICKNESSES:
            return m.group(1)
    return PLASTER_DEFAULT_THICKNESS


def _extract_ratio(material: str, metadata: dict) -> str:
    for src in (str(metadata.get("grade", "")), material):
        m = _RATIO_RE.search(src)
        if m:
            ratio = f"1:{m.group(1)}"
            if ratio in _VALID_RATIOS:
                return ratio
    return PLASTER_DEFAULT_RATIO


class PlasterCalculator(BaseCalculator):
    """Handles: plaster_cement, plaster_gypsum."""

    def calculate(self, category, material, qty, unit, metadata) -> CarbonResult:
        qty_m2 = qty

        if category == "plaster_gypsum":
            # Gypsum plaster has no reliable emission factor in our dataset
            return CarbonResult(
                category=category, material=material, qty=qty, unit=unit,
                a1a3_kgco2e=0.0, factor_kgco2e_per_unit=0.0,
                needs_factor=True,
                warning="No emission factor for gypsum plaster — set factor in workbench",
            )

        thickness = _extract_thickness(material, metadata)
        ratio = _extract_ratio(material, metadata)
        mix = PLASTER_MIX_TABLE.get((thickness, ratio),
              PLASTER_MIX_TABLE[(PLASTER_DEFAULT_THICKNESS, PLASTER_DEFAULT_RATIO)])

        cement_kg = qty_m2 * mix["cement"]
        sand_kg = qty_m2 * mix["sand"]

        cement_co2 = cement_kg * EMISSION_FACTORS["cement"]["value"]
        sand_co2 = sand_kg * EMISSION_FACTORS["sand"]["value"]
        a1a3 = cement_co2 + sand_co2

        factor = a1a3 / qty_m2 if qty_m2 > 0 else 0.0

        return CarbonResult(
            category=category,
            material=material,
            qty=qty,
            unit=unit,
            a1a3_kgco2e=round(a1a3, 3),
            factor_kgco2e_per_unit=round(factor, 4),
            breakdown={"cement": round(cement_co2, 3), "sand": round(sand_co2, 3)},
            source="IFC 2019",
            needs_factor=False,
            grade=f"{thickness}mm {ratio}",
        )
