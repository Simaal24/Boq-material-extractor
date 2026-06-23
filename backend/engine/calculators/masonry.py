import re
from .base import BaseCalculator
from ..types import CarbonResult
from ..coefficients import (
    MASONRY_DENSITY, MASONRY_DEFAULT_THICKNESS,
    MASONRY_FACTOR_KEY, EMISSION_FACTORS,
)

_THICK_RE = re.compile(r'(\d+)\s*mm', re.IGNORECASE)


def _extract_thickness_m(material: str, metadata: dict, category: str) -> float:
    for src in (str(metadata.get("thickness", "")), material, str(metadata.get("grade", ""))):
        m = _THICK_RE.search(src)
        if m:
            return float(m.group(1)) / 1000
    return MASONRY_DEFAULT_THICKNESS.get(category, 0.20)


class MasonryCalculator(BaseCalculator):
    """Handles: masonry_brick, masonry_block_aac, masonry_block_concrete, masonry_block_flyash."""

    def calculate(self, category, material, qty, unit, metadata) -> CarbonResult:
        qty_m2 = qty
        thickness_m = _extract_thickness_m(material, metadata, category)
        vol_m3 = qty_m2 * thickness_m
        density = MASONRY_DENSITY.get(category, 1800)
        mass_kg = vol_m3 * density

        factor_key = MASONRY_FACTOR_KEY.get(category, "concrete_block")
        ef_info = EMISSION_FACTORS.get(factor_key, {"value": 0.0, "source": "Estimate"})
        ef = ef_info["value"]
        a1a3 = mass_kg * ef

        factor = a1a3 / qty_m2 if qty_m2 > 0 else 0.0

        return CarbonResult(
            category=category,
            material=material,
            qty=qty,
            unit=unit,
            a1a3_kgco2e=round(a1a3, 3),
            factor_kgco2e_per_unit=round(factor, 4),
            breakdown={factor_key: round(a1a3, 3)},
            source=ef_info["source"],
            needs_factor=False,
        )
