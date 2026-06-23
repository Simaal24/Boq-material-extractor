from .base import BaseCalculator
from ..types import CarbonResult
from ..coefficients import EMISSION_FACTORS, FLOORING_AREA_DENSITY

_CATEGORY_FACTOR_KEY = {
    "flooring_vitrified": "vitrified_tile",
    "flooring_ceramic":   "ceramic_tile",
}


class FlooringCalculator(BaseCalculator):
    """Handles: flooring_vitrified, flooring_ceramic, flooring_granite."""

    def calculate(self, category, material, qty, unit, metadata) -> CarbonResult:
        qty_m2 = qty

        if category == "flooring_granite":
            ef_info = EMISSION_FACTORS["granite"]
            a1a3 = qty_m2 * ef_info["value"]
            factor = ef_info["value"]
            return CarbonResult(
                category=category, material=material, qty=qty, unit=unit,
                a1a3_kgco2e=round(a1a3, 3),
                factor_kgco2e_per_unit=factor,
                breakdown={"granite": round(a1a3, 3)},
                source=ef_info["source"],
                needs_factor=False,
            )

        factor_key = _CATEGORY_FACTOR_KEY.get(category)
        if not factor_key:
            return CarbonResult(
                category=category, material=material, qty=qty, unit=unit,
                a1a3_kgco2e=0.0, factor_kgco2e_per_unit=0.0,
                needs_factor=True,
                warning=f"No flooring factor for category '{category}'",
            )

        density = FLOORING_AREA_DENSITY[category]
        mass_kg = qty_m2 * density
        ef_info = EMISSION_FACTORS[factor_key]
        a1a3 = mass_kg * ef_info["value"]
        factor = a1a3 / qty_m2 if qty_m2 > 0 else 0.0

        return CarbonResult(
            category=category, material=material, qty=qty, unit=unit,
            a1a3_kgco2e=round(a1a3, 3),
            factor_kgco2e_per_unit=round(factor, 4),
            breakdown={factor_key: round(a1a3, 3)},
            source=ef_info["source"],
            needs_factor=False,
        )
