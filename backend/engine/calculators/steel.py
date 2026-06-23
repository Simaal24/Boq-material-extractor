from .base import BaseCalculator
from ..types import CarbonResult
from ..coefficients import EMISSION_FACTORS


class SteelCalculator(BaseCalculator):
    """Handles: rebar, structural_steel."""

    def calculate(self, category, material, qty, unit, metadata) -> CarbonResult:
        qty_kg = self.to_kg(qty, unit)
        if qty_kg <= 0:
            return CarbonResult(
                category=category, material=material, qty=qty, unit=unit,
                a1a3_kgco2e=0.0, factor_kgco2e_per_unit=0.0,
                needs_factor=False, warning="Zero quantity",
            )

        factor_key = "steel_rebar" if category == "rebar" else "structural_steel"
        ef = EMISSION_FACTORS[factor_key]["value"]
        a1a3 = qty_kg * ef

        return CarbonResult(
            category=category,
            material=material,
            qty=qty,
            unit=unit,
            a1a3_kgco2e=round(a1a3, 3),
            factor_kgco2e_per_unit=ef,
            breakdown={factor_key: round(a1a3, 3)},
            source=EMISSION_FACTORS[factor_key]["source"],
            needs_factor=False,
        )
