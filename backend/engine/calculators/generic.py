from .base import BaseCalculator
from ..types import CarbonResult


class GenericCalculator(BaseCalculator):
    """Fallback for all categories without a dedicated emission factor."""

    def calculate(self, category, material, qty, unit, metadata) -> CarbonResult:
        return CarbonResult(
            category=category,
            material=material,
            qty=qty,
            unit=unit,
            a1a3_kgco2e=0.0,
            factor_kgco2e_per_unit=0.0,
            needs_factor=True,
            warning=f"No emission factor for '{category}' — set factor in workbench",
        )
