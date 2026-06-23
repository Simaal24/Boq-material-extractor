import re
from .base import BaseCalculator
from ..types import CarbonResult
from ..coefficients import CONCRETE_MIX_DESIGNS, EMISSION_FACTORS, DEFAULT_CONCRETE_GRADE

_GRADE_RE = re.compile(r'\bM\s*(\d+)\b', re.IGNORECASE)
_VALID_GRADES = set(CONCRETE_MIX_DESIGNS.keys())


def _extract_grade(material: str, metadata: dict) -> str:
    for src in (metadata.get("grade", ""), material):
        m = _GRADE_RE.search(str(src))
        if m:
            candidate = f"M{m.group(1)}"
            if candidate in _VALID_GRADES:
                return candidate
    return DEFAULT_CONCRETE_GRADE


class ConcreteCalculator(BaseCalculator):
    """Handles: concrete_structural, concrete_foundations, flooring_screed."""

    def calculate(self, category, material, qty, unit, metadata) -> CarbonResult:
        qty_m3 = self.to_m3(qty, unit)
        if qty_m3 <= 0:
            return CarbonResult(
                category=category, material=material, qty=qty, unit=unit,
                a1a3_kgco2e=0.0, factor_kgco2e_per_unit=0.0,
                needs_factor=False, warning="Zero quantity",
            )

        grade = _extract_grade(material, metadata)
        mix = CONCRETE_MIX_DESIGNS[grade]

        breakdown: dict[str, float] = {}
        total = 0.0
        for component, kg_per_m3 in mix.items():
            if kg_per_m3 == 0:
                continue
            ef = EMISSION_FACTORS.get(component, {}).get("value", 0.0)
            emission = qty_m3 * kg_per_m3 * ef
            if emission > 0:
                breakdown[component] = round(emission, 3)
            total += emission

        factor = total / qty_m3 if qty_m3 > 0 else 0.0

        return CarbonResult(
            category=category,
            material=material,
            qty=qty,
            unit=unit,
            a1a3_kgco2e=round(total, 3),
            factor_kgco2e_per_unit=round(factor, 4),
            breakdown=breakdown,
            source="IFC 2019",
            needs_factor=False,
            grade=grade,
        )
