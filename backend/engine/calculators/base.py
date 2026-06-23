from abc import ABC, abstractmethod
from ..types import CarbonResult


class BaseCalculator(ABC):

    @abstractmethod
    def calculate(
        self,
        category: str,
        material: str,
        qty: float,
        unit: str,
        metadata: dict,
    ) -> CarbonResult: ...

    # ── Unit normalisation helpers ────────────────────────────────────────────

    def to_m3(self, qty: float, unit: str) -> float:
        """Normalise volume to m³."""
        u = unit.lower().strip()
        aliases = {"cum", "m3", "cubic meter", "cubic metres", "cu.m", "m^3", "cmt"}
        return qty if u in ("m³", *aliases) else qty

    def to_kg(self, qty: float, unit: str) -> float:
        """Normalise mass to kg (tonnes → kg)."""
        u = unit.lower().strip()
        if u in ("mt", "m.t", "metric ton", "metric tons", "tonne", "tonnes"):
            return qty * 1000
        return qty
