"""
Types — Shared dataclasses for the new pipeline.

CarbonResult  : output of every calculator (carries source item metadata for drill-down)
WorkbenchRow  : one consolidated row sent to the frontend (includes line_items for expand)
WorkbenchPayload : canonical JSON response the frontend consumes
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime, timezone


@dataclass
class CarbonResult:
    category: str
    material: str
    qty: float
    unit: str
    a1a3_kgco2e: float
    factor_kgco2e_per_unit: float
    breakdown: dict[str, float] = field(default_factory=dict)
    source: str = ""
    needs_factor: bool = False
    warning: Optional[str] = None
    grade: Optional[str] = None
    # Source item metadata — carried through for the expand-rows feature
    description: str = ""
    row_index: int = 0
    sheet: str = ""


@dataclass
class WorkbenchRow:
    id: str
    category: str
    group: str
    group_display: str
    material: str
    qty: float
    unit: str
    a1a3_kgco2e: float
    factor_kgco2e_per_unit: float
    breakdown: dict[str, float] = field(default_factory=dict)
    source: str = ""
    needs_factor: bool = False
    grade: Optional[str] = None
    # Individual BOQ line items that were consolidated into this row
    line_items: list = field(default_factory=list)
    # Marketplace product overlay — set client-side when a row picks a catalogue
    # product; never populated by the pipeline itself.
    price: Optional[float] = None
    price_unit: Optional[str] = None
    product_name: Optional[str] = None
    product_brand: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "id":                     self.id,
            "category":               self.category,
            "group":                  self.group,
            "group_display":          self.group_display,
            "material":               self.material,
            "qty":                    self.qty,
            "unit":                   self.unit,
            "a1a3_kgco2e":            round(self.a1a3_kgco2e, 3),
            "factor_kgco2e_per_unit": round(self.factor_kgco2e_per_unit, 4),
            "breakdown":              {k: round(v, 3) for k, v in self.breakdown.items()},
            "source":                 self.source,
            "needs_factor":           self.needs_factor,
            "grade":                  self.grade,
            "line_items":             self.line_items,
            "price":                  self.price,
            "price_unit":             self.price_unit,
            "product_name":           self.product_name,
            "product_brand":          self.product_brand,
        }


def build_workbench_payload(
    rows: list[WorkbenchRow],
    source_file: str,
    warnings: list[dict],
) -> dict:
    """Assemble the final WorkbenchPayload dict from WorkbenchRow list."""
    total_a1a3 = sum(r.a1a3_kgco2e for r in rows)

    by_group: dict[str, float] = {}
    by_category: dict[str, float] = {}
    for r in rows:
        by_group[r.group]       = by_group.get(r.group, 0.0)       + r.a1a3_kgco2e
        by_category[r.category] = by_category.get(r.category, 0.0) + r.a1a3_kgco2e

    return {
        "source_file":  source_file,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "rows":         [r.to_dict() for r in rows],
        "totals": {
            "a1a3_kgco2e": round(total_a1a3, 3),
            "a1a3_tco2e":  round(total_a1a3 / 1000, 3),
            "by_group":    {k: round(v, 3) for k, v in by_group.items()},
            "by_category": {k: round(v, 3) for k, v in by_category.items()},
        },
        "warnings": warnings,
    }
