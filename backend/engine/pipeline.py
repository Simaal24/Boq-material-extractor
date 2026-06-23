"""
Pipeline — Extract → Calculate → Assemble WorkbenchPayload

Single entry point for app.py. Calls the existing 3-stage Gemini extraction,
then runs carbon calculators on every line item, and assembles the canonical
WorkbenchPayload that the frontend consumes.
"""

import asyncio
import logging
import os
import re
from collections import defaultdict
from typing import Optional

from .taxonomy import TAXONOMY, validate_slug, get_calculator, GROUP_DISPLAY
from .types import CarbonResult, WorkbenchRow, build_workbench_payload
from .calculators import (
    ConcreteCalculator, SteelCalculator, MasonryCalculator,
    PlasterCalculator, FlooringCalculator, GenericCalculator,
    BaseCalculator,
)

logger = logging.getLogger(__name__)

# ── Calculator routing ────────────────────────────────────────────────────────

_CONCRETE  = ConcreteCalculator()
_STEEL     = SteelCalculator()
_MASONRY   = MasonryCalculator()
_PLASTER   = PlasterCalculator()
_FLOORING  = FlooringCalculator()
_GENERIC   = GenericCalculator()

_CALCULATOR_MAP: dict[str, BaseCalculator] = {
    "concrete_structural":    _CONCRETE,
    "concrete_foundations":   _CONCRETE,
    "flooring_screed":        _CONCRETE,
    "rebar":                  _STEEL,
    "structural_steel":       _STEEL,
    "masonry_brick":          _MASONRY,
    "masonry_block_aac":      _MASONRY,
    "masonry_block_concrete": _MASONRY,
    "masonry_block_flyash":   _MASONRY,
    "plaster_cement":         _PLASTER,
    "plaster_gypsum":         _PLASTER,
    "flooring_vitrified":     _FLOORING,
    "flooring_ceramic":       _FLOORING,
    "flooring_granite":       _FLOORING,
}


def _get_calculator(category: str) -> BaseCalculator:
    return _CALCULATOR_MAP.get(category, _GENERIC)


# ── Old-category → new-slug mapping (for legacy AI output) ────────────────────

_LEGACY_TO_SLUG: dict[str, str] = {
    "STRUCTURE_CONCRETE":     "concrete_structural",
    "REINFORCEMENT_STEEL":    "rebar",
    "STEEL_WORKS":            "structural_steel",
    "MASONRY_WALL":           "masonry_block_concrete",
    "PLASTERING_WORK":        "plaster_cement",
    "FLOORING_TILE":          "flooring_vitrified",
    "PAINTING_FINISHING":     "paint_interior",
    "WATERPROOFING_MEMBRANE": "waterproofing",
    "JOINERY_DOORS":          "glazing_window",
    "GLAZING":                "glazing_facade",
    "MEP_ELECTRICAL":         "mep_electrical",
    "MEP_PLUMBING":           "mep_plumbing",
    "FORMWORK_SHUTTERING":    "formwork",
    "EXCAVATION_EARTHWORK":   "site_earthwork",
    "OTHERS":                 "other",
    "DEMOLITION":             "other",
}


def _normalise_category(raw: str) -> str:
    """Map raw AI category string to a valid taxonomy slug."""
    if raw in TAXONOMY:
        return raw
    upper = raw.upper()
    if upper in _LEGACY_TO_SLUG:
        return _LEGACY_TO_SLUG[upper]
    return validate_slug(raw)


# ── Post-extraction junk filter ──────────────────────────────────────────────

_SUBTOTAL_RE = re.compile(
    r"^(SUB\s*TOTAL|TOTAL\s+(OF|-))|^GRAND\s+TOTAL",
    re.IGNORECASE,
)

# Universal preamble boilerplate — these phrases appear in standard Indian BOQ formats
# (CPWD, NIT, contractor tender docs) and are never a real billable line item.
_PREAMBLE_PHRASES = [
    "rate quoted should include",
    "rate to include for",
    "contractor shall quote",
    "the tenderer shall",
    "mode of measurement",
    "please note that,unless",
    "while quoting for structural",
    "preamble for",
    "preamble :",
    "preamble:",
]

# Universal column-header labels that sometimes appear as repeated rows mid-sheet.
_HEADER_LABELS = {"DESCRIPTION", "AMOUNT", "RATE", "UNIT"}


def _is_junk_row(item: dict) -> bool:
    """Return True if this extracted item is a preamble, subtotal, or note — not a real BOQ line."""
    desc = (item.get("original_description", "") or "").strip()
    if not desc:
        return True

    desc_upper = desc.upper().strip().rstrip(": .")

    if desc_upper in _HEADER_LABELS:
        return True
    if _SUBTOTAL_RE.search(desc):
        return True

    desc_lower = desc.lower()
    for phrase in _PREAMBLE_PHRASES:
        if phrase in desc_lower:
            return True

    # A description longer than 200 chars with no quantity and no unit is a specification
    # paragraph, not a billable item — safe to remove across all BOQ formats.
    qty = item.get("original_quantity", 0)
    unit = (item.get("original_unit", "") or "").strip()
    try:
        qty_val = float(qty) if qty else 0
    except (ValueError, TypeError):
        qty_val = 0

    if qty_val == 0 and not unit and len(desc) > 200:
        return True

    return False


def _filter_junk(items: list[dict]) -> list[dict]:
    """Remove junk rows (preambles, subtotals, notes) from extracted items."""
    kept = [it for it in items if not _is_junk_row(it)]
    removed = len(items) - len(kept)
    if removed:
        logger.info(f"Pipeline: filtered {removed} junk rows (preambles/subtotals/notes), {len(kept)} items remain")
    return kept


# ── Carbon calculation for a flat list of extracted items ─────────────────────

def _calculate_carbon(items: list[dict]) -> list[CarbonResult]:
    results = []
    for item in items:
        # Field names from ExtractedLineItem.__dict__ (orchestrator path)
        # Fall back to capitalised/lowercase variants for future flexibility
        raw_cat  = str(item.get("final_category",
                        item.get("Category", item.get("category", "other"))))
        material = str(item.get("final_material",
                        item.get("Material", item.get("material", "Unknown"))))
        grade    = str(item.get("extracted_grade",
                        item.get("Grade", item.get("grade", ""))))
        unit     = str(item.get("original_unit",
                        item.get("Unit", item.get("unit", "lot"))))

        category = _normalise_category(raw_cat)

        raw_qty = item.get("original_quantity",
                    item.get("Quantity", item.get("quantity", 0)))
        try:
            qty = float(raw_qty) if raw_qty not in (None, "", "N/A", "nan") else 0.0
        except (TypeError, ValueError):
            qty = 0.0

        metadata = {
            "grade": grade,
            "specifications": str(item.get("technical_specs",
                                    item.get("Specifications", ""))),
        }

        calc = _get_calculator(category)
        result = calc.calculate(category, material, qty, unit, metadata)

        # Attach source-item metadata for the expand-rows drill-down
        result.description = str(item.get("original_description",
                                   item.get("description", "")))
        result.row_index   = int(item.get("original_row_index",
                                   item.get("row_index", 0)) or 0)
        result.sheet       = str(item.get("_sheet", ""))

        results.append(result)

    return results


# ── Consolidate line items into WorkbenchRows ─────────────────────────────────

def _consolidate(results: list[CarbonResult], source_file: str) -> tuple[list[WorkbenchRow], list[dict]]:
    """
    Group CarbonResults by category+material+grade into WorkbenchRows.
    Returns (rows, warnings).
    """
    groups: dict[str, list[CarbonResult]] = defaultdict(list)
    for r in results:
        key = f"{r.category}::{r.material}::{r.grade or ''}"
        groups[key].append(r)

    rows: list[WorkbenchRow] = []
    warning_map: dict[str, dict] = {}
    idx = 0

    for key, group in groups.items():
        rep = group[0]
        category = rep.category
        tax = TAXONOMY.get(category, TAXONOMY["other"])
        group_slug = tax["group"]
        group_display = GROUP_DISPLAY.get(group_slug, "Other")

        total_qty = sum(r.qty for r in group)
        total_a1a3 = sum(r.a1a3_kgco2e for r in group)

        merged_breakdown: dict[str, float] = defaultdict(float)
        for r in group:
            for comp, val in r.breakdown.items():
                merged_breakdown[comp] += val

        factor = total_a1a3 / total_qty if total_qty > 0 else 0.0
        needs_factor = any(r.needs_factor for r in group)
        source = rep.source
        grade = rep.grade
        unit = rep.unit

        # Build per-line-item drill-down list for expand rows in the workbench
        line_items = [
            {
                "description": r.description or f"Row {r.row_index}",
                "qty":         round(r.qty, 3),
                "unit":        r.unit,
                "a1a3_kgco2e": round(r.a1a3_kgco2e, 3),
                "row":         r.row_index,
                "sheet":       r.sheet,
            }
            for r in group
        ]

        rows.append(WorkbenchRow(
            id=f"{category}_{idx}",
            category=category,
            group=group_slug,
            group_display=group_display,
            material=rep.material,
            qty=round(total_qty, 3),
            unit=unit,
            a1a3_kgco2e=round(total_a1a3, 3),
            factor_kgco2e_per_unit=round(factor, 4),
            breakdown=dict(merged_breakdown),
            source=source,
            needs_factor=needs_factor,
            grade=grade,
            line_items=line_items,
        ))
        idx += 1

        if needs_factor:
            if category not in warning_map:
                warning_map[category] = {
                    "category": category,
                    "count": 0,
                    "message": f"No emission factor for '{category}' — set factor in workbench",
                }
            warning_map[category]["count"] += 1

    return rows, list(warning_map.values())


# ── Main entry point ──────────────────────────────────────────────────────────

async def run_pipeline(
    file_path: str,
    selected_worksheets: list[str],
    api_key: str,
    cached_analysis=None,
) -> dict:
    """
    Full pipeline: 3-stage Gemini extraction → carbon calculation → WorkbenchPayload.
    Returns a WorkbenchPayload dict ready to send as JSON.
    """
    from .orchestrator import run_complete_boq_processing

    logger.info(f"Pipeline: processing {file_path}, sheets={selected_worksheets}")

    extraction = await run_complete_boq_processing(
        file_path, selected_worksheets, api_key, cached_analysis
    )

    if "error" in extraction:
        return {"error": extraction["error"]}

    # Flatten all extracted items from all sheets
    flat_items: list[dict] = []
    for sheet_name, result in extraction.get("extraction_results", {}).items():
        if sheet_name.startswith("_") or "error" in result:
            continue
        sheet_items = result.get("data", [])
        for item in sheet_items:
            item["_sheet"] = sheet_name
        flat_items.extend(sheet_items)

    if not flat_items:
        return {"error": "No items extracted from the selected worksheets"}

    flat_items = _filter_junk(flat_items)

    if not flat_items:
        return {"error": "All extracted items were filtered as junk (preambles/subtotals)"}

    logger.info(f"Pipeline: running carbon calculations on {len(flat_items)} items")
    carbon_results = _calculate_carbon(flat_items)

    source_file = os.path.basename(file_path)
    rows, warnings = _consolidate(carbon_results, source_file)

    payload = build_workbench_payload(rows, source_file, warnings)
    total_line_items = sum(len(r.get("line_items", [])) for r in payload.get("rows", []))
    logger.info(f"Pipeline: assembled payload — {len(rows)} rows, {len(warnings)} warnings, {total_line_items} total line_items")

    # Attach per-item detail for the verification Excel download.
    # Each entry merges the extracted item dict with its carbon result.
    item_details = []
    for item, cr in zip(flat_items, carbon_results):
        item_details.append({
            "sheet":            item.get("_sheet", ""),
            "row_index":        item.get("original_row_index", ""),
            "description":      item.get("original_description", ""),
            "unit":             item.get("original_unit", ""),
            "quantity":         item.get("original_quantity", ""),
            "category":         _normalise_category(item.get("final_category", "other")),
            "material":         item.get("final_material", ""),
            "grade":            item.get("extracted_grade", "") or "",
            "dimensions":       item.get("extracted_dimensions", "") or "",
            "specs":            item.get("technical_specs", "") or "",
            "decision_reason":  item.get("context_decision_reason", ""),
            "a1a3_kgco2e":      round(cr.a1a3_kgco2e, 4),
            "factor":           round(cr.factor_kgco2e_per_unit, 6),
            "needs_factor":     cr.needs_factor,
        })
    payload["_item_details"] = item_details
    logger.info(f"Pipeline: item_details count = {len(item_details)}")

    # Clean up context cache — delete it from Gemini's servers now that Stage 2 is done.
    # If cleanup fails it expires automatically after the 15-minute TTL.
    from .gemini_client import get_client as _get_client
    _client = _get_client()
    if _client:
        _client.cleanup_all_caches()

    return payload
