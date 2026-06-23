"""
Item-level assessment using Stage1 only (rule-based, instant, no API).
Generates assessment.xlsx with every BOQ description and its classification.
Run from repo root:  python assess_items.py
"""
import sys, os, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import logging
logging.basicConfig(level=logging.ERROR)          # silence engine noise

FILE_PATH = r"backend\temp_uploads\20260617_132424_B.Lumina_-_Main_Civil_Finishes__WP_BOQ_-_Final_13.3.26.xlsx"
SHEETS    = ["CIVIL BOQ", "Fire Doors", "Expansion Joint BOQ-R1"]

# ── Direct pre-processor + stage1 pass ───────────────────────────────────────
from backend.engine.pre_processor import BOQPreProcessor
from backend.engine.stage1_detector import Stage1RuleBasedDetector
from backend.engine.taxonomy import TAXONOMY, GROUP_DISPLAY
from backend.engine.pipeline import _calculate_carbon, _normalise_category

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from collections import defaultdict

GROUP_COLOURS = {
    "civil_structure":  "C8E6C9",
    "masonry_plaster":  "BBDEFB",
    "finishes":         "F8BBD9",
    "envelope":         "FFE0B2",
    "mep":              "E1BEE7",
    "site_external":    "D7CCC8",
    "other":            "EEEEEE",
}

thin   = Side(style="thin", color="CCCCCC")
border = Border(left=thin, right=thin, top=thin, bottom=thin)

def hdr_cell(ws, row, col, value, w=None):
    c = ws.cell(row=row, column=col, value=value)
    c.font   = Font(bold=True, color="FFFFFF", size=10)
    c.fill   = PatternFill("solid", fgColor="1E3A5F")
    c.alignment = Alignment(horizontal="center", vertical="center")
    c.border = border
    if w:
        ws.column_dimensions[get_column_letter(col)].width = w
    return c

def run():
    preprocessor = BOQPreProcessor()
    stage1       = Stage1RuleBasedDetector()

    all_items = []   # list of dicts per row

    for sheet in SHEETS:
        print(f"  Processing {sheet} ...")
        try:
            analysis = preprocessor.analyze_worksheet(FILE_PATH, sheet)
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

        df        = analysis.get("df")
        header_row = analysis.get("header_row_index", 0)
        col_map    = analysis.get("column_mapping", {})

        if df is None:
            print(f"    No dataframe returned")
            continue

        desc_col = col_map.get("description")
        unit_col = col_map.get("unit")
        qty_col  = col_map.get("quantity")

        if desc_col is None:
            print(f"    No description column found")
            continue

        for idx, row in df.iterrows():
            desc = str(row.get(desc_col, "") or "").strip()
            unit = str(row.get(unit_col, "") or "").strip() if unit_col is not None else ""
            qty  = str(row.get(qty_col,  "") or "").strip() if qty_col  is not None else ""

            if not desc or desc.lower() in ("nan", "none", ""):
                continue

            # Stage1 rule-based classification
            result = stage1.classify_item(desc, unit)
            category = result.get("category", "other")
            category = _normalise_category(category)
            material = result.get("material", "Mixed Materials")

            group = TAXONOMY.get(category, TAXONOMY["other"]).get("group", "other")

            all_items.append({
                "sheet":       sheet,
                "row_index":   idx,
                "description": desc,
                "unit":        unit,
                "quantity":    qty,
                "category":    category,
                "group":       group,
                "material":    material,
                "grade":       result.get("grade", ""),
                "method":      result.get("method", "RULE"),
                "confidence":  result.get("confidence", 0.0),
            })

    print(f"\nTotal items: {len(all_items)}\n")

    # ── Build carbon stub (0 if needs_factor, real if calculable) ────────────
    flat_for_carbon = [
        {
            "final_category":    it["category"],
            "final_material":    it["material"],
            "extracted_grade":   it["grade"],
            "original_unit":     it["unit"],
            "original_quantity": it["quantity"],
        }
        for it in all_items
    ]
    carbon = _calculate_carbon(flat_for_carbon)

    # ── Excel ─────────────────────────────────────────────────────────────────
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Item Assessment"

    COLS = [
        ("S.No",            6),
        ("Sheet",           18),
        ("Row",             7),
        ("Description",     65),
        ("Unit",            8),
        ("Quantity",        10),
        ("Category",        24),
        ("Group",           20),
        ("Material",        22),
        ("Grade",           10),
        ("A1A3 (kgCO2e)",   15),
        ("Factor",          14),
        ("Needs Factor",    13),
        ("Method",          10),
        ("Confidence",      11),
    ]

    for ci, (h, w) in enumerate(COLS, 1):
        hdr_cell(ws, 1, ci, h, w)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"

    warn_fill = PatternFill("solid", fgColor="FFF3CD")
    ok_fill   = PatternFill("solid", fgColor="E6F4EA")

    for ri, (it, cr) in enumerate(zip(all_items, carbon), start=2):
        group   = it["group"]
        cat_fill = PatternFill("solid", fgColor=GROUP_COLOURS.get(group, "EEEEEE"))
        alt_fill = PatternFill("solid", fgColor="F7FAFF") if ri % 2 == 0 else None

        vals = [
            ri - 1,
            it["sheet"],
            it["row_index"],
            it["description"],
            it["unit"],
            it["quantity"],
            it["category"],
            GROUP_DISPLAY.get(group, group),
            it["material"],
            it["grade"] or "",
            round(cr.a1a3_kgco2e, 3),
            round(cr.factor_kgco2e_per_unit, 5),
            "YES" if cr.needs_factor else "no",
            it["method"],
            round(it["confidence"], 2),
        ]

        for ci, val in enumerate(vals, 1):
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.border = border
            cell.alignment = Alignment(vertical="center", wrap_text=(ci == 4))
            if ci == 7:
                cell.fill = cat_fill
                cell.font = Font(bold=True, size=9)
            elif ci == 13:
                cell.fill = warn_fill if cr.needs_factor else ok_fill
            elif ci == 11 and cr.a1a3_kgco2e > 0:
                cell.fill = ok_fill
            elif alt_fill:
                cell.fill = alt_fill

        ws.row_dimensions[ri].height = 16

    # ── Summary sheet ─────────────────────────────────────────────────────────
    ws2 = wb.create_sheet("Category Summary")
    cat_totals = defaultdict(lambda: {"count": 0, "a1a3": 0.0, "group": "other"})
    for it, cr in zip(all_items, carbon):
        cat = it["category"]
        cat_totals[cat]["count"] += 1
        cat_totals[cat]["a1a3"]  += cr.a1a3_kgco2e
        cat_totals[cat]["group"]  = it["group"]

    COLS2 = [("Category",24),("Group",20),("Items",10),("A1A3 kgCO2e",18),("A1A3 tCO2e",14),("Needs Factor",13)]
    for ci, (h, w) in enumerate(COLS2, 1):
        hdr_cell(ws2, 1, ci, h, w)
    ws2.row_dimensions[1].height = 28

    for ri2, (cat, t) in enumerate(sorted(cat_totals.items(), key=lambda x: -x[1]["a1a3"]), start=2):
        group = t["group"]
        nf = any(cr.needs_factor for it, cr in zip(all_items, carbon) if it["category"] == cat)
        ws2.append([cat, GROUP_DISPLAY.get(group, group), t["count"],
                    round(t["a1a3"], 1), round(t["a1a3"] / 1000, 3), "YES" if nf else "no"])
        cf = PatternFill("solid", fgColor=GROUP_COLOURS.get(group, "EEEEEE"))
        ws2.cell(row=ri2, column=1).fill = cf
        ws2.cell(row=ri2, column=1).font = Font(bold=True)

    out = "assessment.xlsx"
    wb.save(out)
    print(f"Saved: {out}")
    print()

    # ── Console summary ───────────────────────────────────────────────────────
    print(f"{'Category':<35} {'Items':>6}  {'A1A3 kgCO2e':>16}  {'Flag'}")
    print("-" * 72)
    grand = 0.0
    for cat, t in sorted(cat_totals.items(), key=lambda x: -x[1]["a1a3"]):
        nf = any(cr.needs_factor for it, cr in zip(all_items, carbon) if it["category"] == cat)
        flag = "[needs_factor]" if nf else ""
        print(f"  {cat:<33} {t['count']:>6}  {t['a1a3']:>16.1f}  {flag}")
        grand += t["a1a3"]
    print("-" * 72)
    print(f"  {'TOTAL':<33} {len(all_items):>6}  {grand:>16.1f}")

run()
