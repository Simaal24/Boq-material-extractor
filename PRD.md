# BOQ App — Product Requirements Document

**Owner:** Simal, Smarter Dharma (SD+)
**Status:** Internal tool, active development
**Last updated:** 2026-06-24

---

## 1. Problem

Embodied + operational carbon assessment for a building today means a consultant
manually opening a Bill of Quantities (BOQ) Excel — often thousands of line items
across multiple sheets, inconsistent headers, free-text material descriptions —
and hand-mapping each line to an emission factor. This is slow, error-prone, and
doesn't scale across SD+'s project pipeline. There's also no easy way to test
"what if" lifecycle scenarios (better grid mix, solar, recycled aggregate, etc.)
once the embodied carbon baseline exists.

## 2. Goal

A web tool that takes a raw construction BOQ Excel file and produces a full
cradle-to-grave (A1–C4) carbon picture of the building, with minimal manual
input, that an SD+ consultant can use to:

1. Get an accurate embodied carbon (A1–A3) baseline from a BOQ in minutes, not days.
2. Fill in the rest of the lifecycle (A4 transport, A5 construction, B6/B7
   operations, B4/B5 replacement, C1–C4 end of life) with sensible defaults that
   can be overridden.
3. Model interventions and scenarios (solar, low-flow fixtures, recycled
   content, etc.) and see the lifecycle impact change live.
4. Swap a generic/default emission factor for a real marketplace product (SD+'s
   own material catalogue) when one exists, to ground the number in something
   purchasable.
5. Export a clean, presentable report and a verification spreadsheet.

## 3. Users

Internal only — SD+ sustainability consultants. Technical enough to read a BOQ
and judge whether a categorization or factor looks wrong, not expected to write
code or understand the pipeline internals.

## 4. Current architecture (as built)

**Backend:** Flask (port 5000), Python 3.13, Gemini 2.5 Flash for extraction, openpyxl for Excel I/O.
**Frontend:** React 18 + TypeScript + Vite (port 5173), Tailwind, React Router v6.

### Pipeline
1. `POST /api/upload` — parse the Excel file, return worksheet list.
2. `POST /api/process` — run the 3-stage extraction pipeline:
   - Stage 1: rule-based header detection (`stage1_detector.py`)
   - Stage 2: Gemini header verification (`stage2_verifier.py`)
   - Stage 3: Gemini line-item extraction with context inheritance (`stage3_extractor.py`)
   - then map each line item into one of **33 material categories** (7 groups:
     civil_structure, masonry_plaster, finishes, envelope, mep, site_external, other)
   - then calculate A1–A3 (`calculators/`: concrete, steel, masonry, plaster,
     flooring, generic) using `coefficients.py` emission factors / mix designs
   - returns a `WorkbenchPayload` (grouped rows + line items + totals)
3. `GET /api/download-verification` — Excel export: one tab per original sheet
   (with AI-added columns highlighted) + a Summary tab.
4. `GET /api/coefficients` / `PUT /api/coefficients` — read/edit emission factors at runtime.
5. `GET /api/marketplace/products` — fetch real product SKUs (with their own
   verified embodied-carbon factors) from SD+'s Strapi product catalogue,
   scored against a BOQ row's material/grade text, for swapping in a
   marketplace-backed factor instead of a generic default.

### Frontend
- **WizardLanding** — entry point.
- **BoqUploadPage** — upload → sheet selection → triggers `/api/process`.
- **LifecycleWorkbench** — the core screen:
  - Rows grouped by the 7 taxonomy groups, expandable to underlying BOQ line items.
  - Per-row carbon breakdown (cement/aggregate/etc.).
  - `MaterialFactorPicker` — lets a consultant search the marketplace catalogue
    and replace a row's default factor with a real product's verified factor
    (with source badges: EPD-verified / EDGE / IFC / Default / Not verified).
  - Lifecycle tabs/components (`A5ConstructionStrip`, `OperationsTab`,
    `EndOfLifeTab`) for entering A5, B6/B7 operational energy & water, and C1–C4
    end-of-life assumptions — each with an Estimated/Measured toggle.
  - `ScenarioPresetSelector` + `InterventionList` — apply named presets
    (Baseline / Best Practice / IGBC Net Zero) or individual interventions
    (VRF HVAC, solar offset, low-flow fixtures, recycled-content end-of-life,
    etc.) and see lifecycle totals recompute client-side (`lib/lifecycleCalc.ts`).
  - Excel download (verification spreadsheet).
- **LcaReport** — stub; intended for the final presentable report (lifecycle
  breakdown chart, by-group chart, stage waterfall).
- **MaterialLibrary** — stub; intended as a browsable factor library /
  custom-material builder.

## 5. Core requirements

### 5.1 BOQ ingestion & extraction
- Accept .xlsx with arbitrary sheet layout, multi-row headers, merged cells.
- Auto-detect which sheets are BOQ data vs. cover/notes sheets.
- Extract line items (description, unit, quantity) even with inconsistent
  column naming, inheriting context (e.g. a grade specified once for a block
  of rows) where the source doesn't repeat it per row.
- Map every line item to exactly one of the 33 taxonomy slugs; flag (not guess)
  when a category can't be determined (`needs_factor`).
- Must survive Gemini token limits and category-name hallucination — current
  known issues: `envelope` (a group name) being returned as a slug, and
  MAX_TOKENS truncation on large batches (see open issues below).

### 5.2 Carbon calculation (A1–A3)
- Calculate per material category using the correct calculator (concrete mix
  design, steel, masonry, plaster, flooring, or generic fallback) and the
  coefficient set in `coefficients.py`.
- Surface a breakdown (e.g. cement/aggregate/water for concrete) per row, not
  just a total.
- Allow manual override of a factor for any row, especially `needs_factor` rows.
- Allow swapping in a marketplace-sourced factor in place of the default,
  unit-converted correctly (t / kg / m² / L) using the same density table used
  for A4 transport, so a per-tonne catalogue figure never gets misapplied to a
  per-m² row.

### 5.3 Full lifecycle (A1–C4)
- A4 (transport): editable, density-aware.
- A5 (construction): benchmark-per-sqm or measured (electricity + diesel) mode.
- B4/B5 (replacement): present in data model (`b4b5_kgco2e`).
- B6/B7 (operations — energy & water): EPI-based estimate or measured annual
  consumption, with grid factor, renewables %, system-mix breakdown,
  occupants/sqm and water-per-person defaults, all overridable.
- C1–C4 (end of life): demolition factor, transport km, processing efficiency,
  per-group waste diversion %, overridable per material group.
- Every stage must be independently editable and persist into the same
  WorkbenchRow the embodied-carbon numbers live in (`setStage()` in
  `WorkbenchContext`).

### 5.4 Scenario modeling
- Named presets (Baseline, Best Practice, IGBC Net Zero) that set sensible
  operations + end-of-life defaults in one click.
- Individual toggleable interventions per lifecycle stage (B6 energy, B7 water,
  end-of-life), each with a stated assumption (e.g. "VRF HVAC — 18% lower HVAC
  energy") and mutual-exclusivity handling where relevant (e.g. grid offset vs.
  100% renewable PPA).
- Recalculation must be instant (client-side) — no round-trip to the backend
  for scenario changes.

### 5.5 Marketplace integration
- Query SD+'s Strapi product catalogue (`backend/engine/marketplace.py`) by
  category/subcategory mapped from the BOQ taxonomy slug.
- Score candidate products against the row's material + grade text
  (token-overlap, no fuzzy matching upstream) and surface a best-match
  suggestion — but never force a low-confidence match.
- Show source/verification badge per product (EPD-verified, EDGE, IFC,
  Default, Not verified) so the consultant can judge reliability before
  swapping a factor in.
- Degrade gracefully (empty list, not an error) if Strapi is unreachable or
  unconfigured.

### 5.6 Reporting & export
- Excel "verification" export: original sheet data + AI-added columns
  (highlighted) + A1A3 results, one tab per source sheet, plus a Summary tab
  sorted by impact with group colour coding.
- LCA Report page: full lifecycle breakdown (by stage, by group), suitable to
  show a client — currently a stub.
- Material Library: browsable factor/material reference, possibly the same
  surface used for adding custom materials not present in any BOQ — currently
  a stub.

## 6. Non-goals (for now)
- Multi-user accounts / auth — single internal user per session.
- Persisting projects server-side across restarts (current caches are
  in-memory and clear on Flask restart — acceptable for now, not a goal to fix
  unless it starts costing real rework).
- Editing the BOQ source file itself — the app is read/analyze/export, not a
  BOQ editor.
- Non-Excel input formats (PDF BOQs, CSV) — out of scope until requested.

## 7. Known issues / open work

| Issue | Where | Status |
|---|---|---|
| `envelope` (group name) hallucinated as a category slug by Gemini | `backend/engine/prompts.py` | Fix identified: render group label distinctly from slug list in the prompt |
| MAX_TOKENS truncation on large batches | `backend/engine/gemini_client.py` | Fix identified: set `thinking_config={"thinking_budget": 0}` |
| `LcaReport.tsx` is a stub | frontend | Needs charts: lifecycle breakdown, by-group, stage waterfall |
| `MaterialLibrary.tsx` is a stub | frontend | Needs browsable list + custom material creation flow |
| Old engine files not yet deleted (`carbon_coefficients.py`, `emission_coefficients.py`, `dynamic_coefficient_manager.py`, `carbon_validation.py`, etc.) | `backend/engine/` | Cleanup once confirmed fully unused |
| In-memory caches cleared on Flask restart | `app.py` (`analysis_cache`, `items_cache`) | Acceptable short-term; no persistence layer yet |

## 8. Success criteria
- A consultant can take a real client BOQ (1000+ line items, multiple sheets)
  from raw Excel to a full A1–C4 lifecycle view with a believable total in
  under 10 minutes of hands-on time.
- Embodied carbon totals for concrete/steel/masonry — the dominant categories
  by mass — are within a defensible margin of a manual calculation.
- Scenario/intervention toggles update totals with no perceptible lag and no
  backend round trip.
- At least one real marketplace-backed factor swap works end-to-end (search →
  pick → row updates → total recalculates) per project, where the catalogue
  has a relevant category.
