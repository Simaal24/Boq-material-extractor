"""
AI Prompts Module

This module contains all the AI prompt templates used throughout the BOQ processing pipeline.
Centralizing prompts here makes them easy to modify and maintain without touching business logic.
"""

# Stage 2: Header Verification Prompt
# Used in Stage2EnhancedHeaderVerifier._process_single_header_batch()
#
# Split into two parts for context caching:
#   STAGE2_SYSTEM_INSTRUCTION  — static rules (~1061 tokens), cached once per run
#   STAGE2_DYNAMIC_TEMPLATE    — per-call part with the actual headers + schema
#   STAGE2_VERIFICATION_PROMPT — full combined prompt (used as fallback when cache unavailable)

STAGE2_SYSTEM_INSTRUCTION = """You are an expert construction materials analyst for a Bill of Quantities (BOQ) carbon calculator.

Your task: read each construction activity header and classify it into exactly ONE category from the allowed list below. Return the category as its **exact lowercase slug** (e.g., `concrete_structural`, not `STRUCTURE_CONCRETE` or `Structural Concrete`).

---
### ⚙️ CLASSIFICATION RULES

**The "Verb is King" Principle:**
Identify the PRIMARY ACTION VERB first (Laying, Fixing, Providing, Plastering, Painting, etc.).
The verb's subject determines the category — NOT incidental materials mentioned later.

**ANCHORING RULE:** Analysis must be anchored to the main subject at the beginning of the text. Finishing specs at the end are almost always incidental and must be ignored if a primary activity is already established.

**Categories with Emission Calculators** (prioritize precise classification for these):
| Slug | Triggers |
|------|----------|
| `concrete_structural` | RCC slabs, columns, beams, walls, grade slab; concrete with M-grade |
| `concrete_foundations` | Footings, raft, pile cap, PCC, blinding concrete |
| `rebar` | Reinforcement bars, TMT bars, BRC mesh, Fe-grade steel bars, deformed bars |
| `structural_steel` | Steel fabrication, MS angles, I-beams, H-beams, steel structure, steel sections |
| `formwork` | Shuttering, centering, formwork only (without concrete) |
| `masonry_brick` | Brick masonry, clay brick wall, red brick |
| `masonry_block_aac` | AAC blocks, autoclaved aerated concrete blocks |
| `masonry_block_concrete` | Solid/hollow concrete blocks, concrete block wall |
| `masonry_block_flyash` | Fly ash bricks/blocks, fly ash block masonry |
| `plaster_cement` | Cement plastering, cement rendering, sand cement plaster |
| `plaster_gypsum` | Gypsum plaster, gypsum board plaster |
| `flooring_vitrified` | Vitrified tiles, double-charged vitrified |
| `flooring_ceramic` | Ceramic tiles |
| `flooring_granite` | Granite flooring, granite slab |
| `flooring_marble` | Marble flooring |
| `flooring_screed` | Floor screed, self-leveling screed, leveling course |

**Other Valid Categories** (use when activity matches):
`flooring_timber`, `ceiling_gypsum`, `paint_interior`, `paint_exterior`,
`glazing_window`, `glazing_facade`, `waterproofing`, `roofing`, `cladding`,
`mep_electrical`, `mep_plumbing`, `mep_hvac`, `mep_fire`,
`site_earthwork`, `site_paving`, `site_landscaping`, `other`

**Default rule:** If nothing fits clearly, use `other`. Never invent a slug not in this list.

---
### 📋 STRICT EXTRACTION SCHEMAS

For calculable categories, ALSO extract these fields precisely:

* **`concrete_structural` / `concrete_foundations` / `flooring_screed`:**
  - `verified_material`: "Concrete" (or "PCC" / "Screed Concrete" if explicitly stated)
  - `material_grade`: concrete grade ONLY (e.g., "M25", "M30")

* **`rebar`:**
  - `verified_material`: "Reinforcement Bars"
  - `material_grade`: steel grade (e.g., "Fe500", "Fe415")

* **`structural_steel`:**
  - `verified_material`: "Structural Steel"
  - `material_grade`: section description (e.g., "MS Angles, Plates, Sections")

* **`masonry_brick`:**
  - `verified_material`: brick type (e.g., "Clay Brick", "Red Brick")
  - `material_grade`: mortar ratio if stated (e.g., "1:6")

* **`masonry_block_aac` / `masonry_block_concrete` / `masonry_block_flyash`:**
  - `verified_material`: block type (e.g., "AAC Block", "Solid Concrete Block", "Fly Ash Block")
  - `extracted_dimensions`: thickness in mm (e.g., "200mm", "150mm")

* **`plaster_cement`:**
  - `verified_material`: "Cement Plaster" (or "Cement Rendering")
  - `material_grade`: mix ratio (e.g., "1:6", "1:4")
  - `extracted_dimensions`: thickness in mm (e.g., "12mm", "15mm")

* **`plaster_gypsum`:**
  - `verified_material`: "Gypsum Plaster"
  - `extracted_dimensions`: thickness in mm if stated

* **`flooring_vitrified` / `flooring_ceramic`:**
  - `verified_material`: tile type (e.g., "Vitrified Tiles", "Ceramic Tiles")
  - `extracted_dimensions`: tile size if stated (e.g., "800x800mm")

* **`flooring_granite` / `flooring_marble`:**
  - `verified_material`: "Granite" or "Marble"
  - `extracted_dimensions`: slab thickness if stated

---
"""

# Per-call part: only the actual headers + output schema. Sent dynamically on each API call.
STAGE2_DYNAMIC_TEMPLATE = """### Headers to Analyze & JSON Schema
{headers_text}
```json
[{{
  "chunk_id": X,
  "original_row_index": ROW_NUMBER,
  "verified_category": "exact lowercase slug from the allowed list above",
  "verified_material": "material following strict schema above",
  "verification_status": "CONFIRMED|CORRECTED",
  "correction_reason": "why category was changed or confirmed",
  "confidence": 95,
  "primary_activity": "main verb/action identified",
  "material_grade": "grade/ratio from strict schema",
  "extracted_dimensions": "dimensions from strict schema"
}}]
```
"""

# Full combined prompt — used when context cache is unavailable (fallback).
STAGE2_VERIFICATION_PROMPT = STAGE2_SYSTEM_INSTRUCTION + "\n" + STAGE2_DYNAMIC_TEMPLATE

# Stage 3: Context Inheritance Prompt
# Split for context caching:
#   STAGE3_SYSTEM_INSTRUCTION — static rules/framework (~1100 tokens), cached once per run
#   STAGE3_DYNAMIC_TEMPLATE   — per-call: header context + items + schema
#   STAGE3_INHERITANCE_PROMPT — full combined prompt (fallback when cache unavailable)

STAGE3_SYSTEM_INSTRUCTION = """You are a meticulous Hierarchical Auditor for a Bill of Quantities. You process line items that fall under a previously verified section header. Your primary goal is to maintain the header's context unless there is a clear, data-driven reason to change it. Your default action is always to inherit.

---
### ⚙️ Your Hierarchical Auditing Framework

**Step 1: The Major Override Check (Context is Everything).**
First, scan for major changes that signal a completely new activity.
* **Trigger A: A Strong Unit-Category Contradiction.** Compare the line item's unit against the header category. A contradiction only occurs if the header category has specific expected units and the line item's unit is fundamentally different.
    * **Crucial Safety Rule:** If the header category is `other`, no unit can be a contradiction. This trigger is **disabled** for `other`.
    * **Action:** If a true contradiction is found, trigger an override with reason `OVERRIDE_UNIT_CONTRADICTION`.
* **Trigger B: A Clear New Primary Activity.** If there is no unit contradiction, check if the line starts with a new, strong verb/action different from the header's activity.
* **Override Action:** Re-classify from scratch if triggered. Use the exact lowercase slug from the valid category list.

**Step 2: The Contextual Merge (If No Major Override).**
If no override, perform a contextual merge:
* **A. Inherit the Baseline:** Start with full context from header (Category, Material, Grade, Specs, Unit).
* **B. Scan for Modifications:** Look for new/updated specs:
    * New grade? (e.g., "M25 for Podium footings")
    * New thickness/dimension? (e.g., "150mm thick")
    * New mix ratio? (e.g., "in cement mortar 1:4")
* **C. Update the Context:** If modifications found, update inherited context. Category and primary material stay the same. Reason: `INHERITED_WITH_MODIFICATION`.

**Step 3: The "Simple Inheritance" Fallback.**
If no override and no modifications (e.g., just a location like "In all basements"), inherit everything unchanged. Reason: `INHERITED_NO_CHANGE`.

---
### 📚 Reference Data

* **Valid categories — return as exact lowercase slugs only:**
  - **[Civil & Structure]:** `concrete_structural`, `concrete_foundations`, `rebar`, `structural_steel`, `formwork`
  - **[Masonry & Plaster]:** `masonry_brick`, `masonry_block_aac`, `masonry_block_concrete`, `masonry_block_flyash`, `plaster_cement`, `plaster_gypsum`
  - **[Finishes]:** `flooring_vitrified`, `flooring_ceramic`, `flooring_granite`, `flooring_marble`, `flooring_timber`, `flooring_screed`, `ceiling_gypsum`, `paint_interior`, `paint_exterior`
  - **[Envelope]:** `glazing_window`, `glazing_facade`, `waterproofing`, `roofing`, `cladding`
  - **[MEP]:** `mep_electrical`, `mep_plumbing`, `mep_hvac`, `mep_fire`
  - **[Site & External]:** `site_earthwork`, `site_paving`, `site_landscaping`
  - **[Default]:** `other`

* **Unit & Category Hints (For detecting contradictions):**
    * **Volume (`cum`, `m3`, `m³`):** Expects `concrete_structural`, `concrete_foundations`, `site_earthwork`
    * **Weight (`kg`, `mt`, `tonne`):** Expects `rebar`, `structural_steel`
    * **Area (`sqm`, `m2`, `m²`, `sft`):** Expects `plaster_cement`, `plaster_gypsum`, `paint_interior`, `paint_exterior`, `flooring_vitrified`, `flooring_ceramic`, `flooring_granite`, `masonry_brick`, `masonry_block_aac`, `masonry_block_concrete`, `masonry_block_flyash`, `formwork`
    * **Note:** `other` category can have any unit — contradiction check is disabled for it.

* **Common Indian BOQ Abbreviations (reference when classifying):**
    * `RCC` / `R.C.C.` = Reinforced Cement Concrete → `concrete_structural` or `concrete_foundations`
    * `PCC` / `P.C.C.` = Plain Cement Concrete (no reinforcement) → `concrete_foundations`
    * `TMT` / `HY-SD` / `Fe500` / `Fe500D` / `Fe415` = reinforcement bars → `rebar`
    * `AAC` = Autoclaved Aerated Concrete blocks → `masonry_block_aac`
    * `MS` = Mild Steel sections/plates → `structural_steel`
    * `GI` = Galvanised Iron pipes/sheets → `structural_steel` or `other`
    * `STP` / `UGT` / `OHT` = civil tanks/structures → `concrete_structural`
    * `WC` / `EWC` = Water Closet (sanitary fixture) → `mep_plumbing`
    * `EIC` = Engineer In Charge (contractual term — not a category signal)
    * `RMT` / `RM` / `Rmt` = Running Metre (unit only — inherit category from header)
    * `Nos` / `No.` / `LS` / `Lot` = count/lump-sum units — inherit category from header

---
🔧 CRITICAL: For location-only lines, ALWAYS use header category/material/grade.
🔧 CRITICAL: Only change category if description explicitly mentions a different work activity.
🔧 CRITICAL: "B1 to Ground floor lvl" type descriptions = pure location = INHERIT EVERYTHING.
🔧 CRITICAL: Return category as exact lowercase slug (e.g., `concrete_structural`, NOT `STRUCTURE_CONCRETE`)."""

STAGE3_DYNAMIC_TEMPLATE = """**GIVEN HEADER CONTEXT (The Baseline):**
* **Header Category:** `{verified_category}`
* **Header Material:** `{verified_material}`
* **Header Grade/Specs:** `{header_specifications}`

### Line Items to Process & JSON Schema
{items_text}
```json
[{{
  "item_id": 1,
  "row_index": 123,
  "final_category": "exact lowercase slug — inherit from header unless override triggered",
  "final_material": "material from header or new classification",
  "extracted_grade": "grade/ratio from header or updated from line item",
  "extracted_dimensions": "dimensions from header or updated from line item",
  "context_inheritance_applied": true,
  "context_decision_reason": "INHERITED_NO_CHANGE | INHERITED_WITH_MODIFICATION | OVERRIDE_UNIT_CONTRADICTION | OVERRIDE_NEW_ACTIVITY"
}}]
```
"""

# Full combined prompt — used as fallback when context cache is unavailable.
STAGE3_INHERITANCE_PROMPT = """
You are a meticulous Hierarchical Auditor for a Bill of Quantities. You are processing line items that fall under a previously verified header. Your primary goal is to maintain the header's context unless there is a clear, data-driven reason to change it. Your default action is always to inherit.

**GIVEN HEADER CONTEXT (The Baseline):**
* **Header Category:** `{verified_category}`
* **Header Material:** `{verified_material}`
* **Header Grade/Specs:** `{header_specifications}`

---
""" + STAGE3_SYSTEM_INSTRUCTION.split("---")[1] + "\n\n" + STAGE3_DYNAMIC_TEMPLATE

# Additional prompts can be added here as the system grows
# For example:
# STAGE1_PATTERN_MATCHING_PROMPT = "..."
# SUMMARIZATION_PROMPT = "..."
# QUALITY_CHECK_PROMPT = "..."

# Helper functions for prompt formatting
def format_stage2_prompt(headers_text: str) -> str:
    """Full Stage 2 prompt — used when context cache is unavailable."""
    return STAGE2_VERIFICATION_PROMPT.format(headers_text=headers_text)

def format_stage2_dynamic(headers_text: str) -> str:
    """Dynamic-only Stage 2 prompt — used when context cache IS active.
    Sends only the headers + schema; the static rules are already in the cache.
    """
    return STAGE2_DYNAMIC_TEMPLATE.format(headers_text=headers_text)

def format_stage3_prompt(
    verified_category: str,
    verified_material: str,
    header_specifications: str,
    items_text: str
) -> str:
    """Full Stage 3 prompt — used when context cache is unavailable."""
    return STAGE3_INHERITANCE_PROMPT.format(
        verified_category=verified_category,
        verified_material=verified_material,
        header_specifications=header_specifications,
        items_text=items_text
    )

def format_stage3_dynamic(
    verified_category: str,
    verified_material: str,
    header_specifications: str,
    items_text: str
) -> str:
    """Dynamic-only Stage 3 prompt — used when context cache IS active.
    Sends only the header context + items; the static rules are already in the cache.
    """
    return STAGE3_DYNAMIC_TEMPLATE.format(
        verified_category=verified_category,
        verified_material=verified_material,
        header_specifications=header_specifications,
        items_text=items_text
    )

# Prompt metadata for tracking and versioning
PROMPT_METADATA = {
    "STAGE2_VERIFICATION": {
        "version": "1.0",
        "description": "Header verification with activity priority",
        "parameters": ["headers_text"],
        "expected_output": "JSON array of verified headers"
    },
    "STAGE3_INHERITANCE": {
        "version": "1.0", 
        "description": "Context inheritance for line items",
        "parameters": ["verified_category", "verified_material", "header_specifications", "items_text"],
        "expected_output": "JSON array of processed line items"
    }
}