"""
Coefficients — Single Source of Truth

All emission factors and physical properties used by calculators.
No other file in the backend should define emission factors.
All keys use snake_case.
"""

# ── Concrete mix designs (kg per m³) ─────────────────────────────────────────
CONCRETE_MIX_DESIGNS: dict[str, dict] = {
    "M10": {"cement": 220,  "fly_ash": 0,  "ggbs": 0, "sand": 830, "aggregate": 1323, "admixture": 2.2},
    "M15": {"cement": 250,  "fly_ash": 0,  "ggbs": 0, "sand": 800, "aggregate": 1200, "admixture": 2.5},
    "M20": {"cement": 300,  "fly_ash": 0,  "ggbs": 0, "sand": 780, "aggregate": 1150, "admixture": 3.0},
    "M25": {"cement": 330,  "fly_ash": 55, "ggbs": 0, "sand": 760, "aggregate": 1100, "admixture": 3.85},
    "M30": {"cement": 360,  "fly_ash": 60, "ggbs": 0, "sand": 740, "aggregate": 1070, "admixture": 4.2},
    "M35": {"cement": 390,  "fly_ash": 65, "ggbs": 0, "sand": 720, "aggregate": 1050, "admixture": 4.7},
    "M40": {"cement": 420,  "fly_ash": 70, "ggbs": 0, "sand": 700, "aggregate": 1020, "admixture": 5.0},
}
DEFAULT_CONCRETE_GRADE = "M25"

# ── Emission factors (kgCO2e per unit stated) ─────────────────────────────────
# "source": "EDGE/IFC 2017" = pulled directly from the EDGE/IFC 2017 materials
# database (confirmed by hand, 2026-06-25) — these are the only entries with a
# checkable origin. Everything tagged "Unverified" previously carried a
# confident-sounding label ("IFC 2019", "EDGE", "American EPD", "Estimate",
# "Internal") that turned out to trace to no actual document anywhere in this
# project's history — relabelled honestly pending one-by-one verification.
EMISSION_FACTORS: dict[str, dict] = {
    # Concrete constituent materials
    "cement":           {"value": 0.91,  "unit": "kgCO2e/kg",  "source": "EDGE/IFC 2017"},
    "fly_ash":          {"value": 0.64,  "unit": "kgCO2e/kg",  "source": "EDGE/IFC 2017"},
    "ggbs":             {"value": 0.066, "unit": "kgCO2e/kg",  "source": "EDGE/IFC 2017"},
    "sand":             {"value": 0.009, "unit": "kgCO2e/kg",  "source": "EDGE/IFC 2017"},
    "aggregate":        {"value": 0.009, "unit": "kgCO2e/kg",  "source": "EDGE/IFC 2017"},
    "admixture":        {"value": 0.5,   "unit": "kgCO2e/kg",  "source": "Unverified"},
    # Steel
    "steel_rebar":      {"value": 2.6,   "unit": "kgCO2e/kg",  "source": "EDGE/IFC 2017"},
    "structural_steel": {"value": 2.6,   "unit": "kgCO2e/kg",  "source": "Unverified"},
    # Masonry
    "concrete_block":   {"value": 0.16,  "unit": "kgCO2e/kg",  "source": "Unverified"},
    "aac_block":        {"value": 0.43,  "unit": "kgCO2e/kg",  "source": "Unverified"},
    "clay_brick":       {"value": 0.24,  "unit": "kgCO2e/kg",  "source": "Unverified"},
    "flyash_block":     {"value": 0.12,  "unit": "kgCO2e/kg",  "source": "Unverified"},
    # Flooring
    "vitrified_tile":   {"value": 0.68,  "unit": "kgCO2e/kg",  "source": "Unverified"},
    "ceramic_tile":     {"value": 0.60,  "unit": "kgCO2e/kg",  "source": "Unverified"},
    "granite":          {"value": 24.0,  "unit": "kgCO2e/m²",  "source": "Unverified"},
}

# ── Masonry physical properties ───────────────────────────────────────────────
MASONRY_DENSITY: dict[str, float] = {      # kg/m³
    "masonry_block_concrete": 2200,
    "masonry_block_aac":       650,
    "masonry_block_flyash":   1800,
    "masonry_brick":          1920,
}

MASONRY_DEFAULT_THICKNESS: dict[str, float] = {  # metres
    "masonry_brick":           0.23,
    "masonry_block_concrete":  0.20,
    "masonry_block_aac":       0.20,
    "masonry_block_flyash":    0.20,
}

MASONRY_FACTOR_KEY: dict[str, str] = {
    "masonry_brick":           "clay_brick",
    "masonry_block_aac":       "aac_block",
    "masonry_block_concrete":  "concrete_block",
    "masonry_block_flyash":    "flyash_block",
}

# ── Plaster mix table: (thickness_mm, mix_ratio) → kg per m² ─────────────────
PLASTER_MIX_TABLE: dict[tuple, dict] = {
    ("10", "1:4"): {"cement": 3.89,  "sand": 17.28},
    ("10", "1:6"): {"cement": 2.78,  "sand": 22.22},
    ("12", "1:4"): {"cement": 4.67,  "sand": 20.74},
    ("12", "1:6"): {"cement": 3.33,  "sand": 26.67},
    ("15", "1:4"): {"cement": 5.84,  "sand": 25.93},
    ("15", "1:6"): {"cement": 4.17,  "sand": 33.33},
    ("20", "1:4"): {"cement": 7.78,  "sand": 34.57},
    ("20", "1:6"): {"cement": 5.56,  "sand": 44.44},
}
PLASTER_DEFAULT_THICKNESS = "12"
PLASTER_DEFAULT_RATIO = "1:6"

# ── Flooring area density (kg/m²) ─────────────────────────────────────────────
FLOORING_AREA_DENSITY: dict[str, float] = {
    "flooring_vitrified": 24.0,
    "flooring_ceramic":   20.0,
}
