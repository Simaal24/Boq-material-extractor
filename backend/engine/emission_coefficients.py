"""
Emission Coefficients Data Module

Contains all emission factors and mix designs for construction materials.
All coefficients are consolidated here for easy management.
"""

import logging

logger = logging.getLogger(__name__)


# ============================================================================
# CONCRETE MIX DESIGNS (M10 to M40)
# ============================================================================
# Standard concrete mix designs (quantities per cubic meter)
CONCRETE_MIX_DESIGNS = {
    "M10": {
        "cementitious_material": 220.0,  # kg/cum
        "m_sand": 830.0,  # kg/cum
        "aggregate": 1323.0,  # kg/cum
        "admixture": 1.32,  # kg/cum
        "water": 143.0  # liters/cum
    },
    "M15": {
        "cementitious_material": 324.0,
        "m_sand": 704.0,
        "aggregate": 1320.0,
        "admixture": 1.0,
        "water": 180.0
    },
    "M20": {
        "cementitious_material": 360.0,
        "m_sand": 693.0,
        "aggregate": 1344.0,
        "admixture": 1.0,
        "water": 180.0
    },
    "M25": {
        "cementitious_material": 365.0,
        "m_sand": 616.0,
        "aggregate": 1155.0,
        "admixture": 1.0,
        "water": 254.0
    },
    "M30": {
        "cementitious_material": 350.0,
        "m_sand": 774.0,
        "aggregate": 1127.0,
        "admixture": 1.93,
        "water": 150.0
    },
    "M35": {
        "cementitious_material": 385.0,
        "m_sand": 720.0,
        "aggregate": 1140.0,
        "admixture": 1.5,
        "water": 165.0
    },
    "M40": {
        "cementitious_material": 410.0,
        "m_sand": 746.0,
        "aggregate": 1104.0,
        "admixture": 1.64,
        "water": 150.0
    }
}

# Default grade to use when grade is not specified or not found
DEFAULT_CONCRETE_GRADE = "M25"


# ============================================================================
# EMISSION FACTORS FOR ALL MATERIALS
# ============================================================================
EMISSION_FACTORS = {
    # Concrete components
    "cement": {
        "value": 0.82,  # kg CO₂e/kg
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    "fly_ash": {
        "value": 0.016,  # kg CO₂e/kg (very low emissions)
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    "ggbs": {
        "value": 0.07,  # kg CO₂e/kg (Ground Granulated Blast-furnace Slag)
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    "m_sand": {
        "value": 0.005,  # kg CO₂e/kg (Manufactured sand)
        "source": "Internal",
        "unit": "kg CO₂e/kg"
    },
    "aggregate": {
        "value": 0.008,  # kg CO₂e/kg
        "source": "Internal",
        "unit": "kg CO₂e/kg"
    },
    "admixture": {
        "value": 0.5,  # kg CO₂e/kg (Chemical admixtures)
        "source": "Estimate",
        "unit": "kg CO₂e/kg"
    },
    "water": {
        "value": 0.0002,  # kg CO₂e/liter (negligible)
        "source": "Standard",
        "unit": "kg CO₂e/liter"
    },
    # Steel components
    "steel_rebar": {
        "value": 2.6,  # kg CO₂e/kg of steel
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    "structural_steel": {
        "value": 2.6,  # kg CO₂e/kg of steel
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    # Masonry components
    "concrete_blocks_density": {
        "value": 2200,  # kg/m3 - Density of concrete blocks
        "source": "EDGE",
        "unit": "kg/m3"
    },
    "concrete_blocks_emission": {
        "value": 0.16,  # kg CO₂e/kg
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    # Plastering components
    "cement_plastering": {
        "value": 0.82,  # kg CO₂e/kg (same as cement)
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    "sand_plastering": {
        "value": 0.005,  # kg CO₂e/kg (manufactured sand)
        "source": "IFC",
        "unit": "kg CO₂e/kg"
    },
    # Flooring components
    "vitrified_tiles_density": {
        "value": 24,  # kg/m2
        "source": "EDGE",
        "unit": "kg/m2"
    },
    "vitrified_tiles_emission": {
        "value": 0.68,  # kg CO₂e/kg
        "source": "EDGE",
        "unit": "kg CO₂e/kg"
    },
    "granite_flooring": {
        "value": 24,  # kg CO₂e/m2 (direct emission per sqm)
        "source": "American EPD",
        "unit": "kg CO₂e/m2"
    }
}


# ============================================================================
# PLASTERING MATERIAL DATA (per sqm)
# ============================================================================
PLASTERING_MATERIALS = {
    "10mm_1:4": {"thickness_mm": 10, "mix_ratio": "1:4", "cement_kg": 3.89, "sand_kg": 17.28},
    "10mm_1:6": {"thickness_mm": 10, "mix_ratio": "1:6", "cement_kg": 2.78, "sand_kg": 18.51},
    "12mm_1:4": {"thickness_mm": 12, "mix_ratio": "1:4", "cement_kg": 4.67, "sand_kg": 20.74},
    "12mm_1:6": {"thickness_mm": 12, "mix_ratio": "1:6", "cement_kg": 3.335, "sand_kg": 22.22},
    "15mm_1:4": {"thickness_mm": 15, "mix_ratio": "1:4", "cement_kg": 5.835, "sand_kg": 25.92},
    "15mm_1:6": {"thickness_mm": 15, "mix_ratio": "1:6", "cement_kg": 4.17, "sand_kg": 27.77},
    "20mm_1:4": {"thickness_mm": 20, "mix_ratio": "1:4", "cement_kg": 7.78, "sand_kg": 34.56},
    "20mm_1:6": {"thickness_mm": 20, "mix_ratio": "1:6", "cement_kg": 5.56, "sand_kg": 37.03}
}

# Default plastering configuration
DEFAULT_PLASTERING_CONFIG = {
    "thickness_mm": 12,
    "mix_ratio": "1:6"
}


# ============================================================================
# DEFAULT CEMENT REPLACEMENT CONFIGURATION
# ============================================================================
DEFAULT_REPLACEMENT_CONFIG = {
    "replacement_type": "fly_ash",  # "fly_ash", "ggbs", or "none"
    "replacement_percentage": 20.0  # 20% by default
}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_mix_design(grade: str) -> dict:
    """
    Get mix design for a specific concrete grade.
    Returns M25 (default) if grade not found.

    Args:
        grade: Concrete grade (e.g., "M25")

    Returns:
        dict: Mix design with component quantities
    """
    if not grade:
        grade = DEFAULT_CONCRETE_GRADE
        logger.info(f"🌱 No grade specified, using default: {DEFAULT_CONCRETE_GRADE}")

    grade_upper = grade.upper().strip()

    if grade_upper not in CONCRETE_MIX_DESIGNS:
        logger.warning(f"⚠️ Grade {grade_upper} not found, using default: {DEFAULT_CONCRETE_GRADE}")
        grade_upper = DEFAULT_CONCRETE_GRADE

    return CONCRETE_MIX_DESIGNS[grade_upper]


def calculate_cement_split(cementitious_total: float, replacement_type: str, replacement_percentage: float) -> dict:
    """
    Calculate cement and replacement material quantities

    Args:
        cementitious_total: Total cementitious material (kg/cum)
        replacement_type: "fly_ash", "ggbs", or "none"
        replacement_percentage: Percentage of replacement (0-100)

    Returns:
        dict: {"cement": float, "fly_ash": float, "ggbs": float}
    """
    if replacement_type == "none" or replacement_percentage <= 0:
        return {
            "cement": cementitious_total,
            "fly_ash": 0.0,
            "ggbs": 0.0
        }

    replacement_qty = cementitious_total * (replacement_percentage / 100.0)
    cement_qty = cementitious_total - replacement_qty

    result = {
        "cement": cement_qty,
        "fly_ash": 0.0,
        "ggbs": 0.0
    }

    if replacement_type == "fly_ash":
        result["fly_ash"] = replacement_qty
    elif replacement_type == "ggbs":
        result["ggbs"] = replacement_qty

    return result


def get_emission_factor(component: str) -> dict:
    """
    Get emission factor for a component

    Args:
        component: Component name (e.g., "cement", "fly_ash")

    Returns:
        dict: Emission factor data
    """
    return EMISSION_FACTORS.get(component.lower(), {
        "value": 0.0,
        "source": "Unknown",
        "unit": "kg CO₂e/kg"
    })
