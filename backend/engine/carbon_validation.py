"""
Carbon Calculation Validation Module
=====================================
Defines strict validation rules for carbon calculations:
- Which units are accepted for each category
- Which materials are supported
- How to handle unsupported combinations
"""

import logging
from typing import Dict, Set, Optional, Tuple

logger = logging.getLogger(__name__)


# ============================================================================
# SUPPORTED UNITS PER CATEGORY
# ============================================================================

SUPPORTED_UNITS = {
    "STRUCTURE_CONCRETE": {"cum", "cu.m", "cu m", "cubic m", "cubic meter", "m3", "m³"},
    "REINFORCEMENT_STEEL": {"mt", "m.t", "metric ton", "tonne", "tonnes", "kg", "kilogram"},
    "STEEL_WORKS": {"mt", "m.t", "metric ton", "tonne", "tonnes", "kg", "kilogram"},
    "MASONRY_WALL": {"sqm", "sq.m", "sq m", "square m", "m2", "m²"},
    "PLASTERING_WORK": {"sqm", "sq.m", "sq m", "square m", "m2", "m²"},
    "FLOORING_TILE": {"sqm", "sq.m", "sq m", "square m", "m2", "m²", "rmt", "rm", "running m"},
}


# ============================================================================
# SUPPORTED MATERIALS (FROM STANDARDIZER)
# ============================================================================

SUPPORTED_MATERIALS = {
    "STRUCTURE_CONCRETE": {
        "PCC", "Concrete", "RCC Precast", "Screed Concrete"
    },
    "REINFORCEMENT_STEEL": {
        "Reinforcement Bars", "Reinforcement Steel"
    },
    "STEEL_WORKS": {
        "Structural Steel", "Mild Steel"
    },
    "MASONRY_WALL": {
        "Concrete Blocks", "Flyash Blocks", "Mud Blocks",
        "Porotherm Blocks", "AAC Blocks"
    },
    "PLASTERING_WORK": {
        "Gypsum Plastering", "Cement Plastering"
    },
    "FLOORING_TILE": {
        "Granite", "Vitrified Tiles", "Marble",
        "Cement Tiles", "Clay Tiles", "Paver Tiles",
    },
}


# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def normalize_unit(unit: str) -> str:
    """
    Normalize unit string for comparison.

    Args:
        unit: Raw unit string

    Returns:
        Normalized lowercase unit string
    """
    if not unit:
        return ""
    return unit.lower().strip()


def is_unit_supported(category: str, unit: str) -> bool:
    """
    Check if a unit is supported for a given category.

    Args:
        category: BOQ category (e.g., "STRUCTURE_CONCRETE")
        unit: Unit string (e.g., "cum", "sqm")

    Returns:
        bool: True if unit is supported, False otherwise
    """
    if not category or not unit:
        return False

    # Get supported units for this category
    supported_units = SUPPORTED_UNITS.get(category)
    if not supported_units:
        logger.warning(f"⚠️ No unit validation rules defined for category '{category}'")
        return False

    # Normalize and check
    unit_normalized = normalize_unit(unit)
    is_supported = unit_normalized in supported_units

    if not is_supported:
        logger.warning(
            f"❌ Unit '{unit}' NOT supported for category '{category}'. "
            f"Supported units: {', '.join(sorted(supported_units))}"
        )

    return is_supported


def is_material_supported(category: str, material: str) -> Tuple[bool, Optional[str]]:
    """
    Check if a material is supported for a given category.

    Args:
        category: BOQ category (e.g., "STRUCTURE_CONCRETE")
        material: Material name (e.g., "Concrete", "CSLM")

    Returns:
        Tuple[bool, Optional[str]]:
            - bool: True if material is supported
            - str: Standardized material key if unsupported (for coefficient creation)
    """
    if not category or not material:
        return False, None

    # Get supported materials for this category
    supported_materials = SUPPORTED_MATERIALS.get(category)
    if not supported_materials:
        logger.info(f"⚠️ No material validation rules defined for category '{category}'")
        # Return True for categories without validation rules
        return True, None

    # Check if material is in supported list
    material_clean = material.strip()
    is_supported = material_clean in supported_materials

    if not is_supported:
        # Generate a standardized key for coefficient creation
        material_key = material_clean.lower().replace(" ", "_").replace("-", "_")
        logger.warning(
            f"❌ Material '{material}' NOT supported for category '{category}'. "
            f"Supported materials: {', '.join(sorted(supported_materials))}. "
            f"Creating coefficient placeholder with key: '{material_key}'"
        )
        return False, material_key

    return True, None


def should_calculate_carbon(category: str, material: str, unit: str) -> Tuple[bool, str]:
    """
    Determine if carbon should be calculated for this combination.

    NEW BEHAVIOR: We now accept ANY material and unit combination.
    - Supported materials with supported units → Calculate normally
    - Unsupported materials with supported units → Create placeholder for user input
    - ANY unit (even unsupported) → Create placeholder with that unit

    Args:
        category: BOQ category
        material: Material name
        unit: Unit string

    Returns:
        Tuple[bool, str]:
            - bool: True if should use predefined coefficients, False if needs placeholder
            - str: Reason if using placeholder
    """
    # Check unit support
    unit_supported = is_unit_supported(category, unit)

    # Check material support
    material_supported, unsupported_key = is_material_supported(category, material)

    # If BOTH are supported, use predefined coefficients
    if unit_supported and material_supported:
        return True, ""

    # Otherwise, create placeholder (even for unsupported units)
    if not unit_supported and not material_supported:
        reason = f"Unit '{unit}' and material '{material}' need user-defined coefficient"
        return False, reason
    elif not unit_supported:
        reason = f"Unit '{unit}' needs user-defined coefficient"
        return False, reason
    else:  # not material_supported
        reason = f"Material '{material}' needs user-defined coefficient"
        return False, reason


def get_unsupported_material_key(category: str, material: str, unit: str) -> str:
    """
    Generate a unique key for unsupported materials to create coefficients.

    Args:
        category: BOQ category
        material: Material name
        unit: Unit string

    Returns:
        str: Unique key for coefficient storage
    """
    material_clean = material.strip().lower().replace(" ", "_").replace("-", "_")
    return f"{material_clean}"


# ============================================================================
# COEFFICIENT PLACEHOLDER CREATION
# ============================================================================

def create_coefficient_placeholder(
    category: str,
    material: str,
    unit: str
) -> Dict:
    """
    Create an empty coefficient placeholder for unsupported materials.

    This allows users to manually enter emission factors in the UI.
    The calculation will be: carbon_kg = quantity × user_emission_factor

    Args:
        category: BOQ category
        material: Material name
        unit: Unit string (as extracted from BOQ - could be anything)

    Returns:
        dict: Coefficient structure with empty values
    """
    material_key = get_unsupported_material_key(category, material, unit)

    # Normalize unit for display
    unit_normalized = normalize_unit(unit) if unit else "unit"

    # Create a generic coefficient structure
    # The emission factor will be: kg CO2e / <extracted_unit>
    # Calculation: carbon_kg = quantity x emission_factor
    coefficient = {
        "material_name": material,
        "original_material": material,  # Keep original for reference
        "category": category,
        "emissionFactor": {
            "value": 0.0,  # User must fill this
            "unit": f"kg CO2e/{unit_normalized}",
            "source": "User Defined"
        },
        "calculation_note": f"Carbon (kg CO2e) = Quantity ({unit}) x Emission Factor (kg CO2e/{unit_normalized})",
        "is_user_defined": True,
        "needs_input": True
    }

    logger.info(
        f"Created coefficient placeholder for '{material}' in category '{category}' "
        f"with unit '{unit}' -> Emission factor: kg CO2e/{unit_normalized} (key: '{material_key}')"
    )

    return coefficient


def validate_and_prepare_calculation(
    category: str,
    material: str,
    quantity: float,
    unit: str
) -> Tuple[bool, Optional[Dict], str]:
    """
    Validate inputs and prepare for calculation.

    NEW BEHAVIOR: Always returns success, creates placeholders for unsupported combinations.

    Args:
        category: BOQ category
        material: Material name
        quantity: Quantity value
        unit: Unit string

    Returns:
        Tuple[bool, Optional[Dict], str]:
            - bool: True if should use predefined calc, False if needs user-defined
            - dict: Coefficient placeholder if unsupported, None if using predefined
            - str: Reason message
    """
    should_calc, reason = should_calculate_carbon(category, material, unit)

    if not should_calc:
        # ANY unsupported combination → create placeholder
        placeholder = create_coefficient_placeholder(category, material, unit)
        return False, placeholder, reason

    # All validations passed - use predefined coefficients
    return True, None, ""


# ============================================================================
# TESTING
# ============================================================================

def test_validation():
    """Test validation logic with common scenarios"""
    print("\n" + "=" * 100)
    print("CARBON VALIDATION TESTS")
    print("=" * 100)

    test_cases = [
        # (category, material, unit, should_pass, description)
        ("STRUCTURE_CONCRETE", "Concrete", "cum", True, "Valid concrete with cum"),
        ("STRUCTURE_CONCRETE", "Concrete", "sqm", False, "Concrete with wrong unit"),
        ("STRUCTURE_CONCRETE", "CSLM", "cum", False, "Unsupported concrete material"),
        ("REINFORCEMENT_STEEL", "Reinforcement Bars", "MT", True, "Valid steel with MT"),
        ("REINFORCEMENT_STEEL", "Reinforcement Bars", "Nos", False, "Steel with wrong unit"),
        ("STEEL_WORKS", "Structural Steel", "kg", True, "Valid steel works"),
        ("MASONRY_WALL", "Concrete Blocks", "sqm", True, "Valid masonry"),
        ("MASONRY_WALL", "Concrete Blocks", "cum", False, "Masonry with wrong unit"),
        ("PLASTERING_WORK", "Cement Plastering", "sqm", True, "Valid plastering"),
        ("FLOORING_TILE", "Granite", "sqm", True, "Valid flooring"),
        ("FLOORING_TILE", "Granite", "rmt", True, "Valid flooring with RMT"),
        ("FLOORING_TILE", "Italian Marble", "sqm", False, "Unsupported flooring material"),
    ]

    print("\n")
    for category, material, unit, expected, desc in test_cases:
        should_calc, placeholder, reason = validate_and_prepare_calculation(
            category, material, 100.0, unit
        )

        status = "✅" if should_calc == expected else "❌"
        result_text = "CALCULATE" if should_calc else "SKIP"

        if placeholder:
            result_text += " (PLACEHOLDER CREATED)"

        print(f"{status} {desc}")
        print(f"   Category: {category}, Material: {material}, Unit: {unit}")
        print(f"   Result: {result_text}")
        if reason:
            print(f"   Reason: {reason}")
        print()

    print("=" * 100)


if __name__ == "__main__":
    test_validation()
