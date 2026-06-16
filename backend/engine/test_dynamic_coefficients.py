"""
Test Dynamic Coefficient Creation System
==========================================
Tests the new system that automatically creates coefficient placeholders
for ANY unsupported material/unit combination.
"""

import sys
import os
import logging

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import carbon_validation
from engine import carbon_coefficients
from engine import carbon_calculation_service

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def test_validation_system():
    """Test the validation system with various material/unit combinations"""
    print("\n" + "=" * 100)
    print("DYNAMIC COEFFICIENT VALIDATION TESTS")
    print("=" * 100)

    test_cases = [
        # (category, material, unit, expected_should_calc, description)
        ("STRUCTURE_CONCRETE", "Concrete", "cum", True, "Supported concrete with supported unit"),
        ("STRUCTURE_CONCRETE", "Concrete", "sqm", False, "Supported concrete with UNSUPPORTED unit - placeholder"),
        ("STRUCTURE_CONCRETE", "CSLM", "cum", False, "UNSUPPORTED concrete type with supported unit - placeholder"),
        ("STRUCTURE_CONCRETE", "Foam Concrete", "nos", False, "UNSUPPORTED material + unit - placeholder"),

        ("REINFORCEMENT_STEEL", "Reinforcement Bars", "MT", True, "Supported steel with supported unit"),
        ("REINFORCEMENT_STEEL", "TMT Bars", "MT", False, "UNSUPPORTED steel type - placeholder"),

        ("FLOORING_TILE", "Vitrified Tiles", "sqm", True, "Supported flooring with supported unit"),
        ("FLOORING_TILE", "Granite", "sqm", True, "Supported granite with supported unit"),
        ("FLOORING_TILE", "Marble", "sqm", False, "Marble (predefined but needs input) - uses predefined"),
        ("FLOORING_TILE", "Italian Marble", "sqm", False, "UNSUPPORTED tile type - placeholder"),
        ("FLOORING_TILE", "Porcelain Tiles", "sqm", False, "UNSUPPORTED tile type - placeholder"),
        ("FLOORING_TILE", "Wooden Flooring", "sqm", False, "UNSUPPORTED flooring type - placeholder"),
        ("FLOORING_TILE", "Vinyl Flooring", "sqft", False, "UNSUPPORTED material + unit - placeholder"),

        ("MASONRY_WALL", "Concrete Blocks", "sqm", True, "Supported masonry"),
        ("MASONRY_WALL", "Red Bricks", "sqm", False, "UNSUPPORTED masonry type - placeholder"),
        ("MASONRY_WALL", "Glass Blocks", "nos", False, "UNSUPPORTED material + unit - placeholder"),
    ]

    print("\n")
    for category, material, unit, expected_should_calc, desc in test_cases:
        should_calc, placeholder, reason = carbon_validation.validate_and_prepare_calculation(
            category, material, 100.0, unit
        )

        status = "[PASS]" if should_calc == expected_should_calc else "[FAIL]"
        result_text = "USE PREDEFINED" if should_calc else "CREATE PLACEHOLDER"

        print(f"{status} {desc}")
        print(f"   Category: {category}, Material: {material}, Unit: {unit}")
        print(f"   Result: {result_text}")

        if placeholder:
            print(f"   Placeholder created:")
            print(f"      - Material: {placeholder.get('material_name')}")
            print(f"      - Emission Factor Unit: {placeholder.get('emissionFactor', {}).get('unit')}")
            print(f"      - Calculation: {placeholder.get('calculation_note')}")

        if reason:
            print(f"   Reason: {reason}")
        print()

    print("=" * 100)


def test_coefficient_creation():
    """Test placeholder creation for various materials"""
    print("\n" + "=" * 100)
    print("COEFFICIENT PLACEHOLDER CREATION TESTS")
    print("=" * 100)

    test_materials = [
        ("FLOORING_TILE", "Italian Marble", "sqm"),
        ("FLOORING_TILE", "Porcelain Tiles", "sqm"),
        ("FLOORING_TILE", "Wooden Flooring", "sqft"),
        ("FLOORING_TILE", "Vinyl Flooring", "rmt"),
        ("MASONRY_WALL", "Red Bricks", "nos"),
        ("MASONRY_WALL", "Glass Blocks", "sqm"),
        ("STRUCTURE_CONCRETE", "Foam Concrete", "cum"),
        ("PLASTERING_WORK", "Lime Plastering", "sqm"),
    ]

    print("\n")
    for category, material, unit in test_materials:
        placeholder = carbon_validation.create_coefficient_placeholder(category, material, unit)

        print(f"[*] Placeholder for: {material}")
        print(f"   Category: {category}")
        print(f"   Unit: {unit}")
        print(f"   Emission Factor Unit: {placeholder['emissionFactor']['unit']}")
        print(f"   Calculation: {placeholder['calculation_note']}")
        print(f"   Is User Defined: {placeholder['is_user_defined']}")
        print(f"   Needs Input: {placeholder['needs_input']}")
        print()

    print("=" * 100)


def test_carbon_calculation_integration():
    """Test the complete flow with carbon calculation service"""
    print("\n" + "=" * 100)
    print("CARBON CALCULATION SERVICE INTEGRATION TEST")
    print("=" * 100)

    # Initialize coefficient manager and service
    coeff_manager = carbon_coefficients.CarbonCoefficientsManager()
    coeff_manager.initialize_concrete_grades(['M25'])

    carbon_service = carbon_calculation_service.CarbonCalculationService(coeff_manager.get_coefficients())

    test_items = [
        # Supported materials
        ("STRUCTURE_CONCRETE", "M25 Concrete", 10.0, "cum", "Should calculate normally"),
        ("REINFORCEMENT_STEEL", "Reinforcement Bars", 5.0, "MT", "Should calculate normally"),
        ("FLOORING_TILE", "Vitrified Tiles", 100.0, "sqm", "Should calculate normally"),
        ("FLOORING_TILE", "Granite", 50.0, "sqm", "Should calculate normally"),

        # Unsupported materials - should create placeholders
        ("FLOORING_TILE", "Italian Marble", 75.0, "sqm", "Should create placeholder"),
        ("FLOORING_TILE", "Porcelain Tiles", 60.0, "sqm", "Should create placeholder"),
        ("FLOORING_TILE", "Wooden Flooring", 45.0, "sqm", "Should create placeholder"),
        ("MASONRY_WALL", "Red Bricks", 200.0, "nos", "Should create placeholder"),
    ]

    print("\n")
    for category, material, quantity, unit, description in test_items:
        print(f"\n[TEST] Testing: {description}")
        print(f"   Material: {material}, Quantity: {quantity} {unit}")

        result = carbon_service.calculate_item(
            category=category,
            material=material,
            quantity=quantity,
            unit=unit
        )

        print(f"   Carbon Result: {result.total_carbon_kg:.2f} kg CO2e")
        # Convert metadata to string and replace Unicode characters
        metadata_str = str(result.metadata).replace('\u2082', '2').replace('₂', '2')
        print(f"   Metadata: {metadata_str}")

        if result.metadata.get('needs_coefficient'):
            expected_unit = str(result.metadata.get('expected_unit', '')).replace('\u2082', '2').replace('₂', '2')
            print(f"   [WARNING] USER INPUT REQUIRED: {expected_unit}")

    # Check if placeholders were stored
    print("\n" + "-" * 100)
    print("[CHECK] Checking stored custom materials:")
    coefficients = carbon_service.coefficients

    categories_to_check = ['Flooring', 'Masonry', 'Plastering', 'Concrete']
    for cat in categories_to_check:
        if cat in coefficients and 'custom_materials' in coefficients[cat]:
            custom_mats = coefficients[cat]['custom_materials']
            if custom_mats:
                print(f"\n{cat} - Custom Materials:")
                for key, value in custom_mats.items():
                    print(f"   - {key}: {value.get('emissionFactor', {}).get('unit')}")

    print("\n" + "=" * 100)


def main():
    """Run all tests"""
    print("\n")
    print("=" * 100)
    print(" " * 25 + "DYNAMIC COEFFICIENT SYSTEM - FULL TEST SUITE")
    print("=" * 100)

    try:
        # Test 1: Validation System
        test_validation_system()

        # Test 2: Placeholder Creation
        test_coefficient_creation()

        # Test 3: Integration with Carbon Service
        test_carbon_calculation_integration()

        print("\n" + "=" * 100)
        print("[SUCCESS] ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 100 + "\n")

    except Exception as e:
        print(f"\n[ERROR] TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
