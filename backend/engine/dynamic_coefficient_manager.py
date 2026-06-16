"""
Dynamic Coefficient Manager - REFACTORED
==========================================
Manages user-defined coefficients for materials not in the predefined list.

KEY CHANGES:
- Track each BOQ item individually (NO aggregation)
- Each item has its own row in the UI
- User can see exact material, quantity, and specification per item
- Proper tracking of which items need coefficients
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import uuid

logger = logging.getLogger(__name__)

# All BOQ categories from patterns.py
ALL_BOQ_CATEGORIES = [
    "EXCAVATION_EARTHWORK",
    "STRUCTURE_CONCRETE",
    "REINFORCEMENT_STEEL",
    "STEEL_WORKS",
    "FORMWORK_SHUTTERING",
    "MASONRY_WALL",
    "PLASTERING_WORK",
    "FLOORING_TILE",
    "WATERPROOFING_MEMBRANE",
    "PAINTING_FINISHING",
    "JOINERY_DOORS",
    "GLAZING",
    "MEP_ELECTRICAL",
    "MEP_PLUMBING",
    "DEMOLITION",
    "OTHERS"
]

# Mapping from BOQ category to coefficient category
CATEGORY_MAPPING = {
    'EXCAVATION_EARTHWORK': 'Excavation',
    'STRUCTURE_CONCRETE': 'Concrete',
    'REINFORCEMENT_STEEL': 'Reinforcement_Steel',
    'STEEL_WORKS': 'Steel_Works',
    'FORMWORK_SHUTTERING': 'Formwork',
    'MASONRY_WALL': 'Masonry',
    'PLASTERING_WORK': 'Plastering',
    'FLOORING_TILE': 'Flooring',
    'WATERPROOFING_MEMBRANE': 'Waterproofing',
    'PAINTING_FINISHING': 'Painting',
    'JOINERY_DOORS': 'Joinery',
    'GLAZING': 'Glazing',
    'MEP_ELECTRICAL': 'MEP_Electrical',
    'MEP_PLUMBING': 'MEP_Plumbing',
    'DEMOLITION': 'Demolition',
    'OTHERS': 'Others'
}


@dataclass
class UndefinedMaterialItem:
    """Represents a single BOQ item that needs user-defined coefficient"""
    item_id: str  # Unique identifier for this specific BOQ item
    category: str  # BOQ category
    material: str  # Material name
    material_key: str  # Normalized key (lowercase, underscored)
    quantity: float  # Quantity for THIS specific item
    unit: str  # Unit of measurement
    specification: str = ""  # Specification (if available)
    grade: str = ""  # Grade (if available)

    # Emission factor data
    emission_factor: float = 0.0  # User-defined emission factor
    emission_factor_unit: str = ""  # e.g., "kg CO₂e/sqm"
    has_user_input: bool = False
    source: str = "User Defined"

    # Calculation result
    calculated_carbon_kg: float = 0.0


class DynamicCoefficientManager:
    """
    Manages dynamic (user-defined) coefficients for all categories.

    NEW BEHAVIOR:
    - Each BOQ item is tracked individually (NO aggregation)
    - Items are stored by unique item_id
    - UI shows all items separately with their own quantities
    - User can define coefficients at item level or bulk-apply to similar materials
    """

    def __init__(self):
        """Initialize the dynamic coefficient manager"""
        # Track INDIVIDUAL items: {category: {item_id: UndefinedMaterialItem}}
        self.undefined_items: Dict[str, Dict[str, UndefinedMaterialItem]] = {
            cat: {} for cat in ALL_BOQ_CATEGORIES
        }

        # Store material-level default coefficients: {category: {material_key: emission_factor}}
        # This allows users to set a default for "italian_marble" that applies to all instances
        self.material_defaults: Dict[str, Dict[str, float]] = {
            cat: {} for cat in ALL_BOQ_CATEGORIES
        }

        logger.info("🔧 Dynamic Coefficient Manager initialized (individual item tracking)")

    def register_undefined_item(
        self,
        category: str,
        material: str,
        quantity: float,
        unit: str,
        specification: str = "",
        grade: str = "",
        item_id: Optional[str] = None
    ) -> str:
        """
        Register a SINGLE BOQ item that needs user-defined coefficient.

        NO AGGREGATION - each call creates a new entry.

        Args:
            category: BOQ category
            material: Material name
            quantity: Quantity for THIS specific item
            unit: Unit of measurement
            specification: Specification (optional)
            grade: Grade (optional)
            item_id: Optional unique identifier (will generate if not provided)

        Returns:
            str: Unique item_id for this entry
        """
        if category not in self.undefined_items:
            logger.warning(f"Unknown category: {category}, adding dynamically")
            self.undefined_items[category] = {}

        # Generate unique ID if not provided
        if item_id is None:
            item_id = str(uuid.uuid4())

        # Create material key (for grouping similar materials)
        material_key = material.lower().replace(" ", "_").replace("-", "_")

        # Create emission factor unit
        emission_factor_unit = f'kg CO₂e/{unit.lower().strip()}'

        # Check if there's a default emission factor for this material
        default_emission_factor = self.material_defaults.get(category, {}).get(material_key, 0.0)
        has_user_input = default_emission_factor > 0

        # Create the item
        item = UndefinedMaterialItem(
            item_id=item_id,
            category=category,
            material=material,
            material_key=material_key,
            quantity=quantity,
            unit=unit,
            specification=specification,
            grade=grade,
            emission_factor=default_emission_factor,
            emission_factor_unit=emission_factor_unit,
            has_user_input=has_user_input,
            source="User Defined"
        )

        # Calculate carbon if emission factor is set
        if default_emission_factor > 0:
            item.calculated_carbon_kg = quantity * default_emission_factor

        # Store the item
        self.undefined_items[category][item_id] = item

        logger.info(
            f"📝 Registered undefined item: {material} ({quantity} {unit}) "
            f"in category {category} with ID {item_id}"
        )

        return item_id

    def set_item_coefficient(
        self,
        category: str,
        item_id: str,
        emission_factor: float,
        source: str = "User Defined"
    ) -> bool:
        """
        Set emission factor for a SPECIFIC item.

        Args:
            category: BOQ category
            item_id: Unique item identifier
            emission_factor: Emission factor value
            source: Source of the coefficient

        Returns:
            bool: True if successful
        """
        if category not in self.undefined_items:
            logger.error(f"Category {category} not found")
            return False

        if item_id not in self.undefined_items[category]:
            logger.error(f"Item {item_id} not found in {category}")
            return False

        item = self.undefined_items[category][item_id]
        item.emission_factor = emission_factor
        item.has_user_input = True
        item.source = source

        # Recalculate carbon
        item.calculated_carbon_kg = item.quantity * emission_factor

        logger.info(
            f"✅ Set coefficient for item {item_id} ({item.material}): "
            f"{emission_factor} {item.emission_factor_unit}"
        )

        return True

    def set_material_default(
        self,
        category: str,
        material_key: str,
        emission_factor: float,
        apply_to_existing: bool = True
    ) -> int:
        """
        Set a default emission factor for a material type.

        This will apply to all items with this material_key in the category.

        Args:
            category: BOQ category
            material_key: Material key (normalized)
            emission_factor: Emission factor value
            apply_to_existing: If True, update all existing items with this material

        Returns:
            int: Number of items updated
        """
        if category not in self.material_defaults:
            self.material_defaults[category] = {}

        self.material_defaults[category][material_key] = emission_factor

        updated_count = 0

        if apply_to_existing and category in self.undefined_items:
            # Apply to all items with this material_key
            for item in self.undefined_items[category].values():
                if item.material_key == material_key:
                    item.emission_factor = emission_factor
                    item.has_user_input = True
                    item.calculated_carbon_kg = item.quantity * emission_factor
                    updated_count += 1

        logger.info(
            f"✅ Set material default for {material_key} in {category}: "
            f"{emission_factor} (updated {updated_count} items)"
        )

        return updated_count

    def get_category_items(self, category: str) -> Dict[str, Any]:
        """
        Get all undefined items for a specific category.

        Returns frontend-ready data structure showing INDIVIDUAL items.

        Returns:
            dict: {
                'category': str,
                'category_display_name': str,
                'items': [
                    {
                        'item_id': str,
                        'material': str,
                        'material_key': str,
                        'quantity': float,
                        'unit': str,
                        'specification': str,
                        'grade': str,
                        'emission_factor': float,
                        'emission_factor_unit': str,
                        'has_user_input': bool,
                        'calculated_carbon_kg': float,
                        'calculated_carbon_tons': float
                    }
                ],
                'total_items': int,
                'items_needing_input': int,
                'items_with_input': int,
                'grouped_by_material': dict  # For bulk-edit suggestions
            }
        """
        if category not in self.undefined_items:
            return {
                'category': category,
                'category_display_name': self._get_display_name(category),
                'items': [],
                'total_items': 0,
                'items_needing_input': 0,
                'items_with_input': 0,
                'grouped_by_material': {}
            }

        items_list = []
        items_needing_input = 0
        items_with_input = 0

        # Group items by material_key for bulk-edit suggestions
        grouped = {}

        for item in self.undefined_items[category].values():
            item_dict = {
                'item_id': item.item_id,
                'material': item.material,
                'material_key': item.material_key,
                'quantity': item.quantity,
                'unit': item.unit,
                'specification': item.specification,
                'grade': item.grade,
                'emission_factor': item.emission_factor,
                'emission_factor_unit': item.emission_factor_unit,
                'has_user_input': item.has_user_input,
                'calculated_carbon_kg': item.calculated_carbon_kg,
                'calculated_carbon_tons': item.calculated_carbon_kg / 1000,
                'source': item.source
            }

            items_list.append(item_dict)

            if item.has_user_input:
                items_with_input += 1
            else:
                items_needing_input += 1

            # Group by material for bulk-edit UI
            if item.material_key not in grouped:
                grouped[item.material_key] = {
                    'material_name': item.material,
                    'count': 0,
                    'total_quantity': 0,
                    'unit': item.unit,
                    'has_default': item.has_user_input,
                    'default_emission_factor': item.emission_factor if item.has_user_input else 0.0
                }

            grouped[item.material_key]['count'] += 1
            grouped[item.material_key]['total_quantity'] += item.quantity

        return {
            'category': category,
            'category_display_name': self._get_display_name(category),
            'items': items_list,
            'total_items': len(items_list),
            'items_needing_input': items_needing_input,
            'items_with_input': items_with_input,
            'grouped_by_material': grouped
        }

    def get_all_summary(self) -> Dict[str, Any]:
        """
        Get summary of all undefined items across all categories.

        Returns:
            dict: {
                'categories': [...],
                'total_items': int,
                'items_needing_input': int,
                'items_with_input': int
            }
        """
        categories_summary = []
        overall_total = 0
        overall_needing_input = 0
        overall_with_input = 0

        for category in ALL_BOQ_CATEGORIES:
            cat_data = self.get_category_items(category)

            if cat_data['total_items'] > 0:
                categories_summary.append({
                    'category': category,
                    'category_display_name': cat_data['category_display_name'],
                    'total_items': cat_data['total_items'],
                    'items_needing_input': cat_data['items_needing_input'],
                    'items_with_input': cat_data['items_with_input']
                })

                overall_total += cat_data['total_items']
                overall_needing_input += cat_data['items_needing_input']
                overall_with_input += cat_data['items_with_input']

        return {
            'categories': categories_summary,
            'total_items': overall_total,
            'items_needing_input': overall_needing_input,
            'items_with_input': overall_with_input
        }

    def get_item_coefficient(self, category: str, item_id: str) -> Optional[float]:
        """Get emission factor for a specific item"""
        if category in self.undefined_items and item_id in self.undefined_items[category]:
            return self.undefined_items[category][item_id].emission_factor
        return None

    def clear_category(self, category: str) -> None:
        """Clear all items for a category"""
        if category in self.undefined_items:
            self.undefined_items[category] = {}
        if category in self.material_defaults:
            self.material_defaults[category] = {}
        logger.info(f"🗑️ Cleared dynamic items for {category}")

    def clear_all(self) -> None:
        """Clear all items and defaults"""
        self.undefined_items = {cat: {} for cat in ALL_BOQ_CATEGORIES}
        self.material_defaults = {cat: {} for cat in ALL_BOQ_CATEGORIES}
        logger.info("🗑️ Cleared all dynamic items")

    def _get_display_name(self, category: str) -> str:
        """Convert BOQ category code to display name"""
        display_names = {
            'EXCAVATION_EARTHWORK': 'Excavation & Earthwork',
            'STRUCTURE_CONCRETE': 'Structural Concrete',
            'REINFORCEMENT_STEEL': 'Reinforcement Steel',
            'STEEL_WORKS': 'Steel Works',
            'FORMWORK_SHUTTERING': 'Formwork & Shuttering',
            'MASONRY_WALL': 'Masonry Walls',
            'PLASTERING_WORK': 'Plastering Work',
            'FLOORING_TILE': 'Flooring & Tiles',
            'WATERPROOFING_MEMBRANE': 'Waterproofing',
            'PAINTING_FINISHING': 'Painting & Finishing',
            'JOINERY_DOORS': 'Joinery & Doors',
            'GLAZING': 'Glazing',
            'MEP_ELECTRICAL': 'MEP - Electrical',
            'MEP_PLUMBING': 'MEP - Plumbing',
            'DEMOLITION': 'Demolition',
            'OTHERS': 'Others'
        }
        return display_names.get(category, category.replace('_', ' ').title())

    # BACKWARD COMPATIBILITY METHODS (for existing API endpoints)

    def bulk_set_coefficients(
        self,
        category: str,
        coefficients: Dict[str, float]
    ) -> Dict[str, bool]:
        """
        Set multiple coefficients at once.

        This can work in two modes:
        1. If key is item_id → set for specific item
        2. If key is material_key → set as default for all items with that material

        Args:
            category: BOQ category
            coefficients: {item_id_or_material_key: emission_factor, ...}

        Returns:
            dict: {key: success_bool, ...}
        """
        results = {}

        for key, emission_factor in coefficients.items():
            # Try as item_id first
            if key in self.undefined_items.get(category, {}):
                success = self.set_item_coefficient(category, key, emission_factor)
                results[key] = success
            else:
                # Treat as material_key (bulk-apply to all matching items)
                count = self.set_material_default(category, key, emission_factor, apply_to_existing=True)
                results[key] = count > 0

        return results

    def export_to_coefficient_structure(self) -> Dict[str, Any]:
        """
        Export user-defined coefficients to standard coefficient structure.

        Uses material_defaults (not individual items) for export.

        Returns:
            dict: Coefficient structure compatible with CarbonCalculationService
        """
        exported = {}

        for boq_category, defaults in self.material_defaults.items():
            if not defaults:
                continue

            # Map BOQ category to coefficient category
            coeff_category = CATEGORY_MAPPING.get(boq_category, boq_category)

            if coeff_category not in exported:
                exported[coeff_category] = {'custom_materials': {}}
            elif 'custom_materials' not in exported[coeff_category]:
                exported[coeff_category]['custom_materials'] = {}

            # Get a sample item to extract unit information
            sample_item = None
            if boq_category in self.undefined_items:
                for material_key, emission_factor in defaults.items():
                    # Find first item with this material_key
                    for item in self.undefined_items[boq_category].values():
                        if item.material_key == material_key:
                            sample_item = item
                            break
                    if sample_item:
                        exported[coeff_category]['custom_materials'][material_key] = {
                            'material_name': sample_item.material,
                            'emissionFactor': {
                                'value': emission_factor,
                                'unit': sample_item.emission_factor_unit,
                                'source': 'User Defined'
                            },
                            'is_user_defined': True
                        }

        return exported
