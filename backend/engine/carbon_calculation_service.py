"""
Carbon Calculation Service
---------------------------
A scalable, maintainable service for calculating carbon emissions across different material categories.

Design Principles:
- Single Responsibility: Each calculator handles one material type
- Open/Closed: Easy to add new material calculators without modifying existing code
- Dependency Injection: Coefficients managed externally
- Testability: Pure functions with no side effects
- Strict Validation: Only calculate for supported units and materials
"""

from typing import Dict, List, Any, Optional, Protocol
from dataclasses import dataclass
import logging
from .carbon_validation import (
    validate_and_prepare_calculation,
    get_unsupported_material_key
)
from .dynamic_coefficient_manager import DynamicCoefficientManager

logger = logging.getLogger(__name__)


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class MaterialComponent:
    """Represents a single material component with its emission properties."""
    name: str
    quantity_per_unit: float  # kg or units per base unit (cum, sqm, etc.)
    emission_factor: float    # kg CO₂e per kg or unit
    unit: str
    source: str = "User Defined"
    is_editable: bool = True

    def calculate_emission(self, base_quantity: float) -> float:
        """Calculate total emission for this component."""
        return base_quantity * self.quantity_per_unit * self.emission_factor


@dataclass
class CarbonResult:
    """Result of carbon calculation for a single line item."""
    category: str
    material: str
    quantity: float
    unit: str
    total_carbon_kg: float
    breakdown: Dict[str, float]  # Component name -> emission contribution
    metadata: Dict[str, Any]      # Additional info (grade, settings, etc.)


# ============================================================================
# Material Calculator Protocol
# ============================================================================

class MaterialCalculator(Protocol):
    """Protocol defining the interface for material-specific calculators."""

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """Calculate carbon emission for a material."""
        ...


# ============================================================================
# Concrete Calculator
# ============================================================================

class ConcreteCalculator:
    """
    Handles carbon calculation for structural concrete with support for:
    - Multiple grades (M10-M40)
    - Cement replacement (Fly Ash/GGBS)
    - Fully editable mix components
    """

    CATEGORY = "STRUCTURE_CONCRETE"
    BASE_UNIT = "cum"  # cubic meter

    def __init__(self, default_grade: str = "M25"):
        self.default_grade = default_grade

    def _extract_grade(self, material: str, coefficients: Dict[str, Any] = None) -> str:
        """Extract concrete grade from material description."""
        material_upper = material.upper()

        # Common patterns: M25, M-25, M 25, CONCRETE M25, etc.
        import re
        match = re.search(r'M[-\s]?(\d{2})', material_upper)
        if match:
            return f"M{match.group(1)}"

        # Check if M25_DEFAULT exists (for items without grade when M25 is present)
        if coefficients:
            concrete_coeffs = coefficients.get('Concrete', {})
            if 'M25_DEFAULT' in concrete_coeffs:
                logger.warning(f"Could not extract grade from '{material}', using M25_DEFAULT")
                return 'M25_DEFAULT'

        logger.warning(f"Could not extract grade from '{material}', using default: {self.default_grade}")
        return self.default_grade

    def _build_components(
        self,
        grade_data: Dict[str, Any],
        quantity_cum: float
    ) -> tuple[List[MaterialComponent], Dict[str, float]]:
        """
        Build material components and calculate breakdown.

        Returns:
            tuple: (components_list, emission_breakdown)
        """
        components = []
        breakdown = {}

        # Get replacement settings
        replacement_type = grade_data.get('replacement_type', 'fly_ash')
        replacement_pct = grade_data.get('replacement_percentage', 20.0)
        cementitious_total = grade_data.get('cementitious_total', 0)

        # Calculate cement split
        replacement_qty = cementitious_total * (replacement_pct / 100.0)
        cement_qty = cementitious_total - replacement_qty

        # Define all components
        component_configs = [
            ('cement', cement_qty),
            ('fly_ash', replacement_qty if replacement_type == 'fly_ash' else 0),
            ('ggbs', replacement_qty if replacement_type == 'ggbs' else 0),
            ('m_sand', grade_data.get('m_sand', {}).get('value', 0)),
            ('aggregate', grade_data.get('aggregate', {}).get('value', 0)),
            ('admixture', grade_data.get('admixture', {}).get('value', 0))
        ]

        for comp_name, qty_per_cum in component_configs:
            comp_data = grade_data.get(comp_name, {})

            # Skip if zero quantity and not active
            if qty_per_cum <= 0:
                continue

            emission_factor = comp_data.get('emissionFactor', comp_data.get('emission_factor', 0))

            component = MaterialComponent(
                name=comp_name,
                quantity_per_unit=qty_per_cum,
                emission_factor=emission_factor,
                unit=comp_data.get('unit', 'kg'),
                source=comp_data.get('source', 'User Defined'),
                is_editable=True
            )

            components.append(component)

            # Calculate emission contribution
            emission = component.calculate_emission(quantity_cum)
            breakdown[comp_name] = emission

        return components, breakdown

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for concrete.

        Args:
            material: Material description (e.g., "M25 CONCRETE")
            quantity: Quantity in cubic meters
            unit: Unit of measurement (should be 'cum')
            coefficients: Coefficient data structure
            metadata: Optional metadata

        Returns:
            CarbonResult with detailed breakdown
        """
        # Extract grade - check metadata first, then material description
        grade = None
        if metadata and metadata.get('Grade'):
            grade = metadata.get('Grade').upper().strip()
            logger.info(f"Using grade from metadata: {grade}")

        if not grade:
            grade = self._extract_grade(material, coefficients)

        # Get grade data
        concrete_coeffs = coefficients.get('Concrete', {})
        grade_data = concrete_coeffs.get(grade, {})

        if not grade_data:
            logger.error(f"No coefficient data found for grade {grade}")
            return CarbonResult(
                category=self.CATEGORY,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=0.0,
                breakdown={},
                metadata={'error': f'No data for grade {grade}'}
            )

        # Build components and calculate
        components, breakdown = self._build_components(grade_data, quantity)

        # Sum total emissions
        total_carbon = sum(breakdown.values())

        return CarbonResult(
            category=self.CATEGORY,
            material=material,
            quantity=quantity,
            unit=unit,
            total_carbon_kg=total_carbon,
            breakdown=breakdown,
            metadata={
                'grade': grade,
                'replacement_type': grade_data.get('replacement_type'),
                'replacement_percentage': grade_data.get('replacement_percentage'),
                'cementitious_total': grade_data.get('cementitious_total')
            }
        )


# ============================================================================
# Steel Calculator (Reinforcement Steel & Steel Works)
# ============================================================================

class SteelCalculator:
    """
    Handles carbon calculation for reinforcement steel and steel works.

    Supports:
    - MT (Metric Tons): Converts to kg, calculates emission, shows result in tons CO₂e
    - kg: Direct calculation, shows result in tons CO₂e

    Emission Factor: 2.6 kg CO₂e/kg of steel
    """

    CATEGORY = "REINFORCEMENT_STEEL"

    def _convert_to_kg(self, quantity: float, unit: str) -> float:
        """Convert quantity to kg based on unit."""
        unit_upper = unit.upper().strip()

        if unit_upper in ['MT', 'METRIC TON', 'METRIC TONS', 'T']:
            # Convert MT to kg
            return quantity * 1000
        elif unit_upper in ['KG', 'KILOGRAM', 'KILOGRAMS']:
            # Already in kg
            return quantity
        else:
            logger.warning(f"Unknown unit '{unit}' for steel, treating as kg")
            return quantity

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for steel.

        Args:
            material: Material description
            quantity: Quantity in MT or kg
            unit: Unit of measurement ('MT' or 'kg')
            coefficients: Coefficient data structure
            metadata: Optional metadata

        Returns:
            CarbonResult with emission in tons CO₂e
        """
        # Get steel coefficient
        steel_coeffs = coefficients.get('Reinforcement_Steel', {})
        steel_data = steel_coeffs.get('steel_rebar', {})

        emission_factor = steel_data.get('emissionFactor', 2.6)

        # Convert quantity to kg
        quantity_kg = self._convert_to_kg(quantity, unit)

        # Calculate emission in kg CO₂e
        total_carbon_kg = quantity_kg * emission_factor

        # Convert to tons CO₂e for display
        total_carbon_tons = total_carbon_kg / 1000

        logger.info(f"Steel calculation: {quantity} {unit} = {quantity_kg} kg → {total_carbon_kg:.2f} kg CO₂e ({total_carbon_tons:.3f} tons CO₂e)")

        return CarbonResult(
            category=self.CATEGORY,
            material=material,
            quantity=quantity,
            unit=unit,
            total_carbon_kg=total_carbon_kg,
            breakdown={'steel_rebar': total_carbon_kg},
            metadata={
                'emission_factor': emission_factor,
                'quantity_kg': quantity_kg,
                'total_carbon_tons': total_carbon_tons
            }
        )


class SteelWorksCalculator:
    """
    Handles carbon calculation for steel works.

    Supports:
    - MT (Metric Tons): Converts to kg, calculates emission, shows result in tons CO₂e
    - kg: Direct calculation, shows result in tons CO₂e

    Emission Factor: 2.6 kg CO₂e/kg of steel
    """

    CATEGORY = "STEEL_WORKS"

    def _convert_to_kg(self, quantity: float, unit: str) -> float:
        """Convert quantity to kg based on unit."""
        unit_upper = unit.upper().strip()

        if unit_upper in ['MT', 'METRIC TON', 'METRIC TONS', 'T']:
            # Convert MT to kg
            return quantity * 1000
        elif unit_upper in ['KG', 'KILOGRAM', 'KILOGRAMS']:
            # Already in kg
            return quantity
        else:
            logger.warning(f"Unknown unit '{unit}' for steel works, treating as kg")
            return quantity

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for steel works.

        Args:
            material: Material description
            quantity: Quantity in MT or kg
            unit: Unit of measurement ('MT' or 'kg')
            coefficients: Coefficient data structure
            metadata: Optional metadata

        Returns:
            CarbonResult with emission in tons CO₂e
        """
        # Get steel works coefficient
        steel_coeffs = coefficients.get('Steel_Works', {})
        steel_data = steel_coeffs.get('structural_steel', {})

        emission_factor = steel_data.get('emissionFactor', 2.6)

        # Convert quantity to kg
        quantity_kg = self._convert_to_kg(quantity, unit)

        # Calculate emission in kg CO₂e
        total_carbon_kg = quantity_kg * emission_factor

        # Convert to tons CO₂e for display
        total_carbon_tons = total_carbon_kg / 1000

        logger.info(f"Steel works calculation: {quantity} {unit} = {quantity_kg} kg → {total_carbon_kg:.2f} kg CO₂e ({total_carbon_tons:.3f} tons CO₂e)")

        return CarbonResult(
            category=self.CATEGORY,
            material=material,
            quantity=quantity,
            unit=unit,
            total_carbon_kg=total_carbon_kg,
            breakdown={'structural_steel': total_carbon_kg},
            metadata={
                'emission_factor': emission_factor,
                'quantity_kg': quantity_kg,
                'total_carbon_tons': total_carbon_tons
            }
        )


# ============================================================================
# Masonry Calculator
# ============================================================================

class MasonryCalculator:
    """
    Handles carbon calculation for masonry walls (concrete blocks, etc.).

    Process:
    1. Extract thickness from specification (e.g., "200x100x100" → 100mm = 0.1m)
       - Takes smallest dimension from "AxBxC" format
    2. Convert sqm to m3: sqm × thickness = m3
    3. Convert m3 to kg: m3 × density (kg/m3) = kg
    4. Calculate emission: kg × emission_factor = kg CO₂e

    Default thickness: 0.1m (100mm) if not specified
    Default density: 2200 kg/m3 (EDGE)
    Default emission factor: 0.16 kg CO₂e/kg (IFC)
    """

    CATEGORY = "MASONRY_WALL"

    def _extract_thickness_from_specification(self, specification: str, grade: str = "") -> float:
        """
        Extract thickness (smallest dimension) from specification.

        Args:
            specification: Specification string (e.g., "200x100x100")
            grade: Grade string (backup location for dimensions)

        Returns:
            float: Thickness in meters (e.g., 0.1 for 100mm)
        """
        import re

        # Pattern to match dimensions like "200x100x100" or "200X100X100"
        dimension_pattern = r'(\d+)\s*[xX×]\s*(\d+)\s*[xX×]\s*(\d+)'

        # Search in specification first
        spec_text = specification or ""
        match = re.search(dimension_pattern, spec_text)

        # If not found, search in grade
        if not match and grade:
            match = re.search(dimension_pattern, grade)

        if match:
            # Extract all three dimensions
            dim1, dim2, dim3 = int(match.group(1)), int(match.group(2)), int(match.group(3))

            # Get smallest dimension (thickness)
            thickness_mm = min(dim1, dim2, dim3)

            # Convert mm to meters
            thickness_m = thickness_mm / 1000.0

            logger.info(f"📐 Extracted thickness from '{spec_text or grade}': {thickness_mm}mm = {thickness_m}m")
            return thickness_m

        logger.warning(f"⚠️ No thickness found in specification '{spec_text}' or grade '{grade}', using default")
        return None

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for masonry.

        Args:
            material: Material description
            quantity: Quantity in sqm
            unit: Unit of measurement (should be 'sqm')
            coefficients: Coefficient data structure
            metadata: Optional metadata (Specification, Grade)

        Returns:
            CarbonResult with emission data
        """
        # Get masonry coefficients
        masonry_coeffs = coefficients.get('Masonry', {})
        block_data = masonry_coeffs.get('concrete_blocks', {})

        # Get editable parameters
        density = block_data.get('density', {}).get('value', 2200)  # kg/m3
        emission_factor = block_data.get('emissionFactor', {}).get('value', 0.16)  # kg CO₂e/kg
        default_thickness = block_data.get('default_thickness', 0.1)  # meters

        # Extract thickness from specification or grade
        thickness_m = None
        if metadata:
            specification = metadata.get('Specification', '')
            grade = metadata.get('Grade', '')
            thickness_m = self._extract_thickness_from_specification(specification, grade)

        # Use default if extraction failed
        if thickness_m is None:
            thickness_m = default_thickness
            logger.info(f"📐 Using default thickness: {thickness_m}m ({thickness_m * 1000}mm)")

        # Step 1: Convert sqm to m3
        volume_m3 = quantity * thickness_m

        # Step 2: Convert m3 to kg
        weight_kg = volume_m3 * density

        # Step 3: Calculate emission
        total_carbon_kg = weight_kg * emission_factor

        logger.info(
            f"🧱 Masonry calculation: {quantity} sqm × {thickness_m}m = {volume_m3:.3f} m3 "
            f"× {density} kg/m3 = {weight_kg:.2f} kg × {emission_factor} = {total_carbon_kg:.2f} kg CO₂e"
        )

        return CarbonResult(
            category=self.CATEGORY,
            material=material,
            quantity=quantity,
            unit=unit,
            total_carbon_kg=total_carbon_kg,
            breakdown={'concrete_blocks': total_carbon_kg},
            metadata={
                'thickness_m': thickness_m,
                'volume_m3': volume_m3,
                'weight_kg': weight_kg,
                'density': density,
                'emission_factor': emission_factor
            }
        )


# ============================================================================
# Plastering Calculator
# ============================================================================

class PlasteringCalculator:
    """
    Handles carbon calculation for plastering work.

    Process:
    1. Extract thickness (mm) from specification or grade (e.g., "12mm", "15 mm")
    2. Extract mix ratio from grade (e.g., "1:4", "1:6")
    3. Look up material quantities (cement kg/sqm, sand kg/sqm) from lookup table
    4. Convert sqm to kg: Area (sqm) × cement_kg/sqm, Area (sqm) × sand_kg/sqm
    5. Calculate emission: cement_kg × cement_emission_factor + sand_kg × sand_emission_factor

    Default: 12mm thickness, 1:6 mix ratio if not specified
    """

    CATEGORY = "PLASTERING_WORK"

    def _extract_thickness_mm(self, specification: str, grade: str = "") -> int:
        """
        Extract thickness in mm from specification or grade.

        Args:
            specification: Specification string
            grade: Grade string (backup location for thickness)

        Returns:
            int: Thickness in mm (e.g., 12, 15, 20)
        """
        import re

        # Pattern to match thickness like "12mm", "15 mm", "20 MM"
        thickness_pattern = r'(\d+)\s*mm'

        # Search in specification first
        spec_text = (specification or "").lower()
        match = re.search(thickness_pattern, spec_text)

        # If not found, search in grade
        if not match and grade:
            grade_text = grade.lower()
            match = re.search(thickness_pattern, grade_text)

        if match:
            thickness_mm = int(match.group(1))
            logger.info(f"🎨 Extracted thickness from '{spec_text or grade}': {thickness_mm}mm")
            return thickness_mm

        logger.warning(f"⚠️ No thickness found in specification '{spec_text}' or grade '{grade}', using default")
        return None

    def _extract_mix_ratio(self, grade: str, specification: str = "") -> str:
        """
        Extract mix ratio from grade or specification.

        Args:
            grade: Grade string (e.g., "1:4", "1:6", "1 : 6")
            specification: Specification string (backup)

        Returns:
            str: Mix ratio (e.g., "1:4", "1:6")
        """
        import re

        # Pattern to match mix ratio like "1:4", "1 : 6", "1:6"
        ratio_pattern = r'1\s*:\s*([46])'

        # Search in grade first
        grade_text = grade or ""
        match = re.search(ratio_pattern, grade_text)

        # If not found, search in specification
        if not match and specification:
            match = re.search(ratio_pattern, specification)

        if match:
            ratio = f"1:{match.group(1)}"
            logger.info(f"🎨 Extracted mix ratio from '{grade_text or specification}': {ratio}")
            return ratio

        logger.warning(f"⚠️ No mix ratio found in grade '{grade_text}' or specification '{specification}', using default")
        return None

    def _get_material_quantities(
        self,
        thickness_mm: int,
        mix_ratio: str,
        material_data: Dict[str, Any]
    ) -> tuple[float, float]:
        """
        Get cement and sand quantities from lookup table.

        Args:
            thickness_mm: Thickness in mm
            mix_ratio: Mix ratio (e.g., "1:4", "1:6")
            material_data: Lookup table with material data

        Returns:
            tuple: (cement_kg_per_sqm, sand_kg_per_sqm)
        """
        # Build lookup key
        lookup_key = f"{thickness_mm}mm_{mix_ratio}"

        if lookup_key in material_data:
            data = material_data[lookup_key]
            cement_kg = data["cement_kg"]
            sand_kg = data["sand_kg"]
            logger.info(f"🎨 Found material data for {lookup_key}: Cement={cement_kg} kg/sqm, Sand={sand_kg} kg/sqm")
            return cement_kg, sand_kg

        logger.warning(f"⚠️ No material data found for {lookup_key}")
        return 0, 0

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for plastering.

        Args:
            material: Material description
            quantity: Quantity in sqm
            unit: Unit of measurement (should be 'sqm')
            coefficients: Coefficient data structure
            metadata: Optional metadata (Specification, Grade)

        Returns:
            CarbonResult with emission data
        """
        # Get plastering coefficients
        plastering_coeffs = coefficients.get('Plastering', {})
        plaster_data = plastering_coeffs.get('cement_plastering', {})

        # Get editable parameters
        cement_emission_factor = plaster_data.get('cement', {}).get('emissionFactor', 0.82)
        sand_emission_factor = plaster_data.get('sand', {}).get('emissionFactor', 0.005)
        default_thickness_mm = plaster_data.get('default_thickness_mm', 12)
        default_mix_ratio = plaster_data.get('default_mix_ratio', '1:6')
        material_data = plaster_data.get('material_data', {})

        # Extract thickness and mix ratio from metadata
        thickness_mm = None
        mix_ratio = None

        if metadata:
            specification = metadata.get('Specification', '')
            grade = metadata.get('Grade', '')

            thickness_mm = self._extract_thickness_mm(specification, grade)
            mix_ratio = self._extract_mix_ratio(grade, specification)

        # Use defaults if extraction failed
        if thickness_mm is None:
            thickness_mm = default_thickness_mm
            logger.info(f"🎨 Using default thickness: {thickness_mm}mm")

        if mix_ratio is None:
            mix_ratio = default_mix_ratio
            logger.info(f"🎨 Using default mix ratio: {mix_ratio}")

        # Get material quantities
        cement_kg_per_sqm, sand_kg_per_sqm = self._get_material_quantities(
            thickness_mm, mix_ratio, material_data
        )

        if cement_kg_per_sqm == 0 and sand_kg_per_sqm == 0:
            logger.error(f"❌ No material data available for {thickness_mm}mm {mix_ratio}")
            return CarbonResult(
                category=self.CATEGORY,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=0.0,
                breakdown={},
                metadata={'error': f'No material data for {thickness_mm}mm {mix_ratio}'}
            )

        # Calculate total kg
        total_cement_kg = quantity * cement_kg_per_sqm
        total_sand_kg = quantity * sand_kg_per_sqm

        # Calculate emissions
        cement_emission = total_cement_kg * cement_emission_factor
        sand_emission = total_sand_kg * sand_emission_factor
        total_carbon_kg = cement_emission + sand_emission

        logger.info(
            f"🎨 Plastering calculation: {quantity} sqm × ({cement_kg_per_sqm} kg cement + {sand_kg_per_sqm} kg sand) "
            f"= {total_cement_kg:.2f} kg cement + {total_sand_kg:.2f} kg sand → {total_carbon_kg:.2f} kg CO₂e"
        )

        return CarbonResult(
            category=self.CATEGORY,
            material=material,
            quantity=quantity,
            unit=unit,
            total_carbon_kg=total_carbon_kg,
            breakdown={
                'cement': cement_emission,
                'sand': sand_emission
            },
            metadata={
                'thickness_mm': thickness_mm,
                'mix_ratio': mix_ratio,
                'cement_kg': total_cement_kg,
                'sand_kg': total_sand_kg,
                'cement_emission_factor': cement_emission_factor,
                'sand_emission_factor': sand_emission_factor
            }
        )


# ============================================================================
# Flooring Calculator
# ============================================================================

class FlooringCalculator:
    """
    Handles carbon calculation for flooring/tiles.

    Unit Handling:
    - **sqm**: Direct calculation
    - **RMT (Running Meters)**: Convert to sqm using default width (0.1m)
      Formula: RMT × Width (m) = sqm

    Two calculation methods:
    1. **Vitrified Tiles**: sqm → kg → emission
       - Convert sqm to kg: Area (sqm) × Density (kg/m2) = Weight (kg)
       - Calculate emission: Weight (kg) × Emission Factor (kg CO₂e/kg)

    2. **Granite**: Direct emission per sqm
       - Calculate emission: Area (sqm) × Emission Factor (kg CO₂e/m2)
    """

    CATEGORY = "FLOORING_TILE"

    def _convert_to_sqm(self, quantity: float, unit: str, default_width_m: float = 0.1) -> float:
        """
        Convert quantity to sqm based on unit.

        Args:
            quantity: Quantity value
            unit: Unit of measurement
            default_width_m: Default width in meters for RMT conversion

        Returns:
            float: Area in sqm
        """
        unit_upper = unit.upper().strip()

        if unit_upper in ['SQM', 'SQ.M', 'M2', 'SQUARE M', 'SQ M']:
            # Already in sqm
            return quantity
        elif unit_upper in ['RMT', 'RM', 'RUNNING M', 'RUNNING METER', 'R.M']:
            # Convert RMT to sqm
            area_sqm = quantity * default_width_m
            logger.info(f"🏠 Converted {quantity} RMT × {default_width_m}m width = {area_sqm} sqm")
            return area_sqm
        else:
            logger.warning(f"⚠️ Unknown unit '{unit}' for flooring, treating as sqm")
            return quantity

    def _detect_material_type(self, material: str, coefficients: Dict[str, Any]) -> str:
        """
        Detect flooring material type from material string.
        Now checks for predefined materials AND custom user-defined materials.

        Args:
            material: Material description
            coefficients: Coefficient data to check for custom materials

        Returns:
            str: Material key (e.g., 'vitrified_tiles', 'granite', 'marble', 'custom_key')
        """
        material_lower = (material or "").lower()

        # Check predefined material types first
        material_keywords = {
            'vitrified_tiles': ['vitrified', 'vitreous'],
            'granite': ['granite'],
            'marble': ['marble'],
            'cement_tiles': ['cement tile', 'cement flooring'],
            'clay_tiles': ['clay tile', 'terracotta'],
            'paver_tiles': ['paver', 'interlocking']
        }

        for mat_key, keywords in material_keywords.items():
            if any(keyword in material_lower for keyword in keywords):
                logger.info(f"🏠 Detected flooring type: {mat_key}")
                return mat_key

        logger.warning(f"⚠️ Unknown flooring type from '{material}', will use generic calculator")
        return 'unknown'

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for flooring.

        Args:
            material: Material description (e.g., "Vitrified Tiles", "Granite")
            quantity: Quantity in sqm or RMT
            unit: Unit of measurement ('sqm' or 'RMT')
            coefficients: Coefficient data structure
            metadata: Optional metadata

        Returns:
            CarbonResult with emission data
        """
        # Get flooring coefficients
        flooring_coeffs = coefficients.get('Flooring', {})

        # Get default width for RMT conversion
        default_width_m = flooring_coeffs.get('default_rmt_width', 0.1)

        # Convert to sqm if needed
        area_sqm = self._convert_to_sqm(quantity, unit, default_width_m)

        # Detect material type
        material_type = self._detect_material_type(material, coefficients)

        # Handle unknown materials - use generic calculator
        if material_type == 'unknown':
            logger.info(f"🏠 Using generic calculator for unknown flooring material: {material}")
            generic_calc = GenericMaterialCalculator(self.CATEGORY)
            return generic_calc.calculate(material, quantity, unit, coefficients, metadata)

        if material_type == 'vitrified_tiles':
            # Vitrified Tiles: sqm → kg → emission
            vitrified_data = flooring_coeffs.get('vitrified_tiles', {})
            density = vitrified_data.get('density', {}).get('value', 24)  # kg/m2
            emission_factor = vitrified_data.get('emissionFactor', {}).get('value', 0.68)  # kg CO₂e/kg

            # Convert sqm to kg
            weight_kg = area_sqm * density

            # Calculate emission
            total_carbon_kg = weight_kg * emission_factor

            logger.info(
                f"🏠 Vitrified Tiles calculation: {area_sqm:.2f} sqm × {density} kg/m2 = {weight_kg:.2f} kg "
                f"× {emission_factor} = {total_carbon_kg:.2f} kg CO₂e"
            )

            return CarbonResult(
                category=self.CATEGORY,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=total_carbon_kg,
                breakdown={'vitrified_tiles': total_carbon_kg},
                metadata={
                    'material_type': 'vitrified_tiles',
                    'area_sqm': area_sqm,
                    'density': density,
                    'weight_kg': weight_kg,
                    'emission_factor': emission_factor
                }
            )

        elif material_type in ['granite', 'marble', 'cement_tiles', 'clay_tiles', 'paver_tiles']:
            # Direct emission per sqm for these materials
            material_data = flooring_coeffs.get(material_type, {})
            emission_factor = material_data.get('emissionFactor', {}).get('value', 0.0)

            needs_input = emission_factor == 0

            # Direct calculation
            total_carbon_kg = area_sqm * emission_factor

            logger.info(
                f"🏠 {material_type.title()} calculation: {area_sqm:.2f} sqm × {emission_factor} kg CO₂e/m2 = {total_carbon_kg:.2f} kg CO₂e"
            )

            return CarbonResult(
                category=self.CATEGORY,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=total_carbon_kg,
                breakdown={material_type: total_carbon_kg},
                metadata={
                    'material_type': material_type,
                    'area_sqm': area_sqm,
                    'emission_factor': emission_factor,
                    'needs_input': needs_input
                }
            )

        else:
            logger.error(f"❌ Unknown flooring material type: {material_type}")
            return CarbonResult(
                category=self.CATEGORY,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=0.0,
                breakdown={},
                metadata={'error': f'Unknown material type: {material_type}'}
            )


# ============================================================================
# Generic Material Calculator (User-Defined Coefficients)
# ============================================================================

class GenericMaterialCalculator:
    """
    Handles carbon calculation for materials with user-defined emission factors.

    This calculator supports ANY material/unit combination by using a simple formula:
    Carbon (kg CO₂e) = Quantity × Emission Factor

    Where Emission Factor is in units of: kg CO₂e/<extracted_unit>
    """

    def __init__(self, category: str):
        self.category = category

    def _find_coefficient(
        self,
        material: str,
        coefficients: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Find user-defined coefficient for this material.

        Args:
            material: Material name (standardized)
            coefficients: Full coefficient structure

        Returns:
            Coefficient dict if found, None otherwise
        """
        # Normalize material name for lookup
        material_key = material.lower().replace(" ", "_").replace("-", "_")

        # Map all categories
        category_mapping = {
            'FLOORING_TILE': 'Flooring',
            'MASONRY_WALL': 'Masonry',
            'PLASTERING_WORK': 'Plastering',
            'STRUCTURE_CONCRETE': 'Concrete',
            'REINFORCEMENT_STEEL': 'Reinforcement_Steel',
            'STEEL_WORKS': 'Steel_Works',
            'EXCAVATION_EARTHWORK': 'Excavation',
            'FORMWORK_SHUTTERING': 'Formwork',
            'WATERPROOFING_MEMBRANE': 'Waterproofing',
            'PAINTING_FINISHING': 'Painting',
            'JOINERY_DOORS': 'Joinery',
            'GLAZING': 'Glazing',
            'MEP_ELECTRICAL': 'MEP_Electrical',
            'MEP_PLUMBING': 'MEP_Plumbing',
            'DEMOLITION': 'Demolition',
            'OTHERS': 'Others'
        }

        coeff_category = category_mapping.get(self.category, self.category)

        # Look for material in coefficient structure
        if coeff_category in coefficients:
            category_coeffs = coefficients[coeff_category]

            # Check direct material match
            if material_key in category_coeffs:
                logger.debug(f"Found coefficient in {coeff_category} for {material_key}")
                return category_coeffs[material_key]

        logger.debug(f"No coefficient found for {material_key} in {coeff_category}")
        return None

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission using user-defined emission factor.

        Formula: carbon_kg = quantity × emission_factor
        Where emission_factor is in kg CO₂e/<unit>
        """
        # Try to find user-defined coefficient
        coeff_data = self._find_coefficient(material, coefficients)

        if coeff_data:
            # Extract emission factor
            emission_factor = coeff_data.get('emissionFactor', {}).get('value', 0.0)
            source = coeff_data.get('emissionFactor', {}).get('source', 'User Defined')

            if emission_factor > 0:
                # Calculate carbon
                total_carbon = quantity * emission_factor

                logger.info(
                    f"🔧 Generic calculation for '{material}': "
                    f"{quantity} {unit} × {emission_factor} kg CO₂e/{unit} = {total_carbon:.2f} kg CO₂e"
                )

                return CarbonResult(
                    category=self.category,
                    material=material,
                    quantity=quantity,
                    unit=unit,
                    total_carbon_kg=total_carbon,
                    breakdown={material: total_carbon},
                    metadata={
                        'emission_factor': emission_factor,
                        'source': source,
                        'calculation_type': 'user_defined'
                    }
                )

        # No coefficient found or emission factor is 0
        logger.warning(
            f"⚠️ No user-defined coefficient found for '{material}' in {self.category}. "
            f"Carbon emission set to 0. User needs to define coefficient."
        )

        return CarbonResult(
            category=self.category,
            material=material,
            quantity=quantity,
            unit=unit,
            total_carbon_kg=0.0,
            breakdown={},
            metadata={
                'error': 'No user-defined coefficient',
                'needs_coefficient': True,
                'expected_unit': f'kg CO₂e/{unit}'
            }
        )


# ============================================================================
# Carbon Calculation Service
# ============================================================================

class CarbonCalculationService:
    """
    Main service orchestrating carbon calculations across all material types.

    This service:
    - Routes calculations to appropriate material calculators
    - Manages coefficient data
    - Provides unified interface for carbon analysis
    """

    def __init__(self, coefficients: Dict[str, Any], dynamic_manager: Optional[DynamicCoefficientManager] = None):
        """
        Initialize service with coefficient data.

        Args:
            coefficients: Complete coefficient structure
            dynamic_manager: Optional dynamic coefficient manager for tracking undefined materials
        """
        self.coefficients = coefficients
        self.dynamic_manager = dynamic_manager if dynamic_manager else DynamicCoefficientManager()

        # Register material calculators
        self.calculators: Dict[str, MaterialCalculator] = {
            'STRUCTURE_CONCRETE': ConcreteCalculator(),
            'REINFORCEMENT_STEEL': SteelCalculator(),
            'STEEL_WORKS': SteelWorksCalculator(),
            'MASONRY_WALL': MasonryCalculator(),
            'PLASTERING_WORK': PlasteringCalculator(),
            'FLOORING_TILE': FlooringCalculator(),
            # Add more calculators as needed
        }

        # Fallback for unregistered categories
        self.default_calculator = GenericMaterialCalculator('OTHERS')

        logger.info("🌱 Carbon Calculation Service initialized with dynamic coefficient tracking")

    def calculate_item(
        self,
        category: str,
        material: str,
        quantity: float,
        unit: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """
        Calculate carbon emission for a single line item.

        NEW BEHAVIOR: Automatically validates and creates placeholders for unsupported materials.

        Args:
            category: BOQ category
            material: Material description
            quantity: Quantity
            unit: Unit of measurement
            metadata: Optional metadata

        Returns:
            CarbonResult with detailed emission data
        """
        # Validate and check if we need to create placeholder
        should_calc, placeholder, reason = validate_and_prepare_calculation(
            category, material, quantity, unit
        )

        if not should_calc and placeholder:
            # Material needs user-defined coefficient
            # Register INDIVIDUAL item with dynamic manager (NO aggregation)
            specification = metadata.get('Specification', '') if metadata else ''
            grade = metadata.get('Grade', '') if metadata else ''

            self.dynamic_manager.register_undefined_item(
                category=category,
                material=material,
                quantity=quantity,
                unit=unit,
                specification=specification,
                grade=grade
            )

            # Use generic calculator for this material
            logger.info(f"🔧 Using generic calculator for {material} (needs user input)")
            generic_calc = GenericMaterialCalculator(category)
            result = generic_calc.calculate(
                material=material,
                quantity=quantity,
                unit=unit,
                coefficients=self.coefficients,
                metadata=metadata
            )
            return result

        # Get appropriate calculator for supported materials
        calculator = self.calculators.get(category, self.default_calculator)

        # Calculate
        try:
            result = calculator.calculate(
                material=material,
                quantity=quantity,
                unit=unit,
                coefficients=self.coefficients,
                metadata=metadata
            )

            # Check if result has 0 carbon and needs_input flag - register with dynamic manager
            if result.total_carbon_kg == 0 and result.metadata.get('needs_input', False):
                logger.info(f"📝 Material '{material}' calculated to 0, registering with dynamic manager")
                specification = metadata.get('Specification', '') if metadata else ''
                grade = metadata.get('Grade', '') if metadata else ''

                self.dynamic_manager.register_undefined_item(
                    category=category,
                    material=material,
                    quantity=quantity,
                    unit=unit,
                    specification=specification,
                    grade=grade
                )

            return result
        except Exception as e:
            logger.error(f"Error calculating carbon for {category}/{material}: {e}")
            return CarbonResult(
                category=category,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=0.0,
                breakdown={},
                metadata={'error': str(e)}
            )

    def _store_placeholder(self, category: str, material: str, placeholder: Dict[str, Any]) -> None:
        """
        Store a coefficient placeholder in the coefficients structure.

        Args:
            category: BOQ category
            material: Material name
            placeholder: Placeholder coefficient structure
        """
        # Map BOQ category to coefficient category
        category_mapping = {
            'FLOORING_TILE': 'Flooring',
            'MASONRY_WALL': 'Masonry',
            'PLASTERING_WORK': 'Plastering',
            'STRUCTURE_CONCRETE': 'Concrete',
            'REINFORCEMENT_STEEL': 'Reinforcement_Steel',
            'STEEL_WORKS': 'Steel_Works',
            'EXCAVATION_EARTHWORK': 'Excavation',
            'FORMWORK_SHUTTERING': 'Formwork',
            'WATERPROOFING_MEMBRANE': 'Waterproofing',
            'PAINTING_FINISHING': 'Painting',
            'JOINERY_DOORS': 'Joinery',
            'GLAZING': 'Glazing',
            'MEP_ELECTRICAL': 'MEP_Electrical',
            'MEP_PLUMBING': 'MEP_Plumbing',
            'DEMOLITION': 'Demolition',
            'OTHERS': 'Others'
        }

        coeff_category = category_mapping.get(category, category)

        # Ensure category exists
        if coeff_category not in self.coefficients:
            self.coefficients[coeff_category] = {}

        # Ensure custom_materials section exists
        if 'custom_materials' not in self.coefficients[coeff_category]:
            self.coefficients[coeff_category]['custom_materials'] = {}

        # Create material key
        material_key = material.lower().replace(" ", "_").replace("-", "_")

        # Only add if not already present
        if material_key not in self.coefficients[coeff_category]['custom_materials']:
            self.coefficients[coeff_category]['custom_materials'][material_key] = placeholder
            logger.info(f"📝 Stored placeholder for '{material}' in {coeff_category}.custom_materials.{material_key}")
        else:
            logger.debug(f"Placeholder for '{material}' already exists, skipping")

    def _merge_user_coefficient(self, category: str, material_key: str, user_coeff: Dict[str, Any]) -> None:
        """
        Merge user-provided coefficient into main coefficients.

        Args:
            category: BOQ category
            material_key: Material key
            user_coeff: User coefficient data
        """
        category_mapping = {
            'FLOORING_TILE': 'Flooring',
            'MASONRY_WALL': 'Masonry',
            'PLASTERING_WORK': 'Plastering',
            'STRUCTURE_CONCRETE': 'Concrete',
            'REINFORCEMENT_STEEL': 'Reinforcement_Steel',
            'STEEL_WORKS': 'Steel_Works',
            'EXCAVATION_EARTHWORK': 'Excavation',
            'FORMWORK_SHUTTERING': 'Formwork',
            'WATERPROOFING_MEMBRANE': 'Waterproofing',
            'PAINTING_FINISHING': 'Painting',
            'JOINERY_DOORS': 'Joinery',
            'GLAZING': 'Glazing',
            'MEP_ELECTRICAL': 'MEP_Electrical',
            'MEP_PLUMBING': 'MEP_Plumbing',
            'DEMOLITION': 'Demolition',
            'OTHERS': 'Others'
        }

        coeff_category = category_mapping.get(category, category)

        if coeff_category in self.coefficients:
            if 'custom_materials' not in self.coefficients[coeff_category]:
                self.coefficients[coeff_category]['custom_materials'] = {}

            self.coefficients[coeff_category]['custom_materials'][material_key] = user_coeff
            logger.info(f"✅ Merged user coefficient for {material_key} in {coeff_category}")

    def calculate_summary(self, summary_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Calculate carbon emissions for entire summary.

        Args:
            summary_data: List of summary items from BOQ extraction

        Returns:
            List of items with added carbon data
        """
        results = []

        for item in summary_data:
            category = item.get('Category', 'OTHERS')
            material = item.get('Material', '')
            quantity = float(item.get('Quantity', 0))
            unit = item.get('Unit', '')

            # Calculate carbon
            carbon_result = self.calculate_item(
                category=category,
                material=material,
                quantity=quantity,
                unit=unit,
                metadata=item
            )

            # Add carbon data to item
            item_with_carbon = item.copy()
            item_with_carbon['carbon'] = carbon_result.total_carbon_kg
            item_with_carbon['carbon_breakdown'] = carbon_result.breakdown
            item_with_carbon['carbon_metadata'] = carbon_result.metadata

            results.append(item_with_carbon)

        return results

    def update_coefficients(self, new_coefficients: Dict[str, Any]) -> None:
        """Update coefficient data."""
        self.coefficients = new_coefficients

    def get_category_emissions(self, summary_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Get total emissions grouped by category."""
        results = self.calculate_summary(summary_data)

        category_totals = {}
        for item in results:
            category = item.get('Category', 'OTHERS')
            carbon = item.get('carbon', 0)

            if category not in category_totals:
                category_totals[category] = 0

            category_totals[category] += carbon

        return category_totals
