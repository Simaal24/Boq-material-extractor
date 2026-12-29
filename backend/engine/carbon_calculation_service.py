"""
Carbon Calculation Service
---------------------------
A scalable, maintainable service for calculating carbon emissions across different material categories.

Design Principles:
- Single Responsibility: Each calculator handles one material type
- Open/Closed: Easy to add new material calculators without modifying existing code
- Dependency Injection: Coefficients managed externally
- Testability: Pure functions with no side effects
"""

from typing import Dict, List, Any, Optional, Protocol
from dataclasses import dataclass
import logging
import re

from .emission_coefficients import CONCRETE_MIX_DESIGNS, DEFAULT_CONCRETE_GRADE
from .units import convert, parse_quantity

logger = logging.getLogger(__name__)


# Every result carries metadata['status'] and metadata['notes']:
#   calculated  - worked out from the row's own details
#   assumed     - counted, but a default was used (the note says which)
#   not_counted - left out of the total, because guessing could be badly wrong
CALCULATED, ASSUMED, NOT_COUNTED = "calculated", "assumed", "not_counted"


def concrete_grade_key(material: str, grade: str = "") -> Optional[str]:
    """Return a grade such as "M25" or "M7.5" from the grade or material text, or None."""
    for text in (grade, material):
        match = re.search(r"\bM[\s-]*(\d+(?:\.\d+)?)", str(text or "").upper())
        if match:
            return f"M{match.group(1)}"
    return None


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

def _status(notes: List[str]) -> Dict[str, Any]:
    return {'status': ASSUMED if notes else CALCULATED, 'notes': notes}


def _not_counted(category: str, material: str, quantity: float, unit: str, reason: str) -> CarbonResult:
    logger.warning(f"⚠️ Not counted: {category} / {material} ({quantity} {unit}): {reason}")
    return CarbonResult(
        category=category, material=material, quantity=quantity, unit=unit,
        total_carbon_kg=0.0, breakdown={},
        metadata={'status': NOT_COUNTED, 'notes': [reason], 'error': reason}
    )


def _to_base(quantity: float, unit: str, expected: str) -> tuple[float, Optional[str]]:
    """Convert to the base unit of `expected`. Returns (value, problem)."""
    dimension, value = convert(quantity, unit)
    if dimension is None:
        return 0.0, f"Unit {unit!r} is not recognised" if str(unit or '').strip() else "The unit is missing"
    if dimension != expected:
        return 0.0, f"Expected a {expected} unit but found {unit!r}"
    return value, None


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
        volume_cum, problem = _to_base(quantity, unit, 'volume')
        if problem:
            return _not_counted(self.CATEGORY, material, quantity, unit, problem)

        notes = []
        stated_grade = str((metadata or {}).get('Grade') or '').strip()
        grade = concrete_grade_key(material, stated_grade)
        if not grade:
            grade = self._extract_grade(material, coefficients)
            notes.append(f"No M grade found{f' in {stated_grade!r}' if stated_grade else ''}, so {self.default_grade} was used")

        # Get grade data
        concrete_coeffs = coefficients.get('Concrete', {})
        grade_data = concrete_coeffs.get(grade, {})

        if not grade_data:
            logger.error(f"No coefficient data found for grade {grade}")
            return _not_counted(self.CATEGORY, material, quantity, unit, f'No data for grade {grade}')

        # Grades without a mix design start as a copy of the default mix. Say so until
        # someone enters real quantities for that grade.
        default_mix = CONCRETE_MIX_DESIGNS[DEFAULT_CONCRETE_GRADE]
        base_grade = grade.replace('_DEFAULT', '')
        if base_grade not in CONCRETE_MIX_DESIGNS and grade_data.get('cementitious_total') == default_mix['cementitious_material']:
            notes.append(f"No mix design for {base_grade}, so {DEFAULT_CONCRETE_GRADE} was used. Edit the {base_grade} mix to correct it")

        # Build components and calculate
        components, breakdown = self._build_components(grade_data, volume_cum)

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
                'cementitious_total': grade_data.get('cementitious_total'),
                **_status(notes)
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
        quantity_kg, problem = _to_base(quantity, unit, 'mass')
        if problem:
            return _not_counted(self.CATEGORY, material, quantity, unit, problem)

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
                'total_carbon_tons': total_carbon_tons,
                **_status([])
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
        quantity_kg, problem = _to_base(quantity, unit, 'mass')
        if problem:
            return _not_counted(self.CATEGORY, material, quantity, unit, problem)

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
                'total_carbon_tons': total_carbon_tons,
                **_status([])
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

        # A single thickness, e.g. "200 mm" or "230mm thick"
        single = re.search(r'(\d+)\s*mm\b', f"{spec_text} {grade or ''}", re.IGNORECASE)
        if single:
            return int(single.group(1)) / 1000.0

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

        notes = []
        if not re.search(r'concrete|solid', material or '', re.IGNORECASE):
            notes.append(f"Concrete block figures were used for {material or 'this masonry'}")

        # Masonry is measured by area (needs a thickness) or directly by volume
        dimension, base_quantity = convert(quantity, unit)
        if dimension not in ('area', 'volume'):
            _, problem = _to_base(quantity, unit, 'area')
            return _not_counted(self.CATEGORY, material, quantity, unit, problem)

        # Use default if extraction failed
        if dimension == 'area' and thickness_m is None:
            thickness_m = default_thickness
            notes.append(f"No wall thickness found, so {default_thickness * 1000:.0f} mm was used")
            logger.info(f"📐 Using default thickness: {thickness_m}m ({thickness_m * 1000}mm)")

        # Step 1: Get the volume in m3
        volume_m3 = base_quantity * thickness_m if dimension == 'area' else base_quantity

        # Step 2: Convert m3 to kg
        weight_kg = volume_m3 * density

        # Step 3: Calculate emission
        total_carbon_kg = weight_kg * emission_factor

        logger.info(
            f"🧱 Masonry calculation: {quantity} {unit} = {volume_m3:.3f} m3 "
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
                'emission_factor': emission_factor,
                **_status(notes)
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
        ratio_pattern = r'\b1\s*:\s*([46])\b'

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

        # Quantities grow in proportion to thickness, so scale the nearest listed one
        same_mix = [d for d in material_data.values() if d.get("mix_ratio") == mix_ratio and d.get("thickness_mm")]
        if same_mix and thickness_mm > 0:
            nearest = min(same_mix, key=lambda d: abs(d["thickness_mm"] - thickness_mm))
            scale = thickness_mm / nearest["thickness_mm"]
            return nearest["cement_kg"] * scale, nearest["sand_kg"] * scale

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

        area_sqm, problem = _to_base(quantity, unit, 'area')
        if problem:
            return _not_counted(self.CATEGORY, material, quantity, unit, problem)

        notes = []
        if 'gypsum' in (material or '').lower():
            notes.append("Cement plaster figures were used for gypsum plaster")
        if thickness_mm is None:
            notes.append(f"No plaster thickness found, so {default_thickness_mm} mm was used")
        if mix_ratio is None:
            notes.append(f"No 1:4 or 1:6 mix found, so {default_mix_ratio} was used")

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
            return _not_counted(self.CATEGORY, material, quantity, unit,
                                f'No material data for {thickness_mm}mm {mix_ratio}')

        # Calculate total kg
        total_cement_kg = area_sqm * cement_kg_per_sqm
        total_sand_kg = area_sqm * sand_kg_per_sqm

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
                'sand_emission_factor': sand_emission_factor,
                **_status(notes)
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

    def _detect_material_type(self, material: str) -> str:
        """
        Detect flooring material type from material string.

        Args:
            material: Material description

        Returns:
            str: 'vitrified_tiles', 'granite', or 'unknown'
        """
        material_lower = (material or "").lower()

        if any(keyword in material_lower for keyword in ['vitrified', 'vitreous']):
            logger.info(f"🏠 Detected flooring type: Vitrified Tiles")
            return 'vitrified_tiles'
        elif any(keyword in material_lower for keyword in ['granite']):
            logger.info(f"🏠 Detected flooring type: Granite")
            return 'granite'
        else:
            logger.warning(f"⚠️ Unknown flooring type from '{material}', defaulting to vitrified_tiles")
            return 'vitrified_tiles'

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
        notes = []
        dimension, base_quantity = convert(quantity, unit)
        if dimension == 'length':
            area_sqm = base_quantity * default_width_m
            notes.append(f"Measured by length, so a width of {default_width_m * 1000:.0f} mm was used")
        else:
            area_sqm, problem = _to_base(quantity, unit, 'area')
            if problem:
                return _not_counted(self.CATEGORY, material, quantity, unit, problem)

        # Detect material type
        material_type = self._detect_material_type(material)
        if material_type == 'vitrified_tiles' and 'vitri' not in (material or '').lower():
            notes.append(f"Vitrified tile figures were used for {material or 'this flooring'}")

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
                    'emission_factor': emission_factor,
                    **_status(notes)
                }
            )

        elif material_type == 'granite':
            # Granite: Direct emission per sqm
            granite_data = flooring_coeffs.get('granite', {})
            emission_factor = granite_data.get('emissionFactor', {}).get('value', 24)  # kg CO₂e/m2

            # Direct calculation
            total_carbon_kg = area_sqm * emission_factor

            logger.info(
                f"🏠 Granite calculation: {area_sqm:.2f} sqm × {emission_factor} kg CO₂e/m2 = {total_carbon_kg:.2f} kg CO₂e"
            )

            return CarbonResult(
                category=self.CATEGORY,
                material=material,
                quantity=quantity,
                unit=unit,
                total_carbon_kg=total_carbon_kg,
                breakdown={'granite': total_carbon_kg},
                metadata={
                    'material_type': 'granite',
                    'area_sqm': area_sqm,
                    'emission_factor': emission_factor,
                    **_status(notes)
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
# Generic Material Calculator
# ============================================================================

class GenericMaterialCalculator:
    """Marks materials that have no emission factor, instead of showing them as zero carbon."""

    def __init__(self, category: str):
        self.category = category

    def calculate(
        self,
        material: str,
        quantity: float,
        unit: str,
        coefficients: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> CarbonResult:
        """There are no emission factors for these categories yet, so say so."""
        return _not_counted(self.category, material, quantity, unit, "There is no emission factor for this category yet")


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

    def __init__(self, coefficients: Dict[str, Any]):
        """
        Initialize service with coefficient data.

        Args:
            coefficients: Complete coefficient structure
        """
        self.coefficients = coefficients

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

        Args:
            category: BOQ category
            material: Material description
            quantity: Quantity
            unit: Unit of measurement
            metadata: Optional metadata

        Returns:
            CarbonResult with detailed emission data
        """
        # Get appropriate calculator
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
            return result
        except Exception as e:
            logger.error(f"Error calculating carbon for {category}/{material}: {e}")
            return _not_counted(category, material, quantity, unit, str(e))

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
            quantity = parse_quantity(item.get('Quantity')) or 0.0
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
            item_with_carbon['carbon_status'] = carbon_result.metadata['status']
            item_with_carbon['carbon_notes'] = carbon_result.metadata['notes']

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
