"""
Carbon Coefficients Module

Manages carbon emission coefficients for construction materials.
"""

import logging
from typing import Dict, Any, List
import copy
from .emission_coefficients import (
    CONCRETE_MIX_DESIGNS,
    EMISSION_FACTORS,
    DEFAULT_REPLACEMENT_CONFIG,
    DEFAULT_CONCRETE_GRADE,
    PLASTERING_MATERIALS,
    DEFAULT_PLASTERING_CONFIG,
    get_mix_design,
    calculate_cement_split,
    get_emission_factor
)

logger = logging.getLogger(__name__)


# Default structure for coefficients
DEFAULT_COEFFICIENTS = {
    "Concrete": {},  # Will be populated dynamically based on detected grades in BOQ
    "Reinforcement_Steel": {
        "steel_rebar": {
            "value": 1.0,  # Per kg of steel (always 1.0 since we calculate per kg)
            "unit": "kg/kg",
            "emissionFactor": 2.6,  # kg CO₂e/kg of steel - EDITABLE
            "source": "IFC"
        }
    },
    "Steel_Works": {
        "structural_steel": {
            "value": 1.0,  # Per kg of steel (always 1.0 since we calculate per kg)
            "unit": "kg/kg",
            "emissionFactor": 2.6,  # kg CO₂e/kg of steel - EDITABLE
            "source": "IFC"
        }
    },
    "Masonry": {
        "concrete_blocks": {
            "density": {
                "value": 2200,  # kg/m3 - EDITABLE
                "unit": "kg/m3",
                "source": "EDGE"
            },
            "emissionFactor": {
                "value": 0.16,  # kg CO₂e/kg - EDITABLE
                "unit": "kg CO₂e/kg",
                "source": "IFC"
            },
            "default_thickness": 0.1  # meters (100mm) - used when specification not available
        }
    },
    "Plastering": {
        "cement_plastering": {
            "cement": {
                "emissionFactor": 0.82,  # kg CO₂e/kg - EDITABLE
                "unit": "kg CO₂e/kg",
                "source": "IFC"
            },
            "sand": {
                "emissionFactor": 0.005,  # kg CO₂e/kg - EDITABLE
                "unit": "kg CO₂e/kg",
                "source": "IFC"
            },
            "default_thickness_mm": 12,  # mm - EDITABLE
            "default_mix_ratio": "1:6",  # EDITABLE
            "material_data": PLASTERING_MATERIALS  # Reference to lookup table
        }
    },
    "Flooring": {
        "default_rmt_width": 0.1,  # meters - for converting RMT to sqm (EDITABLE)
        "vitrified_tiles": {
            "density": {
                "value": 24,  # kg/m2 - EDITABLE
                "unit": "kg/m2",
                "source": "EDGE"
            },
            "emissionFactor": {
                "value": 0.68,  # kg CO₂e/kg - EDITABLE
                "unit": "kg CO₂e/kg",
                "source": "EDGE"
            }
        },
        "granite": {
            "emissionFactor": {
                "value": 24,  # kg CO₂e/m2 (direct per sqm) - EDITABLE
                "unit": "kg CO₂e/m2",
                "source": "American EPD"
            }
        },
        "marble": {
            "emissionFactor": {
                "value": 0.0,  # kg CO₂e/m2 - USER MUST DEFINE
                "unit": "kg CO₂e/m2",
                "source": "User Defined"
            },
            "needs_input": True
        },
        "cement_tiles": {
            "emissionFactor": {
                "value": 0.0,  # kg CO₂e/m2 - USER MUST DEFINE
                "unit": "kg CO₂e/m2",
                "source": "User Defined"
            },
            "needs_input": True
        },
        "clay_tiles": {
            "emissionFactor": {
                "value": 0.0,  # kg CO₂e/m2 - USER MUST DEFINE
                "unit": "kg CO₂e/m2",
                "source": "User Defined"
            },
            "needs_input": True
        },
        "paver_tiles": {
            "emissionFactor": {
                "value": 0.0,  # kg CO₂e/m2 - USER MUST DEFINE
                "unit": "kg CO₂e/m2",
                "source": "User Defined"
            },
            "needs_input": True
        }
    },
    "Finishing": {}, # Blank for now
    "Other": {}      # Blank for now
}


class CarbonCoefficientsManager:
    """Manages carbon emission coefficients"""

    def __init__(self):
        self.coefficients = copy.deepcopy(DEFAULT_COEFFICIENTS)
        logger.info("🌱 Carbon Coefficients Manager initialized")

    def get_coefficients(self) -> Dict[str, Any]:
        """Get current coefficients"""
        return self.coefficients

    def update_coefficients(self, new_coefficients: Dict[str, Any]) -> bool:
        """
        Update coefficients with user-provided values

        Args:
            new_coefficients: Dictionary with updated coefficient values

        Returns:
            bool: True if update successful, False otherwise
        """
        try:
            self.coefficients = copy.deepcopy(new_coefficients)
            logger.info("✅ Carbon coefficients updated successfully")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to update coefficients: {e}")
            return False

    def initialize_concrete_grades(self, grades: List[str]) -> None:
        """
        Initialize concrete grade coefficients from detected grades in BOQ

        Args:
            grades: List of concrete grades found in the BOQ (e.g., ['M15', 'M20', 'M25'])
        """
        # Ensure we have at least the default grade
        if not grades or len(grades) == 0:
            grades = [DEFAULT_CONCRETE_GRADE]
            logger.info(f"🌱 No grades provided, initializing default: {DEFAULT_CONCRETE_GRADE}")

        for grade in grades:
            if not grade:
                continue

            grade_upper = grade.upper().strip()

            # Skip if already initialized
            if grade_upper in self.coefficients["Concrete"]:
                logger.info(f"🌱 Grade {grade_upper} already initialized, skipping")
                continue

            # Get mix design (will use M25 as default if not found)
            mix_design = get_mix_design(grade_upper)

            if not mix_design:
                logger.warning(f"⚠️ No mix design found for grade {grade_upper}, skipping")
                continue

            # Create grade configuration with cement replacement
            cementitious_total = mix_design["cementitious_material"]

            # Calculate cement split with default 20% replacement
            cement_split = calculate_cement_split(
                cementitious_total,
                DEFAULT_REPLACEMENT_CONFIG["replacement_type"],
                DEFAULT_REPLACEMENT_CONFIG["replacement_percentage"]
            )

            # Build grade coefficients
            grade_coeffs = {
                "replacement_type": DEFAULT_REPLACEMENT_CONFIG["replacement_type"],
                "replacement_percentage": DEFAULT_REPLACEMENT_CONFIG["replacement_percentage"],
                "cementitious_total": cementitious_total,
                "cement": {
                    "value": cement_split["cement"],
                    "unit": "kg/cum",
                    "emissionFactor": get_emission_factor("cement")["value"],
                    "source": get_emission_factor("cement")["source"]
                },
                "fly_ash": {
                    "value": cement_split["fly_ash"],
                    "unit": "kg/cum",
                    "emissionFactor": get_emission_factor("fly_ash")["value"],
                    "source": get_emission_factor("fly_ash")["source"]
                },
                "ggbs": {
                    "value": cement_split["ggbs"],
                    "unit": "kg/cum",
                    "emissionFactor": get_emission_factor("ggbs")["value"],
                    "source": get_emission_factor("ggbs")["source"]
                },
                "m_sand": {
                    "value": mix_design["m_sand"],
                    "unit": "kg/cum",
                    "emissionFactor": get_emission_factor("m_sand")["value"],
                    "source": get_emission_factor("m_sand")["source"]
                },
                "aggregate": {
                    "value": mix_design["aggregate"],
                    "unit": "kg/cum",
                    "emissionFactor": get_emission_factor("aggregate")["value"],
                    "source": get_emission_factor("aggregate")["source"]
                },
                "admixture": {
                    "value": mix_design["admixture"],
                    "unit": "kg/cum",
                    "emissionFactor": get_emission_factor("admixture")["value"],
                    "source": get_emission_factor("admixture")["source"]
                }
            }

            self.coefficients["Concrete"][grade_upper] = grade_coeffs
            logger.info(f"🌱 Initialized coefficients for concrete grade: {grade_upper}")

    def update_concrete_replacement(self, grade: str, replacement_type: str, replacement_percentage: float) -> None:
        """
        Update cement replacement configuration for a specific grade

        Args:
            grade: Concrete grade (e.g., "M25")
            replacement_type: "fly_ash", "ggbs", or "none"
            replacement_percentage: Percentage of replacement (0-100)
        """
        grade_upper = grade.upper().strip()

        if grade_upper not in self.coefficients["Concrete"]:
            logger.warning(f"⚠️ Grade {grade_upper} not initialized")
            return

        grade_coeffs = self.coefficients["Concrete"][grade_upper]
        cementitious_total = grade_coeffs["cementitious_total"]

        # Recalculate cement split
        cement_split = calculate_cement_split(cementitious_total, replacement_type, replacement_percentage)

        # Update values
        grade_coeffs["replacement_type"] = replacement_type
        grade_coeffs["replacement_percentage"] = replacement_percentage
        grade_coeffs["cement"]["value"] = cement_split["cement"]
        grade_coeffs["fly_ash"]["value"] = cement_split["fly_ash"]
        grade_coeffs["ggbs"]["value"] = cement_split["ggbs"]

        logger.info(f"🌱 Updated replacement for {grade_upper}: {replacement_percentage}% {replacement_type}")

    def get_concrete_emission(self, grade: str, quantity: float) -> float:
        """
        Calculate carbon emission for concrete of a specific grade

        Args:
            grade: Concrete grade (e.g., 'M25')
            quantity: Quantity in cubic meters

        Returns:
            float: Carbon emission in kg CO₂e
        """
        if not grade:
            grade = DEFAULT_CONCRETE_GRADE
            logger.info(f"🌱 No grade provided, using default: {DEFAULT_CONCRETE_GRADE}")

        grade_upper = grade.upper().strip()

        # If grade not in coefficients, initialize it with default (M25)
        if grade_upper not in self.coefficients.get("Concrete", {}):
            logger.warning(f"⚠️ Grade {grade_upper} not found, initializing with default mix design")
            self.initialize_concrete_grades([grade_upper])

        # Try again after initialization
        if grade_upper not in self.coefficients.get("Concrete", {}):
            logger.error(f"❌ Failed to initialize grade {grade_upper}, returning 0")
            return 0.0

        grade_coeffs = self.coefficients["Concrete"][grade_upper]
        total_emission = 0.0

        # Calculate emissions for each component
        components = ["cement", "fly_ash", "ggbs", "m_sand", "aggregate", "admixture"]

        for component in components:
            if component in grade_coeffs:
                comp_data = grade_coeffs[component]
                component_emission = quantity * comp_data["value"] * comp_data["emissionFactor"]
                total_emission += component_emission

        logger.info(f"🌱 Calculated {total_emission:.2f} kg CO₂e for {quantity} cum of {grade_upper}")
        return total_emission

