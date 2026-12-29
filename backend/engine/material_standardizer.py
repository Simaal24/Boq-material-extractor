"""
Material Standardization Module

This module standardizes AI-extracted BOQ data (material, grade, specifications)
into canonical formats for carbon footprint analysis. It uses fuzzy matching and
rule-based normalization to ensure consistency.
"""

import re
import logging
from typing import Dict, Optional, Tuple
from difflib import SequenceMatcher

from .units import canonical_unit as find_canonical_unit

logger = logging.getLogger(__name__)


class MaterialStandardizer:
    """
    Standardizes material names, grades, and specifications from AI extraction results
    into canonical formats for carbon analysis.
    """

    def __init__(self):
        """Initialize the standardizer with material rules"""
        logger.info("🔧 Material Standardizer initialized")

        # Unit standardization patterns (case-insensitive)
        self.unit_patterns = {
            "sqm": [
                r'\bsq\s*\.?\s*m\b',
                r'\bsquare\s+m',
                r'\bsqm\b',
                r'\bsqmt\b',
                r'\bsq\s*mt\b',
                r'\bm2\b',
                r'\bm\^2\b'
            ],
            "cum": [
                r'\bc\s*\.?\s*m\b',
                r'\bcubic\s+m',
                r'\bcum\b',
                r'\bcmt\b',
                r'\bcubic\s+meter',
                r'\bm3\b',
                r'\bm\^3\b'
            ],
            "Nos": [
                r'\bno\b',
                r'\bno\s*\.?\s*s?\b',
                r'\bnos\b',
                r'\bnumber',
                r'\bqty\b',
                r'\bquantity\b'
            ],
            "MT": [
                r'\bm\s*\.?\s*t\b',
                r'\bmt\b',
                r'\bmetric\s+ton',
                r'\btonne',
                r'\btonnes\b'
            ],
            "kg": [
                r'\bkg\b',
                r'\bkilo',
                r'\bkilogram'
            ],
            "m": [
                r'\bmtr\b',
                r'\bmeter',
                r'\bmetre'
            ],
            "Rmt": [
                r'\brmt\b',
                r'\brunning\s+m',
                r'\brun\s+m'
            ]
        }

        # Concrete material patterns and their canonical forms (ORDER MATTERS - check specific first!)
        self.concrete_patterns = {
            "PCC": {
                "patterns": [
                    r'\bpcc\b',
                    r'\bplain\s+cement\s+concrete\b',
                    r'\bplain\s+concrete\b'
                ],
                "canonical": "PCC"
            },
            "RCC Precast": {
                "patterns": [
                    r'\brcc\s+precast\b',
                    r'\bprecast\s+rcc\b',
                    r'\bprecast\s+concrete\b',
                    r'\bpre-cast\b'
                ],
                "canonical": "RCC Precast"
            },
            "Screed Concrete": {
                "patterns": [
                    r'\bscreed\s+concrete\b',
                    r'\bscreed\b.*\bconcrete\b',
                    r'\bconcrete\s+screed\b'
                ],
                "canonical": "Screed Concrete"
            },
            "Concrete": {
                "patterns": [
                    r'\bconcrete\b',
                    r'\brcc\b',
                    r'\breinforced\s+cement\s+concrete\b',
                    r'\bcement\s+concrete\b'
                ],
                "canonical": "Concrete"
            }
        }

        # Masonry material patterns and their canonical forms
        self.masonry_patterns = {
            "Concrete Blocks": {
                "patterns": [
                    r'\bconcrete\s+block',
                    r'\bcement\s+block',
                    r'\bsolid\s+block'
                ],
                "canonical": "Concrete Blocks"
            },
            "Flyash Blocks": {
                "patterns": [
                    r'\bfly\s*ash\s+block',
                    r'\bflyash\s+block'
                ],
                "canonical": "Flyash Blocks"
            },
            "Mud Blocks": {
                "patterns": [
                    r'\bmud\s+block',
                    r'\bcompressed\s+earth\s+block',
                    r'\bceb\b'
                ],
                "canonical": "Mud Blocks"
            },
            "Porotherm Blocks": {
                "patterns": [
                    r'\bporotherm\s+block',
                    r'\bclay\s+block',
                    r'\bterracotta\s+block'
                ],
                "canonical": "Porotherm Blocks"
            },
            "AAC Blocks": {
                "patterns": [
                    r'\baac\s+block',
                    r'\bautoclaved\s+aerated\s+concrete',
                    r'\baerated\s+concrete\s+block'
                ],
                "canonical": "AAC Blocks"
            }
        }

        # Plastering material patterns
        self.plastering_patterns = {
            "Gypsum Plastering": {
                "patterns": [r'\bgypsum\s+plaster', r'\bgypsum'],
                "canonical": "Gypsum Plastering"
            },
            "Cement Plastering": {
                "patterns": [r'\bcement\s+plaster', r'\bcement\s+rendering'],
                "canonical": "Cement Plastering"
            }
        }

        # Flooring/Tile material patterns
        self.flooring_patterns = {
            "Granite": {
                "patterns": [r'\bgranite'],
                "canonical": "Granite"
            },
            "Vitrified Tiles": {
                "patterns": [r'\bvitrified\s+tile', r'\bvitrified'],
                "canonical": "Vitrified Tiles"
            },
            "Marble": {
                "patterns": [r'\bmarble'],
                "canonical": "Marble"
            },
            "Cement Tiles": {
                "patterns": [r'\bcement\s+tile', r'\bconcrete\s+tile'],
                "canonical": "Cement Tiles"
            },
            "Clay Tiles": {
                "patterns": [r'\bclay\s+tile', r'\bterracotta\s+tile'],
                "canonical": "Clay Tiles"
            },
            "Paver Tiles": {
                "patterns": [r'\bpaver\s+tile', r'\bpaver', r'\bpaving\s+tile'],
                "canonical": "Paver Tiles"
            }
        }

        # Painting material patterns
        self.painting_patterns = {
            "Acrylic Emulsion Paint": {
                "patterns": [r'\bacrylic\s+emulsion'],
                "canonical": "Acrylic Emulsion Paint"
            },
            "Emulsion Paint": {
                "patterns": [r'\bemulsion\s+paint', r'\bemulsion'],
                "canonical": "Emulsion Paint"
            },
            "Distemper": {
                "patterns": [r'\bdistemper'],
                "canonical": "Distemper"
            },
            "Cement Based Paint": {
                "patterns": [r'\bcement\s+based\s+paint', r'\bcement\s+paint'],
                "canonical": "Cement Based Paint"
            },
            "Primer": {
                "patterns": [r'\bprimer'],
                "canonical": "Primer"
            },
            "Enamel Paint": {
                "patterns": [r'\benamel\s+paint', r'\benamel'],
                "canonical": "Enamel Paint"
            }
        }

        # Grade extraction patterns
        self.grade_patterns = {
            "concrete": r'[Mm]\s*-?\s*(\d+(?:\.\d+)?)',  # Matches M20, M-20, m20, M 20, etc.
            "steel": r'[Ff][Ee]\s*-?\s*(\d+)',  # Matches Fe415, FE-415, etc.
            "mortar": r'(\d+)\s*(?:cement|Cement)?\s*:\s*(\d+(?:\s*[:\-]\s*\d+)?)',  # Matches 1:4, 1:2:4, 1 Cement : 6 M-sand, etc.
            "coating": r'(\d+)\s*coat'  # Matches 1 coat, 2 coat, etc.
        }

        # Dimension/Thickness extraction patterns
        self.dimension_pattern = r'(\d+)\s*[xX×]\s*(\d+)\s*[xX×]\s*(\d+)'  # 400x200x200 mm
        self.thickness_pattern = r'(\d+)\s*mm'  # Matches 15mm, 20 mm, etc.

        # Invalid grade indicators
        self.invalid_grade_patterns = [
            r'no\s+specific',
            r'not\s+specified',
            r'n/?a',
            r'none',
            r'nil',
            r'tbd',
            r'to\s+be\s+decided',
            r'as\s+per'
        ]

    def standardize_concrete_material(self, material: str) -> str:
        """
        Standardize concrete material names to canonical forms.

        Args:
            material: Raw material name from AI extraction

        Returns:
            Canonical material name (PCC, RCC Precast, Screed Concrete, or Concrete)
        """
        if not material or not isinstance(material, str):
            return "Concrete"

        material_lower = material.lower().strip()

        # Check for PCC first (highest priority)
        for pattern in self.concrete_patterns["PCC"]["patterns"]:
            if re.search(pattern, material_lower):
                logger.debug(f"🔧 Standardized '{material}' → 'PCC'")
                return "PCC"

        # Check for RCC Precast (second priority - must come before general RCC)
        for pattern in self.concrete_patterns["RCC Precast"]["patterns"]:
            if re.search(pattern, material_lower):
                logger.debug(f"🔧 Standardized '{material}' → 'RCC Precast'")
                return "RCC Precast"

        # Check for Screed Concrete (third priority)
        for pattern in self.concrete_patterns["Screed Concrete"]["patterns"]:
            if re.search(pattern, material_lower):
                logger.debug(f"🔧 Standardized '{material}' → 'Screed Concrete'")
                return "Screed Concrete"

        # Check for general Concrete (fourth priority)
        for pattern in self.concrete_patterns["Concrete"]["patterns"]:
            if re.search(pattern, material_lower):
                logger.debug(f"🔧 Standardized '{material}' → 'Concrete'")
                return "Concrete"

        # If no concrete pattern matches, return original
        logger.warning(f"⚠️ No concrete pattern matched for '{material}', returning as-is")
        return material

    def standardize_masonry_material(self, material: str) -> str:
        """
        Standardize masonry material names to canonical forms.

        Args:
            material: Raw material name from AI extraction

        Returns:
            Canonical material name (defaults to "Concrete Blocks")
        """
        if not material or not isinstance(material, str):
            return "Concrete Blocks"

        material_lower = material.lower().strip()

        # Check each masonry type (order doesn't matter much here)
        for masonry_type, config in self.masonry_patterns.items():
            for pattern in config["patterns"]:
                if re.search(pattern, material_lower):
                    logger.debug(f"🔧 Standardized masonry: '{material}' → '{config['canonical']}'")
                    return config["canonical"]

        # Default to Concrete Blocks if no match
        logger.debug(f"🔧 No masonry match for '{material}', defaulting to 'Concrete Blocks'")
        return "Concrete Blocks"

    def extract_mortar_ratio(self, grade: str) -> str:
        """
        Extract and normalize mortar ratio from grade string.

        Args:
            grade: Raw grade/specification string

        Returns:
            Normalized ratio (e.g., "1:6", "1:2:4") or empty string

        Examples:
            "1 : 6" → "1:6"
            "1 Cement : 6 M-sand" → "1:6"
            "cement mortar 1:4" → "1:4"
            "1 : 2 : 4" → "1:2:4"
        """
        if not grade or not isinstance(grade, str):
            return ""

        # Extract ratio using pattern
        match = re.search(self.grade_patterns["mortar"], grade)
        if match:
            if match.lastindex == 2 and match.group(2):
                # Two or three part ratio
                ratio = f"{match.group(1)}:{match.group(2).replace(' ', '').replace(':', ':')}"
            else:
                ratio = f"{match.group(1)}:{match.group(2)}"

            logger.debug(f"🔧 Extracted mortar ratio: '{grade}' → '{ratio}'")
            return ratio

        logger.warning(f"⚠️ Could not extract mortar ratio from '{grade}'")
        return ""

    def extract_dimension(self, dimension: str) -> str:
        """
        Extract and normalize dimension from various formats.

        Args:
            dimension: Raw dimension string

        Returns:
            Normalized dimension (e.g., "400x200x200 mm") or None

        Examples:
            "400X200X200" → "400x200x200 mm"
            "400 x 200 x 200 mm" → "400x200x200 mm"
            "400x200x200mm" → "400x200x200 mm"
        """
        if not dimension or not isinstance(dimension, str):
            return ""

        # Extract dimensions using pattern
        match = re.search(self.dimension_pattern, dimension)
        if match:
            normalized_dim = f"{match.group(1)}x{match.group(2)}x{match.group(3)} mm"
            logger.debug(f"🔧 Extracted dimension: '{dimension}' → '{normalized_dim}'")
            return normalized_dim

        # A wall is often described only by its thickness, e.g. "200mm thick"
        thickness = re.search(r'(\d+)\s*mm\b', dimension, re.IGNORECASE)
        if thickness:
            return f"{thickness.group(1)} mm"

        logger.warning(f"⚠️ Could not extract dimension from '{dimension}'")
        return ""

    def extract_thickness(self, dimension: str) -> str:
        """
        Extract and normalize thickness (removes "thickness" text).

        Args:
            dimension: Raw dimension string

        Returns:
            Normalized thickness (e.g., "15mm", "20mm") or None

        Examples:
            "15mm thickness" → "15mm"
            "20 mm" → "20mm"
            "thickness 10mm" → "10mm"
        """
        if not dimension or not isinstance(dimension, str):
            return ""

        # Extract thickness using pattern
        match = re.search(self.thickness_pattern, dimension)
        if match:
            normalized_thickness = f"{match.group(1)}mm"
            logger.debug(f"🔧 Extracted thickness: '{dimension}' → '{normalized_thickness}'")
            return normalized_thickness

        logger.warning(f"⚠️ Could not extract thickness from '{dimension}'")
        return ""

    def standardize_plastering_material(self, material: str) -> str:
        """Standardize plastering material names"""
        if not material or not isinstance(material, str):
            return "Cement Plastering"

        material_lower = material.lower().strip()

        for plaster_type, config in self.plastering_patterns.items():
            for pattern in config["patterns"]:
                if re.search(pattern, material_lower):
                    logger.debug(f"🔧 Standardized plastering: '{material}' → '{config['canonical']}'")
                    return config["canonical"]

        # Default to Cement Plastering
        logger.debug(f"🔧 No plastering match for '{material}', defaulting to 'Cement Plastering'")
        return "Cement Plastering"

    def standardize_flooring_material(self, material: str) -> str:
        """Standardize flooring/tile material names"""
        if not material or not isinstance(material, str):
            return "Vitrified Tiles"

        material_lower = material.lower().strip()

        for flooring_type, config in self.flooring_patterns.items():
            for pattern in config["patterns"]:
                if re.search(pattern, material_lower):
                    logger.debug(f"🔧 Standardized flooring: '{material}' → '{config['canonical']}'")
                    return config["canonical"]

        # Default to Vitrified Tiles
        logger.debug(f"🔧 No flooring match for '{material}', defaulting to 'Vitrified Tiles'")
        return "Vitrified Tiles"

    def standardize_painting_material(self, material: str) -> str:
        """Standardize painting material names"""
        if not material or not isinstance(material, str):
            return "Emulsion Paint"

        material_lower = material.lower().strip()

        # Check for Acrylic Emulsion first (more specific)
        for pattern in self.painting_patterns["Acrylic Emulsion Paint"]["patterns"]:
            if re.search(pattern, material_lower):
                logger.debug(f"🔧 Standardized painting: '{material}' → 'Acrylic Emulsion Paint'")
                return "Acrylic Emulsion Paint"

        # Then check other types
        for paint_type, config in self.painting_patterns.items():
            if paint_type == "Acrylic Emulsion Paint":
                continue  # Already checked
            for pattern in config["patterns"]:
                if re.search(pattern, material_lower):
                    logger.debug(f"🔧 Standardized painting: '{material}' → '{config['canonical']}'")
                    return config["canonical"]

        # Default to Emulsion Paint
        logger.debug(f"🔧 No painting match for '{material}', defaulting to 'Emulsion Paint'")
        return "Emulsion Paint"

    def extract_coating_count(self, grade: str) -> str:
        """
        Extract number of coats from grade string.

        Args:
            grade: Raw grade string

        Returns:
            Normalized coat count (e.g., "1 coat", "2 coat") or None

        Examples:
            "2 coats" → "2 coat"
            "1 coat" → "1 coat"
            "three coats" → None (only numeric)
        """
        if not grade or not isinstance(grade, str):
            return ""

        # Extract coat count using pattern
        match = re.search(self.grade_patterns["coating"], grade.lower())
        if match:
            coat_count = f"{match.group(1)} coat"
            logger.debug(f"🔧 Extracted coating: '{grade}' → '{coat_count}'")
            return coat_count

        logger.warning(f"⚠️ Could not extract coating count from '{grade}'")
        return ""

    def extract_steel_grade(self, grade: str) -> str:
        """
        Extract steel grade - ONLY extracts 'Mild Steel' if MS is detected, otherwise returns empty.

        Args:
            grade: Raw grade string

        Returns:
            'Mild Steel' if MS detected, otherwise empty string

        Examples:
            "MS Chequered plate" → "Mild Steel"
            "M.S. angles, flats, plates" → "Mild Steel"
            "MS ladders with railing" → "Mild Steel"
            "SS304" → "" (empty)
            "Grade A Steel" → "" (empty)
        """
        if not grade or not isinstance(grade, str):
            return ""

        grade_str = grade.strip()

        # Check for MS (Mild Steel) - only this is valid, also handle M.S. with dots
        if re.search(r'\bm\s*\.?\s*s\s*\.?\b', grade_str.lower()):
            logger.debug(f"🔧 Standardized steel grade: '{grade}' → 'Mild Steel'")
            return "Mild Steel"

        # For all other steel types, return empty (not needed for carbon analysis)
        logger.debug(f"🔧 Steel grade not MS, clearing: '{grade}' → ''")
        return ""

    def standardize_unit(self, unit: str) -> str:
        """
        Standardize unit names to canonical forms.

        Args:
            unit: Raw unit string from extraction

        Returns:
            Standardized unit string

        Examples:
            "Sq.m" → "sqm"
            "SQUARE MT" → "sqm"
            "No.s" → "Nos"
            "M.T" → "MT"
            "Cubic Meter" → "cum"
        """
        if not unit or not isinstance(unit, str):
            return ""

        unit_str = unit.strip()
        unit_lower = unit_str.lower()

        known_unit = find_canonical_unit(unit_str)
        if known_unit:
            return known_unit

        # "100 sqm" is a multiple, not a plain unit. Keep it so it gets flagged later.
        if re.match(r'(per\s+)?\d{2,}\s*[a-z]', unit_lower):
            return unit_str

        # Try to match against each unit pattern
        for canonical_unit, patterns in self.unit_patterns.items():
            for pattern in patterns:
                if re.search(pattern, unit_lower):
                    logger.debug(f"🔧 Standardized unit: '{unit}' → '{canonical_unit}'")
                    return canonical_unit

        # If no match, return original but cleaned
        cleaned_unit = unit_str.strip()
        logger.debug(f"🔧 Unit not standardized: '{unit}' (keeping as-is)")
        return cleaned_unit

    def extract_concrete_grade(self, grade: str) -> str:
        """
        Extract and normalize concrete grade from various formats.

        Args:
            grade: Raw grade string from AI extraction

        Returns:
            Normalized grade (e.g., "M20", "M25") or None if invalid/not specified

        Examples:
            "M20" → "M20"
            "M25 Grade" → "M25"
            "M-40" → "M40"
            "m 55" → "M55"
            "No specific specifications" → None
            "Grade M20" → "M20"
        """
        if not grade or not isinstance(grade, str):
            return ""

        grade_str = grade.strip()

        # Check for invalid grade indicators first
        grade_lower = grade_str.lower()
        for invalid_pattern in self.invalid_grade_patterns:
            if re.search(invalid_pattern, grade_lower):
                logger.debug(f"🔧 Invalid grade detected: '{grade}' → None")
                return ""

        # Extract grade using pattern
        match = re.search(self.grade_patterns["concrete"], grade_str)
        if match:
            grade_value = match.group(1)
            normalized_grade = f"M{grade_value}"
            logger.debug(f"🔧 Extracted grade: '{grade}' → '{normalized_grade}'")
            return normalized_grade

        # If no pattern matches, check if it's already in clean format
        if re.match(r'^M\d+$', grade_str):
            logger.debug(f"🔧 Grade already clean: '{grade}'")
            return grade_str

        logger.warning(f"⚠️ Could not extract concrete grade from '{grade}'")
        return ""

    def standardize_material_entry(self, material: str, grade: str, category: str = None,
                                   dimension: str = None) -> Tuple[str, str, str]:
        """
        Standardize a complete material entry (material + grade + dimension) based on category.

        Args:
            material: Raw material name
            grade: Raw grade specification
            category: Category hint (e.g., "STRUCTURE_CONCRETE", "EXCAVATION_EARTHWORK")
            dimension: Raw dimension specification (for masonry)

        Returns:
            Tuple of (standardized_material, standardized_grade, standardized_dimension)
            All return empty string "" instead of None
        """
        material_lower = material.lower() if material else ""
        category_upper = category.upper() if category else ""

        # Log the input for debugging
        logger.info(f"📝 STANDARDIZATION INPUT → Category: '{category}', Material: '{material}', Grade: '{grade}', Dimension: '{dimension}'")

        # CATEGORY-BASED STANDARDIZATION

        # 1. EXCAVATION_EARTHWORK: Always "Earth", clear grade and specs
        if "EXCAVATION" in category_upper or "EARTHWORK" in category_upper:
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: EXCAVATION | Material: '{material}' → 'Earth' | Grade: '{grade}' → '' (cleared) | Dimension: '{dimension}' → '' (cleared)")
            return "Earth", "", ""

        # 2. REINFORCEMENT_STEEL: Always "Reinforcement Bars", clear grade and dimension
        if "REINFORCEMENT" in category_upper:
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: REINFORCEMENT | Material: '{material}' → 'Reinforcement Bars' | Grade: '{grade}' → '' (cleared) | Dimension: '{dimension}' → '' (cleared)")
            return "Reinforcement Bars", "", ""

        # 3. STEEL_WORKS: Always "Structural Steel", extract MS grade
        if "STEEL_WORKS" in category_upper or "STEEL" in category_upper:
            std_grade = self.extract_steel_grade(grade) or ""
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: STEEL_WORKS | Material: '{material}' → 'Structural Steel' | Grade: '{grade}' → '{std_grade}' | Dimension: '{dimension}' → '' (cleared)")
            return "Structural Steel", std_grade, ""

        # 4. FORMWORK_SHUTTERING: Always "Formwork Shuttering", clear everything
        if "FORMWORK" in category_upper or "SHUTTERING" in category_upper:
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: FORMWORK | Material: '{material}' → 'Formwork Shuttering' | Grade: '{grade}' → '' (cleared) | Dimension: '{dimension}' → '' (cleared)")
            return "Formwork Shuttering", "", ""

        # 5. MASONRY_WALL: Standardize material, extract mortar ratio and dimension
        if "MASONRY" in category_upper:
            std_material = self.standardize_masonry_material(material)
            std_grade = self.extract_mortar_ratio(grade) or ""
            std_dimension = self.extract_dimension(dimension) if dimension else ""
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: MASONRY | Material: '{material}' → '{std_material}' | Grade: '{grade}' → '{std_grade}' | Dimension: '{dimension}' → '{std_dimension}'")
            return std_material, std_grade, std_dimension

        # 6. PLASTERING_WORK: Standardize material, extract mortar ratio and thickness
        if "PLASTERING" in category_upper:
            std_material = self.standardize_plastering_material(material)
            std_grade = self.extract_mortar_ratio(grade) if grade else ""
            std_dimension = self.extract_thickness(dimension) if dimension else ""
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: PLASTERING | Material: '{material}' → '{std_material}' | Grade: '{grade}' → '{std_grade}' | Dimension: '{dimension}' → '{std_dimension}'")
            return std_material, std_grade, std_dimension

        # 7. FLOORING_TILE: Standardize material, extract mortar ratio and thickness
        if "FLOORING" in category_upper or "TILE" in category_upper:
            std_material = self.standardize_flooring_material(material)
            std_grade = self.extract_mortar_ratio(grade) if grade else ""
            std_dimension = self.extract_thickness(dimension) if dimension else ""
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: FLOORING | Material: '{material}' → '{std_material}' | Grade: '{grade}' → '{std_grade}' | Dimension: '{dimension}' → '{std_dimension}'")
            return std_material, std_grade, std_dimension

        # 8. PAINTING_FINISHING: Standardize material, extract coating count
        if "PAINTING" in category_upper or "FINISHING" in category_upper:
            std_material = self.standardize_painting_material(material)
            std_grade = self.extract_coating_count(grade) if grade else ""
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: PAINTING | Material: '{material}' → '{std_material}' | Grade: '{grade}' → '{std_grade}' | Dimension: '' (not applicable)")
            return std_material, std_grade, ""

        # 9. CONCRETE (STRUCTURE_CONCRETE, etc.): Standardize concrete material and grade
        if ("CONCRETE" in category_upper or "concrete" in material_lower or
            "pcc" in material_lower or "rcc" in material_lower):
            std_material = self.standardize_concrete_material(material)
            std_grade = self.extract_concrete_grade(grade) or ""
            logger.info(f"✅ STANDARDIZATION OUTPUT → Category: CONCRETE | Material: '{material}' → '{std_material}' | Grade: '{grade}' → '{std_grade}' | Dimension: '' (not applicable)")
            return std_material, std_grade, ""

        # Default: Return as-is
        logger.info(f"⚠️ STANDARDIZATION OUTPUT → Category: '{category}' (NO RULE) | Material: '{material}' (unchanged) | Grade: '{grade}' (unchanged) | Dimension: '{dimension}' (unchanged)")
        return material or "", grade or "", dimension or ""

    def calculate_similarity(self, str1: str, str2: str) -> float:
        """
        Calculate similarity ratio between two strings (0.0 to 1.0).

        Args:
            str1: First string
            str2: Second string

        Returns:
            Similarity ratio (0.0 = no match, 1.0 = exact match)
        """
        if not str1 or not str2:
            return 0.0

        return SequenceMatcher(None, str1.lower(), str2.lower()).ratio()

    def fuzzy_match_material(self, material: str, candidate_list: list, threshold: float = 0.8) -> str:
        """
        Find the best fuzzy match for a material from a list of candidates.

        Args:
            material: Material name to match
            candidate_list: List of canonical material names
            threshold: Minimum similarity threshold (0.0-1.0)

        Returns:
            Best matching canonical material or None if no good match
        """
        if not material or not candidate_list:
            return ""

        best_match = None
        best_score = 0.0

        for candidate in candidate_list:
            score = self.calculate_similarity(material, candidate)
            if score > best_score:
                best_score = score
                best_match = candidate

        if best_score >= threshold:
            logger.debug(f"🔧 Fuzzy matched '{material}' → '{best_match}' (score: {best_score:.2f})")
            return best_match
        else:
            logger.debug(f"🔧 No fuzzy match for '{material}' (best score: {best_score:.2f})")
            return ""


def standardize_extracted_item(item_data: Dict, standardizer: MaterialStandardizer = None) -> Dict:
    """
    Standardize a single extracted line item's material, grade, and dimension fields.

    Args:
        item_data: Dictionary containing extraction results (final_material, extracted_grade, etc.)
        standardizer: MaterialStandardizer instance (creates new if None)

    Returns:
        Updated dictionary with standardized fields
    """
    if standardizer is None:
        standardizer = MaterialStandardizer()

    material = item_data.get('final_material', '')
    grade = item_data.get('extracted_grade', '')
    category = item_data.get('final_category', '')
    dimension = item_data.get('extracted_dimensions', '')

    # Standardize material, grade, and dimension
    std_material, std_grade, std_dimension = standardizer.standardize_material_entry(
        material, grade, category, dimension
    )

    # Update the item data
    item_data['final_material'] = std_material
    item_data['extracted_grade'] = std_grade
    if std_dimension:
        item_data['extracted_dimensions'] = std_dimension

    return item_data


def batch_standardize_items(items: list) -> list:
    """
    Standardize a batch of extracted items.

    Args:
        items: List of item dictionaries from AI extraction

    Returns:
        List of standardized item dictionaries
    """
    standardizer = MaterialStandardizer()
    standardized_items = []

    logger.info(f"🔧 Standardizing {len(items)} extracted items...")

    for item in items:
        try:
            standardized_item = standardize_extracted_item(item, standardizer)
            standardized_items.append(standardized_item)
        except Exception as e:
            logger.error(f"❌ Error standardizing item: {e}")
            # Keep original item if standardization fails
            standardized_items.append(item)

    logger.info(f"✅ Standardization complete: {len(standardized_items)} items processed")
    return standardized_items


# Convenience function for testing
def test_material_standardization():
    """Test function to validate all material standardization rules"""
    import sys
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8')

    standardizer = MaterialStandardizer()

    print("\n" + "=" * 100)
    print("Testing Material Standardization for Carbon Analysis")
    print("=" * 100)

    # Test 1: Concrete Materials
    print("\n1. CONCRETE MATERIAL TESTS")
    print("-" * 100)
    concrete_tests = [
        ("Concrete", "M20 Grade", None, None, "Concrete", "M20", None),
        ("PCC Concrete", "M15", None, None, "PCC", "M15", None),
        ("RCC Precast", "M40", None, None, "RCC Precast", "M40", None),
        ("Screed Concrete", "M25 Grade", None, None, "Screed Concrete", "M25", None),
        ("RCC", "M40", None, None, "Concrete", "M40", None),
        ("Plain Cement Concrete", "M10", None, None, "PCC", "M10", None),
        ("Concrete", "No specific specifications", None, None, "Concrete", None, None),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in concrete_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade == exp_grade) else "❌"
        print(f"{status} '{mat}' + '{grade}' → '{std_mat}' + '{std_grade}' (expected: '{exp_mat}' + '{exp_grade}')")

    # Test 2: Excavation/Earthwork
    print("\n2. EXCAVATION/EARTHWORK TESTS")
    print("-" * 100)
    excavation_tests = [
        ("Excavated Soil", "M20", None, "EXCAVATION_EARTHWORK", "Earth", None, None),
        ("Earth", "Any grade", None, "EXCAVATION_EARTHWORK", "Earth", None, None),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in excavation_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade is None) else "❌"
        print(f"{status} Category: {cat} → Material: '{std_mat}', Grade: {std_grade} (expected: '{exp_mat}', None)")

    # Test 3: Reinforcement Steel
    print("\n3. REINFORCEMENT STEEL TESTS")
    print("-" * 100)
    steel_tests = [
        ("Steel Bars", "Fe415", None, "REINFORCEMENT_STEEL", "Reinforcement Bars", None, None),
        ("TMT Bars", "Fe500", None, "REINFORCEMENT_STEEL", "Reinforcement Bars", None, None),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in steel_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade is None) else "❌"
        print(f"{status} Category: {cat} → Material: '{std_mat}', Grade: {std_grade} (expected: '{exp_mat}', None)")

    # Test 4: Formwork/Shuttering
    print("\n4. FORMWORK/SHUTTERING TESTS")
    print("-" * 100)
    formwork_tests = [
        ("Plywood", "18mm", None, "FORMWORK_SHUTTERING", "Formwork Shuttering", None, None),
        ("Steel Formwork", "Grade A", None, "FORMWORK_SHUTTERING", "Formwork Shuttering", None, None),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in formwork_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade is None) else "❌"
        print(f"{status} Category: {cat} → Material: '{std_mat}', Grade: {std_grade} (expected: '{exp_mat}', None)")

    # Test 5: Masonry
    print("\n5. MASONRY WALL TESTS")
    print("-" * 100)
    masonry_tests = [
        ("AAC Block", "1 Cement : 6 M-sand", "400x200x200mm", "MASONRY_WALL", "AAC Blocks", "1:6", "400x200x200 mm"),
        ("Flyash blocks", "1:4 mortar", "400X200X200", "MASONRY_WALL", "Flyash Blocks", "1:4", "400x200x200 mm"),
        ("Concrete blocks", "cement mortar 1 : 6", "400 x 200 x 200 mm", "MASONRY_WALL", "Concrete Blocks", "1:6", "400x200x200 mm"),
        ("Porotherm block", "1:4", "300x200x200", "MASONRY_WALL", "Porotherm Blocks", "1:4", "300x200x200 mm"),
        ("Mud block", "1:6", "400x200x200", "MASONRY_WALL", "Mud Blocks", "1:6", "400x200x200 mm"),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in masonry_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade == exp_grade and std_dim == exp_dim) else "❌"
        print(f"{status} '{mat}' + '{grade}' + '{dim}' →")
        print(f"   Material: '{std_mat}' (expected: '{exp_mat}')")
        print(f"   Ratio: '{std_grade}' (expected: '{exp_grade}')")
        print(f"   Dimension: '{std_dim}' (expected: '{exp_dim}')")

    # Test 6: Steel Works
    print("\n6. STEEL WORKS TESTS")
    print("-" * 100)
    steel_works_tests = [
        ("Steel Plate", "MS Chequered plate", None, "STEEL_WORKS", "Structural Steel", "Mild Steel", None),
        ("Steel Ladder", "MS ladders with railing", None, "STEEL_WORKS", "Structural Steel", "Mild Steel", None),
        ("Steel Beam", "SS304", None, "STEEL_WORKS", "Structural Steel", "SS304", None),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in steel_works_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade == exp_grade) else "❌"
        print(f"{status} '{mat}' + '{grade}' → '{std_mat}' + '{std_grade}' (expected: '{exp_mat}' + '{exp_grade}')")

    # Test 7: Plastering
    print("\n7. PLASTERING WORK TESTS")
    print("-" * 100)
    plastering_tests = [
        ("Gypsum", None, "10mm", "PLASTERING_WORK", "Gypsum Plastering", None, "10mm"),
        ("Cement Plaster", "1:4", "15mm thickness", "PLASTERING_WORK", "Cement Plastering", "1:4", "15mm"),
        ("Cement Plastering", "1 : 6", "20 mm", "PLASTERING_WORK", "Cement Plastering", "1:6", "20mm"),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in plastering_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade == exp_grade and std_dim == exp_dim) else "❌"
        print(f"{status} '{mat}' + '{grade}' + '{dim}' →")
        print(f"   Material: '{std_mat}' (expected: '{exp_mat}')")
        print(f"   Ratio: '{std_grade}' (expected: '{exp_grade}')")
        print(f"   Thickness: '{std_dim}' (expected: '{exp_dim}')")

    # Test 8: Flooring/Tiles
    print("\n8. FLOORING/TILE TESTS")
    print("-" * 100)
    flooring_tests = [
        ("Granite", "1:4", "20mm", "FLOORING_TILE", "Granite", "1:4", "20mm"),
        ("Vitrified tiles", "cement mortar 1:3", "15 mm", "FLOORING_TILE", "Vitrified Tiles", "1:3", "15mm"),
        ("Marble flooring", "1:6", "25mm thickness", "FLOORING_TILE", "Marble", "1:6", "25mm"),
        ("Cement tiles", "1:4", "18mm", "FLOORING_TILE", "Cement Tiles", "1:4", "18mm"),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in flooring_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade == exp_grade and std_dim == exp_dim) else "❌"
        print(f"{status} '{mat}' + '{grade}' + '{dim}' →")
        print(f"   Material: '{std_mat}' (expected: '{exp_mat}')")
        print(f"   Ratio: '{std_grade}' (expected: '{exp_grade}')")
        print(f"   Thickness: '{std_dim}' (expected: '{exp_dim}')")

    # Test 9: Painting/Finishing
    print("\n9. PAINTING/FINISHING TESTS")
    print("-" * 100)
    painting_tests = [
        ("Acrylic emulsion", "2 coats", None, "PAINTING_FINISHING", "Acrylic Emulsion Paint", "2 coat", None),
        ("Emulsion paint", "1 coat", None, "PAINTING_FINISHING", "Emulsion Paint", "1 coat", None),
        ("Distemper", "2 coat", None, "PAINTING_FINISHING", "Distemper", "2 coat", None),
        ("Primer coat", "1 coat", None, "PAINTING_FINISHING", "Primer", "1 coat", None),
        ("Enamel", "2 coats", None, "PAINTING_FINISHING", "Enamel Paint", "2 coat", None),
    ]

    for mat, grade, dim, cat, exp_mat, exp_grade, exp_dim in painting_tests:
        std_mat, std_grade, std_dim = standardizer.standardize_material_entry(mat, grade, cat, dim)
        status = "✅" if (std_mat == exp_mat and std_grade == exp_grade) else "❌"
        print(f"{status} '{mat}' + '{grade}' → '{std_mat}' + '{std_grade}' (expected: '{exp_mat}' + '{exp_grade}')")

    print("\n" + "=" * 100)
    print("✅ All tests completed!")
    print("=" * 100)


if __name__ == "__main__":
    # Run tests when module is executed directly
    test_material_standardization()
