"""
Stage 3 Extractor Module

This is the most powerful module in the engine. It takes the AI-verified headers from Stage 2
and processes each individual line item, applying the principle of "context inheritance"
to classify items with high accuracy and consistency.
"""

import asyncio
import json
import logging
from typing import List, Dict, Tuple

# Imports from our new engine modules
from .data_structures import ExtractedLineItem, VerifiedHeader
from .prompts import format_stage3_prompt
from .gemini_client import generate_content
from .patterns import (
    is_location_only_line,
    LOCATION_MAPPING,
    STRUCTURED_MATERIAL_RULES,
    BOQ_CATEGORIES
)
from .material_standardizer import MaterialStandardizer

logger = logging.getLogger(__name__)

# Valid category names
VALID_CATEGORIES = set(BOQ_CATEGORIES.keys())

class Stage3EnhancedContextInheritance:
    """🔧 FIXED: Enhanced context inheritance with location-only detection and grade preservation"""

    def __init__(self):
        self.api_calls = 0
        self.standardizer = MaterialStandardizer()
        logger.info(f"🔧 Stage 3 ENHANCED: Context inheritance with decision tracking + material standardization")

    def extract_location(self, description: str) -> str:
        """Extract standardized location from description"""
        text_lower = description.lower()
        
        # Check each location category
        for location, keywords in LOCATION_MAPPING.items():
            if any(keyword in text_lower for keyword in keywords):
                return location
        
        # Default fallback
        return "Other Building Elements"

    def extract_structured_material(self, description: str, category: str) -> Tuple[str, str, str]:
        """Extract structured material, grade, and dimensions based on category"""
        text_lower = description.lower()
        
        if category not in STRUCTURED_MATERIAL_RULES:
            return "Mixed Materials", None, None
        
        rules = STRUCTURED_MATERIAL_RULES[category]
        material = None
        grade = None
        dimensions = None
        
        # Extract based on category-specific rules
        if category == "STRUCTURE_CONCRETE":
            # Check for special types first
            for special_key, special_material in rules.get("special_types", {}).items():
                if special_key in text_lower:
                    material = special_material
                    break
            
            if not material:
                material = rules.get("material_output", "Concrete")
            
            # Extract grade
            if "grade_pattern" in rules:
                import re
                grade_match = re.search(rules["grade_pattern"], text_lower)
                if grade_match:
                    grade = rules["grade_format"].format(grade_match.group(1))
        
        elif category == "REINFORCEMENT_STEEL":
            material = rules.get("material_output", "Reinforcement Steel")
            if "grade_pattern" in rules:
                import re
                grade_match = re.search(rules["grade_pattern"], text_lower)
                if grade_match:
                    grade = rules["grade_format"].format(grade_match.group(1))
        
        elif category == "STEEL_WORKS":
            material = rules.get("material_output", "Structural Steel")
            if "grade_format" in rules:
                grade = rules["grade_format"]
        
        elif category in ["MASONRY_WALL", "PLASTERING_WORK"]:
            # Find specific material type
            for material_type in rules.get("material_types", []):
                if any(word in text_lower for word in material_type.lower().split()):
                    material = material_type
                    break
            
            if not material:
                material = rules["material_types"][0] if rules.get("material_types") else "Mixed"
            
            # Extract grade (ratio)
            if "grade_pattern" in rules:
                import re
                grade_match = re.search(rules["grade_pattern"], text_lower)
                if grade_match:
                    grade = rules["grade_format"].format(grade_match.group(1))
            
            # Extract dimensions
            if category == "MASONRY_WALL" and "dimension_pattern" in rules:
                import re
                dim_match = re.search(rules["dimension_pattern"], text_lower)
                if dim_match:
                    dimensions = f"{dim_match.group(1)}x{dim_match.group(2)}x{dim_match.group(3)} mm"
                else:
                    thick_match = re.search(rules["thickness_pattern"], text_lower)
                    if thick_match:
                        dimensions = f"{thick_match.group(1)} mm"
            elif category == "PLASTERING_WORK" and "thickness_pattern" in rules:
                import re
                thick_match = re.search(rules["thickness_pattern"], text_lower)
                if thick_match:
                    dimensions = f"{thick_match.group(1)}mm thickness"
        
        elif category == "FLOORING_TILE":
            # Find specific material type
            for material_type in rules.get("material_types", []):
                if any(word in text_lower for word in material_type.lower().split()):
                    material = material_type
                    break
            
            if not material:
                material = "Flooring Material"
            
            # Extract thickness
            if "thickness_pattern" in rules:
                import re
                thick_match = re.search(rules["thickness_pattern"], text_lower)
                if thick_match:
                    dimensions = f"{thick_match.group(1)}mm thickness"
        
        elif category == "PAINTING_FINISHING":
            # Find specific material type
            for material_type in rules.get("material_types", []):
                if any(word in text_lower for word in material_type.lower().split()):
                    material = material_type
                    break
            
            if not material:
                material = "Paint"
        
        return material or "Mixed Materials", grade, dimensions

    def _validate_header_context_preservation(self, extracted_items: List[ExtractedLineItem], original_header: VerifiedHeader) -> str:
        """Validate that header context was properly preserved across all batches"""
        if not extracted_items:
            return "No items to validate"

        context_preserved_count = 0
        category_preserved_count = 0
        material_preserved_count = 0
        specs_preserved_count = 0

        for item in extracted_items:
            if item.context_applied:
                context_preserved_count += 1

            if item.final_category == original_header.verified_category:
                category_preserved_count += 1

            if item.final_material == original_header.verified_material:
                material_preserved_count += 1

            if item.specifications_inherited == original_header.header_specifications:
                specs_preserved_count += 1

        total_items = len(extracted_items)
        result = (
            f"{context_preserved_count}/{total_items} context preserved, "
            f"{category_preserved_count}/{total_items} category preserved, "
            f"{material_preserved_count}/{total_items} material preserved, "
            f"{specs_preserved_count}/{total_items} specs preserved"
        )

        # Log any context preservation issues
        if context_preserved_count < total_items:
            logger.warning(f"⚠️ CONTEXT LOSS DETECTED: {total_items - context_preserved_count} items lost header context")

        return result


    async def extract_chunk_details_enhanced(self, chunk_info: Dict, verified_header: VerifiedHeader, chunk_items: List[Tuple]) -> List[ExtractedLineItem]:
        """🔧 FIXED: Enhanced context inheritance with location-only detection"""
        if not chunk_items:
            return []

        # Reduced batch size to avoid MAX_TOKENS errors
        OPTIMAL_BATCH_SIZE = 8

        if len(chunk_items) <= OPTIMAL_BATCH_SIZE:
            return await self._process_batch_with_enhanced_inheritance(chunk_info, verified_header, chunk_items, batch_num=1, total_batches=1)
        else:
            logger.info(f"🔧 ENHANCED INHERITANCE: Chunk {chunk_info['chunk_id']} has {len(chunk_items)} items - breaking into internal batches of {OPTIMAL_BATCH_SIZE}")

            all_extracted_items = []
            total_batches = (len(chunk_items) + OPTIMAL_BATCH_SIZE - 1) // OPTIMAL_BATCH_SIZE

            for i in range(0, len(chunk_items), OPTIMAL_BATCH_SIZE):
                batch = chunk_items[i:i + OPTIMAL_BATCH_SIZE]
                batch_num = (i // OPTIMAL_BATCH_SIZE) + 1

                logger.info(f"🔧 Processing enhanced inheritance batch {batch_num}/{total_batches} ({len(batch)} items)")

                batch_results = await self._process_batch_with_enhanced_inheritance(
                    chunk_info, verified_header, batch, batch_num, total_batches
                )
                all_extracted_items.extend(batch_results)

            logger.info(f"🔧 ENHANCED INHERITANCE: Completed {total_batches} internal batches for chunk {chunk_info['chunk_id']}")
            return all_extracted_items

    async def _process_batch_with_enhanced_inheritance(self, chunk_info: Dict, verified_header: VerifiedHeader, batch_items: List[Tuple], batch_num: int, total_batches: int) -> List[ExtractedLineItem]:
        """🔧 FIXED: Process batch with enhanced context inheritance rules"""
        MAX_RETRIES = 2
        BASE_DELAY = 0.5
        
        for attempt in range(MAX_RETRIES + 1):
            try:
                if attempt > 0:
                    logger.info(f"🔧 INHERITANCE RETRY: Attempt {attempt + 1}/{MAX_RETRIES + 1} for batch {batch_num}")
                
                return await self._process_single_batch_enhanced(chunk_info, verified_header, batch_items, batch_num, total_batches)
                
            except json.JSONDecodeError as e:
                logger.warning(f"🔧 JSON decode error (attempt {attempt + 1}): {e}")
                if attempt == MAX_RETRIES:
                    logger.error(f"🔧 JSON parsing failed after {MAX_RETRIES + 1} attempts")
                    return self._create_enhanced_inheritance_fallback(chunk_info, verified_header, batch_items, f"JSON decode failed after {MAX_RETRIES + 1} attempts")
            
            except Exception as e:
                error_msg = str(e).lower()
                
                # Check for non-retriable errors
                non_retriable_errors = [
                    "api key not valid", "invalid api key", "unauthorized", 
                    "403", "401", "billing", "quota exceeded permanently",
                    "rate limit exceeded", "resource exhausted"
                ]
                
                is_non_retriable = any(phrase in error_msg for phrase in non_retriable_errors)
                
                if is_non_retriable:
                    logger.error(f"🔧 Non-retriable error: {e}")
                    return self._create_enhanced_inheritance_fallback(chunk_info, verified_header, batch_items, f"Non-retriable error: {str(e)}")
                
                if attempt < MAX_RETRIES:
                    delay = BASE_DELAY * (2 ** attempt)
                    logger.warning(f"🔧 Retrying in {delay}s (attempt {attempt + 1}): {e}")
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"🔧 All retries exhausted: {e}")
                    return self._create_enhanced_inheritance_fallback(chunk_info, verified_header, batch_items, f"API failed after {MAX_RETRIES + 1} attempts: {str(e)}")
        
        return self._create_enhanced_inheritance_fallback(chunk_info, verified_header, batch_items, "Unexpected retry loop exit")

    async def _process_single_batch_enhanced(self, chunk_info: Dict, verified_header: VerifiedHeader, batch_items: List[Tuple], batch_num: int, total_batches: int) -> List[ExtractedLineItem]:
        """🔧 FIXED: Simplified context inheritance with STRICT rules"""
        
        # Pre-process items to detect location-only lines
        processed_items = []
        for i, item_tuple in enumerate(batch_items):
            # Handle both old (3-item) and new (4-item) tuple formats
            if len(item_tuple) == 4:
                row_idx, desc, unit, quantity = item_tuple
            else:
                row_idx, desc, unit = item_tuple
                quantity = ""
            
            is_location_only = is_location_only_line(desc)
            processed_items.append({
                "item_id": i + 1,
                "row_index": row_idx,
                "description": desc,
                "unit": unit or "N/A",
                "quantity": quantity or "N/A",
                "is_location_only": is_location_only
            })
        
        # Build simplified prompt focusing on INHERITANCE FIRST
        items_text = "\n".join([
            f"Item {item['item_id']} (Row {item['row_index']}): \"{item['description']}\" | Unit: \"{item['unit']}\" | Quantity: \"{item['quantity']}\" | Location-only: {item['is_location_only']}"
            for item in processed_items
        ])
        
        # Ensure header specifications are properly formatted
        header_specs = verified_header.header_specifications or {}
        header_specs_text = ", ".join([f"{k}: {v}" for k, v in header_specs.items() if v]) if any(header_specs.values()) else "No specific specifications"


        # Use our centralized prompt formatting
        final_prompt = format_stage3_prompt(
            verified_category=verified_header.verified_category,
            verified_material=verified_header.verified_material,
            header_specifications=header_specs_text,
            items_text=items_text
        )
        
        # Use our new central API client
        extraction_data = await generate_content(final_prompt)
        self.api_calls += 1

        if extraction_data is None:
            logger.error(f"AI call failed for line item batch {batch_num}. Falling back.")
            return self._create_enhanced_inheritance_fallback(chunk_info, verified_header, batch_items, "AI call failed")

        
        # Convert AI results to ExtractedLineItem objects
        extracted_items = []
        
        try:
            # Handle both list and dict responses
            if isinstance(extraction_data, list):
                response_list = extraction_data
            elif isinstance(extraction_data, dict) and 'results' in extraction_data:
                response_list = extraction_data['results']
            else:
                # Try to extract from the response
                response_list = [extraction_data] if isinstance(extraction_data, dict) else []
            
            answers = self._match_answers_to_rows(response_list, batch_items)

            for item_tuple, item_data in zip(batch_items, answers):
                if item_data is None:
                    logger.warning(f"⚠️ AI skipped row {item_tuple[0]} - using the heading instead")
                    extracted_items.extend(self._create_enhanced_inheritance_fallback(
                        chunk_info, verified_header, [item_tuple], "AI did not return this row"
                    ))
                else:
                    # Handle both old (3-item) and new (4-item) tuple formats
                    if len(item_tuple) == 4:
                        row_idx, description, unit, quantity = item_tuple
                    else:
                        row_idx, description, unit = item_tuple
                        quantity = ""
                    
                    # Simple inheritance tracking - just like the old working version
                    context_inherited = item_data.get('context_inheritance_applied', True)
                    material_change_detected = item_data.get('material_change_detected', False)
                    context_decision_reason = item_data.get('context_decision_reason', 'INHERITED_FROM_HEADER')
                    
                    # Enhanced grade and specs handling
                    ai_grade = item_data.get('extracted_grade')
                    ai_dimensions = item_data.get('extracted_dimensions')
                    ai_location = item_data.get('extracted_location')
                    ai_tech_specs = item_data.get('technical_specs')
                    
                    # Fallback to Python extraction if AI left fields empty
                    if not ai_grade or not ai_dimensions:
                        fallback_material, fallback_grade, fallback_dimensions = self.extract_structured_material(
                            description, item_data.get('final_category', verified_header.verified_category)
                        )
                        ai_grade = ai_grade or fallback_grade
                        ai_dimensions = ai_dimensions or fallback_dimensions
                    
                    # If neither the AI nor the row gives these, use the heading's
                    row_category = str(item_data.get('final_category') or verified_header.verified_category).upper()
                    if context_inherited and row_category == str(verified_header.verified_category).upper():
                        is_mortar_work = row_category in ("MASONRY_WALL", "PLASTERING_WORK")
                        ai_grade = ai_grade or header_specs.get('ratio' if is_mortar_work else 'grade')
                        ai_dimensions = ai_dimensions or header_specs.get('dimensions') or header_specs.get('thickness')

                    if not ai_location:
                        ai_location = self.extract_location(description)
                    
                    # Preserve header specifications if context inherited
                    final_specs = header_specs.copy() if context_inherited else {}

                    
                    # Standard category and material extraction - just like old version
                    final_category = item_data.get('final_category', verified_header.verified_category)
                    final_material = item_data.get('final_material', verified_header.verified_material)

                    # 🔧 VALIDATE CATEGORY: AI sometimes hallucinates invalid categories
                    final_category = str(final_category or 'OTHERS').strip().upper()
                    if final_category not in VALID_CATEGORIES:
                        logger.warning(f"⚠️ AI generated invalid category '{final_category}' at row {row_idx} - forcing to OTHERS")
                        logger.warning(f"   Valid categories: {', '.join(sorted(VALID_CATEGORIES))}")
                        final_category = "OTHERS"

                    # 🔧 MATERIAL STANDARDIZATION: Apply standardization rules for carbon analysis
                    standardized_material, standardized_grade, standardized_dimension = self.standardizer.standardize_material_entry(
                        material=final_material,
                        grade=ai_grade,
                        category=final_category,
                        dimension=ai_dimensions
                    )

                    # Use standardized values (always update, even if empty string)
                    final_material = standardized_material
                    ai_grade = standardized_grade
                    ai_dimensions = standardized_dimension  # Update even if empty string

                    # Standardize unit
                    unit = self.standardizer.standardize_unit(unit)
                    logger.debug(f"🔧 Standardized unit for row {row_idx}: '{unit}'")

                    # Clear technical specs for categories that don't need them OR if it contains invalid values
                    category_upper = final_category.upper() if final_category else ""
                    should_clear_specs = any(keyword in category_upper for keyword in [
                        "EXCAVATION", "EARTHWORK", "REINFORCEMENT", "FORMWORK", "SHUTTERING"
                    ])

                    # Also clear if technical specs contain invalid values
                    if ai_tech_specs and isinstance(ai_tech_specs, str):
                        tech_specs_lower = ai_tech_specs.lower().strip()
                        invalid_specs = [
                            "no specific", "not specified", "n/a", "na", "none",
                            "nil", "tbd", "to be decided", "as per"
                        ]
                        if any(invalid in tech_specs_lower for invalid in invalid_specs):
                            should_clear_specs = True
                            logger.debug(f"🔧 Clearing invalid technical specs: '{ai_tech_specs}'")

                    if should_clear_specs:
                        logger.debug(f"🔧 Clearing technical specs for category: {final_category}")
                        ai_tech_specs = ""  # Empty string, not None

                    extracted_items.append(ExtractedLineItem(
                        original_row_index=row_idx,
                        original_description=description,
                        original_unit=unit,
                        original_quantity=quantity,
                        chunk_id=chunk_info['chunk_id'],
                        final_category=final_category,
                        final_material=final_material,
                        extracted_grade=ai_grade, 
                        extracted_dimensions=ai_dimensions,
                        extracted_location=ai_location, 
                        technical_specs=ai_tech_specs,
                        anomaly_flag=item_data.get('anomaly_flag', False),
                        anomaly_reason=item_data.get('material_change_reason') if material_change_detected else None,
                        confidence=item_data.get('confidence', 90.0),
                        extraction_notes=f"🔧 Enhanced Inheritance: {item_data.get('ai_reasoning', 'Context processed')}" + (" (Confidence defaulted)" if 'confidence' not in item_data else ""),
                        processing_stage='STAGE_3_ENHANCED_INHERITANCE', 
                        processing_time=0.1,
                        context_applied=context_inherited,
                        extraction_method="ENHANCED_CONTEXT_INHERITANCE",
                        unit_verified=True,
                        material_change_detected=material_change_detected,
                        specifications_inherited=final_specs,
                        context_decision_reason=context_decision_reason
                    ))
            
            logger.info(f"🔧 ENHANCED INHERITANCE SUCCESS: Batch {batch_num} processed {len(extracted_items)} items")

            return extracted_items
            
        except Exception as e:
            logger.error(f"Error processing AI response for batch {batch_num}: {e}")
            return self._create_enhanced_inheritance_fallback(chunk_info, verified_header, batch_items, f"Response processing error: {str(e)}")

    @staticmethod
    def _match_answers_to_rows(response_list: List, batch_items: List[Tuple]) -> List:
        """
        Line up AI answers with the rows we sent, using item_id and then row_index.

        Returns one entry per row, with None where the AI gave no usable answer.
        Position is only trusted when no answer has an id and the counts agree.
        """
        def as_int(value):
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        response_list = [a for a in response_list if isinstance(a, dict)]
        by_item_id, by_row = {}, {}
        for answer in response_list:
            item_id, row = as_int(answer.get('item_id')), as_int(answer.get('row_index'))
            if item_id is not None:
                by_item_id.setdefault(item_id, answer)
            elif row is not None:
                by_row.setdefault(row, answer)

        if not by_item_id and not by_row:
            if len(response_list) == len(batch_items):
                return response_list
            return [None] * len(batch_items)

        return [by_item_id.get(i) or by_row.get(as_int(item[0])) for i, item in enumerate(batch_items, 1)]

    def _create_enhanced_inheritance_fallback(self, chunk_info: Dict, verified_header: VerifiedHeader, batch_items: List[Tuple], error_reason: str) -> List[ExtractedLineItem]:
        """🔧 FIXED: Strict inheritance fallback - ALWAYS inherit header context"""
        logger.info(f"🔧 STRICT INHERITANCE FALLBACK: All {len(batch_items)} items will inherit header context")
        logger.info(f"🔧 FALLBACK CONTEXT PRESERVED: Category='{verified_header.verified_category}', Material='{verified_header.verified_material}'")
        logger.info(f"🔧 FALLBACK SPECS PRESERVED: {verified_header.header_specifications}")
        
        fallback_items = []
        for item_tuple in batch_items:
            # Handle both old (3-item) and new (4-item) tuple formats
            if len(item_tuple) == 4:
                row_idx, description, unit, quantity = item_tuple
            else:
                row_idx, description, unit = item_tuple
                quantity = ""
            try:
                # ✅ CRITICAL: Always inherit from header in fallback - context never lost
                category = verified_header.verified_category  # Never change this
                material = verified_header.verified_material  # Never change this
                
                # ALWAYS use header specifications - preserve grade
                header_specs = verified_header.header_specifications or {}
                grade = header_specs.get('grade', '')  # Preserve grade
                thickness = header_specs.get('thickness', '')
                ratio = header_specs.get('ratio', '')
                
                # A grade, ratio or thickness written on the row itself beats the heading
                if category in ("MASONRY_WALL", "PLASTERING_WORK"):
                    grade = ratio
                    thickness = header_specs.get('dimensions') or thickness
                if category in ("STRUCTURE_CONCRETE", "MASONRY_WALL", "PLASTERING_WORK", "FLOORING_TILE"):
                    _, row_grade, row_dimensions = self.extract_structured_material(description, category)
                    grade = row_grade or grade or verified_header.material_grade or ''
                    thickness = row_dimensions or thickness

                # Only extract location - everything else inherited
                location = self.extract_location(description)
                
                # Build technical specs from header specifications
                tech_specs_parts = []
                if grade:
                    tech_specs_parts.append(f"Grade: {grade}")
                if thickness:
                    tech_specs_parts.append(f"Thickness: {thickness}")
                if ratio:
                    tech_specs_parts.append(f"Ratio: {ratio}")
                
                tech_specs = "; ".join(tech_specs_parts) if tech_specs_parts else "Inherited from header"
                
                # Always inherit - no material change detection in fallback
                context_decision_reason = "FALLBACK_BUT_CONTEXT_PRESERVED"
                confidence = 85.0  # High confidence in inheritance

                # 🔧 MATERIAL STANDARDIZATION: Apply standardization rules even in fallback
                standardized_material, standardized_grade, standardized_dimension = self.standardizer.standardize_material_entry(
                    material=material,
                    grade=grade,
                    category=category,
                    dimension=thickness
                )

                # Use standardized values (always update, even if empty string)
                material = standardized_material
                grade = standardized_grade
                thickness = standardized_dimension  # Update even if empty string

                # Standardize unit
                unit = self.standardizer.standardize_unit(unit)
                logger.debug(f"🔧 Standardized unit for fallback row {row_idx}: '{unit}'")

                # Clear technical specs for categories that don't need them OR if it contains invalid values
                category_upper = category.upper() if category else ""
                should_clear_specs = any(keyword in category_upper for keyword in [
                    "EXCAVATION", "EARTHWORK", "REINFORCEMENT", "FORMWORK", "SHUTTERING"
                ])

                # Also clear if technical specs contain invalid values
                if tech_specs and isinstance(tech_specs, str):
                    tech_specs_lower = tech_specs.lower().strip()
                    invalid_specs = [
                        "no specific", "not specified", "n/a", "na", "none",
                        "nil", "tbd", "to be decided", "as per"
                    ]
                    if any(invalid in tech_specs_lower for invalid in invalid_specs):
                        should_clear_specs = True
                        logger.debug(f"🔧 Clearing invalid technical specs: '{tech_specs}'")

                if should_clear_specs:
                    logger.debug(f"🔧 Clearing technical specs for category: {category}")
                    tech_specs = ""  # Empty string, not None

                fallback_items.append(ExtractedLineItem(
                    original_row_index=row_idx,
                    original_description=description,
                    original_unit=unit,
                    original_quantity=quantity,
                    chunk_id=chunk_info['chunk_id'],
                    final_category=category,
                    final_material=material, 
                    extracted_grade=grade, 
                    extracted_dimensions=thickness,
                    extracted_location=location, 
                    technical_specs=tech_specs, 
                    anomaly_flag=True,
                    anomaly_reason=f"🔧 Strict Inheritance Fallback: {error_reason}", 
                    confidence=confidence,
                    extraction_notes=f'🔧 Strict inheritance fallback - all context inherited from header', 
                    processing_stage='STAGE_3_STRICT_INHERITANCE_FALLBACK', 
                    processing_time=0.001,
                    context_applied=True,  # Always true in fallback
                    extraction_method='STRICT_INHERITANCE_FALLBACK',
                    unit_verified=False, 
                    material_change_detected=False,  # Never in fallback
                    specifications_inherited=verified_header.header_specifications,
                    context_decision_reason=context_decision_reason
                ))
                
            except Exception as fallback_error:
                # Ultimate fallback - still inherit header context
                fallback_items.append(ExtractedLineItem(
                    original_row_index=row_idx, 
                    original_description=description, 
                    original_unit=unit,
                    original_quantity=quantity,
                    chunk_id=chunk_info['chunk_id'], 
                    final_category=verified_header.verified_category,
                    final_material=verified_header.verified_material, 
                    extracted_grade=verified_header.header_specifications.get('grade', ''), 
                    extracted_dimensions=verified_header.header_specifications.get('thickness', ''),
                    extracted_location="Other Building Elements", 
                    technical_specs="Ultimate inheritance fallback", 
                    anomaly_flag=True,
                    anomaly_reason=f"🔧 Ultimate Inheritance Fallback: {error_reason} + {fallback_error}",
                    confidence=80.0, 
                    extraction_notes='🔧 Ultimate inheritance fallback - header context preserved',
                    processing_stage='STAGE_3_ULTIMATE_INHERITANCE_FALLBACK', 
                    processing_time=0.001,
                    context_applied=True,  # Always inherit
                    extraction_method='ULTIMATE_INHERITANCE_FALLBACK',
                    unit_verified=False, 
                    material_change_detected=False,
                    specifications_inherited=verified_header.header_specifications,
                    context_decision_reason='ULTIMATE_INHERITANCE_FALLBACK'
                ))
        
        logger.info(f"🔧 STRICT INHERITANCE FALLBACK: Created {len(fallback_items)} items - ALL inherit header context")
        return fallback_items


def run_stage3_extraction(chunk_info: Dict, verified_header: VerifiedHeader, chunk_items: List[Tuple]) -> List[ExtractedLineItem]:
    """
    Convenience function to run Stage 3 context inheritance extraction.
    
    Args:
        chunk_info: Dictionary containing chunk metadata
        verified_header: VerifiedHeader object from Stage 2
        chunk_items: List of (row_idx, description, unit) tuples
        
    Returns:
        List of ExtractedLineItem objects with context inheritance applied
    """
    async def _run_extraction():
        extractor = Stage3EnhancedContextInheritance()
        return await extractor.extract_chunk_details_enhanced(chunk_info, verified_header, chunk_items)
    
    return asyncio.run(_run_extraction())