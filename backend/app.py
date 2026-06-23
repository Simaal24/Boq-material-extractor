"""
BOQ App Backend - Flask API Server

This server provides the REST API endpoints for the BOQ extraction application.
It handles file uploads, worksheet analysis, and data extraction.
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import logging
import pandas as pd
import asyncio
from werkzeug.utils import secure_filename
import tempfile
from datetime import datetime
import traceback
from dataclasses import asdict

# FIXED: Load .env file from the engine directory where it's actually located
from dotenv import load_dotenv

# Try multiple locations for the .env file
env_locations = [
    os.path.join(os.path.dirname(__file__), 'engine', '.env'),  # /backend/engine/.env
    os.path.join(os.path.dirname(__file__), '.env'),           # /backend/.env
    '.env'  # Current directory
]

env_loaded = False
for env_path in env_locations:
    if os.path.exists(env_path):
        load_dotenv(env_path)
        logging.info(f"✅ Loaded .env file from: {env_path}")
        env_loaded = True
        break

if not env_loaded:
    logging.warning("⚠️ .env file not found in any expected location")
    logging.warning(f"Searched locations: {env_locations}")

# Import our refactored engine modules
from engine import (
    run_initial_analysis,
    FileExtraction,
    WorksheetExtraction,
    initialize_client,
    get_usage_stats,
    generate_summary_dataframe,
    run_complete_boq_processing,
    generate_summary_file
)
from engine.data_structures import ExtractedLineItem, VerifiedHeader
from engine.carbon_coefficients import CarbonCoefficientsManager
from engine.carbon_calculation_service import CarbonCalculationService
from engine.dynamic_coefficient_manager import DynamicCoefficientManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Ensure all engine modules show INFO level logs
logging.getLogger('engine.orchestrator').setLevel(logging.INFO)
logging.getLogger('engine.stage1_detector').setLevel(logging.INFO)
logging.getLogger('engine.stage2_verifier').setLevel(logging.INFO)
logging.getLogger('engine.stage3_extractor').setLevel(logging.INFO)
logging.getLogger('engine.pre_processor').setLevel(logging.INFO)

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=False)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
app.config['GEMINI_API_KEY'] = os.getenv("GEMINI_API_KEY") 

# FIXED: Add debug logging to check if API key is loaded
if app.config['GEMINI_API_KEY']:
    logger.info(f"✅ Gemini API key loaded successfully (length: {len(app.config['GEMINI_API_KEY'])} chars)")
    if app.config['GEMINI_API_KEY'].startswith("AIzaSy"):
        logger.info("✅ API key format looks correct")
    else:
        logger.warning("⚠️ API key doesn't start with 'AIzaSy' - please verify it's correct")
else:
    logger.error("❌ GEMINI_API_KEY not found in environment variables!")
    logger.error("Please check that your .env file contains: GEMINI_API_KEY=your_actual_key")

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# OPTIMIZATION: In-memory cache for analysis results to avoid re-running analysis
analysis_cache = {}

# Cache for per-item extraction detail (populated by /api/process, consumed by /api/download-verification)
items_cache: dict[str, list[dict]] = {}

# Initialize Carbon Analysis components
carbon_coefficients_manager = CarbonCoefficientsManager()
dynamic_coeff_manager = DynamicCoefficientManager()
carbon_service = None  # Will be initialized on first use

# FIXED: Initialize Gemini client on startup with better error handling
try:
    if app.config['GEMINI_API_KEY']:
        gemini_client = initialize_client(app.config['GEMINI_API_KEY'])
        logger.info("🤖 Gemini AI client initialized successfully")
    else:
        logger.error("❌ Cannot initialize Gemini client: API key is missing")
        gemini_client = None
except Exception as e:
    logger.error(f"❌ Gemini client initialization failed: {e}")
    logger.error("AI features will be limited without Gemini client")
    gemini_client = None

# Allowed file extensions
ALLOWED_EXTENSIONS = {'xlsx', 'xls', 'xlsm'}

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def serialize_analysis_result(analysis_result):
    """Convert the analysis result to a JSON-serializable format"""
    try:
        # Convert dataclass to dict
        result_dict = asdict(analysis_result)
        
        # Handle pandas DataFrames in BOQ tables
        for worksheet in result_dict['worksheets']:
            if 'boq_regions' in worksheet:
                for region in worksheet['boq_regions']:
                    # Convert any pandas objects to basic types
                    if 'data' in region:
                        # Convert DataFrame to dict if present
                        region['data'] = region['data'].to_dict('records') if hasattr(region['data'], 'to_dict') else region['data']
        
        return result_dict
    except Exception as e:
        logger.error(f"Error serializing analysis result: {str(e)}")
        return {"error": "Failed to serialize analysis result"}

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint with comprehensive system status"""
    
    # Get Gemini client status
    usage_stats = get_usage_stats()
    gemini_status = "healthy" if "error" not in usage_stats else "error"
    
    # FIXED: Add API key status to health check
    api_key_status = "present" if app.config['GEMINI_API_KEY'] else "missing"
    
    # Test Stage 1 detector availability
    stage1_status = "healthy"
    try:
        from engine import Stage1EnhancedHeaderDetector
        detector = Stage1EnhancedHeaderDetector()
        # Quick test
        test_result = detector.is_main_header("Providing and laying concrete")
        stage1_status = "healthy" if isinstance(test_result, bool) else "error"
    except Exception as e:
        stage1_status = f"error: {str(e)}"
    
    # Test Stage 2 verifier availability
    stage2_status = "healthy"
    try:
        from engine import Stage2EnhancedHeaderVerifier
        verifier = Stage2EnhancedHeaderVerifier(batch_size=1)
        stage2_status = f"healthy (batch_size: {verifier.batch_size})"
    except Exception as e:
        stage2_status = f"error: {str(e)}"
    
    # Test Stage 3 extractor availability
    stage3_status = "healthy"
    try:
        from engine import Stage3EnhancedContextInheritance
        extractor = Stage3EnhancedContextInheritance()
        stage3_status = f"healthy (api_calls: {extractor.api_calls})"
    except Exception as e:
        stage3_status = f"error: {str(e)}"
    
    # Test summarizer availability
    summarizer_status = "healthy"
    try:
        from engine import FixedBOQSummarizer, generate_summary_dataframe
        summarizer = FixedBOQSummarizer()
        summarizer_status = f"healthy (categories: {len(summarizer.category_priority)})"
    except Exception as e:
        summarizer_status = f"error: {str(e)}"
    
    # Test patterns availability
    patterns_status = "healthy"
    try:
        from engine.patterns import BOQ_CATEGORIES
        patterns_count = len(BOQ_CATEGORIES)
        patterns_status = f"healthy ({patterns_count} categories)"
    except Exception as e:
        patterns_status = f"error: {str(e)}"
    
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "BOQ Backend API",
        "components": {
            "gemini_client": {
                "status": gemini_status,
                "api_key_status": api_key_status,
                "usage": usage_stats
            },
            "stage1_detector": {
                "status": stage1_status,
                "description": "Rule-based header detection and chunking"
            },
            "stage2_verifier": {
                "status": stage2_status,
                "description": "AI-powered header verification and correction"
            },
            "stage3_extractor": {
                "status": stage3_status,
                "description": "AI context inheritance for line items"
            },
            "summarizer": {
                "status": summarizer_status,
                "description": "Material aggregation and summary generation"
            },
            "patterns_module": {
                "status": patterns_status,
                "description": "BOQ classification patterns and rules"
            },
            "data_structures": {
                "status": "healthy",
                "description": "ProcessingChunk, ExtractedLineItem, etc."
            }
        },
        "capabilities": [
            "File upload and structure analysis",
            "Stage 1: Rule-based BOQ header detection and chunking", 
            "Stage 2: AI-powered header verification with activity priority",
            "Stage 3: AI context inheritance for line item classification",
            "Material summarization and aggregation by Category, Material, Grade, and Specification",
            "Activity priority classification (work type over materials)",
            "Context preservation and grade inheritance (M25, Fe500, etc.)",
            "Location-only line detection and proper inheritance",
            "Complete 3-stage BOQ processing pipeline",
            "Robust error handling with graceful fallbacks",
            "Gemini AI integration with rate limiting"
        ]
    })

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """
    Step 1: Upload & Pre-processing
    Handles file upload and performs initial analysis
    """
    try:
        # Check if file is present in request
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Validate file type
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Please upload Excel files (.xlsx, .xls, .xlsm)"}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_filename = f"{timestamp}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        file.save(file_path)
        logger.info(f"📁 File uploaded successfully: {unique_filename}")
        logger.info(f"📁 File saved to: {file_path}")
        
        # FIXED: Ensure API key is passed to pre-processor
        api_key = app.config['GEMINI_API_KEY']
        if not api_key:
            logger.warning("⚠️ API key missing - pre-processor will run without AI features")
        else:
            logger.info(f"🤖 API key available for AI processing")
        
        # OPTIMIZATION: Check cache first, only run analysis if not cached
        if file_path in analysis_cache:
            logger.info(f"✅ Using CACHED analysis result for: {unique_filename}")
            analysis_result = analysis_cache[file_path]
        else:
            # Run initial analysis using our refactored engine
            logger.info(f"🚀 Starting initial BOQ analysis for: {unique_filename}")
            analysis_result = run_initial_analysis(
                file_path=file_path,
                gemini_api_key=api_key
            )
            logger.info(f"✅ Initial analysis complete for: {unique_filename}")
            
            # CACHE the analysis result for future use
            analysis_cache[file_path] = analysis_result
            logger.info(f"💾 Analysis result CACHED for: {unique_filename}")
        
        # Serialize the result for JSON response
        serialized_result = serialize_analysis_result(analysis_result)
        
        # Add file path to the response for future operations
        serialized_result['file_path'] = file_path
        serialized_result['original_filename'] = filename
        
        return jsonify({
            "message": "File uploaded and analyzed successfully",
            "analysis": serialized_result
        })
        
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500

@app.route('/api/worksheets/<file_id>', methods=['GET'])
def get_worksheets(file_id):
    """
    Step 2: Worksheet Selection
    Returns available worksheets from the uploaded file
    """
    try:
        # In a production app, you'd retrieve this from a database
        # For now, we'll assume the file_id is the file path
        file_path = file_id  # Simplified for demo
        
        if not os.path.exists(file_path):
            return jsonify({"error": "File not found"}), 404
        
        # OPTIMIZATION: Use cached analysis instead of re-running
        if file_path in analysis_cache:
            logger.info(f"✅ Using CACHED analysis for worksheet info: {os.path.basename(file_path)}")
            analysis_result = analysis_cache[file_path]
        else:
            # Fallback: run analysis if not cached (shouldn't happen in normal flow)
            logger.warning(f"⚠️ No cached analysis found, running fresh analysis for: {os.path.basename(file_path)}")
            analysis_result = run_initial_analysis(
                file_path=file_path,
                gemini_api_key=app.config['GEMINI_API_KEY']
            )
            # Cache it for future use
            analysis_cache[file_path] = analysis_result
        
        # Extract worksheet information
        worksheets = []
        for ws in analysis_result.worksheets:
            worksheets.append({
                "name": ws.name,
                "dimensions": ws.dimensions,
                "has_boq": len(ws.boq_regions) > 0,
                "data_density": ws.data_density,
                "suspected_headers": len(ws.suspected_headers),
                "ai_confidence": ws.boq_regions[0]['confidence'] if ws.boq_regions else 0
            })
        
        return jsonify({
            "worksheets": worksheets,
            "total_count": len(worksheets),
            "file_info": {
                "filename": analysis_result.filename,
                "file_size": analysis_result.file_size,
                "processing_time": analysis_result.processing_time
            }
        })
        
    except Exception as e:
        logger.error(f"Worksheet retrieval error: {str(e)}")
        return jsonify({"error": f"Failed to get worksheets: {str(e)}"}), 500

@app.route('/api/extract', methods=['POST'])
def extract_boq():
    """
    Step 3: Main Extraction
    Extracts BOQ data from selected worksheets using the complete orchestrator pipeline
    """
    try:
        data = request.get_json()
        
        if not data or 'file_path' not in data or 'selected_worksheets' not in data:
            return jsonify({"error": "Missing required parameters"}), 400
        
        file_path = data['file_path']
        selected_worksheets = data['selected_worksheets']
        
        if not os.path.exists(file_path):
            return jsonify({"error": "File not found"}), 404
        
        # FIXED: Check if Gemini client is available before processing
        if not app.config['GEMINI_API_KEY']:
            return jsonify({"error": "Gemini API key not configured. Please check your .env file."}), 500
        
        logger.info(f"🚀 Starting 3-stage BOQ extraction for sheets: {selected_worksheets}")
        logger.info(f"📄 Processing file: {file_path}")
        
        # Run the complete BOQ processing pipeline using orchestrator
        logger.info(f"🔄 Initializing async event loop for parallel processing...")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            # OPTIMIZATION: Get cached analysis to pass to orchestrator
            cached_analysis = analysis_cache.get(file_path)
            if cached_analysis:
                logger.info(f"🚀 Running complete BOQ processing pipeline with CACHED analysis...")
            else:
                logger.warning(f"⚠️ No cached analysis found, running without cache...")
            
            results = loop.run_until_complete(
                run_complete_boq_processing(file_path, selected_worksheets, app.config['GEMINI_API_KEY'], cached_analysis)
            )
            logger.info(f"✅ BOQ processing pipeline completed")
        finally:
            loop.close()
        
        # Check if there was an error
        if "error" in results:
            return jsonify({"error": results["error"]}), 500
        
        # Extract results and statistics
        extraction_results = results.get("extraction_results", {})
        overall_stats = results.get("overall_stats", {})
        
        logger.info(f"📊 EXTRACTION RESULTS SUMMARY:")
        logger.info(f"   📋 Sheets processed: {overall_stats.get('total_sheets_processed', 0)}/{overall_stats.get('total_sheets_requested', 0)}")
        logger.info(f"   📊 Success rate: {overall_stats.get('processing_success_rate', 0):.1%}")
        
        # Format response for frontend
        extracted_tables = []
        total_rows = 0
        
        for sheet_name, sheet_result in extraction_results.items():
            if "error" not in sheet_result:
                data_items = sheet_result.get("data", [])
                stats = sheet_result.get("stats", {})
                
                logger.info(f"   ✅ Sheet '{sheet_name}': {len(data_items)} items extracted")
                
                table_data = {
                    "worksheet_name": sheet_name,
                    "data_count": len(data_items),
                    "stats": stats,
                    "extraction_notes": f"Extracted {len(data_items)} items with 3-stage AI processing"
                }
                extracted_tables.append(table_data)
                total_rows += len(data_items)
            else:
                logger.warning(f"   ❌ Sheet '{sheet_name}': {sheet_result.get('error', 'Unknown error')}")
        
        logger.info(f"✅ Extraction complete: {overall_stats.get('total_sheets_processed', 0)} sheets, {total_rows} total items")
        
        return jsonify({
            "message": f"Successfully processed {overall_stats.get('total_sheets_processed', 0)} worksheets",
            "extracted_tables": extracted_tables,
            "total_rows": total_rows,
            "overall_stats": overall_stats,
            "extraction_data": extraction_results,  # Full data for verification step
            "ready_for_verification": True
        })
        
    except Exception as e:
        logger.error(f"Extraction error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Extraction failed: {str(e)}"}), 500

@app.route('/api/verify', methods=['POST'])
def verify_data():
    """
    Step 4: Verification & Correction
    Placeholder for data verification and correction
    """
    try:
        data = request.get_json()
        
        # This would integrate with the AI enrichment module
        # For now, return a placeholder response
        
        return jsonify({
            "message": "Data verification completed",
            "verified_rows": data.get('row_count', 0),
            "corrections_applied": 0,
            "ready_for_summarization": True
        })
        
    except Exception as e:
        logger.error(f"Verification error: {str(e)}")
        return jsonify({"error": f"Verification failed: {str(e)}"}), 500

@app.route('/api/summarize', methods=['POST'])
def summarize_results():
    """
    Step 5: Final Summarization
    Generates material summary from verified BOQ data using orchestrator
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        # Get the corrected/verified data from the frontend
        corrected_data = data.get('verified_data', [])
        
        if not corrected_data:
            return jsonify({"error": "No verified data provided"}), 400
        
        logger.info(f"📊 Generating summary for {len(corrected_data)} verified items")
        logger.info(f"📊 Sample data: {corrected_data[0] if corrected_data else 'No data'}")
        logger.info(f"📊 Data columns: {list(corrected_data[0].keys()) if corrected_data else 'No columns'}")
        
        # Sanitize corrected_data to ensure JSON serializable types
        sanitized_data = []
        for item in corrected_data:
            sanitized_item = {}
            for key, value in item.items():
                # Convert pandas/numpy types to native Python types
                if hasattr(value, 'item'):  # numpy/pandas scalar
                    sanitized_item[key] = value.item()
                elif pd.isna(value):  # Handle NaN values
                    sanitized_item[key] = None
                else:
                    sanitized_item[key] = value
            sanitized_data.append(sanitized_item)
        
        # Generate the summary Excel file using orchestrator
        excel_file = generate_summary_file(sanitized_data)
        
        # For now, we'll save it temporarily and provide download info
        # In a production app, you might store this in cloud storage
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_filename = f"material_summary_{timestamp}.xlsx"
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
        
        # Save the BytesIO content to a temporary file
        with open(temp_path, 'wb') as f:
            f.write(excel_file.getvalue())
        
        # Calculate summary statistics (simplified - no amounts)
        summary_groups = 0
        total_quantity = 0.0
        summary_df = pd.DataFrame()  # Initialize empty DataFrame
        
        if sanitized_data:
            df = pd.DataFrame(sanitized_data)
            summary_df = generate_summary_dataframe(df)
            summary_groups = int(len(summary_df))  # All rows are material groups (no totals row)
            
            # Extract total quantity (convert to native Python types for JSON serialization)
            if 'Quantity' in summary_df.columns:
                qty_sum = summary_df['Quantity'].sum()
                total_quantity = float(qty_sum) if not pd.isna(qty_sum) else 0.0
        
        logger.info(f"✅ Simplified summary generated: {summary_groups} material groups, {total_quantity} total quantity")
        
        # Convert summary DataFrame to JSON-serializable format for frontend display
        summary_data = []
        if not summary_df.empty:
            summary_data = summary_df.to_dict('records')
            logger.info(f"📊 Summary data for frontend: {len(summary_data)} records")
        
        return jsonify({
            "message": "Simplified material summary generated successfully",
            "summary_groups": summary_groups,
            "total_quantity": total_quantity,
            "input_rows": len(sanitized_data),
            "ready_for_download": True,
            "download_url": f"/api/download/{temp_filename}",
            "file_name": temp_filename,
            "summary_data": summary_data  # Add actual summary data for frontend
        })
        
    except Exception as e:
        logger.error(f"Summarization error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Summarization failed: {str(e)}"}), 500

@app.route('/api/download/<filename>', methods=['GET'])
def download_file(filename):
    """
    Step 6: Download
    Serves generated Excel files
    """
    try:
        # Security check - ensure filename is safe
        if not filename.endswith('.xlsx') or '..' in filename or '/' in filename:
            return jsonify({"error": "Invalid filename"}), 400

        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        if not os.path.exists(file_path):
            return jsonify({"error": "File not found"}), 404

        # Serve the Excel file
        return send_file(
            file_path,
            as_attachment=True,
            download_name=filename,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )

    except Exception as e:
        logger.error(f"Download error: {str(e)}")
        return jsonify({"error": f"Download failed: {str(e)}"}), 500

@app.route('/api/carbon/calculate', methods=['POST'])
def calculate_carbon():
    """
    Carbon Analysis: Calculate carbon emissions for BOQ summary data
    """
    global carbon_service

    try:
        data = request.get_json()

        if not data or 'summary_data' not in data:
            return jsonify({"error": "No summary data provided"}), 400

        summary_data = data['summary_data']

        logger.info(f"🌱 Calculating carbon emissions for {len(summary_data)} items")

        # First pass: identify all concrete grades
        concrete_grades = set()
        has_items_without_grade = False

        for item in summary_data:
            category = item.get('Category', 'OTHERS')
            if category == 'STRUCTURE_CONCRETE':
                material = item.get('Material', '')
                grade = item.get('Grade', '')

                # Try to extract grade from material if not in Grade field
                if not grade and material:
                    import re
                    match = re.search(r'M[-\s]?(\d{2})', material.upper())
                    if match:
                        grade = f"M{match.group(1)}"

                if grade:
                    concrete_grades.add(grade)
                else:
                    # Track if there are items without grade
                    has_items_without_grade = True

        # Add default grade if there are items without grade
        # Use "M25 (Default)" to keep it separate from actual M25
        if has_items_without_grade:
            if 'M25' in concrete_grades:
                # If M25 already exists, use a different key for default
                concrete_grades.add('M25_DEFAULT')
                logger.info(f"🌱 Adding M25_DEFAULT for items without grade (M25 already exists)")
            else:
                # If M25 doesn't exist, we can use M25 for both
                concrete_grades.add('M25')
                logger.info(f"🌱 Adding M25 as default for items without grade")

        # Initialize concrete grade coefficients before creating service
        if concrete_grades:
            carbon_coefficients_manager.initialize_concrete_grades(list(concrete_grades))
            logger.info(f"🌱 Initialized {len(concrete_grades)} concrete grades: {concrete_grades}")

        # Initialize or update service with coefficients and dynamic manager
        coefficients = carbon_coefficients_manager.get_coefficients()

        if carbon_service is None:
            # First time - create service
            carbon_service = CarbonCalculationService(coefficients, dynamic_coeff_manager)
            logger.info("🌱 Created new carbon calculation service")
        else:
            # Service exists - just update coefficients
            carbon_service.update_coefficients(coefficients)
            carbon_service.dynamic_manager = dynamic_coeff_manager
            logger.info("🌱 Updated existing carbon calculation service with new coefficients")

        # Calculate carbon for each item using new service
        carbon_data = carbon_service.calculate_summary(summary_data)

        # Calculate total emissions
        total_carbon = sum(item.get("carbon", 0) for item in carbon_data)

        logger.info(f"✅ Carbon calculation complete: {total_carbon / 1000:.2f} Ton CO₂e")

        return jsonify({
            "message": "Carbon emissions calculated successfully",
            "carbon_data": carbon_data,
            "total_carbon_kg": total_carbon,
            "total_carbon_tons": total_carbon / 1000
        })

    except Exception as e:
        logger.error(f"Carbon calculation error: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Carbon calculation failed: {str(e)}"}), 500

@app.route('/api/carbon/coefficients', methods=['GET'])
def get_carbon_coefficients():
    """
    Carbon Analysis: Get current carbon coefficients
    """
    try:
        coefficients = carbon_coefficients_manager.get_coefficients()

        return jsonify({
            "message": "Coefficients retrieved successfully",
            "coefficients": coefficients
        })

    except Exception as e:
        logger.error(f"Error retrieving coefficients: {str(e)}")
        return jsonify({"error": f"Failed to retrieve coefficients: {str(e)}"}), 500

@app.route('/api/carbon/coefficients', methods=['POST'])
def update_carbon_coefficients():
    """
    Carbon Analysis: Update carbon coefficients with user-provided values
    """
    global carbon_service

    try:
        data = request.get_json()

        if not data or 'coefficients' not in data:
            return jsonify({"error": "No coefficients provided"}), 400

        new_coefficients = data['coefficients']

        logger.info("🌱 Updating carbon coefficients")

        # Update the coefficients in manager
        success = carbon_coefficients_manager.update_coefficients(new_coefficients)

        if success:
            # Update service with new coefficients
            if carbon_service is not None:
                carbon_service.update_coefficients(new_coefficients)

            return jsonify({
                "message": "Coefficients updated successfully",
                "coefficients": carbon_coefficients_manager.get_coefficients()
            })
        else:
            return jsonify({"error": "Failed to update coefficients"}), 500

    except Exception as e:
        logger.error(f"Error updating coefficients: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Failed to update coefficients: {str(e)}"}), 500

@app.route('/api/carbon/dynamic-coefficients/summary', methods=['GET'])
def get_dynamic_coefficients_summary():
    """
    Get summary of all undefined items across all categories
    """
    try:
        summary = dynamic_coeff_manager.get_all_summary()

        return jsonify({
            "message": "Dynamic coefficients summary retrieved successfully",
            "summary": summary
        })

    except Exception as e:
        logger.error(f"Error getting dynamic coefficients summary: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Failed to get summary: {str(e)}"}), 500


@app.route('/api/carbon/dynamic-coefficients/<category>', methods=['GET'])
def get_category_dynamic_coefficients(category):
    """
    Get all undefined items for a specific category (NOT aggregated)

    Args:
        category: BOQ category (e.g., "FLOORING_TILE", "MASONRY_WALL")

    Returns:
        Individual BOQ items that need coefficients, with their specific quantities
    """
    try:
        category_data = dynamic_coeff_manager.get_category_items(category)

        return jsonify({
            "message": f"Dynamic coefficients for {category} retrieved successfully",
            "data": category_data
        })

    except Exception as e:
        logger.error(f"Error getting category dynamic coefficients: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Failed to get category coefficients: {str(e)}"}), 500


@app.route('/api/carbon/dynamic-coefficients/<category>', methods=['POST'])
def set_category_dynamic_coefficients(category):
    """
    Set user-defined coefficients for materials in a category

    Request body:
    {
        "coefficients": {
            "material_key": emission_factor_value,
            ...
        }
    }
    """
    global carbon_service

    try:
        data = request.get_json()

        if not data or 'coefficients' not in data:
            return jsonify({"error": "No coefficients provided"}), 400

        coefficients = data['coefficients']

        logger.info(f"🔧 Setting dynamic coefficients for {category}: {len(coefficients)} materials")

        # Set the coefficients
        results = dynamic_coeff_manager.bulk_set_coefficients(category, coefficients)

        # Export to standard coefficient structure
        exported = dynamic_coeff_manager.export_to_coefficient_structure()

        # Merge with main coefficients
        current_coeffs = carbon_coefficients_manager.get_coefficients()

        for coeff_category, cat_data in exported.items():
            if coeff_category not in current_coeffs:
                current_coeffs[coeff_category] = {}
            if 'custom_materials' not in current_coeffs[coeff_category]:
                current_coeffs[coeff_category]['custom_materials'] = {}

            current_coeffs[coeff_category]['custom_materials'].update(
                cat_data.get('custom_materials', {})
            )

        # Update coefficient manager
        carbon_coefficients_manager.update_coefficients(current_coeffs)

        # Update service if it exists
        if carbon_service is not None:
            carbon_service.update_coefficients(current_coeffs)
            # Also update the dynamic manager reference
            carbon_service.dynamic_manager = dynamic_coeff_manager

        # Get updated category data
        updated_data = dynamic_coeff_manager.get_category_undefined_materials(category)

        return jsonify({
            "message": f"Successfully updated {len(coefficients)} coefficients for {category}",
            "results": results,
            "updated_data": updated_data
        })

    except Exception as e:
        logger.error(f"Error setting dynamic coefficients: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Failed to set coefficients: {str(e)}"}), 500


@app.route('/api/carbon/dynamic-coefficients/clear/<category>', methods=['DELETE'])
def clear_category_dynamic_coefficients(category):
    """
    Clear all dynamic coefficients for a category
    """
    try:
        dynamic_coeff_manager.clear_category(category)

        return jsonify({
            "message": f"Cleared all dynamic coefficients for {category}"
        })

    except Exception as e:
        logger.error(f"Error clearing dynamic coefficients: {str(e)}")
        return jsonify({"error": f"Failed to clear coefficients: {str(e)}"}), 500


@app.route('/api/carbon/dynamic-coefficients/clear-all', methods=['DELETE'])
def clear_all_dynamic_coefficients():
    """
    Clear all dynamic coefficients across all categories
    """
    try:
        dynamic_coeff_manager.clear_all()

        return jsonify({
            "message": "Cleared all dynamic coefficients"
        })

    except Exception as e:
        logger.error(f"Error clearing all dynamic coefficients: {str(e)}")
        return jsonify({"error": f"Failed to clear all coefficients: {str(e)}"}), 500


# ── New clean endpoints (Phase B6) ───────────────────────────────────────────

@app.route('/api/process', methods=['POST'])
def process_boq():
    """
    Combined endpoint: extract + carbon calculate → WorkbenchPayload.
    Replaces the old extract → summarize → carbon/calculate 3-call chain.

    Request body: { file_path: str, selected_worksheets: [str] }
    Response: WorkbenchPayload (rows, totals, warnings)
    """
    try:
        data = request.get_json()
        if not data or 'file_path' not in data or 'selected_worksheets' not in data:
            return jsonify({"error": "Missing required parameters: file_path, selected_worksheets"}), 400

        file_path = data['file_path']
        selected_worksheets = data['selected_worksheets']

        if not os.path.exists(file_path):
            return jsonify({"error": "File not found — re-upload the file"}), 404

        api_key = app.config.get('GEMINI_API_KEY')
        if not api_key:
            return jsonify({"error": "Gemini API key not configured"}), 500

        from engine.pipeline import run_pipeline

        cached_analysis = analysis_cache.get(file_path)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            payload = loop.run_until_complete(
                run_pipeline(file_path, selected_worksheets, api_key, cached_analysis)
            )
        finally:
            loop.close()

        if "error" in payload:
            return jsonify({"error": payload["error"]}), 500

        # Cache per-item detail for Excel download; also return to frontend for All Items tab
        item_details = payload.pop("_item_details", [])
        logger.info(f"item_details from pipeline: {len(item_details)} entries")
        if item_details:
            items_cache[file_path] = item_details
            logger.info(f"✅ Cached {len(item_details)} item details for {os.path.basename(file_path)}")
        else:
            logger.warning(f"⚠️ No item_details returned by pipeline — Excel download will fail")

        payload["item_details"] = item_details
        return jsonify(payload)

    except Exception as e:
        logger.error(f"Process error: {e}\n{traceback.format_exc()}")
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


@app.route('/api/download-verification', methods=['GET'])
def download_verification():
    """
    Return an Excel verification file matching the original BOQ extractor format.
    One tab per worksheet + a Summary tab.
    Columns (original order): Category | Material | Grade | Specifications | Unit | Quantity | Description | A1A3 (kgCO2e)
    """
    try:
        import io
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        from collections import defaultdict
        from engine.taxonomy import TAXONOMY, GROUP_DISPLAY

        file_path = request.args.get("file_path", "")
        details   = items_cache.get(file_path, [])

        if not details:
            return jsonify({"error": "No cached item data — run /api/process first"}), 404

        # ── Style helpers ─────────────────────────────────────────────────────
        thin   = Side(style="thin", color="D1D5DB")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        # Teal zone (AI-extracted): matches original teal-50 / teal-700 theme
        TEAL_HDR  = PatternFill("solid", fgColor="0D9488")   # teal-600
        TEAL_FONT = Font(bold=True, color="FFFFFF", size=10)
        TEAL_CELL = PatternFill("solid", fgColor="F0FDFA")   # teal-50

        # Gray zone (original BOQ data): matches original gray-50 / gray-600 theme
        GRAY_HDR  = PatternFill("solid", fgColor="6B7280")   # gray-500
        GRAY_FONT = Font(bold=True, color="FFFFFF", size=10)
        GRAY_CELL = PatternFill("solid", fgColor="F9FAFB")   # gray-50

        # A1A3 zone (new carbon column): green accent
        GREEN_HDR  = PatternFill("solid", fgColor="059669")  # emerald-600
        GREEN_FONT = Font(bold=True, color="FFFFFF", size=10)
        GREEN_CELL = PatternFill("solid", fgColor="ECFDF5")  # emerald-50

        # Worksheet separator row
        SEP_FILL = PatternFill("solid", fgColor="F3F4F6")    # gray-100
        SEP_FONT = Font(bold=True, color="374151", size=9)   # gray-700

        # Column definitions — (header, width, zone)
        # zone: "ai" = teal, "orig" = gray, "carbon" = green
        COLS = [
            ("Category",       22, "ai"),
            ("Material",       22, "ai"),
            ("Grade",          10, "ai"),
            ("Specifications", 32, "ai"),
            ("Unit",            8, "orig"),
            ("Quantity",       12, "orig"),
            ("Description",    62, "orig"),
            ("A1A3 (kgCO2e)",  16, "carbon"),
        ]
        N = len(COLS)

        # ── Group items by sheet ──────────────────────────────────────────────
        sheets_order: list[str] = []
        by_sheet: dict[str, list[dict]] = defaultdict(list)
        for item in details:
            sname = item.get("sheet", "Unknown")
            if sname not in by_sheet:
                sheets_order.append(sname)
            by_sheet[sname].append(item)

        wb = openpyxl.Workbook()
        wb.remove(wb.active)   # remove default blank sheet

        def _write_header_row(ws, row_num):
            for ci, (hdr, w, zone) in enumerate(COLS, 1):
                cell = ws.cell(row=row_num, column=ci, value=hdr)
                if zone == "ai":
                    cell.fill = TEAL_HDR; cell.font = TEAL_FONT
                elif zone == "orig":
                    cell.fill = GRAY_HDR; cell.font = GRAY_FONT
                else:
                    cell.fill = GREEN_HDR; cell.font = GREEN_FONT
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = border
                ws.column_dimensions[get_column_letter(ci)].width = w
            ws.row_dimensions[row_num].height = 28

        def _write_item_row(ws, row_num, item, sno):
            cat   = item.get("category", "other")
            specs = item.get("dimensions") or item.get("specs") or ""
            a1a3  = item.get("a1a3_kgco2e", 0) or 0
            nf    = item.get("needs_factor", False)

            vals = [
                cat,
                item.get("material", ""),
                item.get("grade", "") or "",
                specs,
                item.get("unit", ""),
                item.get("quantity", ""),
                item.get("description", ""),
                round(a1a3, 3) if a1a3 else "",
            ]

            alt = (sno % 2 == 0)
            for ci, (val, (_, _, zone)) in enumerate(zip(vals, COLS), 1):
                cell = ws.cell(row=row_num, column=ci, value=val)
                cell.border = border
                cell.alignment = Alignment(vertical="center", wrap_text=(ci == 7))

                if ci == 8:  # A1A3 column
                    if a1a3 and a1a3 > 0:
                        cell.fill = GREEN_CELL
                        cell.font = Font(bold=True, size=9, color="065F46")
                    elif nf:
                        cell.fill = PatternFill("solid", fgColor="FEF3C7")  # amber-100
                        cell.font = Font(size=9, color="92400E")
                        cell.value = "needs factor"
                elif zone == "ai":
                    cell.fill = TEAL_CELL if not alt else PatternFill("solid", fgColor="E6FFFA")
                    cell.font = Font(size=9)
                    if ci == 1:  # Category bold
                        cell.font = Font(bold=True, size=9, color="0F766E")
                else:
                    cell.fill = GRAY_CELL if not alt else PatternFill("solid", fgColor="F3F4F6")
                    cell.font = Font(size=9, color="374151")

            ws.row_dimensions[row_num].height = 15

        # ── One tab per worksheet ─────────────────────────────────────────────
        for sheet_name in sheets_order:
            items = by_sheet[sheet_name]
            # Excel sheet name max 31 chars
            safe_name = sheet_name[:31]
            ws = wb.create_sheet(title=safe_name)

            # Title row
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=N)
            title_cell = ws.cell(row=1, column=1, value=f"Worksheet: {sheet_name}  ({len(items)} items)")
            title_cell.font  = Font(bold=True, size=11, color="1F2937")
            title_cell.fill  = SEP_FILL
            title_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
            ws.row_dimensions[1].height = 22

            _write_header_row(ws, 2)
            ws.freeze_panes = "A3"

            for sno, item in enumerate(items, 1):
                _write_item_row(ws, sno + 2, item, sno)

            # Totals row at the bottom
            total_a1a3 = sum(it.get("a1a3_kgco2e", 0) or 0 for it in items)
            tr = len(items) + 3
            ws.cell(row=tr, column=6, value="TOTAL").font = Font(bold=True, size=9)
            tc = ws.cell(row=tr, column=8, value=round(total_a1a3, 1))
            tc.font = Font(bold=True, size=10, color="065F46")
            tc.fill = GREEN_CELL
            tc.border = border
            tc.alignment = Alignment(horizontal="center", vertical="center")
            ws.row_dimensions[tr].height = 18

        # ── Summary tab ───────────────────────────────────────────────────────
        ws_sum = wb.create_sheet(title="Summary")

        GROUP_COLOURS = {
            "civil_structure":  "D1FAE5",
            "masonry_plaster":  "DBEAFE",
            "finishes":         "FCE7F3",
            "envelope":         "FEF3C7",
            "mep":              "EDE9FE",
            "site_external":    "F5F5F4",
            "other":            "F3F4F6",
        }

        SUM_COLS = [
            ("Category",       24), ("Group",   20), ("Items", 8),
            ("A1A3 (kgCO2e)", 18), ("A1A3 (tCO2e)", 14), ("Needs Factor", 13),
        ]
        for ci, (h, w) in enumerate(SUM_COLS, 1):
            cell = ws_sum.cell(row=1, column=ci, value=h)
            cell.fill      = TEAL_HDR
            cell.font      = TEAL_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border    = border
            ws_sum.column_dimensions[get_column_letter(ci)].width = w
        ws_sum.row_dimensions[1].height = 28
        ws_sum.freeze_panes = "A2"

        cat_totals: dict = defaultdict(lambda: {"count": 0, "a1a3": 0.0, "group": "other"})
        for item in details:
            cat = item.get("category", "other")
            cat_totals[cat]["count"] += 1
            cat_totals[cat]["a1a3"]  += item.get("a1a3_kgco2e", 0) or 0
            cat_totals[cat]["group"]  = TAXONOMY.get(cat, TAXONOMY["other"]).get("group", "other")

        for ri2, (cat, t) in enumerate(sorted(cat_totals.items(), key=lambda x: -x[1]["a1a3"]), start=2):
            group = t["group"]
            nf = any(it.get("needs_factor") for it in details if it.get("category") == cat)
            row_vals = [
                cat,
                GROUP_DISPLAY.get(group, group),
                t["count"],
                round(t["a1a3"], 1),
                round(t["a1a3"] / 1000, 3),
                "YES" if nf else "",
            ]
            gfill = PatternFill("solid", fgColor=GROUP_COLOURS.get(group, "F3F4F6"))
            for ci, val in enumerate(row_vals, 1):
                cell = ws_sum.cell(row=ri2, column=ci, value=val)
                cell.border = border
                cell.alignment = Alignment(vertical="center")
                if ci == 1:
                    cell.fill = gfill
                    cell.font = Font(bold=True, size=9)
                elif ci == 4 and t["a1a3"] > 0:
                    cell.fill = GREEN_CELL
                    cell.font = Font(bold=True, size=9, color="065F46")
                elif ci == 6 and nf:
                    cell.fill = PatternFill("solid", fgColor="FEF3C7")
                    cell.font = Font(size=9, color="92400E")
            ws_sum.row_dimensions[ri2].height = 16

        buf = io.BytesIO()
        wb.save(buf)
        buf.seek(0)

        fname = f"verification_{os.path.splitext(os.path.basename(file_path))[0]}_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
        return send_file(buf, as_attachment=True, download_name=fname,
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    except Exception as e:
        logger.error(f"Download error: {e}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/coefficients', methods=['GET'])
def get_coefficients():
    """Return all emission factors and mix designs from coefficients.py."""
    from engine.coefficients import EMISSION_FACTORS, CONCRETE_MIX_DESIGNS
    return jsonify({
        "factors": EMISSION_FACTORS,
        "mix_designs": CONCRETE_MIX_DESIGNS,
    })


@app.route('/api/coefficients', methods=['PUT'])
def update_coefficient():
    """
    Update a single emission factor at runtime.
    Body: { "key": "cement", "value": 0.90 }
    """
    from engine import coefficients as coeff_module
    data = request.get_json()
    if not data or 'key' not in data or 'value' not in data:
        return jsonify({"error": "Body must contain 'key' and 'value'"}), 400
    key = data['key']
    value = float(data['value'])
    if key not in coeff_module.EMISSION_FACTORS:
        return jsonify({"error": f"Unknown coefficient key: {key}"}), 404
    coeff_module.EMISSION_FACTORS[key]['value'] = value
    logger.info(f"Coefficient updated: {key} = {value}")
    return jsonify({"updated": True, "key": key, "value": value})


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({"error": "File too large. Maximum size is 50MB"}), 413

@app.errorhandler(404)
def not_found(e):
    """Handle not found error"""
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server error"""
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    logger.info("🚀 Starting BOQ Backend API Server...")
    logger.info(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    logger.info(f"📏 Max file size: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024)}MB")
    
    # FIXED: Add final status check
    if app.config['GEMINI_API_KEY']:
        logger.info("✅ Server starting with Gemini AI enabled")
    else:
        logger.warning("⚠️ Server starting WITHOUT Gemini AI (check .env file)")
        logger.warning("🔧 Place your .env file in the /backend/engine/ folder with: GEMINI_API_KEY=your_actual_key")
    
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)