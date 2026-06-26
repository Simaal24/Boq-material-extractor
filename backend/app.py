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
    initialize_client,
    get_usage_stats,
)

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


@app.route('/api/marketplace/products', methods=['GET'])
def marketplace_products():
    """
    Look up marketplace products for a BOQ row's category, with an optional
    suggested best match scored against the row's material/grade text.

    Query params: category (taxonomy slug, required), material, grade (both optional)
    Response: { mapped, marketplace_category, marketplace_subcategory, products, suggestion }
    """
    from engine import marketplace as mp

    category_slug = request.args.get('category', '')
    material = request.args.get('material', '')
    grade = request.args.get('grade', '') or None

    mapping = mp.get_marketplace_category(category_slug)
    if not mapping:
        return jsonify({
            "mapped": False,
            "marketplace_category": None,
            "marketplace_subcategory": None,
            "products": [],
            "suggestion": None,
        })

    strapi_category, strapi_subcategory = mapping
    raw_products = mp.fetch_products_cached(strapi_category, strapi_subcategory)
    products = [mp.normalize_product(p) for p in raw_products]
    suggestion = mp.suggest_best_match(products, material, grade)

    return jsonify({
        "mapped": True,
        "marketplace_category": strapi_category,
        "marketplace_subcategory": strapi_subcategory,
        "products": products,
        "suggestion": suggestion,
    })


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