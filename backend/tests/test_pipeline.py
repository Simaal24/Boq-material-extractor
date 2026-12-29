"""Runs a real Excel file through the API with a fake AI that skips and reorders answers."""
import io
import re

import openpyxl
import pytest

import app as server
from engine import orchestrator, stage2_verifier, stage3_extractor
from engine.pre_processor import AdvancedBOQExtractor

CONCRETE = "Providing and laying M25 grade reinforced cement concrete including vibrating and curing complete as per drawing 20mm aggregate"
STEEL = "Supplying and fixing Fe500 TMT reinforcement steel bars of all dia including cutting and bending complete"
WALL = "Providing and constructing 200mm thick solid concrete block masonry in cement mortar 1:6 complete including curing"


async def fake_ai(prompt, max_retries=3):
    headers = re.findall(r'^\s*Header \d+ \(Chunk (\d+), Row (\d+)\): "(.*?)" \| Stage1: (\w+) \| (.*?) \| Specs', prompt, re.M)
    if headers:
        # Skip the last heading, and return the ids as text
        return [{"chunk_id": c, "verified_category": cat, "verified_material": mat} for c, _, _, cat, mat in headers[:-1]]
    category = re.search(r"Header Category:\*\* `(\w+)`", prompt).group(1)
    material = re.search(r"Header Material:\*\* `(.*?)`", prompt).group(1)
    items = re.findall(r'^\s*Item (\d+) \(Row (\d+)\): "(.*?)" \| Unit', prompt, re.M)
    answers = [{
        "item_id": int(i), "row_index": int(row), "final_category": category, "final_material": material,
        "extracted_grade": (re.search(r"M\d\d", text) or re.search("M25", "M25")).group() if "CONCRETE" in category else "",
    } for i, row, text in items if "SKIP" not in text]
    return list(reversed(answers))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(server.app.config, "UPLOAD_FOLDER", str(tmp_path))
    monkeypatch.setitem(server.app.config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(server, "initialize_client", lambda key: None)
    monkeypatch.setattr(AdvancedBOQExtractor, "call_gemini_api", lambda self, prompt: None)
    monkeypatch.setattr(stage2_verifier, "generate_content", fake_ai)
    monkeypatch.setattr(stage3_extractor, "generate_content", fake_ai)
    return server.app.test_client()


def run(client, rows):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "BOQ"
    sheet.append(["Sl No", "Description", "Unit", "Quantity"])
    for number, row in enumerate(rows, 1):
        sheet.append([number, *row])
    buffer = io.BytesIO()
    book.save(buffer)
    buffer.seek(0)
    uploaded = client.post("/api/upload", data={"file": (buffer, "boq.xlsx")})
    assert uploaded.status_code == 200, uploaded.json
    path = uploaded.json["analysis"]["file_path"]
    extracted = client.post("/api/extract", json={"file_path": path, "selected_worksheets": ["BOQ"]})
    assert extracted.status_code == 200, extracted.json
    return extracted.json["extraction_data"]["BOQ"]["data"]


ROWS = [
    (CONCRETE, None, None), ("Footings", "Cu.M", 42), ("Columns SKIP", "Cu.M", 18), ("Slabs in M40", "Cu.M", 65),
    (STEEL, None, None), ("Bars for all of the above", "Tonne", 9.8),
    (WALL, None, None), ("Ground floor", "Sq.M", 120),
]


def test_every_row_survives_with_its_own_details(client):
    data = {item["original_description"]: item for item in run(client, ROWS)}
    assert len(data) == len(ROWS)
    assert data["Footings"]["extracted_grade"] == "M25"
    assert "FALLBACK" not in data["Footings"]["processing_stage"]
    assert data["Footings"]["original_unit"] == "cum"
    assert data["Columns SKIP"]["extracted_grade"] == "M25"
    assert data["Columns SKIP"]["original_quantity"].startswith("18")
    assert "FALLBACK" in data["Columns SKIP"]["processing_stage"]
    assert data["Slabs in M40"]["extracted_grade"] == "M40"
    # The AI skipped this heading, so the rule-based result must be used
    assert data["Ground floor"]["final_category"] == "MASONRY_WALL"


def test_carbon_total_from_the_file(client):
    items = [{
        "Category": i["final_category"], "Material": i["final_material"], "Grade": i["extracted_grade"],
        "Specifications": i["technical_specs"] or i["extracted_dimensions"], "Unit": i["original_unit"],
        "Quantity": i["original_quantity"],
    } for i in run(client, ROWS)]
    summary = client.post("/api/summarize", json={"verified_data": items}).json
    book = openpyxl.load_workbook(io.BytesIO(client.get(summary["download_url"]).data))
    assert book.sheetnames == ["Material_Summary", "Verification_Data"]
    result = client.post("/api/carbon/calculate", json={"summary_data": summary["summary_data"]}).json
    by_category = {}
    for row in result["carbon_data"]:
        by_category[row["Category"]] = by_category.get(row["Category"], 0) + row["carbon"]
    assert by_category["REINFORCEMENT_STEEL"] == pytest.approx(9800 * 2.6)
    assert by_category["MASONRY_WALL"] == pytest.approx(120 * 0.2 * 2200 * 0.16)
    assert by_category["STRUCTURE_CONCRETE"] == pytest.approx(60 * 253.428 + 65 * 283.744, rel=1e-3)
    assert result["not_counted"] == 0


def test_long_first_section_keeps_its_heading(client):
    data = run(client, [(CONCRETE, None, None)] + [(f"Part {n}", "cum", 1) for n in range(60)])
    assert len(data) == 61
    assert {item["final_category"] for item in data} == {"STRUCTURE_CONCRETE"}


def test_failed_task_still_returns_its_rows(client, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(orchestrator.Stage3EnhancedContextInheritance, "extract_chunk_details_enhanced", broken)
    assert len(run(client, ROWS)) == len(ROWS)


def test_answers_without_ids_are_not_guessed():
    match = stage3_extractor.Stage3EnhancedContextInheritance._match_answers_to_rows
    rows = [(10, "a", "", ""), (11, "b", "", "")]
    assert match([{"x": 1}], rows) == [None, None]
    assert match([{"x": 1}, {"x": 2}], rows) == [{"x": 1}, {"x": 2}]


def test_api_cannot_read_files_outside_the_upload_folder(client, tmp_path_factory):
    outside = tmp_path_factory.mktemp("private") / "secret.xlsx"
    openpyxl.Workbook().save(outside)
    for path in (str(outside), "../secret.xlsx", ""):
        response = client.post("/api/extract", json={"file_path": path, "selected_worksheets": ["Sheet"]})
        assert response.status_code == 404


def test_other_websites_cannot_call_the_api(client):
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    blocked = client.get("/api/health", headers={"Origin": "https://example.com"})
    assert allowed.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    assert "Access-Control-Allow-Origin" not in blocked.headers
