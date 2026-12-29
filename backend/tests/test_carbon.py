import pandas as pd
import pytest

from engine.carbon_calculation_service import CarbonCalculationService, concrete_grade_key
from engine.carbon_coefficients import CarbonCoefficientsManager
from engine.summarizer import generate_summary_dataframe
from engine.units import canonical_unit, convert, parse_quantity


def carbon(category, material, quantity, unit, grade="", spec=""):
    manager = CarbonCoefficientsManager()
    key = concrete_grade_key(material, grade)
    manager.initialize_concrete_grades(["M25"] + ([key] if key else []))
    return CarbonCalculationService(manager.get_coefficients()).calculate_summary([{
        "Category": category, "Material": material, "Grade": grade,
        "Specification": spec, "Quantity": quantity, "Unit": unit,
    }])[0]


@pytest.mark.parametrize("unit,expected", [
    ("Sq.M", "sqm"), ("Cu.M.", "cum"), ("m³", "cum"), ("CFT", "cft"), ("Sq. Ft.", "sqft"),
    ("M.T.", "MT"), ("Tonnes", "MT"), ("ton", "MT"), ("Qtl", "quintal"), ("R.M.T", "Rmt"),
    ("LS", None), ("", None), (None, None),
])
def test_unit_spellings(unit, expected):
    assert canonical_unit(unit) == expected


def test_conversions():
    assert convert(100, "cft") == ("volume", pytest.approx(2.8317, abs=1e-3))
    assert convert(2, "quintal") == ("mass", 200)
    assert convert(5, "bags") == (None, 0.0)


@pytest.mark.parametrize("text,expected", [
    ("1,250.50", 1250.5), ("1,25,000", 125000), (42, 42), ("LS", None), ("", None), (float("nan"), None),
])
def test_quantities(text, expected):
    assert parse_quantity(text) == expected


def test_steel_is_the_same_in_every_mass_unit():
    results = [carbon("REINFORCEMENT_STEEL", "Reinforcement Bars", q, u)["carbon"]
               for q, u in [(1000, "kg"), (1, "MT"), (1, "ton"), (1, "tonne"), (10, "quintal")]]
    assert results == pytest.approx([2600] * 5)


def test_concrete_in_cubic_feet():
    metric = carbon("STRUCTURE_CONCRETE", "Concrete", 1, "cum", "M25")
    feet = carbon("STRUCTURE_CONCRETE", "Concrete", 35.3146667, "cft", "M25")
    assert feet["carbon"] == pytest.approx(metric["carbon"], rel=1e-6)
    assert metric["carbon_status"] == "calculated"


@pytest.mark.parametrize("args", [
    ("STRUCTURE_CONCRETE", "Concrete", 5, "sqm", "M25"),
    ("REINFORCEMENT_STEEL", "Reinforcement Bars", 5, "Nos"),
    ("REINFORCEMENT_STEEL", "Reinforcement Bars", 5, ""),
    ("PAINTING_FINISHING", "Primer", 100, "sqm"),
])
def test_unusable_rows_are_flagged_not_guessed(args):
    result = carbon(*args)
    assert result["carbon"] == 0
    assert result["carbon_status"] == "not_counted"
    assert result["carbon_notes"]


@pytest.mark.parametrize("grade", ["M45", "M7.5", "1:2:4", ""])
def test_default_mix_is_flagged(grade):
    result = carbon("STRUCTURE_CONCRETE", "Concrete", 1, "cum", grade)
    assert result["carbon"] > 0
    assert result["carbon_status"] == "assumed"


def test_flag_goes_away_once_the_mix_is_entered():
    manager = CarbonCoefficientsManager()
    manager.initialize_concrete_grades(["M45"])
    coefficients = manager.get_coefficients()
    coefficients["Concrete"]["M45"]["cementitious_total"] = 450
    result = CarbonCalculationService(coefficients).calculate_summary([
        {"Category": "STRUCTURE_CONCRETE", "Material": "Concrete", "Grade": "M45", "Quantity": 1, "Unit": "cum"}])[0]
    assert result["carbon_status"] == "calculated"


def test_wall_thickness_and_volume():
    thin = carbon("MASONRY_WALL", "Concrete Blocks", 10, "sqm", spec="400x200x100 mm")["carbon"]
    thick = carbon("MASONRY_WALL", "Concrete Blocks", 10, "sqm", spec="200 mm")["carbon"]
    volume = carbon("MASONRY_WALL", "Concrete Blocks", 2, "cum")["carbon"]
    assert thick == pytest.approx(2 * thin)
    assert volume == pytest.approx(thick)


def test_plaster_thickness_not_in_the_table_is_scaled():
    six = carbon("PLASTERING_WORK", "Cement Plastering", 10, "sqm", "1:4", "6mm")
    twelve = carbon("PLASTERING_WORK", "Cement Plastering", 10, "sqm", "1:4", "12mm")
    assert six["carbon"] == pytest.approx(twelve["carbon"] / 2, rel=0.01)
    assert six["carbon_status"] == "calculated"


def test_summary_keeps_thickness_and_reads_commas():
    rows = [
        {"Category": "MASONRY_WALL", "Material": "Concrete Blocks", "Grade": "1:6", "Specifications": "200 mm", "Unit": "sqm", "Quantity": "1,250"},
        {"Category": "MASONRY_WALL", "Material": "Concrete Blocks", "Grade": "1:6", "Specifications": "100 mm", "Unit": "sqm", "Quantity": "10"},
        {"Category": "STRUCTURE_CONCRETE", "Material": "Concrete", "Grade": "M25", "Specifications": "a", "Unit": "cum", "Quantity": 5},
        {"Category": "STRUCTURE_CONCRETE", "Material": "Concrete", "Grade": "M25", "Specifications": "b", "Unit": "cum", "Quantity": 7},
    ]
    summary = generate_summary_dataframe(pd.DataFrame(rows))
    walls = summary[summary.Category == "MASONRY_WALL"].set_index("Specification").Quantity
    assert walls["200 mm"] == 1250 and walls["100 mm"] == 10
    assert summary[summary.Category == "STRUCTURE_CONCRETE"].Quantity.tolist() == [12]
