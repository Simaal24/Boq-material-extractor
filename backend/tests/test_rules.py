import pytest

from engine.stage1_detector import Stage1EnhancedHeaderDetector

ROWS = [
    # First set
    ("Providing and laying M25 grade reinforced cement concrete in footings including vibrating and curing complete", "STRUCTURE_CONCRETE"),
    ("Providing and laying PCC M10 below foundations", "STRUCTURE_CONCRETE"),
    ("Supplying, cutting, bending and fixing Fe500 TMT reinforcement bars in all RCC work", "REINFORCEMENT_STEEL"),
    ("Providing and fixing shuttering for RCC columns and beams", "FORMWORK_SHUTTERING"),
    ("Centering and formwork to concrete slabs", "FORMWORK_SHUTTERING"),
    ("Earthwork excavation in all soils for foundations up to 1.5m depth", "EXCAVATION_EARTHWORK"),
    ("200mm thick solid concrete block masonry in cement mortar 1:6", "MASONRY_WALL"),
    ("Brick work in cement mortar 1:4 in superstructure", "MASONRY_WALL"),
    ("12mm thick cement plaster 1:4 to internal walls", "PLASTERING_WORK"),
    ("Cement plaster on concrete ceiling surfaces 6mm thick", "PLASTERING_WORK"),
    ("Providing and laying 600x600 vitrified tile flooring over cement mortar bed", "FLOORING_TILE"),
    ("Granite flooring 18mm thick in lobby", "FLOORING_TILE"),
    ("Two coats of acrylic emulsion paint over primer on plastered walls", "PAINTING_FINISHING"),
    ("APP membrane waterproofing on terrace concrete slab", "WATERPROOFING_MEMBRANE"),
    ("Structural steel work in trusses including fabricating and erection", "STEEL_WORKS"),
    ("Flush door shutters 35mm thick with frame", "JOINERY_DOORS"),
    ("Aluminium windows with 6mm toughened glass glazing", "JOINERY_DOORS"),
    ("Wiring for light points in concealed PVC conduit", "MEP_ELECTRICAL"),
    ("CPVC pipe 25mm dia for water supply with fittings", "MEP_PLUMBING"),
    ("Dismantling existing brick wall and carting away debris", "DEMOLITION"),
    # Second set, written after the rules
    ("Filling available excavated earth in trenches and plinth in layers", "EXCAVATION_EARTHWORK"),
    ("Back filling with approved soil around foundations", "EXCAVATION_EARTHWORK"),
    ("Design mix concrete M-30 for raft slab using 20mm granite aggregate", "STRUCTURE_CONCRETE"),
    ("Plain cement concrete 1:4:8 in levelling course", "STRUCTURE_CONCRETE"),
    ("Precast RCC cover slabs for drains", "STRUCTURE_CONCRETE"),
    ("Thermo mechanically treated bars Fe 550D for columns", "REINFORCEMENT_STEEL"),
    ("Steel reinforcement for R.C.C. work including straightening and binding", "REINFORCEMENT_STEEL"),
    ("Fabricating and erecting ISMB beams and channels in mild steel", "STEEL_WORKS"),
    ("MS handrail for staircase with two coats of enamel paint", "STEEL_WORKS"),
    ("AAC block wall 150mm thick with thin bed adhesive", "MASONRY_WALL"),
    ("Half brick partition with RCC band at every fourth course", "MASONRY_WALL"),
    ("Gypsum plaster 13mm on block walls", "PLASTERING_WORK"),
    ("15 mm cement plaster on rough side of brick wall", "PLASTERING_WORK"),
    ("Ceramic tiles in toilet dado up to 2.1m height", "FLOORING_TILE"),
    ("Kota stone flooring 25mm thick over 20mm cement mortar", "FLOORING_TILE"),
    ("Distempering with oil bound washable distemper", "PAINTING_FINISHING"),
    ("Exterior weatherproof acrylic paint on concrete facade", "PAINTING_FINISHING"),
    ("Integral cement based waterproofing for sunken toilets", "WATERPROOFING_MEMBRANE"),
    ("Teak wood door frame 100x65mm", "JOINERY_DOORS"),
    ("UPVC sliding window with mosquito mesh", "JOINERY_DOORS"),
    ("Structural glazing with double glazed units", "GLAZING"),
    ("Supplying and laying 4 core 16 sqmm armoured copper cable", "MEP_ELECTRICAL"),
    ("Wall hung EWC with concealed cistern", "MEP_PLUMBING"),
    ("Demolishing RCC slab manually including stacking steel bars", "DEMOLITION"),
]


@pytest.mark.parametrize("text,expected", ROWS)
def test_category(text, expected):
    assert Stage1EnhancedHeaderDetector().infer_category_from_header(text) == expected
