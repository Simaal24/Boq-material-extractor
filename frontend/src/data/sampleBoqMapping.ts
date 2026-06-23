
export interface ConsolidatedRow {
  id: string;
  sdGroup: string;
  sdGroupAccent: string;
  sdCategory: string;
  mappedMaterial: string;
  grade: string | null;
  unit: string;
  totalQty: number;
  marketplaceCategory: string | null;
  subCategory?: string | null;
  productMatch: string | null;
  productBrand: string | null;
  carbonFactor: number;
  carbonUnit: string;
  factorSource: string;
  confidence: 'high' | 'medium' | 'low';
  children: { description: string; qty: number; unit: string; section: string }[];
  _origin?: string;
}

export const SAMPLE_CONSOLIDATED_ROWS: ConsolidatedRow[] = [
  {
    id: 'pcc_m10', sdGroup: 'Civil Works', sdGroupAccent: '#916AAC', sdCategory: 'Structural Concrete',
    mappedMaterial: 'Plain Cement Concrete (PCC)', grade: 'M10', unit: 'cum', totalQty: 3370,
    marketplaceCategory: 'Cement', productMatch: 'ACC RMC M10', productBrand: 'ACC',
    carbonFactor: 245, carbonUnit: 'kgCO2e/cum', factorSource: 'EDGE', confidence: 'high',
    children: [
      { description: 'PCC M10 below isolated footings, tower raft, stitch raft & grade slab', qty: 1789, unit: 'cum', section: 'Substructure' },
      { description: 'PCC M10 below retaining wall raft', qty: 70, unit: 'cum', section: 'Substructure' },
      { description: 'PCC M10 below UG sump, STP & water retaining structures', qty: 106, unit: 'cum', section: 'Substructure' },
      { description: 'Plum concrete M10 (60:40 concrete:boulder) for levelling', qty: 1405, unit: 'cum', section: 'Substructure' },
    ],
  },
  {
    id: 'rcc_m30_sub', sdGroup: 'Civil Works', sdGroupAccent: '#916AAC', sdCategory: 'Structural Concrete',
    mappedMaterial: 'M30 Concrete', grade: 'M30', unit: 'cum', totalQty: 6824,
    marketplaceCategory: 'Cement', productMatch: 'UltraTech RMC M30', productBrand: 'UltraTech',
    carbonFactor: 345, carbonUnit: 'kgCO2e/cum', factorSource: 'EDGE', confidence: 'high',
    children: [
      { description: 'Tower raft / lift core raft / shear blocks', qty: 1200, unit: 'cum', section: 'Substructure' },
      { description: 'Isolated / combined footings all shapes', qty: 2091, unit: 'cum', section: 'Substructure' },
      { description: 'Stitched raft', qty: 767, unit: 'cum', section: 'Substructure' },
      { description: 'Grade slab', qty: 1483, unit: 'cum', section: 'Substructure' },
      { description: 'Retaining wall raft all profiles', qty: 389, unit: 'cum', section: 'Substructure' },
      { description: 'Retaining walls all profiles', qty: 894, unit: 'cum', section: 'Substructure' },
    ],
  },
  {
    id: 'rcc_m30_super', sdGroup: 'Civil Works', sdGroupAccent: '#916AAC', sdCategory: 'Structural Concrete',
    mappedMaterial: 'M30 Concrete', grade: 'M30', unit: 'cum', totalQty: 15531,
    marketplaceCategory: 'Cement', productMatch: 'UltraTech RMC M30', productBrand: 'UltraTech',
    carbonFactor: 345, carbonUnit: 'kgCO2e/cum', factorSource: 'EDGE', confidence: 'high',
    children: [
      { description: 'RCC columns — 2nd to 5th floor level', qty: 3038, unit: 'cum', section: 'Superstructure' },
      { description: 'RCC columns — 6th to 10th floor level', qty: 3797, unit: 'cum', section: 'Superstructure' },
      { description: 'RCC columns — 11th to 15th floor level', qty: 3797, unit: 'cum', section: 'Superstructure' },
      { description: 'RCC columns — 16th to 19th floor & terrace', qty: 3124, unit: 'cum', section: 'Superstructure' },
      { description: 'Shear walls — all floor levels', qty: 1775, unit: 'cum', section: 'Superstructure' },
    ],
  },
  {
    id: 'rebar_fe550', sdGroup: 'Civil Works', sdGroupAccent: '#916AAC', sdCategory: 'Reinforcement & Structural Steel',
    mappedMaterial: 'TMT Rebar (Fe 500)', grade: 'Fe 550', unit: 't', totalQty: 4103,
    marketplaceCategory: 'Steel', productMatch: 'Tata Tiscon SD', productBrand: 'Tata Steel',
    carbonFactor: 1820, carbonUnit: 'kgCO2e/t', factorSource: 'IFC', confidence: 'high',
    children: [
      { description: 'TMT Fe 550 high yield strength deformed bars — all structural elements', qty: 4100, unit: 'MT', section: 'Substructure + Superstructure' },
      { description: 'Reinforcement steel for drain wall & bottom slab', qty: 3.1, unit: 'MT', section: 'External Works' },
    ],
  },
  {
    id: 'block_200', sdGroup: 'Masonry & Plaster', sdGroupAccent: '#7CA3EE', sdCategory: 'Wall Blocks & Bricks',
    mappedMaterial: 'Solid Concrete Block', grade: '200mm', unit: 'sqm', totalQty: 1933,
    marketplaceCategory: 'Wall Blocks', productMatch: 'MagicBlox Solid 200mm', productBrand: 'MagicBlox',
    carbonFactor: 68, carbonUnit: 'kgCO2e/sqm', factorSource: 'EDGE', confidence: 'high',
    children: [
      { description: 'Solid concrete block 400×200×200mm in CM 1:6 — external walls', qty: 1021, unit: 'sqm', section: 'Masonry' },
      { description: 'Solid concrete block 400×200×200mm in CM 1:6 — waterproofing support walls', qty: 912, unit: 'sqm', section: 'Masonry' },
    ],
  },
  {
    id: 'plaster_gypsum', sdGroup: 'Masonry & Plaster', sdGroupAccent: '#7CA3EE', sdCategory: 'Plastering',
    mappedMaterial: 'Gypsum Partition Wall', grade: '8mm', unit: 'sqm', totalQty: 94703,
    marketplaceCategory: null, productMatch: 'Gyproc by Saint-Gobain', productBrand: 'Saint-Gobain',
    carbonFactor: 11, carbonUnit: 'kgCO2e/sqm', factorSource: 'IFC', confidence: 'high',
    children: [
      { description: 'Gypsum plaster 8mm — internal ceilings all levels', qty: 87145, unit: 'sqm', section: 'Plastering' },
      { description: 'Gypsum plaster — internal ceiling (non-8mm areas)', qty: 7558, unit: 'sqm', section: 'Plastering' },
    ],
  },
  {
    id: 'floor_vitrified', sdGroup: 'Finishes', sdGroupAccent: '#26E0A3', sdCategory: 'Flooring',
    mappedMaterial: 'Vitrified Tile', grade: null, unit: 'sqm', totalQty: 5240,
    marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring',
    productMatch: 'Kajaria Eternity', productBrand: 'Kajaria',
    carbonFactor: 16.5, carbonUnit: 'kgCO2e/sqm', factorSource: 'EDGE', confidence: 'high',
    children: [
      { description: 'Vitrified tiles 600×600mm — apartment living & bedrooms', qty: 3450, unit: 'sqm', section: 'Flooring' },
      { description: 'Vitrified tiles 600×600mm — apartment kitchen', qty: 980, unit: 'sqm', section: 'Flooring' },
      { description: 'Vitrified tiles 600×600mm — lobby & corridors', qty: 810, unit: 'sqm', section: 'Flooring' },
    ],
  },
  {
    id: 'paint_ext', sdGroup: 'Finishes', sdGroupAccent: '#26E0A3', sdCategory: 'Paints & Coatings',
    mappedMaterial: 'Exterior Paint', grade: null, unit: 'sqm', totalQty: 71734,
    marketplaceCategory: 'Paints', subCategory: 'Exterior Paint',
    productMatch: 'Asian Paints Apex Ultima', productBrand: 'Asian Paints',
    carbonFactor: 2.3, carbonUnit: 'kgCO2e/sqm', factorSource: 'IFC', confidence: 'medium',
    children: [
      { description: 'Exterior emulsion (scratch texture + 2 coats) — elevation walls GF to terrace', qty: 40340, unit: 'sqm', section: 'Painting' },
      { description: 'Exterior paint — terrace, refugee terrace & parapet walls', qty: 6389, unit: 'sqm', section: 'Painting' },
      { description: 'Exterior paint — chejjas, window projections, balcony projections', qty: 1179, unit: 'sqm', section: 'Painting' },
    ],
  },
  {
    id: 'glazing_dgu', sdGroup: 'Envelope', sdGroupAccent: '#E29578', sdCategory: 'Glazing',
    mappedMaterial: 'Double Glazing (DGU Low-E)', grade: null, unit: 'sqm', totalQty: 685,
    marketplaceCategory: 'Glazing', productMatch: 'AIS Ecosense Edge DGU', productBrand: 'AIS Glass',
    carbonFactor: 48, carbonUnit: 'kgCO2e/sqm', factorSource: 'EPD', confidence: 'high',
    children: [
      { description: 'DGU 6mm+12mm air gap+6mm Low-E — windows all floors', qty: 685, unit: 'sqm', section: 'Glazing' },
    ],
  },
  {
    id: 'plumbing_cpvc', sdGroup: 'MEP Services', sdGroupAccent: '#0EA5A8', sdCategory: 'Plumbing',
    mappedMaterial: 'CPVC Piping', grade: null, unit: 'm', totalQty: 4250,
    marketplaceCategory: null, productMatch: 'Astral CPVC Pro', productBrand: 'Astral Pipes',
    carbonFactor: 1.4, carbonUnit: 'kgCO2e/m', factorSource: 'IFC', confidence: 'medium',
    children: [
      { description: 'CPVC hot & cold water piping — risers & branches all floors', qty: 4250, unit: 'm', section: 'Plumbing' },
    ],
  },
  {
    id: 'paver_block', sdGroup: 'External Works', sdGroupAccent: '#0F766E', sdCategory: 'Paving & Landscape',
    mappedMaterial: 'Interlocking Paver Block', grade: null, unit: 'sqm', totalQty: 2800,
    marketplaceCategory: null, productMatch: 'Generic paver blocks', productBrand: null,
    carbonFactor: 28, carbonUnit: 'kgCO2e/sqm', factorSource: 'IFC', confidence: 'medium',
    children: [
      { description: 'Interlocking paver blocks 80mm — driveways & vehicle paths', qty: 1800, unit: 'sqm', section: 'External' },
      { description: 'Interlocking paver blocks 60mm — pedestrian walkways', qty: 1000, unit: 'sqm', section: 'External' },
    ],
  },
];

export const SAMPLE_CATEGORY_BREAKDOWN = (() => {
  const map: Record<string, { group: string; accent: string; tco2e: number }> = {};
  SAMPLE_CONSOLIDATED_ROWS.forEach((r) => {
    const key = r.sdGroup;
    if (!map[key]) map[key] = { group: key, accent: r.sdGroupAccent, tco2e: 0 };
    map[key].tco2e += (r.totalQty * r.carbonFactor) / 1000;
  });
  return Object.values(map).sort((a, b) => b.tco2e - a.tco2e);
})();

export const SAMPLE_BOQ_SUMMARY = (() => {
  const totalTco2e = SAMPLE_CONSOLIDATED_ROWS.reduce((s, r) => s + (r.totalQty * r.carbonFactor) / 1000, 0);
  const totalChildren = SAMPLE_CONSOLIDATED_ROWS.reduce((s, r) => s + r.children.length, 0);
  return {
    totalLineItems: 186,
    mappedLineItems: 162,
    consolidatedRows: SAMPLE_CONSOLIDATED_ROWS.length,
    highConfidence: 128,
    mediumConfidence: 34,
    unmapped: 24,
    epdVerified: 89,
    totalEmbodiedTco2e: Math.round(totalTco2e * 10) / 10,
    perSqmKgCO2e: Math.round((totalTco2e * 1000) / 52000),
    builtUpArea: 52000,
    projectName: 'B.Lumina — 25-storey residential tower',
    boqLineItems: totalChildren,
  };
})();

export const SAMPLE_BOQ_ROWS = SAMPLE_CONSOLIDATED_ROWS.map((r) => ({
  boqDescription: r.children[0]?.description || r.mappedMaterial,
  boqQuantity: r.totalQty,
  boqUnit: r.unit,
  sdGroup: r.sdGroup,
  sdGroupAccent: r.sdGroupAccent,
  sdCategory: r.sdCategory,
  mappedMaterial: r.mappedMaterial,
  grade: r.grade,
  productMatch: r.productMatch,
  productBrand: r.productBrand,
  carbonFactor: r.carbonFactor,
  carbonUnit: r.carbonUnit,
  factorSource: r.factorSource,
  confidence: r.confidence,
  embodiedCarbon: Math.round((r.totalQty * r.carbonFactor) / 10) / 100,
}));
