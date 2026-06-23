export interface Material {
  key: string;
  name: string;
  grade?: string;
  unit: string;
  factor: number | null;
  factorUnit: string;
  source: string;
  needsInput?: boolean;
  marketplaceCategory?: string;
  subCategory?: string;
}

export interface Category {
  code: string;
  name: string;
  note?: string;
  gradeAware?: boolean;
  materials: Material[];
}

export interface MaterialGroup {
  code: string;
  name: string;
  accent: string;
  description: string;
  categories: Category[];
}

export const MATERIAL_GROUPS: MaterialGroup[] = [
  {
    code: 'CIVIL',
    name: 'Civil Works',
    accent: '#916AAC',
    description: 'Structural concrete, reinforcement and steel — the largest embodied carbon drivers',
    categories: [
      {
        code: 'CIVIL_CONCRETE',
        name: 'Structural Concrete',
        note: 'Pick concrete grade and GGBS / Fly Ash replacement. Quantity in cubic metres.',
        gradeAware: true,
        materials: [
          { key: 'concrete_m20', name: 'M20 Concrete', grade: 'M20', unit: 'cum', factor: 295, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Cement', subCategory: '' },
          { key: 'concrete_m25', name: 'M25 Concrete', grade: 'M25', unit: 'cum', factor: 320, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Cement', subCategory: '' },
          { key: 'concrete_m30', name: 'M30 Concrete', grade: 'M30', unit: 'cum', factor: 345, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Cement', subCategory: '' },
          { key: 'concrete_m35', name: 'M35 Concrete', grade: 'M35', unit: 'cum', factor: 370, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Cement', subCategory: '' },
          { key: 'concrete_m40', name: 'M40 Concrete', grade: 'M40', unit: 'cum', factor: 400, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Cement', subCategory: '' },
          { key: 'pcc', name: 'Plain Cement Concrete (PCC)', grade: 'M10', unit: 'cum', factor: 245, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Cement', subCategory: '' },
        ],
      },
      {
        code: 'CIVIL_STEEL',
        name: 'Reinforcement & Structural Steel',
        materials: [
          { key: 'rebar_fe500', name: 'TMT Rebar (Fe 500)', unit: 't', factor: 1820, factorUnit: 'kgCO2e/t', source: 'IFC', marketplaceCategory: 'Steel', subCategory: '' },
          { key: 'rebar_fe550', name: 'TMT Rebar (Fe 550 D)', unit: 't', factor: 1850, factorUnit: 'kgCO2e/t', source: 'IFC', marketplaceCategory: 'Steel', subCategory: '' },
          { key: 'structural_steel', name: 'Structural Steel Sections', unit: 't', factor: 1950, factorUnit: 'kgCO2e/t', source: 'IFC', marketplaceCategory: 'Steel', subCategory: '' },
        ],
      },
    ],
  },
  {
    code: 'MASONRY',
    name: 'Masonry & Plaster',
    accent: '#7CA3EE',
    description: 'Walling, partitions and plastering',
    categories: [
      {
        code: 'MASONRY_WALL',
        name: 'Wall Blocks & Bricks',
        materials: [
          { key: 'aac_block', name: 'AAC Block Masonry', unit: 'cum', factor: 295, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Wall Blocks', subCategory: '' },
          { key: 'clay_brick', name: 'Burnt Clay Brick', unit: 'cum', factor: 380, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Wall Blocks', subCategory: '' },
          { key: 'flyash_brick', name: 'Fly Ash Brick', unit: 'cum', factor: 210, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Wall Blocks', subCategory: '' },
          { key: 'concrete_block', name: 'Solid Concrete Block', unit: 'cum', factor: 340, factorUnit: 'kgCO2e/cum', source: 'EDGE', marketplaceCategory: 'Wall Blocks', subCategory: '' },
          { key: 'gypsum_partition', name: 'Gypsum Partition Wall', unit: 'sqm', factor: 11, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
        ],
      },
      {
        code: 'PLASTERING',
        name: 'Plastering',
        materials: [
          { key: 'plaster_12mm', name: 'Cement Plaster (12mm)', unit: 'sqm', factor: 9.4, factorUnit: 'kgCO2e/sqm', source: 'EDGE' },
          { key: 'plaster_20mm', name: 'Cement Plaster (20mm)', unit: 'sqm', factor: 15.2, factorUnit: 'kgCO2e/sqm', source: 'EDGE' },
          { key: 'putty_primer', name: 'Wall Putty + Primer', unit: 'sqm', factor: 0.9, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
        ],
      },
    ],
  },
  {
    code: 'FINISHES',
    name: 'Finishes',
    accent: '#26E0A3',
    description: 'Flooring, paint, ceiling — the visible part of the building',
    categories: [
      {
        code: 'FLOORING',
        name: 'Flooring',
        materials: [
          { key: 'floor_vitrified', name: 'Vitrified Tile', unit: 'sqm', factor: 16.5, factorUnit: 'kgCO2e/sqm', source: 'EDGE', marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring' },
          { key: 'floor_ceramic', name: 'Ceramic Tile', unit: 'sqm', factor: 12.2, factorUnit: 'kgCO2e/sqm', source: 'EDGE', marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring' },
          { key: 'floor_granite', name: 'Granite Flooring', unit: 'sqm', factor: 24, factorUnit: 'kgCO2e/sqm', source: 'EPD', marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring' },
          { key: 'floor_marble', name: 'Marble Flooring', unit: 'sqm', factor: null, factorUnit: 'kgCO2e/sqm', source: 'User Defined', needsInput: true, marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring' },
          { key: 'floor_wood', name: 'Engineered Wood', unit: 'sqm', factor: 9.8, factorUnit: 'kgCO2e/sqm', source: 'EDGE', marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring' },
          { key: 'floor_vinyl', name: 'LVT / Vinyl', unit: 'sqm', factor: 14.2, factorUnit: 'kgCO2e/sqm', source: 'EDGE', marketplaceCategory: 'Flooring', subCategory: 'Interior Flooring' },
          { key: 'floor_cement', name: 'Cement / IPS Flooring', unit: 'sqm', factor: null, factorUnit: 'kgCO2e/sqm', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'PAINTS',
        name: 'Paints & Coatings',
        materials: [
          { key: 'paint_interior', name: 'Interior Emulsion Paint', unit: 'sqm', factor: 1.8, factorUnit: 'kgCO2e/sqm', source: 'IFC', marketplaceCategory: 'Paints', subCategory: 'Interior Paint' },
          { key: 'paint_exterior', name: 'Exterior Paint', unit: 'sqm', factor: 2.3, factorUnit: 'kgCO2e/sqm', source: 'IFC', marketplaceCategory: 'Paints', subCategory: 'Exterior Paint' },
          { key: 'paint_cool_roof', name: 'Cool Roof Coating', unit: 'sqm', factor: 2.1, factorUnit: 'kgCO2e/sqm', source: 'EPD', marketplaceCategory: 'Roof Solutions', subCategory: 'Cool Roof' },
          { key: 'paint_waterproofing', name: 'Waterproofing Coating', unit: 'sqm', factor: 4.5, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
        ],
      },
      {
        code: 'CEILING',
        name: 'False Ceiling',
        materials: [
          { key: 'ceiling_gypsum', name: 'Gypsum False Ceiling', unit: 'sqm', factor: 6.8, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
          { key: 'ceiling_metal', name: 'Metal False Ceiling', unit: 'sqm', factor: 12.5, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
        ],
      },
    ],
  },
  {
    code: 'ENVELOPE',
    name: 'Envelope (Doors, Windows, Glazing)',
    accent: '#E29578',
    description: 'External openings and glazing systems',
    categories: [
      {
        code: 'GLAZING',
        name: 'Glazing',
        materials: [
          { key: 'glazing_single', name: 'Single Glazing (Tinted)', unit: 'sqm', factor: 38, factorUnit: 'kgCO2e/sqm', source: 'EDGE', marketplaceCategory: 'Glazing', subCategory: '' },
          { key: 'glazing_dgu', name: 'Double Glazing (DGU Low-E)', unit: 'sqm', factor: 48, factorUnit: 'kgCO2e/sqm', source: 'EPD', marketplaceCategory: 'Glazing', subCategory: '' },
          { key: 'glazing_acp', name: 'ACP Cladding', unit: 'sqm', factor: 28, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
        ],
      },
      {
        code: 'DOORS_WINDOWS',
        name: 'Doors & Window Frames',
        materials: [
          { key: 'frame_aluminium', name: 'Aluminium Window Frame', unit: 't', factor: 8400, factorUnit: 'kgCO2e/t', source: 'IFC' },
          { key: 'frame_upvc', name: 'uPVC Window Frame', unit: 'sqm', factor: 22, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
          { key: 'door_ext', name: 'External Door', unit: 'nos', factor: 42, factorUnit: 'kgCO2e/door', source: 'IFC' },
          { key: 'door_int', name: 'Internal Door', unit: 'nos', factor: 26, factorUnit: 'kgCO2e/door', source: 'IFC' },
        ],
      },
    ],
  },
  {
    code: 'MEP',
    name: 'MEP Services',
    accent: '#0EA5A8',
    description: 'Plumbing, HVAC, fire protection, electrical',
    categories: [
      {
        code: 'PLUMBING',
        name: 'Plumbing',
        materials: [
          { key: 'pipe_cpvc', name: 'CPVC Piping', unit: 'm', factor: 1.4, factorUnit: 'kgCO2e/m', source: 'IFC' },
          { key: 'pipe_ppr', name: 'PPR Piping', unit: 'm', factor: 1.2, factorUnit: 'kgCO2e/m', source: 'IFC' },
          { key: 'sanitary_wc', name: 'Water Closet', unit: 'nos', factor: 65, factorUnit: 'kgCO2e/unit', source: 'IFC' },
          { key: 'sanitary_basin', name: 'Wash Basin', unit: 'nos', factor: 38, factorUnit: 'kgCO2e/unit', source: 'IFC' },
        ],
      },
      {
        code: 'HVAC',
        name: 'HVAC',
        materials: [
          { key: 'duct_gi', name: 'GI Ductwork', unit: 'sqm', factor: 12, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
          { key: 'chiller', name: 'Chiller Unit', unit: 'TR', factor: 145, factorUnit: 'kgCO2e/TR', source: 'IFC' },
          { key: 'vrf_indoor', name: 'VRF Indoor Unit', unit: 'nos', factor: 220, factorUnit: 'kgCO2e/unit', source: 'IFC' },
        ],
      },
      {
        code: 'ELECTRICAL',
        name: 'Electrical',
        materials: [
          { key: 'cable_xlpe', name: 'XLPE Copper Cable', unit: 'm', factor: 2.8, factorUnit: 'kgCO2e/m', source: 'IFC' },
          { key: 'cable_pvc', name: 'PVC Cable', unit: 'm', factor: 1.9, factorUnit: 'kgCO2e/m', source: 'IFC' },
          { key: 'led_fixture', name: 'LED Light Fixture', unit: 'nos', factor: 7.2, factorUnit: 'kgCO2e/unit', source: 'IFC' },
          { key: 'solar_mounting', name: 'Solar PV Mounting Steel', unit: 't', factor: 1950, factorUnit: 'kgCO2e/t', source: 'IFC' },
        ],
      },
      {
        code: 'FIRE',
        name: 'Fire Protection',
        materials: [
          { key: 'fire_pipe', name: 'GI Fire Piping', unit: 'm', factor: 5.4, factorUnit: 'kgCO2e/m', source: 'IFC' },
          { key: 'sprinkler', name: 'Sprinkler Head', unit: 'nos', factor: 2.8, factorUnit: 'kgCO2e/unit', source: 'IFC' },
        ],
      },
    ],
  },
  {
    code: 'EXTERNAL',
    name: 'External Works',
    accent: '#0F766E',
    description: 'Site paving, landscape, rainwater harvesting, STP',
    categories: [
      {
        code: 'PAVING',
        name: 'Paving & Landscape',
        materials: [
          { key: 'paving_pcc', name: 'PCC Site Paving', unit: 'cum', factor: 245, factorUnit: 'kgCO2e/cum', source: 'EDGE' },
          { key: 'paving_block', name: 'Interlocking Paver Block', unit: 'sqm', factor: 28, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
          { key: 'landscape_soft', name: 'Soft Landscape (planting)', unit: 'sqm', factor: -1.2, factorUnit: 'kgCO2e/sqm', source: 'IFC' },
        ],
      },
      {
        code: 'SITE_UTILITIES',
        name: 'Site Utilities',
        materials: [
          { key: 'rwh_tank', name: 'Rainwater Harvesting Tank (civil)', unit: 'cum', factor: 305, factorUnit: 'kgCO2e/cum', source: 'EDGE' },
          { key: 'stp_civil', name: 'STP Civil Construction', unit: 'cum', factor: 340, factorUnit: 'kgCO2e/cum', source: 'EDGE' },
        ],
      },
    ],
  },
];

export const CEMENT_REPLACEMENT_OPTIONS = [
  { id: 'none', label: 'No replacement (100% OPC)', reductionFactor: 1.0 },
  { id: 'flyash_20', label: 'Fly Ash 20%', reductionFactor: 0.86 },
  { id: 'flyash_30', label: 'Fly Ash 30%', reductionFactor: 0.78 },
  { id: 'ggbs_30', label: 'GGBS 30%', reductionFactor: 0.74 },
  { id: 'ggbs_50', label: 'GGBS 50%', reductionFactor: 0.58 },
  { id: 'ggbs_70', label: 'GGBS 70%', reductionFactor: 0.42 },
];

export const SOURCE_BADGES: Record<string, { label: string; bg: string; color: string; dot: string }> = {
  EPD: { label: 'EPD-verified', bg: '#D1FAE5', color: '#065F46', dot: '#26E0A3' },
  EDGE: { label: 'EDGE', bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  IFC: { label: 'IFC', bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  Default: { label: 'Default', bg: '#FEF3C7', color: '#92400E', dot: '#F59E0B' },
  'User Defined': { label: 'Not verified', bg: '#FEE2E2', color: '#B91C1C', dot: '#EF4444' },
};
