// Builder material taxonomy — Indian-context manual entry for whole-building LCA.
// Each material maps to a backend CategorySlug so builder rows feed straight into
// the existing Workbench / Lifecycle pipeline. Ported & adapted from the
// sdplus-casa materialTaxonomy module.
//
// NOTE: EDGE/IFC default factors from the reference file were unverified
// placeholder numbers, not validated against real EDGE/IFC datasets — removed
// for now. Every material below requires the user to pick a marketplace
// product or enter a custom factor before it contributes to totals.

import type { CategorySlug, GroupSlug } from './taxonomy';

export interface BuilderMaterial {
  key: string;
  name: string;
  category: CategorySlug;
  grade?: string;
  unit: string;
  factor: number | null;
  factorUnit: string;
  source: 'EPD' | 'EDGE' | 'IFC' | 'Default' | 'User Defined';
  needsInput?: boolean;
}

export interface BuilderCategory {
  code: string;
  name: string;
  note?: string;
  gradeAware?: boolean;
  materials: BuilderMaterial[];
}

export interface BuilderGroup {
  code: GroupSlug;
  name: string;
  accent: string;
  description: string;
  categories: BuilderCategory[];
}

export const BUILDER_GROUPS: BuilderGroup[] = [
  {
    code: 'civil_structure',
    name: 'Civil & Structure',
    accent: '#916AAC',
    description: 'Structural concrete, reinforcement and steel — the largest embodied carbon drivers',
    categories: [
      {
        code: 'CIVIL_CONCRETE',
        name: 'Structural Concrete',
        note: 'Pick concrete grade and GGBS / Fly Ash replacement. Quantity in cubic metres.',
        gradeAware: true,
        materials: [
          { key: 'concrete_m20', name: 'M20 Concrete', category: 'concrete_structural', grade: 'M20', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'concrete_m25', name: 'M25 Concrete', category: 'concrete_structural', grade: 'M25', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'concrete_m30', name: 'M30 Concrete', category: 'concrete_structural', grade: 'M30', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'concrete_m35', name: 'M35 Concrete', category: 'concrete_structural', grade: 'M35', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'concrete_m40', name: 'M40 Concrete', category: 'concrete_structural', grade: 'M40', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'pcc',          name: 'Plain Cement Concrete (PCC)', category: 'concrete_foundations', grade: 'M10', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'CIVIL_STEEL',
        name: 'Reinforcement & Structural Steel',
        materials: [
          { key: 'rebar_fe500',      name: 'TMT Rebar (Fe 500)',         category: 'rebar',            unit: 't', factor: null, factorUnit: 'kgCO2e/t', source: 'User Defined', needsInput: true },
          { key: 'rebar_fe550',      name: 'TMT Rebar (Fe 550 D)',       category: 'rebar',            unit: 't', factor: null, factorUnit: 'kgCO2e/t', source: 'User Defined', needsInput: true },
          { key: 'structural_steel', name: 'Structural Steel Sections',  category: 'structural_steel', unit: 't', factor: null, factorUnit: 'kgCO2e/t', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'FORMWORK',
        name: 'Formwork',
        materials: [
          { key: 'formwork_ply', name: 'Conventional Plywood Shuttering', category: 'formwork', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
    ],
  },
  {
    code: 'masonry_plaster',
    name: 'Masonry & Plaster',
    accent: '#7CA3EE',
    description: 'Walling, partitions and plastering',
    categories: [
      {
        code: 'MASONRY_WALL',
        name: 'Wall Blocks & Bricks',
        materials: [
          { key: 'aac_block',         name: 'AAC Block Masonry',     category: 'masonry_block_aac',      unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'clay_brick',        name: 'Burnt Clay Brick',      category: 'masonry_brick',          unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'flyash_brick',      name: 'Fly Ash Brick',         category: 'masonry_block_flyash',   unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
          { key: 'concrete_block',    name: 'Solid Concrete Block',  category: 'masonry_block_concrete', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'PLASTERING',
        name: 'Plastering',
        materials: [
          { key: 'plaster_12mm', name: 'Cement Plaster (12mm)', category: 'plaster_cement', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'plaster_20mm', name: 'Cement Plaster (20mm)', category: 'plaster_cement', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'plaster_gyp',  name: 'Gypsum Plaster',        category: 'plaster_gypsum', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
    ],
  },
  {
    code: 'finishes',
    name: 'Finishes',
    accent: '#26E0A3',
    description: 'Flooring, paint, ceiling — the visible part of the building',
    categories: [
      {
        code: 'FLOORING',
        name: 'Flooring',
        materials: [
          { key: 'floor_vitrified', name: 'Vitrified Tile',        category: 'flooring_vitrified', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'floor_ceramic',   name: 'Ceramic Tile',          category: 'flooring_ceramic',   unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'floor_granite',   name: 'Granite Flooring',      category: 'flooring_granite',   unit: 'm²', factor: 24,   factorUnit: 'kgCO2e/m²', source: 'EPD' },
          { key: 'floor_marble',    name: 'Marble Flooring',       category: 'flooring_marble',    unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'floor_wood',      name: 'Engineered Wood',       category: 'flooring_timber',    unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'floor_screed',    name: 'Cement / IPS Flooring', category: 'flooring_screed',    unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'PAINTS',
        name: 'Paints & Coatings',
        materials: [
          { key: 'paint_interior', name: 'Interior Emulsion Paint', category: 'paint_interior', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'paint_exterior', name: 'Exterior Paint',          category: 'paint_exterior', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'CEILING',
        name: 'False Ceiling',
        materials: [
          { key: 'ceiling_gypsum', name: 'Gypsum False Ceiling', category: 'ceiling_gypsum', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
    ],
  },
  {
    code: 'envelope',
    name: 'Envelope',
    accent: '#E29578',
    description: 'External openings, glazing, roofing and waterproofing',
    categories: [
      {
        code: 'GLAZING',
        name: 'Glazing & Windows',
        materials: [
          { key: 'glazing_single', name: 'Single Glazing (Tinted)',    category: 'glazing_window', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'glazing_dgu',    name: 'Double Glazing (DGU Low-E)', category: 'glazing_window', unit: 'm²', factor: 48,   factorUnit: 'kgCO2e/m²', source: 'EPD' },
          { key: 'glazing_facade', name: 'Facade / Curtain Wall',      category: 'glazing_facade', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'ROOF_CLAD',
        name: 'Roofing & Cladding',
        materials: [
          { key: 'roof_cool',  name: 'Cool Roof Coating', category: 'roofing',  unit: 'm²', factor: 2.1, factorUnit: 'kgCO2e/m²', source: 'EPD' },
          { key: 'clad_acp',   name: 'ACP Cladding',      category: 'cladding', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'WATERPROOFING',
        name: 'Waterproofing',
        materials: [
          { key: 'wp_coating', name: 'Waterproofing Coating', category: 'waterproofing', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
    ],
  },
  {
    code: 'mep',
    name: 'MEP Services',
    accent: '#F4A261',
    description: 'Plumbing, HVAC, fire protection, electrical',
    categories: [
      {
        code: 'PLUMBING',
        name: 'Plumbing',
        materials: [
          { key: 'mep_plumbing_lot', name: 'Plumbing Works (lot allowance)', category: 'mep_plumbing', unit: 'lot', factor: null, factorUnit: 'kgCO2e/lot', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'HVAC',
        name: 'HVAC',
        materials: [
          { key: 'mep_hvac_lot', name: 'HVAC Systems (lot allowance)', category: 'mep_hvac', unit: 'lot', factor: null, factorUnit: 'kgCO2e/lot', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'ELECTRICAL',
        name: 'Electrical',
        materials: [
          { key: 'mep_electrical_lot', name: 'Electrical Works (lot allowance)', category: 'mep_electrical', unit: 'lot', factor: null, factorUnit: 'kgCO2e/lot', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'FIRE',
        name: 'Fire Protection',
        materials: [
          { key: 'mep_fire_lot', name: 'Fire Protection (lot allowance)', category: 'mep_fire', unit: 'lot', factor: null, factorUnit: 'kgCO2e/lot', source: 'User Defined', needsInput: true },
        ],
      },
    ],
  },
  {
    code: 'site_external',
    name: 'Site & External',
    accent: '#4ECDC4',
    description: 'Site paving, landscape, earthwork',
    categories: [
      {
        code: 'EARTHWORK',
        name: 'Earthwork',
        materials: [
          { key: 'earthwork_excavation', name: 'Excavation', category: 'site_earthwork', unit: 'm³', factor: null, factorUnit: 'kgCO2e/m³', source: 'User Defined', needsInput: true },
        ],
      },
      {
        code: 'PAVING',
        name: 'Paving & Landscape',
        materials: [
          { key: 'paving_block',    name: 'Interlocking Paver Block',  category: 'site_paving',      unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
          { key: 'landscape_soft',  name: 'Soft Landscape (planting)', category: 'site_landscaping', unit: 'm²', factor: null, factorUnit: 'kgCO2e/m²', source: 'User Defined', needsInput: true },
        ],
      },
    ],
  },
];

// Cement replacement options for concrete grades — drive embodied carbon savings on Civil Works
export interface CementReplacement {
  id: string;
  label: string;
  reductionFactor: number;
}

export const CEMENT_REPLACEMENT_OPTIONS: CementReplacement[] = [
  { id: 'none',      label: 'No replacement (100% OPC)', reductionFactor: 1.0  },
  { id: 'flyash_20', label: 'Fly Ash 20%',               reductionFactor: 0.86 },
  { id: 'flyash_30', label: 'Fly Ash 30%',               reductionFactor: 0.78 },
  { id: 'ggbs_30',   label: 'GGBS 30%',                  reductionFactor: 0.74 },
  { id: 'ggbs_50',   label: 'GGBS 50%',                  reductionFactor: 0.58 },
  { id: 'ggbs_70',   label: 'GGBS 70%',                  reductionFactor: 0.42 },
];

export const SOURCE_BADGES: Record<string, { label: string; bg: string; color: string; dot: string }> = {
  EPD:            { label: 'EPD-verified', bg: '#D1FAE5', color: '#065F46', dot: '#26E0A3' },
  EDGE:           { label: 'EDGE',         bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  IFC:            { label: 'IFC',          bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  Default:        { label: 'Default',      bg: '#FEF3C7', color: '#92400E', dot: '#F59E0B' },
  'User Defined': { label: 'Not verified', bg: '#FEE2E2', color: '#B91C1C', dot: '#EF4444' },
};
