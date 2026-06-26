// BOQ-specific lifecycle calculation constants and helpers.
//
// The SD+ casa version of lifecycle calc keys lookups by SD+ category names
// (e.g. "Structural Concrete") and mapped material strings (e.g. "M25 Concrete").
// The BOQ app keys by 33-category taxonomy *slugs* (e.g. "concrete_structural"),
// so this module translates between the two.

import type { CategorySlug } from '../data/taxonomy';

// ── Constants ────────────────────────────────────────────────────────────────

export const TRANSPORT_FACTOR = 0.062;           // kgCO₂e per tonne·km (road, diesel truck)
export const DEFAULT_TRANSPORT_KM = 150;
export const DIESEL_KGCO2_PER_LITRE = 2.68;
export const DEFAULT_YEARS = 25;
export const DEFAULT_BUILT_UP_AREA = 50_000;     // m²

// ── Per-unit density (tonnes / quantity unit) for A4 transport and EoL waste ──

export const DENSITY_BY_UNIT: Record<string, number> = {
  // volume
  'm³': 2.4, 'm3': 2.4, 'cum': 2.4, 'cu.m': 2.4,
  // mass
  kg: 0.001, KG: 0.001,
  t: 1, T: 1, MT: 1, tonne: 1, tonnes: 1,
  // area
  'm²': 0.05, 'm2': 0.05, sqm: 0.05, 'sq.m': 0.05,
  // length
  m: 0.01, M: 0.01, rm: 0.01, Rmt: 0.01, rmt: 0.01,
  // count
  no: 0.02, nos: 0.02, No: 0.02, Nos: 0.02, each: 0.02,
  // bulk / catch-all
  lot: 0.5, Lot: 0.5, LS: 0.5,
};

export function densityForUnit(unit: string | undefined | null): number {
  if (!unit) return 0.05;
  return DENSITY_BY_UNIT[unit] ?? 0.05;
}

// ── Replacement ages per BOQ category slug ──────────────────────────────────
// Falls back to 25 yrs (typical SD+ default) when nothing else matches.

export const BOQ_REPLACEMENT_AGE_BY_CATEGORY: Record<CategorySlug, number | null> = {
  // Civil & structure — long-lived
  concrete_structural:    50,
  concrete_foundations:   50,
  rebar:                  50,
  structural_steel:       50,
  formwork:               null,   // consumable, not in service post-construction
  // Masonry & plaster
  masonry_brick:          50,
  masonry_block_aac:      50,
  masonry_block_concrete: 50,
  masonry_block_flyash:   50,
  plaster_cement:         50,
  plaster_gypsum:         25,
  // Finishes
  flooring_vitrified:     25,
  flooring_ceramic:       25,
  flooring_granite:       50,
  flooring_marble:        50,
  flooring_timber:        15,
  flooring_screed:        25,
  ceiling_gypsum:         20,
  paint_interior:         8,
  paint_exterior:         7,
  // Envelope
  glazing_window:         25,
  glazing_facade:         30,
  waterproofing:          12,
  roofing:                30,
  cladding:               30,
  // MEP
  mep_electrical:         20,
  mep_plumbing:           30,
  mep_hvac:               15,
  mep_fire:               25,
  // Site & external
  site_earthwork:         null,   // not a replaceable component
  site_paving:            25,
  site_landscaping:       15,
  // Other
  other:                  25,
};

// Long-lived = effectively no replacement over a 25-50 yr window.
// We hide the replacement-age input for these rows.
export const LONG_LIVED_CATEGORIES = new Set<CategorySlug>([
  'concrete_structural', 'concrete_foundations', 'rebar', 'structural_steel',
  'masonry_brick', 'masonry_block_aac', 'masonry_block_concrete', 'masonry_block_flyash',
  'plaster_cement',
  'flooring_granite', 'flooring_marble',
  'glazing_facade', 'roofing', 'cladding',
  'site_paving',
]);

export function defaultReplacementAge(category: CategorySlug): number | null {
  return BOQ_REPLACEMENT_AGE_BY_CATEGORY[category] ?? 25;
}

export function isLongLivedCategory(category: CategorySlug): boolean {
  return LONG_LIVED_CATEGORIES.has(category);
}

// ── Per-row stage helpers ────────────────────────────────────────────────────

export interface StageInputs {
  qty: number;
  unit: string;
  density?: number | null;       // override; if absent we look up by unit
  transportKm?: number | null;   // override; if absent we use DEFAULT_TRANSPORT_KM
  a1a3Kg: number;                // already in kgCO₂e
  replacementAge?: number | null;
  years: number;
}

export interface StageOutputs {
  a4Kg: number;
  b4b5Kg: number;
  replacementsCount: number;
  wasteTonnes: number;
}

export function computeRowStages(input: StageInputs): StageOutputs {
  const density = input.density ?? densityForUnit(input.unit);
  const transportKm = input.transportKm ?? DEFAULT_TRANSPORT_KM;
  const wasteTonnes = input.qty * density;
  const a4Kg = wasteTonnes * transportKm * TRANSPORT_FACTOR;

  const age = input.replacementAge;
  const replacementsCount = age && age > 0
    ? Math.max(0, Math.ceil(input.years / age) - 1)
    : 0;
  const b4b5Kg = input.a1a3Kg * replacementsCount;

  return { a4Kg, b4b5Kg, replacementsCount, wasteTonnes };
}
