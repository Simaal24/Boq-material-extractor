export const REPLACEMENT_AGES: Record<string, number> = {
  'Plain Cement Concrete (PCC)': 50,
  'M10 Concrete': 50, 'M20 Concrete': 50, 'M25 Concrete': 50,
  'M30 Concrete': 50, 'M35 Concrete': 50, 'M40 Concrete': 50,
  'TMT Rebar (Fe 500)': 50,
  'Structural Steel': 50,
  'Solid Concrete Block': 50,
  'AAC Block': 50,
  'Cement Plaster (12mm)': 50,
  'Gypsum Partition Wall': 25,
  'Vitrified Tile': 25,
  'Granite Flooring': 50,
  'Marble Flooring': 50,
  'Exterior Paint': 7,
  'Interior Emulsion Paint': 8,
  'Waterproofing Coating': 12,
  'Double Glazing (DGU Low-E)': 30,
  'Single Glazing (SGU)': 25,
  'Internal Door': 20,
  'External Door': 25,
  'Aluminium Window Frame': 30,
  'CPVC Piping': 30,
  'XLPE Copper Cable': 30,
  'LED Light Fixture': 12,
  'HVAC Equipment': 15,
  'PCC Site Paving': 30,
  'Interlocking Paver Block': 25,
};

export const REPLACEMENT_AGES_BY_CATEGORY: Record<string, number> = {
  'Structural Concrete': 50,
  'Reinforcement & Structural Steel': 50,
  'Wall Blocks & Bricks': 50,
  'Plastering': 30,
  'Flooring': 25,
  'Paints & Coatings': 8,
  'Glazing': 30,
  'Doors & Window Frames': 25,
  'Plumbing': 30,
  'Electrical': 20,
  'Paving & Landscape': 25,
};

export function getDefaultReplacementAge(mappedMaterial: string, sdCategory: string): number {
  return REPLACEMENT_AGES[mappedMaterial]
    ?? REPLACEMENT_AGES_BY_CATEGORY[sdCategory]
    ?? 25;
}

export const DEFAULT_A5 = {
  mode: 'benchmark' as const,
  benchmarkPerSqm: 30,
  electricityKwh: '',
  dieselL: '',
  pastArea: '',
};

export const DEFAULT_OPERATIONS = {
  mode: 'estimated' as const,
  epi: 130,
  gridFactor: 0.71,
  renewablesPct: 0,
  systemMix: { hvac: 45, lighting: 15, plug: 20, dhw: 10, vertical: 5, other: 5 },
  occupantsPerSqm: 0.025,
  waterPerPersonLpd: 135,
  waterFactor: 0.00035,
  measured: null as null | { annualKwh: number; annualWater: number },
};

export const DEFAULT_EOL = {
  demolitionFactor: 5.5,
  transportKm: 60,
  processingEfficiencyPct: 80,
  perGroupDiversion: {
    'Civil Works': 80,
    'Masonry & Plaster': 75,
    'Finishes': 50,
    'Envelope': 70,
    'MEP Services': 90,
    'External Works': 80,
  } as Record<string, number>,
};

export const WASTE_DENSITY_BY_UNIT: Record<string, number> = {
  cum: 2.4, t: 1, MT: 1, sqm: 0.05, m: 0.01, Rmt: 0.01, nos: 0.02,
};

export const LANDFILL_FACTOR = 0.05;
export const RECYCLING_FACTOR = -0.02;

export const SCENARIO_PRESETS: Record<string, {
  label: string;
  description: string;
  operations: Partial<typeof DEFAULT_OPERATIONS>;
  eol?: Partial<typeof DEFAULT_EOL>;
  materialOverridesByGrade?: Record<string, { replacement: string }>;
}> = {
  baseline: {
    label: 'Baseline',
    description: 'Industry-default factors. No cement replacement. Grid only.',
    operations: { epi: 130, gridFactor: 0.71, renewablesPct: 0 },
    eol: { perGroupDiversion: { 'Civil Works': 80, 'Masonry & Plaster': 75, 'Finishes': 50, 'Envelope': 70, 'MEP Services': 90, 'External Works': 80 } },
    materialOverridesByGrade: {},
  },
  best_practice: {
    label: 'Best practice',
    description: '30% GGBS on concrete. EPI 100. 20% rooftop solar. Higher diversion.',
    operations: { epi: 100, gridFactor: 0.71, renewablesPct: 20 },
    eol: { perGroupDiversion: { 'Civil Works': 90, 'Masonry & Plaster': 85, 'Finishes': 65, 'Envelope': 80, 'MEP Services': 95, 'External Works': 90 } },
    materialOverridesByGrade: {
      M20: { replacement: 'ggbs_30' }, M25: { replacement: 'ggbs_30' },
      M30: { replacement: 'ggbs_30' }, M35: { replacement: 'ggbs_30' },
      M40: { replacement: 'ggbs_30' },
    },
  },
  igbc_nz: {
    label: 'IGBC Net Zero',
    description: '50% GGBS on concrete. EPI 80. 100% renewable. ≥90% diversion. Net Zero target.',
    operations: { epi: 80, gridFactor: 0.71, renewablesPct: 100 },
    eol: { perGroupDiversion: { 'Civil Works': 95, 'Masonry & Plaster': 95, 'Finishes': 80, 'Envelope': 90, 'MEP Services': 98, 'External Works': 95 } },
    materialOverridesByGrade: {
      M20: { replacement: 'ggbs_50' }, M25: { replacement: 'ggbs_50' },
      M30: { replacement: 'ggbs_50' }, M35: { replacement: 'ggbs_50' },
      M40: { replacement: 'ggbs_50' },
    },
  },
};

export const SCENARIO_ORDER = ['baseline', 'best_practice', 'igbc_nz', 'custom'];
export const CUSTOM_SCENARIO = { label: 'Custom', description: 'Your own configuration.' };
