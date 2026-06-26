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

// No cited basis for a demolition-energy or waste-transport-distance default —
// left at 0 (no C1/C2 contribution) until the user enters a project-specific
// value. (processingEfficiencyPct / perGroupDiversion were removed entirely:
// they were also unsourced AND dead — no calculation ever read them.)
export const DEFAULT_EOL = {
  demolitionFactor: 0,
  transportKm: 0,
};

export const SCENARIO_PRESETS: Record<string, {
  label: string;
  description: string;
  operations: Partial<typeof DEFAULT_OPERATIONS>;
}> = {
  baseline: {
    label: 'Baseline',
    description: 'Industry-default factors. Grid only.',
    operations: { epi: 130, gridFactor: 0.71, renewablesPct: 0 },
  },
  best_practice: {
    label: 'Best practice',
    description: 'EPI 100. 20% rooftop solar.',
    operations: { epi: 100, gridFactor: 0.71, renewablesPct: 20 },
  },
  igbc_nz: {
    label: 'IGBC Net Zero',
    description: 'EPI 80. 100% renewable.',
    operations: { epi: 80, gridFactor: 0.71, renewablesPct: 100 },
  },
};

export const SCENARIO_ORDER = ['baseline', 'best_practice', 'igbc_nz', 'custom'];
export const CUSTOM_SCENARIO = { label: 'Custom', description: 'Your own configuration.' };
