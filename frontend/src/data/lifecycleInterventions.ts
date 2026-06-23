export interface Intervention {
  id: string;
  label: string;
  description: string;
  category: string;
  demand?: number;
  gridOffset?: number;
  delta?: number;
  exclusive?: string;
  marketplace?: string;
}

export const B6_INTERVENTIONS: Intervention[] = [
  { id: 'vrf', label: 'VRF HVAC', description: 'Variable refrigerant flow system — 18% lower HVAC energy than chillers', category: 'HVAC', demand: 0.18, marketplace: 'HVAC' },
  { id: 'high_perf_glazing', label: 'High-performance glazing', description: 'Low-E DGU reduces cooling load by ~12% — pairs with HVAC sizing', category: 'Envelope', demand: 0.12, marketplace: 'Glazing' },
  { id: 'led_retrofit', label: 'LED retrofit (all fixtures)', description: 'Replace conventional with LED — 8% of total energy savings', category: 'Lighting', demand: 0.08, marketplace: 'Lighting' },
  { id: 'daylight_harvest', label: 'Daylight harvesting', description: 'Dimmable LED + photo-sensors — 4% additional savings on top of LED', category: 'Lighting', demand: 0.04 },
  { id: 'occupancy_sensors', label: 'Occupancy sensors (common areas)', description: 'Auto-off in corridors, parking, restrooms — 3% savings', category: 'Controls', demand: 0.03 },
  { id: 'solar_20', label: '20% rooftop solar', description: 'Offsets 20% of annual grid demand', category: 'Renewable', gridOffset: 0.20, marketplace: 'Solar' },
  { id: 'solar_100', label: '100% renewable PPA', description: 'Full open-access renewable power purchase agreement', category: 'Renewable', gridOffset: 1.0, exclusive: 'grid' },
  { id: 'heat_pump_dhw', label: 'Heat-pump DHW', description: 'Replace electric geyser with HPWH — 60% DHW savings', category: 'DHW', demand: 0.06 },
];

export const B7_INTERVENTIONS: Intervention[] = [
  { id: 'low_flow_fixtures', label: 'Low-flow fixtures', description: 'WaterSense aerators + 4.5L flush — 25% potable water savings', category: 'Fixtures', demand: 0.25, marketplace: 'Fixtures' },
  { id: 'dual_flush', label: 'Dual-flush toilets', description: '3/6L dual-flush — 15% additional toilet water savings', category: 'Fixtures', demand: 0.08 },
  { id: 'greywater_reuse', label: 'Greywater reuse', description: 'Bath + lavatory greywater for flushing & landscape — 30% savings', category: 'Recycling', demand: 0.30 },
  { id: 'rainwater', label: 'Rainwater harvesting', description: 'Captures monsoon runoff — 15% offset of municipal supply', category: 'Recycling', demand: 0.15 },
  { id: 'stp_reuse', label: 'STP-treated water reuse', description: 'Sewage treated to non-potable, used for cooling tower + flushing', category: 'Recycling', demand: 0.20 },
];

export const EOL_INTERVENTIONS: Intervention[] = [
  { id: 'concrete_recycling', label: 'Concrete recycling agreement', description: 'On-site crushing → aggregate reuse. Diverts 95% of concrete waste.', category: 'Civil', delta: -0.20 },
  { id: 'steel_recovery', label: 'Steel scrap recovery contract', description: '95%+ rebar & structural steel recovered as recycled feedstock', category: 'Civil', delta: -0.10 },
  { id: 'short_haul', label: 'Short-haul waste partner (≤20 km)', description: 'Local processor instead of distant landfill — 60% lower C2 transport', category: 'Logistics', delta: -0.05 },
  { id: 'modular_dismantle', label: 'Design for dismantling', description: 'Bolted connections + modular envelope — 30% lower demolition energy', category: 'Design', delta: -0.08 },
  { id: 'glass_recycling', label: 'Glazing recycling stream', description: 'Separated glass collection — avoids landfill of envelope glazing', category: 'Envelope', delta: -0.02 },
];

export function applyEnergyInterventions(base: number, gridFactor: number, activeIds: string[]) {
  let demandFactor = 1;
  let gridOffset = 0;
  activeIds.forEach((id) => {
    const i = B6_INTERVENTIONS.find((x) => x.id === id);
    if (!i) return;
    if (i.demand) demandFactor *= (1 - i.demand);
    if (i.gridOffset) gridOffset = Math.min(1, gridOffset + i.gridOffset);
  });
  return {
    demandFactor,
    effectiveGridFactor: gridFactor * (1 - gridOffset),
    value: base * demandFactor * (1 - gridOffset),
  };
}

export function applyWaterInterventions(base: number, activeIds: string[]) {
  let demandFactor = 1;
  activeIds.forEach((id) => {
    const i = B7_INTERVENTIONS.find((x) => x.id === id);
    if (i?.demand) demandFactor *= (1 - i.demand);
  });
  return { demandFactor, value: base * demandFactor };
}

export function applyEolInterventions(base: number, activeIds: string[]) {
  let delta = 0;
  activeIds.forEach((id) => {
    const i = EOL_INTERVENTIONS.find((x) => x.id === id);
    if (i?.delta) delta += i.delta;
  });
  const factor = Math.max(0.05, 1 + delta);
  return { factor, value: base * factor };
}

export const LONG_LIVED_MATERIALS = new Set([
  'Plain Cement Concrete (PCC)',
  'M10 Concrete', 'M20 Concrete', 'M25 Concrete', 'M30 Concrete', 'M35 Concrete', 'M40 Concrete',
  'TMT Rebar (Fe 500)', 'Structural Steel',
  'Solid Concrete Block', 'AAC Block',
  'Cement Plaster (12mm)',
  'Granite Flooring', 'Marble Flooring',
  'PCC Site Paving',
  'Aluminium Window Frame',
  'External Door',
]);

export function isLongLived(row: { mappedMaterial: string; sdCategory: string }): boolean {
  if (LONG_LIVED_MATERIALS.has(row.mappedMaterial)) return true;
  return ['Structural Concrete', 'Reinforcement & Structural Steel', 'Wall Blocks & Bricks']
    .includes(row.sdCategory);
}
