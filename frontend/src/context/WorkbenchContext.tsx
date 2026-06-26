import React, {
  createContext, useCallback, useContext, useEffect, useMemo, useState,
} from 'react';
import type { CategorySlug, GroupSlug } from '../data/taxonomy';
import {
  DEFAULT_A5, DEFAULT_OPERATIONS, DEFAULT_EOL,
  SCENARIO_PRESETS,
} from '../data/defaultLifecycle';
import {
  applyEnergyInterventions, applyWaterInterventions, applyEolInterventions,
} from '../data/lifecycleInterventions';
import {
  TRANSPORT_FACTOR, DEFAULT_TRANSPORT_KM, DIESEL_KGCO2_PER_LITRE,
  DEFAULT_YEARS, DEFAULT_BUILT_UP_AREA,
  densityForUnit, defaultReplacementAge, isLongLivedCategory,
} from '../lib/lifecycleCalc';

// ── Types ────────────────────────────────────────────────────────────────────

export interface ItemDetail {
  sheet: string;
  row_index: number;
  description: string;
  unit: string;
  quantity: number | string;
  category: string;
  material: string;
  grade: string;
  dimensions: string;
  specs: string;
  decision_reason: string;
  a1a3_kgco2e: number;
  factor: number;
  needs_factor: boolean;
}

export interface LineItem {
  description: string;
  qty: number;
  unit: string;
  a1a3_kgco2e: number;
  row: number;
  sheet: string;
}

// Raw row as the backend pipeline returns it + overlays we set in-frontend.
// Stage values (a4_kgco2e etc.) are recomputed live from per-row overrides; they
// are no longer stored. We keep transportKm/replacementAge overrides on the row.
export interface WorkbenchRow {
  id: string;
  category: CategorySlug;
  group: GroupSlug;
  group_display: string;
  material: string;
  qty: number;
  unit: string;
  a1a3_kgco2e: number;
  factor_kgco2e_per_unit: number;
  breakdown: Record<string, number>;
  source: string;
  factor_source: string;
  custom_note: string | null;
  needs_factor: boolean;
  grade: string | null;
  line_items: LineItem[];
  // Per-row lifecycle overrides
  transport_km: number | null;
  replacement_age: number | null;
  // Marketplace product overlay — set when a row picks a catalogue product
  price: number | null;
  price_unit: string | null;
  product_name: string | null;
  product_brand: string | null;
}

export interface WorkbenchMeta {
  source_file: string;
  processed_at: string;
  totals: {
    a1a3_kgco2e: number;
    a1a3_tco2e: number;
    by_group: Record<string, number>;
    by_category: Record<string, number>;
  };
  warnings: Array<{ category: string; count: number; message: string }>;
}

export interface ProjectMeta {
  projectName: string;
  builtUpArea: number;
}

export interface ConstructionState {
  mode: 'benchmark' | 'past_project';
  benchmarkPerSqm: number;
  electricityKwh: string;
  dieselL: string;
  pastArea: string;
}

export interface OperationsState {
  mode: 'estimated' | 'measured';
  epi: number;
  gridFactor: number;
  renewablesPct: number;
  systemMix: { hvac: number; lighting: number; plug: number; dhw: number; vertical: number; other: number };
  occupantsPerSqm: number;
  waterPerPersonLpd: number;
  waterFactor: number;
  measured: null | { annualKwh: number; annualWater: number };
}

export interface EndOfLifeState {
  demolitionFactor: number;
  transportKm: number;
}

export type StageKey =
  | 'a1a3' | 'a4' | 'a5'
  | 'b1' | 'b2b3' | 'b4b5' | 'b6' | 'b7'
  | 'c1' | 'c2' | 'c3c4';

export interface StageBreakdownEntry {
  key: StageKey;
  label: string;
  tco2e: number;
  accent: string;
  tab: 'materials' | 'operations' | 'eol';
}

// Enriched row: includes computed per-row a4/b4b5 in tCO₂e
export interface EnrichedRow extends WorkbenchRow {
  a1a3_tco2e: number;
  a4_tco2e: number;
  b4b5_tco2e: number;
  replacements_count: number;
  density: number;
  long_lived: boolean;
  default_replacement_age: number | null;
  total_tco2e: number;          // a1a3 + a4 (consistent with SD+ MaterialsTab semantics)
}

// ── Context value shape ─────────────────────────────────────────────────────

interface WorkbenchContextValue {
  // Data
  rows: WorkbenchRow[];
  enrichedRows: EnrichedRow[];
  meta: WorkbenchMeta | null;
  itemDetails: ItemDetail[];
  hasData: boolean;
  projectMeta: ProjectMeta;

  // Seeding
  seed(rows: WorkbenchRow[], meta: WorkbenchMeta, itemDetails?: ItemDetail[]): void;
  reset(): void;

  // Per-row mutations
  setFactor(id: string, factor: number, source?: string, note?: string | null): void;
  setProduct(id: string, product: {
    factor: number; unit?: string | null; price?: number | null; priceUnit?: string | null;
    productName: string; productBrand?: string | null;
  }): void;
  setTransportKm(id: string, km: number | null): void;
  setReplacementAge(id: string, age: number | null): void;
  setProjectMeta(patch: Partial<ProjectMeta>): void;

  // Lifecycle stage state
  years: number;
  setYears(v: number): void;
  construction: ConstructionState;
  updateConstruction(patch: Partial<ConstructionState>): void;
  operations: OperationsState;
  updateOperations(patch: Partial<OperationsState>): void;
  endOfLife: EndOfLifeState;
  updateEndOfLife(patch: Partial<EndOfLifeState>): void;

  b1Refrigerant: number;
  setB1Refrigerant(v: number): void;
  b2b3MaintenancePct: number;
  setB2b3MaintenancePct(v: number): void;

  // Interventions
  b6Interventions: Set<string>;
  b7Interventions: Set<string>;
  eolInterventions: Set<string>;
  toggleIntervention(stage: 'b6' | 'b7' | 'eol', id: string): void;

  // Scenarios
  scenario: string;
  applyScenario(name: string): void;

  // Stage totals (tCO₂e)
  liveTotalA1A3: number;
  liveTotalA4: number;
  liveTotalB4B5: number;
  liveTotalCostInr: number;
  pricedRowCount: number;
  a5Tco2e: number;
  a5DerivedPerSqm: number | null;
  b1Tco2e: number;
  b2b3Tco2e: number;
  b6Tco2e: number;
  b6Base: number;
  b6Adjusted: ReturnType<typeof applyEnergyInterventions>;
  b7Tco2e: number;
  b7Base: number;
  b7Adjusted: ReturnType<typeof applyWaterInterventions>;
  c1Tco2e: number;
  c2Tco2e: number;
  c3c4Tco2e: number;
  cBase: number;
  cAdjusted: ReturnType<typeof applyEolInterventions>;

  liveLifetimeTco2e: number;
  stageBreakdown: StageBreakdownEntry[];

  // Breakdowns
  liveBreakdown: Array<{ group: GroupSlug; accent: string; tco2e: number }>;
  wasteByGroup: Record<string, number>;
  totalWasteTonnes: number;
  sourcesMix: Record<string, number>;

  // Baseline reference (no overrides, no interventions)
  baselineTotals: {
    a1a3: number;
    a4: number;
    materialsTotal: number;
    lifecycle: number;
  };

  // Toggles
  recommendationsOn: boolean;
  setRecommendationsOn(v: boolean): void;
}

const WorkbenchContext = createContext<WorkbenchContextValue | null>(null);

// ── sessionStorage ───────────────────────────────────────────────────────────

const STORAGE_KEY = 'boqApp.workbench.v2';

interface PersistedShape {
  rows: WorkbenchRow[];
  meta: WorkbenchMeta | null;
  itemDetails: ItemDetail[];
  projectMeta: ProjectMeta;
  years: number;
  construction: ConstructionState;
  operations: OperationsState;
  endOfLife: EndOfLifeState;
  b1Refrigerant: number;
  b2b3MaintenancePct: number;
  b6Interventions: string[];
  b7Interventions: string[];
  eolInterventions: string[];
  scenario: string;
  recommendationsOn: boolean;
}

function loadFromStorage(): PersistedShape | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    return JSON.parse(raw) as PersistedShape;
  } catch {
    return null;
  }
}

function saveToStorage(snap: PersistedShape) {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(snap));
  } catch { /* quota / private mode */ }
}

// ── Provider ─────────────────────────────────────────────────────────────────

export function WorkbenchProvider({ children }: { children: React.ReactNode }) {
  const persisted = loadFromStorage();

  // Core data
  const [rows, setRows] = useState<WorkbenchRow[]>(persisted?.rows ?? []);
  const [meta, setMeta] = useState<WorkbenchMeta | null>(persisted?.meta ?? null);
  const [itemDetails, setItemDetails] = useState<ItemDetail[]>(persisted?.itemDetails ?? []);
  const [projectMeta, setProjectMetaState] = useState<ProjectMeta>(
    persisted?.projectMeta ?? { projectName: 'Untitled BOQ', builtUpArea: DEFAULT_BUILT_UP_AREA }
  );

  // Lifecycle state
  const [years, setYears] = useState<number>(persisted?.years ?? DEFAULT_YEARS);
  const [construction, setConstruction] = useState<ConstructionState>(persisted?.construction ?? { ...DEFAULT_A5 });
  const [operations, setOperations] = useState<OperationsState>(persisted?.operations ?? { ...DEFAULT_OPERATIONS });
  const [endOfLife, setEndOfLife] = useState<EndOfLifeState>(persisted?.endOfLife ?? { ...DEFAULT_EOL });
  const [b1Refrigerant, setB1Refrigerant] = useState<number>(persisted?.b1Refrigerant ?? 0);
  const [b2b3MaintenancePct, setB2b3MaintenancePct] = useState<number>(persisted?.b2b3MaintenancePct ?? 0);

  // Interventions (Set<string>)
  const [b6Interventions, setB6Interventions] = useState<Set<string>>(new Set(persisted?.b6Interventions ?? []));
  const [b7Interventions, setB7Interventions] = useState<Set<string>>(new Set(persisted?.b7Interventions ?? []));
  const [eolInterventions, setEolInterventions] = useState<Set<string>>(new Set(persisted?.eolInterventions ?? []));

  const [scenario, setScenario] = useState<string>(persisted?.scenario ?? 'baseline');
  const [recommendationsOn, setRecommendationsOn] = useState<boolean>(persisted?.recommendationsOn ?? true);

  // Persist every state change
  useEffect(() => {
    saveToStorage({
      rows, meta, itemDetails, projectMeta, years,
      construction, operations, endOfLife,
      b1Refrigerant, b2b3MaintenancePct,
      b6Interventions: Array.from(b6Interventions),
      b7Interventions: Array.from(b7Interventions),
      eolInterventions: Array.from(eolInterventions),
      scenario, recommendationsOn,
    });
  }, [
    rows, meta, itemDetails, projectMeta, years,
    construction, operations, endOfLife,
    b1Refrigerant, b2b3MaintenancePct,
    b6Interventions, b7Interventions, eolInterventions,
    scenario, recommendationsOn,
  ]);

  // ── Mutators ───────────────────────────────────────────────────────────────

  const flipToCustom = useCallback(() => {
    setScenario((s) => (s === 'custom' ? s : 'custom'));
  }, []);

  const seed = useCallback((newRows: WorkbenchRow[], newMeta: WorkbenchMeta, newItemDetails?: ItemDetail[]) => {
    setRows(newRows);
    setMeta(newMeta);
    if (newItemDetails) setItemDetails(newItemDetails);
    if (newMeta?.source_file) {
      setProjectMetaState((prev) => ({ ...prev, projectName: newMeta.source_file }));
    }
  }, []);

  const reset = useCallback(() => {
    setRows([]); setMeta(null); setItemDetails([]);
    setConstruction({ ...DEFAULT_A5 });
    setOperations({ ...DEFAULT_OPERATIONS });
    setEndOfLife({ ...DEFAULT_EOL });
    setB1Refrigerant(0); setB2b3MaintenancePct(0);
    setB6Interventions(new Set()); setB7Interventions(new Set()); setEolInterventions(new Set());
    setScenario('baseline');
    try { sessionStorage.removeItem(STORAGE_KEY); } catch { /* noop */ }
  }, []);

  const setFactor = useCallback(
    (id: string, factor: number, source: string = 'User Defined', note: string | null = null) => {
      setRows((prev) => prev.map((r) => {
        if (r.id !== id) return r;
        return {
          ...r,
          factor_kgco2e_per_unit: factor,
          a1a3_kgco2e: r.qty * factor,
          needs_factor: false,
          factor_source: source,
          custom_note: note,
        };
      }));
    },
    []
  );

  const setProduct = useCallback(
    (id: string, product: {
      factor: number; unit?: string | null; price?: number | null; priceUnit?: string | null;
      productName: string; productBrand?: string | null;
    }) => {
      setRows((prev) => prev.map((r) => {
        if (r.id !== id) return r;
        return {
          ...r,
          factor_kgco2e_per_unit: product.factor,
          a1a3_kgco2e: r.qty * product.factor,
          needs_factor: false,
          factor_source: 'EPD',
          custom_note: null,
          price: product.price ?? null,
          price_unit: product.priceUnit ?? null,
          product_name: product.productName,
          product_brand: product.productBrand ?? null,
        };
      }));
    },
    []
  );

  const setTransportKm = useCallback((id: string, km: number | null) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, transport_km: km } : r)));
  }, []);

  const setReplacementAge = useCallback((id: string, age: number | null) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, replacement_age: age } : r)));
  }, []);

  const setProjectMeta = useCallback((patch: Partial<ProjectMeta>) => {
    setProjectMetaState((prev) => ({ ...prev, ...patch }));
  }, []);

  const updateConstruction = useCallback((patch: Partial<ConstructionState>) => {
    setConstruction((prev) => ({ ...prev, ...patch }));
  }, []);

  const updateOperations = useCallback((patch: Partial<OperationsState>) => {
    setOperations((prev) => ({ ...prev, ...patch }));
    flipToCustom();
  }, [flipToCustom]);

  const updateEndOfLife = useCallback((patch: Partial<EndOfLifeState>) => {
    setEndOfLife((prev) => ({ ...prev, ...patch }));
    flipToCustom();
  }, [flipToCustom]);

  const toggleIntervention = useCallback((stage: 'b6' | 'b7' | 'eol', id: string) => {
    const setter =
      stage === 'b6' ? setB6Interventions
      : stage === 'b7' ? setB7Interventions
      : setEolInterventions;
    setter((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
    flipToCustom();
  }, [flipToCustom]);

  const applyScenario = useCallback((name: string) => {
    const preset = SCENARIO_PRESETS[name];
    if (!preset) { setScenario(name); return; }
    setOperations((prev) => ({ ...prev, ...preset.operations }));
    setScenario(name);
  }, []);

  // ── Derivations ────────────────────────────────────────────────────────────

  const enrichedRows: EnrichedRow[] = useMemo(() => {
    return rows.map((r) => {
      const density = densityForUnit(r.unit);
      const transportKm = r.transport_km ?? DEFAULT_TRANSPORT_KM;
      const wasteTonnes = r.qty * density;
      const a4Kg = wasteTonnes * transportKm * TRANSPORT_FACTOR;

      const longLived = isLongLivedCategory(r.category);
      const defaultAge = longLived ? null : defaultReplacementAge(r.category);
      const age = r.replacement_age ?? defaultAge;
      const replacementsCount = age && age > 0
        ? Math.max(0, Math.ceil(years / age) - 1)
        : 0;
      const b4b5Kg = r.a1a3_kgco2e * replacementsCount;

      return {
        ...r,
        density,
        long_lived: longLived,
        default_replacement_age: defaultAge,
        a1a3_tco2e: r.a1a3_kgco2e / 1000,
        a4_tco2e: a4Kg / 1000,
        b4b5_tco2e: b4b5Kg / 1000,
        replacements_count: replacementsCount,
        total_tco2e: (r.a1a3_kgco2e + a4Kg) / 1000,
      };
    });
  }, [rows, years]);

  // ── Totals ────────────────────────────────────────────────────────────────

  const liveTotalA1A3 = useMemo(() => enrichedRows.reduce((s, r) => s + r.a1a3_tco2e, 0), [enrichedRows]);
  const liveTotalA4 = useMemo(() => enrichedRows.reduce((s, r) => s + r.a4_tco2e, 0), [enrichedRows]);
  const liveTotalB4B5 = useMemo(() => enrichedRows.reduce((s, r) => s + r.b4b5_tco2e, 0), [enrichedRows]);
  // Marketplace-priced material cost — only rows with a price applied contribute,
  // so this is a partial estimate, not a full BoQ cost (most rows have no price source).
  const liveTotalCostInr = useMemo(
    () => rows.reduce((s, r) => s + (r.price != null ? r.qty * r.price : 0), 0),
    [rows]
  );
  const pricedRowCount = useMemo(() => rows.filter((r) => r.price != null).length, [rows]);

  // A5 — construction
  const a5Tco2e = useMemo(() => {
    const area = projectMeta.builtUpArea || 0;
    if (construction.mode === 'past_project') {
      const ek = parseFloat(construction.electricityKwh) || 0;
      const dl = parseFloat(construction.dieselL) || 0;
      const pa = parseFloat(construction.pastArea) || 0;
      if (pa <= 0) return 0;
      const pastKg = ek * operations.gridFactor + dl * DIESEL_KGCO2_PER_LITRE;
      const perSqm = pastKg / pa;
      return (perSqm * area) / 1000;
    }
    return ((construction.benchmarkPerSqm || 0) * area) / 1000;
  }, [construction, projectMeta.builtUpArea, operations.gridFactor]);

  const a5DerivedPerSqm = useMemo(() => {
    if (construction.mode !== 'past_project') return null;
    const ek = parseFloat(construction.electricityKwh) || 0;
    const dl = parseFloat(construction.dieselL) || 0;
    const pa = parseFloat(construction.pastArea) || 0;
    if (pa <= 0) return null;
    return (ek * operations.gridFactor + dl * DIESEL_KGCO2_PER_LITRE) / pa;
  }, [construction, operations.gridFactor]);

  // B1 — user-entered
  const b1Tco2e = b1Refrigerant || 0;

  // B2-B3 — % of A1-A3 over the analysis window
  const b2b3Tco2e = useMemo(
    () => (liveTotalA1A3 * (b2b3MaintenancePct / 100) * (years / 25)),
    [liveTotalA1A3, b2b3MaintenancePct, years]
  );

  // B6 — operational energy
  const b6Base = useMemo(() => {
    if (operations.mode === 'measured' && operations.measured?.annualKwh) {
      return (operations.measured.annualKwh * operations.gridFactor * years) / 1000;
    }
    const area = projectMeta.builtUpArea || 0;
    return (operations.epi * area * operations.gridFactor * years) / 1000;
  }, [operations, projectMeta.builtUpArea, years]);

  const b6Adjusted = useMemo(
    () => applyEnergyInterventions(b6Base, operations.gridFactor, Array.from(b6Interventions)),
    [b6Base, operations.gridFactor, b6Interventions]
  );
  const b6Tco2e = b6Adjusted.value;

  // B7 — operational water
  const b7Base = useMemo(() => {
    if (operations.mode === 'measured' && operations.measured?.annualWater) {
      return (operations.measured.annualWater * operations.waterFactor * years) / 1000;
    }
    const area = projectMeta.builtUpArea || 0;
    const occupants = operations.occupantsPerSqm * area;
    return (occupants * operations.waterPerPersonLpd * 365 * operations.waterFactor * years) / 1000;
  }, [operations, projectMeta.builtUpArea, years]);

  const b7Adjusted = useMemo(
    () => applyWaterInterventions(b7Base, Array.from(b7Interventions)),
    [b7Base, b7Interventions]
  );
  const b7Tco2e = b7Adjusted.value;

  // Per-group waste tonnage (drives C2/C3/C4)
  const wasteByGroup = useMemo(() => {
    const map: Record<string, number> = {};
    enrichedRows.forEach((r) => {
      const tonnes = r.qty * r.density;
      map[r.group] = (map[r.group] || 0) + tonnes;
    });
    return map;
  }, [enrichedRows]);

  const totalWasteTonnes = useMemo(
    () => Object.values(wasteByGroup).reduce((s, t) => s + t, 0),
    [wasteByGroup]
  );

  const c1Tco2e = useMemo(
    () => (projectMeta.builtUpArea * endOfLife.demolitionFactor) / 1000,
    [projectMeta.builtUpArea, endOfLife.demolitionFactor]
  );

  const c2Tco2e = useMemo(
    () => (totalWasteTonnes * endOfLife.transportKm * TRANSPORT_FACTOR) / 1000,
    [totalWasteTonnes, endOfLife.transportKm]
  );

  // C3+C4 base = 0; interventions still apply via cBase composition
  const c3c4Base = 0;
  const cBase = useMemo(() => c1Tco2e + c2Tco2e + c3c4Base, [c1Tco2e, c2Tco2e]);
  const cAdjusted = useMemo(
    () => applyEolInterventions(cBase, Array.from(eolInterventions)),
    [cBase, eolInterventions]
  );
  const eolFactor = cBase > 0 ? cAdjusted.value / cBase : 1;
  const c3c4Tco2e = c3c4Base * eolFactor;

  // Lifecycle total
  const liveLifetimeTco2e = useMemo(
    () =>
      liveTotalA1A3 + liveTotalA4 + a5Tco2e
      + b1Tco2e + b2b3Tco2e + liveTotalB4B5 + b6Tco2e + b7Tco2e
      + c1Tco2e + c2Tco2e + c3c4Tco2e,
    [
      liveTotalA1A3, liveTotalA4, a5Tco2e,
      b1Tco2e, b2b3Tco2e, liveTotalB4B5, b6Tco2e, b7Tco2e,
      c1Tco2e, c2Tco2e, c3c4Tco2e,
    ]
  );

  const stageBreakdown: StageBreakdownEntry[] = useMemo(() => ([
    { key: 'a1a3', label: 'A1–A3 Materials',         tco2e: liveTotalA1A3, accent: '#916AAC', tab: 'materials' },
    { key: 'a4',   label: 'A4 Transport',            tco2e: liveTotalA4,   accent: '#A78BCA', tab: 'materials' },
    { key: 'a5',   label: 'A5 Construction',         tco2e: a5Tco2e,       accent: '#7CA3EE', tab: 'materials' },
    { key: 'b1',   label: 'B1 Use phase',            tco2e: b1Tco2e,       accent: '#B0CFFF', tab: 'operations' },
    { key: 'b2b3', label: 'B2–B3 Maintenance',       tco2e: b2b3Tco2e,     accent: '#9BBFF4', tab: 'operations' },
    { key: 'b4b5', label: 'B4–B5 Replacement',       tco2e: liveTotalB4B5, accent: '#FFAA7A', tab: 'materials' },
    { key: 'b6',   label: 'B6 Operational energy',   tco2e: b6Tco2e,       accent: '#E29578', tab: 'operations' },
    { key: 'b7',   label: 'B7 Operational water',    tco2e: b7Tco2e,       accent: '#26E0A3', tab: 'operations' },
    { key: 'c1',   label: 'C1 Demolition',           tco2e: c1Tco2e,       accent: '#0EA5A8', tab: 'eol' },
    { key: 'c2',   label: 'C2 Waste transport',      tco2e: c2Tco2e,       accent: '#0F766E', tab: 'eol' },
    { key: 'c3c4', label: 'C3–C4 Processing & disposal', tco2e: c3c4Tco2e, accent: '#0B5C57', tab: 'eol' },
  ]), [liveTotalA1A3, liveTotalA4, a5Tco2e, b1Tco2e, b2b3Tco2e, liveTotalB4B5, b6Tco2e, b7Tco2e, c1Tco2e, c2Tco2e, c3c4Tco2e]);

  const liveBreakdown = useMemo(() => {
    const map: Record<string, { group: GroupSlug; accent: string; tco2e: number }> = {};
    enrichedRows.forEach((r) => {
      if (!map[r.group]) map[r.group] = { group: r.group, accent: '#916AAC', tco2e: 0 };
      map[r.group].tco2e += r.total_tco2e;
    });
    // Try to use the group's accent if available via taxonomy lookups; we keep the default for simplicity here.
    return Object.values(map).sort((a, b) => b.tco2e - a.tco2e);
  }, [enrichedRows]);

  const sourcesMix = useMemo(() => {
    const m: Record<string, number> = { EPD: 0, EDGE: 0, IFC: 0, 'User Defined': 0, Default: 0, Other: 0 };
    enrichedRows.forEach((r) => {
      const k = r.factor_source || 'Default';
      if (m[k] !== undefined) m[k] += 1;
      else m.Other += 1;
    });
    return m;
  }, [enrichedRows]);

  // Baseline = no overrides, default transport, default ops/EoL benchmarks
  const baselineTotals = useMemo(() => {
    let a1a3 = 0, a4 = 0;
    rows.forEach((r) => {
      const density = densityForUnit(r.unit);
      a1a3 += r.a1a3_kgco2e / 1000;
      a4 += (r.qty * density * DEFAULT_TRANSPORT_KM * TRANSPORT_FACTOR) / 1000;
    });
    const materialsTotal = a1a3 + a4;
    const area = projectMeta.builtUpArea || 0;
    const baseA5 = (DEFAULT_A5.benchmarkPerSqm * area) / 1000;
    const baseB6 = (DEFAULT_OPERATIONS.epi * area * DEFAULT_OPERATIONS.gridFactor * years) / 1000;
    const baseB7 = (DEFAULT_OPERATIONS.occupantsPerSqm * area
                    * DEFAULT_OPERATIONS.waterPerPersonLpd * 365
                    * DEFAULT_OPERATIONS.waterFactor * years) / 1000;
    const baseC1 = (area * DEFAULT_EOL.demolitionFactor) / 1000;
    const totalWasteBase = rows.reduce((s, r) => s + r.qty * densityForUnit(r.unit), 0);
    const baseC2 = (totalWasteBase * DEFAULT_EOL.transportKm * TRANSPORT_FACTOR) / 1000;
    const lifecycle = materialsTotal + baseA5 + baseB6 + baseB7 + baseC1 + baseC2;
    return { a1a3, a4, materialsTotal, lifecycle };
  }, [rows, projectMeta.builtUpArea, years]);

  const value: WorkbenchContextValue = {
    rows, enrichedRows, meta, itemDetails, hasData: rows.length > 0, projectMeta,
    seed, reset,
    setFactor, setProduct, setTransportKm, setReplacementAge, setProjectMeta,
    years, setYears,
    construction, updateConstruction,
    operations, updateOperations,
    endOfLife, updateEndOfLife,
    b1Refrigerant, setB1Refrigerant,
    b2b3MaintenancePct, setB2b3MaintenancePct,
    b6Interventions, b7Interventions, eolInterventions, toggleIntervention,
    scenario, applyScenario,
    liveTotalA1A3, liveTotalA4, liveTotalB4B5, liveTotalCostInr, pricedRowCount,
    a5Tco2e, a5DerivedPerSqm,
    b1Tco2e, b2b3Tco2e,
    b6Tco2e, b6Base, b6Adjusted,
    b7Tco2e, b7Base, b7Adjusted,
    c1Tco2e, c2Tco2e, c3c4Tco2e, cBase, cAdjusted,
    liveLifetimeTco2e, stageBreakdown,
    liveBreakdown, wasteByGroup, totalWasteTonnes, sourcesMix,
    baselineTotals,
    recommendationsOn, setRecommendationsOn,
  };

  return <WorkbenchContext.Provider value={value}>{children}</WorkbenchContext.Provider>;
}

export function useWorkbench(): WorkbenchContextValue {
  const ctx = useContext(WorkbenchContext);
  if (!ctx) throw new Error('useWorkbench must be used inside WorkbenchProvider');
  return ctx;
}

// ── Payload → rows adapter ───────────────────────────────────────────────────

export function payloadToWorkbenchRows(payload: any): WorkbenchRow[] {
  return (payload.rows ?? []).map((r: any): WorkbenchRow => ({
    id:                     r.id,
    category:               r.category,
    group:                  r.group,
    group_display:          r.group_display,
    material:               r.material,
    qty:                    r.qty,
    unit:                   r.unit,
    a1a3_kgco2e:            r.a1a3_kgco2e ?? 0,
    factor_kgco2e_per_unit: r.factor_kgco2e_per_unit ?? 0,
    breakdown:              r.breakdown ?? {},
    source:                 r.source ?? '',
    factor_source:          r.factor_source ?? (r.needs_factor ? '' : 'Default'),
    custom_note:            null,
    needs_factor:           r.needs_factor ?? false,
    grade:                  r.grade ?? null,
    line_items:             r.line_items ?? [],
    transport_km:           null,
    replacement_age:        null,
    price:                  r.price ?? null,
    price_unit:             r.price_unit ?? null,
    product_name:           r.product_name ?? null,
    product_brand:          r.product_brand ?? null,
  }));
}

export function payloadToMeta(payload: any, fileName?: string): WorkbenchMeta {
  return {
    source_file:   payload.source_file ?? fileName ?? '',
    processed_at:  payload.processed_at ?? new Date().toISOString(),
    totals:        payload.totals ?? { a1a3_kgco2e: 0, a1a3_tco2e: 0, by_group: {}, by_category: {} },
    warnings:      payload.warnings ?? [],
  };
}
