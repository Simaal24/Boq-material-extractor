import React, { createContext, useContext, useState, useCallback } from 'react';
import type { CategorySlug, GroupSlug } from '../data/taxonomy';

// ── Item detail (flat per-line-item from backend, used by All Items tab) ─────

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

// ── Row type ──────────────────────────────────────────────────────────────────

export interface LineItem {
  description: string;
  qty: number;
  unit: string;
  a1a3_kgco2e: number;
  row: number;
  sheet: string;
}

export interface WorkbenchRow {
  id: string;
  category: CategorySlug;
  group: GroupSlug;
  group_display: string;
  material: string;
  qty: number;
  unit: string;
  // A1–A3 from backend
  a1a3_kgco2e: number;
  factor_kgco2e_per_unit: number;
  breakdown: Record<string, number>;
  source: string;
  needs_factor: boolean;
  grade: string | null;
  // Individual BOQ line items consolidated into this row
  line_items: LineItem[];
  // User-filled lifecycle stages (zero until user enters values)
  a4_kgco2e: number;
  a5_kgco2e: number;
  b4b5_kgco2e: number;
  b6_kgco2e: number;
  c1c4_kgco2e: number;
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

// ── Context value ─────────────────────────────────────────────────────────────

interface WorkbenchContextValue {
  rows: WorkbenchRow[];
  meta: WorkbenchMeta | null;
  itemDetails: ItemDetail[];
  seed(rows: WorkbenchRow[], meta: WorkbenchMeta, itemDetails?: ItemDetail[]): void;
  setFactor(id: string, factor: number): void;
  setStage(id: string, stage: 'a4_kgco2e' | 'a5_kgco2e' | 'b4b5_kgco2e' | 'b6_kgco2e' | 'c1c4_kgco2e', value: number): void;
  totals: {
    a1a3: number;
    a4: number;
    a5: number;
    b4b5: number;
    b6: number;
    c1c4: number;
    lifecycle: number;
    by_group: Record<GroupSlug, number>;
  };
}

// ── Context ───────────────────────────────────────────────────────────────────

const WorkbenchContext = createContext<WorkbenchContextValue | null>(null);

export function WorkbenchProvider({ children }: { children: React.ReactNode }) {
  const [rows, setRows] = useState<WorkbenchRow[]>([]);
  const [meta, setMeta] = useState<WorkbenchMeta | null>(null);
  const [itemDetails, setItemDetails] = useState<ItemDetail[]>([]);

  const seed = useCallback((newRows: WorkbenchRow[], newMeta: WorkbenchMeta, newItemDetails?: ItemDetail[]) => {
    setRows(newRows);
    setMeta(newMeta);
    if (newItemDetails) setItemDetails(newItemDetails);
  }, []);

  const setFactor = useCallback((id: string, factor: number) => {
    setRows((prev) =>
      prev.map((r) => {
        if (r.id !== id) return r;
        const a1a3 = r.qty * factor;
        return { ...r, factor_kgco2e_per_unit: factor, a1a3_kgco2e: a1a3, needs_factor: false };
      })
    );
  }, []);

  const setStage = useCallback((
    id: string,
    stage: 'a4_kgco2e' | 'a5_kgco2e' | 'b4b5_kgco2e' | 'b6_kgco2e' | 'c1c4_kgco2e',
    value: number
  ) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, [stage]: value } : r)));
  }, []);

  const totals = React.useMemo(() => {
    const a1a3 = rows.reduce((s, r) => s + r.a1a3_kgco2e, 0);
    const a4   = rows.reduce((s, r) => s + r.a4_kgco2e, 0);
    const a5   = rows.reduce((s, r) => s + r.a5_kgco2e, 0);
    const b4b5 = rows.reduce((s, r) => s + r.b4b5_kgco2e, 0);
    const b6   = rows.reduce((s, r) => s + r.b6_kgco2e, 0);
    const c1c4 = rows.reduce((s, r) => s + r.c1c4_kgco2e, 0);

    const by_group: Record<string, number> = {};
    rows.forEach((r) => {
      by_group[r.group] = (by_group[r.group] ?? 0) + r.a1a3_kgco2e;
    });

    return {
      a1a3, a4, a5, b4b5, b6, c1c4,
      lifecycle: a1a3 + a4 + a5 + b4b5 + b6 + c1c4,
      by_group: by_group as Record<GroupSlug, number>,
    };
  }, [rows]);

  return (
    <WorkbenchContext.Provider value={{ rows, meta, itemDetails, seed, setFactor, setStage, totals }}>
      {children}
    </WorkbenchContext.Provider>
  );
}

export function useWorkbench() {
  const ctx = useContext(WorkbenchContext);
  if (!ctx) throw new Error('useWorkbench must be used inside WorkbenchProvider');
  return ctx;
}

// ── Payload → rows adapter ────────────────────────────────────────────────────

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
    needs_factor:           r.needs_factor ?? false,
    grade:                  r.grade ?? null,
    line_items:             r.line_items ?? [],
    a4_kgco2e:   0,
    a5_kgco2e:   0,
    b4b5_kgco2e: 0,
    b6_kgco2e:   0,
    c1c4_kgco2e: 0,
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
