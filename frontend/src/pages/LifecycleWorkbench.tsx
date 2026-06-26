import React, { useEffect, useMemo, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  useWorkbench, payloadToWorkbenchRows, payloadToMeta,
} from '../context/WorkbenchContext';
import type { WorkbenchRow, EnrichedRow, LineItem, ItemDetail } from '../context/WorkbenchContext';
import { GROUP_META, GROUP_ORDER, TAXONOMY } from '../data/taxonomy';
import type { GroupSlug, CategorySlug } from '../data/taxonomy';
import MaterialFactorPicker from '../components/MaterialFactorPicker';
import A5ConstructionStrip from '../components/lifecycle/A5ConstructionStrip';
import OperationsTab from '../components/lifecycle/OperationsTab';
import EndOfLifeTab from '../components/lifecycle/EndOfLifeTab';
import ScenarioPresetSelector from '../components/lifecycle/ScenarioPresetSelector';
import numberWithCommas from '../utils/numberWithCommas';

const API = 'http://127.0.0.1:5000';
const SESSION_FP_KEY = 'boqApp.lastFilePath';

type TabId = 'materials' | 'operations' | 'eol' | 'items';

const TABS: { id: TabId; label: string; sub: string; accent: string }[] = [
  { id: 'materials',  label: 'Materials & Construction', sub: 'A1–A5', accent: '#916AAC' },
  { id: 'operations', label: 'Operations',                sub: 'B1–B7', accent: '#E29578' },
  { id: 'eol',        label: 'End of Life',               sub: 'C1–C4', accent: '#0EA5A8' },
  { id: 'items',      label: 'All Items',                 sub: 'audit',  accent: '#6B7280' },
];

function fmt(n: number, dp = 0) {
  return n.toLocaleString(undefined, { maximumFractionDigits: dp });
}

function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      width="12" height="12" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"
      style={{ transform: open ? 'rotate(90deg)' : 'rotate(0deg)', transition: 'transform 0.18s ease' }}
    >
      <polyline points="9 18 15 12 9 6" />
    </svg>
  );
}

function BreakdownBar({ breakdown, total }: { breakdown: Record<string, number>; total: number }) {
  if (!total || Object.keys(breakdown).length === 0) return null;
  const COLOURS = ['#916AAC', '#7CA3EE', '#26E0A3', '#F4A261', '#E29578', '#4ECDC4', '#9CA3AF'];
  const entries = Object.entries(breakdown).sort((a, b) => b[1] - a[1]);
  return (
    <div className="flex items-center gap-1.5">
      <div className="flex h-1.5 rounded-full overflow-hidden flex-1 min-w-[60px]" style={{ background: '#F3F4F6' }}>
        {entries.map(([k, v], i) => (
          <div key={k} style={{ width: `${(v / total) * 100}%`, background: COLOURS[i % COLOURS.length] }} />
        ))}
      </div>
      <span className="text-[10px] text-gray-400 shrink-0">{entries[0]?.[0]}</span>
    </div>
  );
}

// ── Expanded line items sub-table ────────────────────────────────────────────

function LineItemsTable({ items, accent }: { items: LineItem[]; accent: string }) {
  if (items.length === 0) return (
    <tr>
      <td colSpan={10} className="px-8 py-3 text-[11px] text-gray-400 italic bg-gray-50/60">
        No individual line items available
      </td>
    </tr>
  );

  return (
    <>
      <tr style={{ background: accent + '08' }}>
        <td />
        <td className="px-2 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400 text-center w-12">Row</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400" colSpan={3}>Description</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400 text-right">Qty</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400">Unit</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400 text-right">A1–A3 kg</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400">Sheet</td>
        <td />
      </tr>
      {items.map((li, i) => (
        <tr
          key={i}
          className="border-t border-dashed"
          style={{ borderColor: accent + '20', background: i % 2 === 0 ? accent + '04' : 'white' }}
        >
          <td className="w-6 pl-3"><div className="w-px h-full mx-auto" style={{ background: accent + '30' }} /></td>
          <td className="px-2 py-2 text-center">
            {li.row ? (
              <span className="inline-block text-[10px] font-bold text-gray-500 bg-gray-100 rounded px-1.5 py-0.5 font-mono">{li.row}</span>
            ) : (<span className="text-[10px] text-gray-300">—</span>)}
          </td>
          <td className="px-3 py-2 max-w-[300px]" colSpan={3}>
            <span className="text-[11px] text-gray-700 line-clamp-2 leading-snug" title={li.description}>{li.description || '—'}</span>
          </td>
          <td className="px-3 py-2 text-right text-[11px] font-medium text-gray-600">{li.qty > 0 ? fmt(li.qty, 2) : '—'}</td>
          <td className="px-3 py-2 text-[11px] text-gray-400">{li.unit}</td>
          <td className="px-3 py-2 text-right">
            {li.a1a3_kgco2e > 0 ? (
              <span className="text-[11px] font-semibold text-gray-700">{fmt(li.a1a3_kgco2e, 1)}</span>
            ) : (<span className="text-[10px] text-gray-300">—</span>)}
          </td>
          <td className="px-3 py-2 text-[10px] text-gray-400">{li.sheet && <span className="font-medium">{li.sheet}</span>}</td>
          <td />
        </tr>
      ))}
    </>
  );
}

// ── Materials table row ──────────────────────────────────────────────────────

function MaterialsTableRow({
  row, expanded, onToggle, accent,
}: {
  row: EnrichedRow; expanded: boolean; onToggle: () => void; accent: string;
}) {
  const tax = TAXONOMY[row.category as CategorySlug];
  const hasItems = row.line_items.length > 0;
  const { setFactor, setProduct, setReplacementAge } = useWorkbench();
  const factorUnit = `kgCO₂e/${row.unit || 'unit'}`;

  const [editingAge, setEditingAge] = useState(false);
  const [ageDraft, setAgeDraft] = useState<string>(
    row.replacement_age != null ? String(row.replacement_age) : (row.default_replacement_age != null ? String(row.default_replacement_age) : '')
  );

  const commitAge = () => {
    setEditingAge(false);
    const trimmed = ageDraft.trim();
    if (trimmed === '') { setReplacementAge(row.id, null); return; }
    const v = parseFloat(trimmed);
    if (!isNaN(v) && v >= 1 && v <= 200) setReplacementAge(row.id, v);
  };

  const ageDisplay = row.replacement_age ?? row.default_replacement_age;
  const ageTitle = row.replacements_count > 0
    ? `Replaced ${row.replacements_count}× over lifetime`
    : (row.long_lived ? 'Long-lived — enter a value if you want B4/B5 to include this row' : 'No replacement in window');

  return (
    <>
      <tr
        className="border-t border-gray-50 transition-colors"
        onClick={hasItems ? onToggle : undefined}
        title={hasItems ? `${row.line_items.length} line items — click to expand` : undefined}
        role={hasItems ? 'button' : undefined}
        tabIndex={hasItems ? 0 : undefined}
        onKeyDown={(e) => { if (hasItems && (e.key === 'Enter' || e.key === ' ')) onToggle(); }}
        style={{ cursor: hasItems ? 'pointer' : 'default', background: expanded ? accent + '06' : undefined }}
      >
        <td className="pl-3 pr-1 py-2.5 w-7">
          {hasItems ? (
            <span style={{ color: expanded ? accent : '#9CA3AF' }}><Chevron open={expanded} /></span>
          ) : (<span className="w-3 h-3 block" />)}
        </td>
        <td className="px-3 py-2.5">
          <div className="font-semibold text-[12px] text-gray-900">{row.material}</div>
          <div className="text-[10px] mt-0.5" style={{ color: accent }}>
            {tax?.display ?? row.category}
            {row.line_items.length > 0 && (
              <span className="ml-1.5 text-gray-300">· {row.line_items.length} items</span>
            )}
          </div>
        </td>
        <td className="px-2 py-2.5 text-[11px] text-gray-500">{row.grade ?? '—'}</td>
        <td className="px-2 py-2.5 text-right text-[12px] font-medium text-gray-800">{fmt(row.qty, 1)}</td>
        <td className="px-2 py-2.5 text-[11px] text-gray-400">{row.unit}</td>
        <td className="px-2 py-2.5 text-right" onClick={(e) => e.stopPropagation()}>
          <MaterialFactorPicker
            currentFactor={row.factor_kgco2e_per_unit > 0 ? row.factor_kgco2e_per_unit : null}
            currentSource={row.factor_source || null}
            customNote={row.custom_note}
            factorUnit={factorUnit}
            category={row.category}
            material={row.material}
            grade={row.grade}
            unit={row.unit}
            onCustomFactor={({ factor, note }) => setFactor(row.id, factor, 'User Defined', note)}
            onSelectProduct={({ factor, price, priceUnit, productName, productBrand }) =>
              setProduct(row.id, { factor, price, priceUnit, productName, productBrand })}
          />
          {row.price != null && (
            <div className="text-[10px] text-gray-400 mt-0.5">₹{row.price.toLocaleString()}{row.product_brand ? ` · ${row.product_brand}` : ''}</div>
          )}
        </td>
        <td className="px-2 py-2.5 text-right" onClick={(e) => e.stopPropagation()}>
          {editingAge ? (
            <input
              type="number" value={ageDraft}
              onChange={(e) => setAgeDraft(e.target.value)}
              onBlur={commitAge}
              onKeyDown={(e) => {
                if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
                if (e.key === 'Escape') { setAgeDraft(row.replacement_age != null ? String(row.replacement_age) : ''); setEditingAge(false); }
              }}
              className="w-[55px] text-right text-[11.5px] px-1.5 py-1 border border-[#FFAA7A] rounded focus:outline-none bg-white"
              autoFocus placeholder="—"
            />
          ) : (
            <button
              onClick={() => { setAgeDraft(ageDisplay != null ? String(ageDisplay) : ''); setEditingAge(true); }}
              className={`text-[11.5px] border-b border-dashed border-gray-300 hover:border-[#FFAA7A] hover:text-[#92400E] transition-colors ${ageDisplay != null ? 'text-gray-700' : 'text-gray-300'}`}
              title={ageTitle}
            >
              {ageDisplay != null ? ageDisplay : '—'}<span className="text-gray-400 ml-0.5 text-[10px]">yr</span>
            </button>
          )}
        </td>
        <td className="px-2 py-2.5 text-right">
          {row.needs_factor ? (
            <span className="text-[11px] text-gray-300">—</span>
          ) : (
            <div>
              <div className="text-[12px] font-semibold text-gray-800">{fmt(row.a1a3_kgco2e)}</div>
              {row.breakdown && row.a1a3_kgco2e > 0 && (
                <div className="mt-1 w-24 ml-auto"><BreakdownBar breakdown={row.breakdown} total={row.a1a3_kgco2e} /></div>
              )}
            </div>
          )}
        </td>
        <td className="px-2 py-2.5 text-right text-[11px] text-gray-600">
          {row.a4_tco2e * 1000 > 0.1 ? fmt(row.a4_tco2e * 1000, 1) : '—'}
        </td>
        <td className="px-2 py-2.5 text-right text-[12px] font-bold text-gray-900">
          {row.total_tco2e > 0 ? row.total_tco2e.toFixed(2) : '—'}
        </td>
      </tr>
      {expanded && hasItems && <LineItemsTable items={row.line_items} accent={accent} />}
    </>
  );
}

// ── Materials Tab ────────────────────────────────────────────────────────────

function MaterialsTabContent() {
  const { enrichedRows, meta, liveTotalA1A3, liveTotalA4 } = useWorkbench();
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  const grouped = useMemo(() => {
    const map = new Map<GroupSlug, EnrichedRow[]>();
    enrichedRows.forEach((r) => {
      if (!map.has(r.group)) map.set(r.group, []);
      map.get(r.group)!.push(r);
    });
    return map;
  }, [enrichedRows]);

  const needsFactorCount = enrichedRows.filter((r) => r.needs_factor).length;

  const toggleRow = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });

  return (
    <>
      {/* Category breakdown summary */}
      <div className="bg-white border border-gray-200 rounded-lg px-4 py-3 mb-4 flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-baseline gap-5 flex-wrap">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold">A1–A3</div>
            <div className="text-[18px] font-bold text-[#916AAC]">{numberWithCommas(Math.round(liveTotalA1A3))}<span className="text-[11px] text-gray-500 ml-1 font-normal">tCO₂e</span></div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold">A4 Transport</div>
            <div className="text-[16px] font-bold text-[#A78BCA]">{numberWithCommas(Math.round(liveTotalA4))}<span className="text-[11px] text-gray-500 ml-1 font-normal">tCO₂e</span></div>
          </div>
        </div>
      </div>

      {/* Materials groups */}
      <div className="space-y-4">
        {GROUP_ORDER.map((groupSlug) => {
          const groupRows = grouped.get(groupSlug);
          if (!groupRows || groupRows.length === 0) return null;
          const gm = GROUP_META[groupSlug];
          const groupTotal = groupRows.reduce((s, r) => s + r.a1a3_kgco2e, 0);
          const groupItems = groupRows.reduce((s, r) => s + r.line_items.length, 0);

          return (
            <div key={groupSlug} className="bg-white border border-gray-100 rounded-xl overflow-hidden shadow-sm">
              <div
                className="px-4 py-3 flex items-center justify-between"
                style={{ borderBottom: `2px solid ${gm.accent}20`, background: gm.accent + '06' }}
              >
                <div className="flex items-center gap-2.5">
                  <div className="w-2.5 h-2.5 rounded-full" style={{ background: gm.accent }} />
                  <span className="text-[13px] font-bold text-gray-900">{gm.display}</span>
                  <span className="text-[11px] text-gray-400">
                    {groupRows.length} {groupRows.length === 1 ? 'group' : 'groups'} · {groupItems} items
                  </span>
                </div>
                <div className="text-right">
                  <div className="text-[13px] font-bold text-gray-800">{(groupTotal / 1000).toFixed(2)} tCO₂e</div>
                  <div className="text-[10px] text-gray-400">{fmt(groupTotal)} kgCO₂e</div>
                </div>
              </div>

              <table className="w-full text-[12px]">
                <thead className="bg-gray-50 border-b border-gray-100">
                  <tr>
                    <th className="w-7" />
                    {[
                      { key: 'mat',   label: 'Material / Category', align: 'left'  },
                      { key: 'grade', label: 'Grade',               align: 'left'  },
                      { key: 'qty',   label: 'Qty',                 align: 'right' },
                      { key: 'unit',  label: 'Unit',                align: 'left'  },
                      { key: 'fac',   label: 'Factor',              align: 'right' },
                      { key: 'age',   label: 'Repl. age',           align: 'right' },
                      { key: 'a1a3',  label: 'A1–A3 kg',            align: 'right' },
                      { key: 'a4',    label: 'A4 kg',               align: 'right' },
                      { key: 'tot',   label: 'Total tCO₂e',         align: 'right' },
                    ].map((h) => (
                      <th
                        key={h.key}
                        className={`px-2 py-2 text-[9.5px] font-bold uppercase tracking-wider text-gray-400 ${h.align === 'right' ? 'text-right' : 'text-left'}`}
                      >
                        {h.label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {groupRows.map((row) => (
                    <MaterialsTableRow
                      key={row.id}
                      row={row}
                      expanded={expanded.has(row.id)}
                      onToggle={() => toggleRow(row.id)}
                      accent={gm.accent}
                    />
                  ))}
                </tbody>
              </table>
            </div>
          );
        })}
      </div>

      {needsFactorCount > 0 && (
        <div className="mt-5 p-4 bg-amber-50 border border-amber-200 rounded-xl">
          <div className="text-[12px] font-semibold text-amber-700 mb-2">
            {needsFactorCount} material {needsFactorCount === 1 ? 'group needs' : 'groups need'} an emission factor
          </div>
          <div className="grid grid-cols-2 gap-x-6 gap-y-0.5">
            {meta?.warnings?.map((w, i) => (
              <div key={i} className="text-[11px] text-amber-600">
                · <span className="font-medium">{w.category}</span> ({w.count} rows)
              </div>
            ))}
          </div>
        </div>
      )}

      {/* A5 construction strip */}
      <div className="mt-5">
        <A5ConstructionStrip />
      </div>
    </>
  );
}

// ── All Items Tab ────────────────────────────────────────────────────────────

function AllItemsTab({ items }: { items: ItemDetail[] }) {
  const [sheetFilter, setSheetFilter] = useState<string>('all');
  const [search, setSearch] = useState('');

  const sheets = useMemo(() => {
    const seen: string[] = [];
    items.forEach((it) => { if (it.sheet && !seen.includes(it.sheet)) seen.push(it.sheet); });
    return seen;
  }, [items]);

  const filtered = useMemo(() => {
    let list = items;
    if (sheetFilter !== 'all') list = list.filter((it) => it.sheet === sheetFilter);
    if (search.trim()) {
      const terms = search.toLowerCase().split(/\s+/).filter(Boolean);
      list = list.filter((it) => terms.every((t) =>
        (it.description ?? '').toLowerCase().includes(t)
        || (it.material ?? '').toLowerCase().includes(t)
        || (it.category ?? '').toLowerCase().includes(t)
      ));
    }
    return list;
  }, [items, sheetFilter, search]);

  if (items.length === 0) {
    return <div className="bg-white border border-gray-200 rounded-xl p-8 text-center text-[12px] text-gray-400">No individual line items captured</div>;
  }

  return (
    <div className="bg-white border border-gray-200 rounded-xl overflow-hidden">
      <div className="px-4 py-3 border-b border-gray-100 flex items-center gap-3 flex-wrap">
        <input
          type="text" placeholder="Search description, material, category…"
          value={search} onChange={(e) => setSearch(e.target.value)}
          className="flex-1 min-w-[200px] text-[12px] px-3 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#916AAC]"
        />
        <select
          value={sheetFilter} onChange={(e) => setSheetFilter(e.target.value)}
          className="text-[12px] px-3 py-1.5 border border-gray-200 rounded bg-white"
        >
          <option value="all">All sheets ({sheets.length})</option>
          {sheets.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        <span className="text-[11px] text-gray-400">{filtered.length} of {items.length} items · {fmt(filtered.reduce((s, it) => s + (it.a1a3_kgco2e || 0), 0), 0)} kgCO₂e</span>
      </div>
      <div className="max-h-[600px] overflow-y-auto">
        <table className="w-full text-[12px]">
          <thead className="bg-gray-50 sticky top-0 z-10">
            <tr>
              <th className="px-2 py-2.5 text-center text-[9px] font-bold uppercase tracking-wider text-gray-400 w-14">Row</th>
              <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Description</th>
              <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Category</th>
              <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Material</th>
              <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Grade</th>
              <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Unit</th>
              <th className="px-3 py-2.5 text-right text-[9px] font-bold uppercase tracking-wider text-gray-400">Qty</th>
              <th className="px-3 py-2.5 text-right text-[9px] font-bold uppercase tracking-wider text-gray-400">A1–A3 kg</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((it, i) => {
              const nf = it.needs_factor;
              const a1a3 = it.a1a3_kgco2e || 0;
              return (
                <tr key={i} className="border-t border-gray-50 hover:bg-gray-50/40">
                  <td className="px-2 py-2 text-center text-[10px] font-mono text-gray-500">{it.row_index || '—'}</td>
                  <td className="px-3 py-2 max-w-[400px]">
                    <div className="text-[11.5px] text-gray-700 line-clamp-2 leading-snug" title={it.description}>{it.description || '—'}</div>
                    {it.sheet && <div className="text-[9.5px] text-gray-400 mt-0.5">{it.sheet}</div>}
                  </td>
                  <td className="px-3 py-2 text-[10.5px] text-gray-500">{it.category || '—'}</td>
                  <td className="px-3 py-2 text-[11px] text-gray-700">{it.material || '—'}</td>
                  <td className="px-3 py-2 text-[10.5px] text-gray-500">{it.grade || '—'}</td>
                  <td className="px-3 py-2 text-[10.5px] text-gray-500">{it.unit}</td>
                  <td className="px-3 py-2 text-right text-[11px] text-gray-700">{typeof it.quantity === 'number' ? fmt(it.quantity, 2) : it.quantity}</td>
                  <td className="px-3 py-2 text-right">
                    {nf ? (
                      <span className="text-[10px] font-semibold text-amber-500">needs factor</span>
                    ) : (
                      <span className="text-[11px] font-semibold text-gray-700">{fmt(a1a3, 1)}</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ── KPI strip ────────────────────────────────────────────────────────────────

function KpiCard({
  label, value, unit, sub, accent, onClick,
}: { label: string; value: string; unit?: string; sub?: string; accent: string; onClick?: () => void }) {
  return (
    <div
      onClick={onClick}
      className={`bg-white border rounded-lg p-3 ${onClick ? 'cursor-pointer hover:shadow-md transition-shadow' : ''}`}
      style={{ borderLeftWidth: 4, borderLeftColor: accent, borderTopColor: '#e5e7eb', borderRightColor: '#e5e7eb', borderBottomColor: '#e5e7eb' }}
    >
      <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold mb-1">{label}</div>
      <div className="flex items-baseline gap-1">
        <span className="text-[20px] font-bold text-gray-900 leading-tight">{value}</span>
        {unit && <span className="text-[11px] text-gray-500">{unit}</span>}
      </div>
      {sub && <div className="text-[10px] text-gray-500 mt-0.5">{sub}</div>}
    </div>
  );
}

// ── Project settings strip ───────────────────────────────────────────────────

function ProjectSettingsStrip() {
  const wb = useWorkbench();
  return (
    <div className="bg-white border border-gray-200 rounded-lg px-4 py-3 mb-4 flex items-center gap-4 flex-wrap">
      <div className="flex items-center gap-1.5">
        <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold">Project</label>
        <input
          type="text" value={wb.projectMeta.projectName}
          onChange={(e) => wb.setProjectMeta({ projectName: e.target.value })}
          className="text-[12px] px-2 py-1 border border-gray-200 rounded bg-white focus:outline-none focus:border-[#916AAC] min-w-[200px]"
        />
      </div>
      <div className="flex items-center gap-1.5">
        <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold">Built-up area</label>
        <input
          type="number" min="0" step="100" value={wb.projectMeta.builtUpArea}
          onChange={(e) => wb.setProjectMeta({ builtUpArea: parseFloat(e.target.value) || 0 })}
          className="w-24 text-right text-[12px] px-2 py-1 border border-gray-200 rounded bg-white focus:outline-none focus:border-[#916AAC]"
        />
        <span className="text-[11px] text-gray-500">m²</span>
      </div>
      <div className="flex items-center gap-1.5">
        <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold">Lifetime</label>
        <input
          type="number" min="1" max="100" step="1" value={wb.years}
          onChange={(e) => wb.setYears(parseFloat(e.target.value) || 25)}
          className="w-16 text-right text-[12px] px-2 py-1 border border-gray-200 rounded bg-white focus:outline-none focus:border-[#916AAC]"
        />
        <span className="text-[11px] text-gray-500">years</span>
      </div>
      <div className="ml-auto">
        <ScenarioPresetSelector />
      </div>
    </div>
  );
}

// ── Main page ────────────────────────────────────────────────────────────────

export default function LifecycleWorkbench() {
  const navigate = useNavigate();
  const location = useLocation();
  const wb = useWorkbench();
  const [filePath, setFilePath] = useState(() => sessionStorage.getItem(SESSION_FP_KEY) ?? '');
  const [downloading, setDownloading] = useState(false);
  const [dlError, setDlError] = useState('');

  // Tab from ?tab= query param
  const activeTab: TabId = useMemo(() => {
    const params = new URLSearchParams(location.search);
    const t = params.get('tab') as TabId | null;
    return TABS.find((x) => x.id === t)?.id ?? 'materials';
  }, [location.search]);

  const goTab = (tabId: TabId) => {
    const params = new URLSearchParams(location.search);
    params.set('tab', tabId);
    navigate(`${location.pathname}?${params.toString()}`, { replace: true });
  };

  // Seed from navigation state
  useEffect(() => {
    const state = location.state as { payload?: any; itemDetails?: ItemDetail[]; fileName?: string; filePath?: string } | null;
    if (state?.payload?.rows && !wb.hasData) {
      wb.seed(
        payloadToWorkbenchRows(state.payload),
        payloadToMeta(state.payload, state.fileName),
        state.itemDetails,
      );
      const fp = state.filePath ?? '';
      setFilePath(fp);
      if (fp) sessionStorage.setItem(SESSION_FP_KEY, fp);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const totalLineItems = wb.rows.reduce((s, r) => s + r.line_items.length, 0);

  const downloadVerification = async () => {
    if (!filePath) return;
    setDownloading(true);
    setDlError('');
    try {
      const res = await fetch(`${API}/api/download-verification?file_path=${encodeURIComponent(filePath)}`);
      if (!res.ok) {
        const body = await res.text();
        let msg = body;
        try { msg = JSON.parse(body)?.error ?? body; } catch { /* keep raw */ }
        if (res.status === 404) msg = 'No cached data — re-upload the file and try again.';
        throw new Error(msg);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = res.headers.get('Content-Disposition')?.match(/filename="?([^"]+)"?/)?.[1] ?? 'verification.xlsx';
      a.click();
      URL.revokeObjectURL(url);
    } catch (e: any) {
      setDlError(e?.message ?? 'Download failed');
    } finally {
      setDownloading(false);
    }
  };

  // ── Empty state ───────────────────────────────────────────────────────────

  if (!wb.hasData) {
    return (
      <div className="px-6 pb-10 max-w-[1040px] mx-auto">
        <div className="mt-8 text-center py-16 bg-white border rounded-xl">
          <div className="text-[13px] text-gray-400 mb-4">No data loaded yet</div>
          <button
            onClick={() => navigate('/upload')}
            className="text-[13px] font-semibold text-purple-600 hover:text-purple-800 transition"
          >
            Upload a BoQ to get started
          </button>
        </div>
      </div>
    );
  }

  const totalPerSqm = wb.projectMeta.builtUpArea > 0
    ? Math.round((wb.liveLifetimeTco2e * 1000) / wb.projectMeta.builtUpArea)
    : 0;

  return (
    <div className="px-6 pb-10 max-w-[1280px] mx-auto">

      {/* ── Page header ──────────────────────────────────────────────────────── */}
      <div className="pt-6 pb-4 flex items-start justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-[20px] font-bold text-gray-900">Lifecycle Workbench</h1>
          {wb.meta && (
            <p className="text-[12px] text-gray-400 mt-0.5">
              {wb.meta.source_file} · {wb.rows.length} material groups · {totalLineItems} line items
            </p>
          )}
        </div>
        <div className="flex flex-col items-end gap-1 shrink-0">
          <div className="flex items-center gap-2">
            <button
              onClick={() => navigate('/report')}
              className="px-3 py-2 bg-[#916AAC] hover:bg-[#7d5594] text-white text-[12px] font-semibold rounded-lg inline-flex items-center gap-1.5"
              title="Open Carbon Dashboard"
            >
              Dashboard
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>
              </svg>
            </button>
            {filePath && (
              <button
                onClick={downloadVerification}
                disabled={downloading}
                className="flex items-center gap-1.5 px-3 py-2 bg-white border border-gray-200 text-gray-600 text-[12px] font-semibold rounded-lg hover:bg-gray-50 hover:border-gray-300 transition disabled:opacity-40"
                title="Download full item-level extraction as Excel"
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/>
                  <polyline points="7 10 12 15 17 10"/>
                  <line x1="12" y1="15" x2="12" y2="3"/>
                </svg>
                {downloading ? 'Generating…' : 'Excel'}
              </button>
            )}
          </div>
          {dlError && <p className="text-[11px] text-red-500 max-w-[280px] text-right">{dlError}</p>}
        </div>
      </div>

      {/* ── Project settings strip ───────────────────────────────────────────── */}
      <ProjectSettingsStrip />

      {/* ── KPI strip ────────────────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-6 gap-2.5 mb-5">
        <KpiCard
          label={`Lifecycle total (${wb.years} yr)`}
          value={numberWithCommas(Math.round(wb.liveLifetimeTco2e))}
          unit="tCO₂e"
          sub={`${totalPerSqm} kgCO₂e/m²`}
          accent="#6B4F8A"
        />
        <KpiCard
          label="A1–A5 Embodied"
          value={numberWithCommas(Math.round(wb.liveTotalA1A3 + wb.liveTotalA4 + wb.a5Tco2e))}
          unit="tCO₂e" accent="#916AAC"
          onClick={() => goTab('materials')}
        />
        <KpiCard
          label="B4–B5 Replacement"
          value={numberWithCommas(Math.round(wb.liveTotalB4B5))}
          unit="tCO₂e" accent="#FFAA7A"
          onClick={() => goTab('materials')}
        />
        <KpiCard
          label="B6 Operational energy"
          value={numberWithCommas(Math.round(wb.b6Tco2e))}
          unit="tCO₂e" accent="#E29578"
          onClick={() => goTab('operations')}
        />
        <KpiCard
          label="B7 Operational water"
          value={numberWithCommas(Math.round(wb.b7Tco2e))}
          unit="tCO₂e" accent="#26E0A3"
          onClick={() => goTab('operations')}
        />
        <KpiCard
          label="C1–C4 End of life"
          value={numberWithCommas(Math.round(wb.c1Tco2e + wb.c2Tco2e + wb.c3c4Tco2e))}
          unit="tCO₂e" accent="#0EA5A8"
          onClick={() => goTab('eol')}
        />
      </div>

      {/* ── Tab nav ──────────────────────────────────────────────────────────── */}
      <div className="border-b border-gray-200 mb-4 flex items-center gap-1">
        {TABS.map((t) => {
          const active = t.id === activeTab;
          return (
            <button
              key={t.id}
              onClick={() => goTab(t.id)}
              className={`px-4 py-2.5 text-[12.5px] font-semibold border-b-2 transition-colors -mb-px inline-flex items-center gap-1.5 ${
                active ? 'border-current' : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
              style={active ? { color: t.accent, borderColor: t.accent } : {}}
            >
              {t.label}
              <span className="text-[10px] font-normal text-gray-400">· {t.sub}</span>
            </button>
          );
        })}
      </div>

      {/* ── Active tab ───────────────────────────────────────────────────────── */}
      {activeTab === 'materials'  && <MaterialsTabContent />}
      {activeTab === 'operations' && <OperationsTab />}
      {activeTab === 'eol'        && <EndOfLifeTab />}
      {activeTab === 'items'      && <AllItemsTab items={wb.itemDetails} />}
    </div>
  );
}
