import React, { useEffect, useState, useMemo } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { useWorkbench, payloadToWorkbenchRows, payloadToMeta } from '../context/WorkbenchContext';
import type { WorkbenchRow, LineItem, ItemDetail } from '../context/WorkbenchContext';
import { GROUP_META, GROUP_ORDER, TAXONOMY } from '../data/taxonomy';
import type { GroupSlug, CategorySlug } from '../data/taxonomy';

const API = 'http://127.0.0.1:5000';

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmt(n: number, dp = 0) {
  return n.toLocaleString(undefined, { maximumFractionDigits: dp });
}
function tco2e(kg: number) {
  return `${(kg / 1000).toFixed(2)} tCO₂e`;
}

// ── Chevron icon ──────────────────────────────────────────────────────────────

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

// ── Category badge ───────────────────────────────────────────────────────────

function CategoryBadge({ slug }: { slug: string }) {
  const tax = TAXONOMY[slug as CategorySlug];
  const accent = tax?.groupAccent ?? '#9CA3AF';
  const label = tax?.display ?? slug;
  return (
    <span
      className="inline-block text-[9px] font-semibold px-1.5 py-0.5 rounded whitespace-nowrap"
      style={{ color: accent, background: accent + '18' }}
    >
      {label}
    </span>
  );
}

// ── BreakdownBar ──────────────────────────────────────────────────────────────

function BreakdownBar({ breakdown, total }: { breakdown: Record<string, number>; total: number }) {
  if (!total || Object.keys(breakdown).length === 0) return null;
  const COLOURS = ['#916AAC', '#7CA3EE', '#26E0A3', '#F4A261', '#E29578', '#4ECDC4', '#9CA3AF'];
  const entries = Object.entries(breakdown).sort((a, b) => b[1] - a[1]);
  return (
    <div className="flex items-center gap-1.5">
      <div className="flex h-1.5 rounded-full overflow-hidden flex-1 min-w-[60px]" style={{ background: '#F3F4F6' }}>
        {entries.map(([k, v], i) => (
          <div
            key={k}
            style={{ width: `${(v / total) * 100}%`, background: COLOURS[i % COLOURS.length] }}
          />
        ))}
      </div>
      <span className="text-[10px] text-gray-400 shrink-0">
        {entries[0]?.[0]}
      </span>
    </div>
  );
}

// ── Expanded line items sub-table (enhanced with row# and category) ──────────

function LineItemsTable({ items, accent }: { items: LineItem[]; accent: string }) {
  if (items.length === 0) return (
    <tr>
      <td colSpan={8} className="px-8 py-3 text-[11px] text-gray-400 italic bg-gray-50/60">
        No individual line items available
      </td>
    </tr>
  );

  return (
    <>
      <tr style={{ background: accent + '08' }}>
        <td />
        <td className="px-2 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400 text-center w-12">Row</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400">Description</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400 text-right">Qty</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400">Unit</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400 text-right">A1–A3 kgCO₂e</td>
        <td className="px-3 py-1.5 text-[9px] font-bold uppercase tracking-wider text-gray-400">Sheet</td>
        <td />
      </tr>
      {items.map((li, i) => (
        <tr
          key={i}
          className="border-t border-dashed"
          style={{ borderColor: accent + '20', background: i % 2 === 0 ? accent + '04' : 'white' }}
        >
          <td className="w-6 pl-3">
            <div className="w-px h-full mx-auto" style={{ background: accent + '30' }} />
          </td>
          <td className="px-2 py-2 text-center">
            {li.row ? (
              <span className="inline-block text-[10px] font-bold text-gray-500 bg-gray-100 rounded px-1.5 py-0.5 font-mono">
                {li.row}
              </span>
            ) : (
              <span className="text-[10px] text-gray-300">—</span>
            )}
          </td>
          <td className="px-3 py-2 max-w-[300px]">
            <span className="text-[11px] text-gray-700 line-clamp-2 leading-snug" title={li.description}>
              {li.description || '—'}
            </span>
          </td>
          <td className="px-3 py-2 text-right text-[11px] font-medium text-gray-600">
            {li.qty > 0 ? fmt(li.qty, 2) : '—'}
          </td>
          <td className="px-3 py-2 text-[11px] text-gray-400">{li.unit}</td>
          <td className="px-3 py-2 text-right">
            {li.a1a3_kgco2e > 0 ? (
              <span className="text-[11px] font-semibold text-gray-700">{fmt(li.a1a3_kgco2e, 1)}</span>
            ) : (
              <span className="text-[10px] text-gray-300">—</span>
            )}
          </td>
          <td className="px-3 py-2 text-[10px] text-gray-400">
            {li.sheet && <span className="font-medium">{li.sheet}</span>}
          </td>
          <td />
        </tr>
      ))}
      <tr style={{ background: accent + '10', borderTop: `1px solid ${accent}30` }}>
        <td />
        <td />
        <td className="px-3 py-1.5 text-[10px] font-bold text-gray-500">
          {items.length} line items
        </td>
        <td />
        <td />
        <td className="px-3 py-1.5 text-right text-[11px] font-bold" style={{ color: accent }}>
          {fmt(items.reduce((s, li) => s + li.a1a3_kgco2e, 0), 0)} kgCO₂e
        </td>
        <td colSpan={2} />
      </tr>
    </>
  );
}

// ── Main WorkbenchRow row (with expand toggle) ────────────────────────────────

function WorkbenchTableRow({
  row, expanded, onToggle, accent,
}: {
  row: WorkbenchRow; expanded: boolean; onToggle: () => void; accent: string;
}) {
  const tax = TAXONOMY[row.category as CategorySlug];
  const hasItems = row.line_items.length > 0;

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
          ) : (
            <span className="w-3 h-3 block" />
          )}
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
        <td className="px-3 py-2.5 text-[11px] text-gray-500">{row.grade ?? '—'}</td>
        <td className="px-3 py-2.5 text-right text-[12px] font-medium text-gray-800">{fmt(row.qty, 1)}</td>
        <td className="px-3 py-2.5 text-[11px] text-gray-400">{row.unit}</td>
        <td className="px-3 py-2.5 text-right">
          {row.needs_factor ? (
            <span className="text-[11px] font-medium text-amber-500">needs factor</span>
          ) : (
            <div>
              <div className="text-[12px] font-semibold text-gray-800">{fmt(row.a1a3_kgco2e)}</div>
              {row.breakdown && row.a1a3_kgco2e > 0 && (
                <div className="mt-1 w-24 ml-auto">
                  <BreakdownBar breakdown={row.breakdown} total={row.a1a3_kgco2e} />
                </div>
              )}
            </div>
          )}
        </td>
        <td className="px-3 py-2.5 text-right text-[11px] text-gray-400">
          {row.factor_kgco2e_per_unit > 0 ? row.factor_kgco2e_per_unit.toFixed(3) : '—'}
        </td>
        <td className="px-3 py-2.5 text-[10px] text-gray-300">{row.source || '—'}</td>
      </tr>
      {expanded && hasItems && <LineItemsTable items={row.line_items} accent={accent} />}
    </>
  );
}


// ══════════════════════════════════════════════════════════════════════════════
// ALL ITEMS TAB — flat verification table of every extracted item
// ══════════════════════════════════════════════════════════════════════════════

function AllItemsTab({
  items, filePath,
}: {
  items: ItemDetail[]; filePath: string;
}) {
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
      list = list.filter((it) => {
        const blob = [it.description, it.material, it.category, it.grade, it.unit]
          .filter(Boolean).join(' ').toLowerCase();
        return terms.every((t) => blob.includes(t));
      });
    }
    return list;
  }, [items, sheetFilter, search]);

  const groupedBySheet = useMemo(() => {
    const map = new Map<string, ItemDetail[]>();
    filtered.forEach((it) => {
      const s = it.sheet || 'Unknown';
      if (!map.has(s)) map.set(s, []);
      map.get(s)!.push(it);
    });
    return map;
  }, [filtered]);

  if (items.length === 0) {
    return (
      <div className="py-12 text-center text-[13px] text-gray-400">
        No item details available. Re-upload the file to populate.
      </div>
    );
  }

  return (
    <div>
      {/* Sheet filter pills + search */}
      <div className="flex items-center gap-3 mb-4 flex-wrap">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            onClick={() => setSheetFilter('all')}
            className={`text-[11px] font-semibold px-3 py-1.5 rounded-full border transition-all ${
              sheetFilter === 'all'
                ? 'bg-[#916AAC] text-white border-[#916AAC]'
                : 'bg-white text-gray-500 border-gray-200 hover:border-gray-300'
            }`}
          >
            All ({items.length})
          </button>
          {sheets.map((s) => {
            const count = items.filter((it) => it.sheet === s).length;
            return (
              <button
                key={s}
                onClick={() => setSheetFilter(s)}
                className={`text-[11px] font-semibold px-3 py-1.5 rounded-full border transition-all ${
                  sheetFilter === s
                    ? 'bg-[#916AAC] text-white border-[#916AAC]'
                    : 'bg-white text-gray-500 border-gray-200 hover:border-gray-300'
                }`}
              >
                {s} ({count})
              </button>
            );
          })}
        </div>

        <div className="ml-auto relative">
          <svg className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-gray-400" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
            <circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>
          </svg>
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search items…"
            className="pl-8 pr-3 py-1.5 text-[11px] border border-gray-200 rounded-lg w-52 focus:outline-none focus:border-[#916AAC] focus:ring-1 focus:ring-[#916AAC]/30"
          />
        </div>
      </div>

      {/* Items table */}
      <div className="bg-white border border-gray-100 rounded-xl overflow-hidden shadow-sm">
        <div className="overflow-x-auto" style={{ maxHeight: 'calc(100vh - 320px)' }}>
          <table className="w-full text-[11px]">
            <thead className="bg-gray-50 sticky top-0 z-10">
              <tr>
                <th className="px-2 py-2.5 text-center text-[9px] font-bold uppercase tracking-wider text-gray-400 w-14">Row</th>
                <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Description</th>
                <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Category</th>
                <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Material</th>
                <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Grade</th>
                <th className="px-3 py-2.5 text-left text-[9px] font-bold uppercase tracking-wider text-gray-400">Unit</th>
                <th className="px-3 py-2.5 text-right text-[9px] font-bold uppercase tracking-wider text-gray-400">Qty</th>
                <th className="px-3 py-2.5 text-right text-[9px] font-bold uppercase tracking-wider text-gray-400">A1–A3 kgCO₂e</th>
              </tr>
            </thead>
            <tbody>
              {Array.from(groupedBySheet.entries()).map(([sheetName, sheetItems]) => (
                <React.Fragment key={sheetName}>
                  {/* Sheet separator */}
                  {(sheetFilter === 'all' && sheets.length > 1) && (
                    <tr>
                      <td colSpan={8} className="px-3 py-2 bg-gray-50 border-t border-b border-gray-100">
                        <div className="flex items-center gap-2">
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#6B7280" strokeWidth="2">
                            <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                          </svg>
                          <span className="text-[11px] font-bold text-gray-600">{sheetName}</span>
                          <span className="text-[10px] text-gray-400">{sheetItems.length} items</span>
                        </div>
                      </td>
                    </tr>
                  )}
                  {sheetItems.map((item, idx) => {
                    const nf = item.needs_factor;
                    const a1a3 = item.a1a3_kgco2e || 0;
                    const qty = typeof item.quantity === 'number' ? item.quantity : parseFloat(String(item.quantity)) || 0;
                    return (
                      <tr
                        key={`${sheetName}-${item.row_index}-${idx}`}
                        className="border-t border-gray-50 hover:bg-gray-50/60 transition-colors"
                      >
                        <td className="px-2 py-2 text-center">
                          {item.row_index ? (
                            <span className="inline-block text-[10px] font-bold text-gray-500 bg-gray-100 rounded px-1.5 py-0.5 font-mono">
                              {item.row_index}
                            </span>
                          ) : (
                            <span className="text-gray-300">—</span>
                          )}
                        </td>
                        <td className="px-3 py-2 max-w-[280px]">
                          <span className="text-[11px] text-gray-700 line-clamp-2 leading-snug" title={item.description}>
                            {item.description || '—'}
                          </span>
                        </td>
                        <td className="px-3 py-2">
                          <CategoryBadge slug={item.category} />
                        </td>
                        <td className="px-3 py-2 text-[11px] text-gray-600">{item.material || '—'}</td>
                        <td className="px-3 py-2 text-[11px] text-gray-400">{item.grade || '—'}</td>
                        <td className="px-3 py-2 text-[11px] text-gray-400">{item.unit || '—'}</td>
                        <td className="px-3 py-2 text-right text-[11px] font-medium text-gray-700">
                          {qty > 0 ? fmt(qty, 2) : '—'}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {nf ? (
                            <span className="text-[10px] font-medium text-amber-500">needs factor</span>
                          ) : a1a3 > 0 ? (
                            <span className="text-[11px] font-semibold text-gray-700">{fmt(a1a3, 1)}</span>
                          ) : (
                            <span className="text-gray-300">—</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </React.Fragment>
              ))}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={8} className="px-3 py-8 text-center text-[12px] text-gray-400">
                    No items match your filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Footer totals */}
        <div className="px-4 py-2.5 bg-gray-50 border-t border-gray-100 flex items-center justify-between">
          <div className="text-[11px] text-gray-500">
            <span className="font-semibold">{filtered.length}</span> items
            {sheetFilter !== 'all' && <span> in {sheetFilter}</span>}
            {search && <span> matching "{search}"</span>}
          </div>
          <div className="text-[12px] font-bold text-gray-800">
            {fmt(filtered.reduce((s, it) => s + (it.a1a3_kgco2e || 0), 0), 0)} kgCO₂e
          </div>
        </div>
      </div>
    </div>
  );
}


// ══════════════════════════════════════════════════════════════════════════════
// PAGE
// ══════════════════════════════════════════════════════════════════════════════

const SESSION_FP_KEY = 'boq_workbench_file_path';

type TabId = 'workbench' | 'all_items';

export default function LifecycleWorkbench() {
  const navigate  = useNavigate();
  const location  = useLocation();
  const { rows, meta, itemDetails, seed, totals } = useWorkbench();
  const [filePath,    setFilePath]    = useState(() => sessionStorage.getItem(SESSION_FP_KEY) ?? '');
  const [downloading, setDownloading] = useState(false);
  const [dlError,     setDlError]     = useState('');
  const [expanded,    setExpanded]    = useState<Set<string>>(new Set());
  const [activeTab,   setActiveTab]   = useState<TabId>('workbench');

  useEffect(() => {
    const state = location.state as { payload?: any; itemDetails?: any[]; fileName?: string; filePath?: string } | null;
    if (state?.payload?.rows) {
      seed(
        payloadToWorkbenchRows(state.payload),
        payloadToMeta(state.payload, state.fileName),
        state.itemDetails,
      );
      const fp = state.filePath ?? '';
      setFilePath(fp);
      if (fp) sessionStorage.setItem(SESSION_FP_KEY, fp);
    }
  }, []);

  const toggleRow = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });

  const grouped = useMemo(() => {
    const map = new Map<GroupSlug, WorkbenchRow[]>();
    rows.forEach((r) => {
      if (!map.has(r.group)) map.set(r.group, []);
      map.get(r.group)!.push(r);
    });
    return map;
  }, [rows]);

  const needsFactorCount = rows.filter((r) => r.needs_factor).length;
  const totalLineItems = rows.reduce((s, r) => s + r.line_items.length, 0);

  const downloadVerification = async () => {
    if (!filePath) return;
    setDownloading(true);
    setDlError('');
    try {
      const res = await fetch(`${API}/api/download-verification?file_path=${encodeURIComponent(filePath)}`);
      if (!res.ok) {
        const body = await res.text();
        let msg = body;
        try { msg = JSON.parse(body)?.error ?? body; } catch {}
        if (res.status === 404) msg = 'No cached data — re-upload the file and try again.';
        throw new Error(msg);
      }
      const blob = await res.blob();
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement('a');
      a.href     = url;
      a.download = res.headers.get('Content-Disposition')?.match(/filename="?([^"]+)"?/)?.[1] ?? 'verification.xlsx';
      a.click();
      URL.revokeObjectURL(url);
    } catch (e: any) {
      setDlError(e?.message ?? 'Download failed');
    } finally {
      setDownloading(false);
    }
  };

  // ── Empty state ─────────────────────────────────────────────────────────────

  if (rows.length === 0) {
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

  // ── Main render ─────────────────────────────────────────────────────────────

  return (
    <div className="px-6 pb-10 max-w-[1040px] mx-auto">

      {/* ── Page header ──────────────────────────────────────────────────────── */}
      <div className="pt-6 pb-4 border-b border-gray-100 mb-5">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h1 className="text-[20px] font-bold text-gray-900">Lifecycle Workbench</h1>
            {meta && (
              <p className="text-[12px] text-gray-400 mt-0.5">
                {meta.source_file} · {rows.length} material groups · {totalLineItems} line items
              </p>
            )}
          </div>

          <div className="flex flex-col items-end gap-1 shrink-0">
            <div className="flex items-center gap-2">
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
                  {downloading ? 'Generating…' : 'Download Excel'}
                </button>
              )}
            </div>
            {dlError && (
              <p className="text-[11px] text-red-500 max-w-[280px] text-right">{dlError}</p>
            )}
          </div>
        </div>

        {/* ── Summary strip ──────────────────────────────────────────────────── */}
        <div className="flex flex-wrap gap-6 mt-4">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold">A1–A3 total</div>
            <div className="text-[22px] font-bold text-gray-900">{tco2e(totals.a1a3)}</div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold">Groups</div>
            <div className="text-[22px] font-bold text-gray-900">{rows.length}</div>
          </div>
          {needsFactorCount > 0 && (
            <div>
              <div className="text-[10px] uppercase tracking-wider text-amber-500 font-semibold">Needs factor</div>
              <div className="text-[22px] font-bold text-amber-500">{needsFactorCount}</div>
            </div>
          )}
          {/* Group mini-bars */}
          <div className="ml-auto flex items-end gap-2">
            {GROUP_ORDER.filter((g) => grouped.has(g)).map((g) => {
              const gm  = GROUP_META[g];
              const kg  = grouped.get(g)!.reduce((s, r) => s + r.a1a3_kgco2e, 0);
              const pct = totals.a1a3 > 0 ? (kg / totals.a1a3) * 100 : 0;
              if (pct < 0.5) return null;
              return (
                <div key={g} className="flex flex-col items-center gap-1" title={`${gm.display}: ${tco2e(kg)}`}>
                  <div className="text-[9px] text-gray-400 font-semibold">{pct.toFixed(0)}%</div>
                  <div className="w-2 rounded-full" style={{ height: Math.max(6, (pct / 100) * 40), background: gm.accent }} />
                  <div className="text-[8px] text-gray-400 max-w-[28px] text-center leading-tight truncate">{gm.display}</div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* ── Tab toggle ────────────────────────────────────────────────────────── */}
      <div className="flex items-center gap-1 mb-5 bg-gray-100 rounded-lg p-1 w-fit">
        <button
          onClick={() => setActiveTab('workbench')}
          className={`text-[12px] font-semibold px-4 py-2 rounded-md transition-all ${
            activeTab === 'workbench'
              ? 'bg-white text-gray-900 shadow-sm'
              : 'text-gray-500 hover:text-gray-700'
          }`}
        >
          Workbench
        </button>
        <button
          onClick={() => setActiveTab('all_items')}
          className={`text-[12px] font-semibold px-4 py-2 rounded-md transition-all ${
            activeTab === 'all_items'
              ? 'bg-white text-gray-900 shadow-sm'
              : 'text-gray-500 hover:text-gray-700'
          }`}
        >
          All Items
          {itemDetails.length > 0 && (
            <span className="ml-1.5 text-[10px] text-gray-400">({itemDetails.length})</span>
          )}
        </button>
      </div>

      {/* ── Workbench tab content ────────────────────────────────────────────── */}
      {activeTab === 'workbench' && (
        <>
          <div className="space-y-4">
            {GROUP_ORDER.map((groupSlug) => {
              const groupRows = grouped.get(groupSlug);
              if (!groupRows || groupRows.length === 0) return null;

              const gm         = GROUP_META[groupSlug];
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
                      <div className="text-[13px] font-bold text-gray-800">{tco2e(groupTotal)}</div>
                      <div className="text-[10px] text-gray-400">{fmt(groupTotal)} kgCO₂e</div>
                    </div>
                  </div>

                  <table className="w-full text-[12px]">
                    <thead className="bg-gray-50 border-b border-gray-100">
                      <tr>
                        <th className="w-7" />
                        {['Material / Category', 'Grade', 'Qty', 'Unit', 'A1–A3 kgCO₂e', 'Factor', 'Source'].map((h) => (
                          <th
                            key={h}
                            className={`px-3 py-2 text-[9.5px] font-bold uppercase tracking-wider text-gray-400 ${
                              ['Qty', 'A1–A3 kgCO₂e', 'Factor'].includes(h) ? 'text-right' : 'text-left'
                            }`}
                          >
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {groupRows.map((row) => (
                        <WorkbenchTableRow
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
        </>
      )}

      {/* ── All Items tab content ─────────────────────────────────────────────── */}
      {activeTab === 'all_items' && (
        <AllItemsTab items={itemDetails} filePath={filePath} />
      )}
    </div>
  );
}
