import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { BackArrow } from '../components/shared/icons';
import MaterialFactorPicker from '../components/MaterialFactorPicker';
import {
  BUILDER_GROUPS,
  CEMENT_REPLACEMENT_OPTIONS,
  SOURCE_BADGES,
  type BuilderMaterial,
} from '../data/builderMaterials';
import { TAXONOMY, GROUP_META, type GroupSlug } from '../data/taxonomy';
import {
  useWorkbench,
  type WorkbenchRow,
  type WorkbenchMeta,
} from '../context/WorkbenchContext';

// ── Row entry shape (per-material state) ─────────────────────────────────────

interface Entry {
  qty?: number;
  factor?: number;
  factorUnit?: string | null;
  source?: string;
  productName?: string | null;
  brand?: string | null;
  customNote?: string | null;
  price?: number | null;
  priceUnit?: string | null;
}

function SourceBadge({ source }: { source: string }) {
  const cfg = SOURCE_BADGES[source] ?? SOURCE_BADGES.Default;
  return (
    <span
      className="inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded"
      style={{ background: cfg.bg, color: cfg.color }}
    >
      <span className="w-1 h-1 rounded-full" style={{ background: cfg.dot }} />
      {cfg.label}
    </span>
  );
}

function Counter({ count, accent }: { count: number; accent: string }) {
  return (
    <span
      className="text-[10px] font-semibold px-1.5 py-0.5 rounded"
      style={{ background: `${accent}15`, color: accent }}
    >
      {count}
    </span>
  );
}

export default function BoqBuilder() {
  const navigate = useNavigate();
  const { seed } = useWorkbench();

  const [activeGroup, setActiveGroup] = useState<GroupSlug>('civil_structure');
  const [search, setSearch] = useState('');
  const [entries, setEntries] = useState<Record<string, Entry>>({});
  const [replacements, setReplacements] = useState<Record<string, string>>({});

  const group = BUILDER_GROUPS.find((g) => g.code === activeGroup);

  const setQty = (key: string, val: string) => {
    const n = parseFloat(val);
    setEntries((prev) => ({
      ...prev,
      [key]: { ...(prev[key] || {}), qty: isNaN(n) ? undefined : n },
    }));
  };

  const setMaterialFactorFromProduct = (
    m: BuilderMaterial,
    payload: { factor: number; unit: string | null; price: number | null; priceUnit: string | null; productName: string; productBrand: string | null }
  ) => {
    setEntries((prev) => ({
      ...prev,
      [m.key]: {
        ...(prev[m.key] || {}),
        factor: payload.factor,
        factorUnit: payload.unit || m.factorUnit,
        source: 'EPD',
        productName: payload.productName,
        brand: payload.productBrand,
        customNote: null,
        price: payload.price,
        priceUnit: payload.priceUnit,
      },
    }));
  };

  const setCustomFactor = (m: BuilderMaterial, payload: { factor: number; note: string | null }) => {
    setEntries((prev) => ({
      ...prev,
      [m.key]: {
        ...(prev[m.key] || {}),
        factor: payload.factor,
        factorUnit: m.factorUnit,
        source: 'User Defined',
        productName: null,
        brand: null,
        customNote: payload.note,
        price: null,
        priceUnit: null,
      },
    }));
  };

  const filteredCategories = useMemo(() => {
    const cats = group?.categories || [];
    if (!search.trim()) return cats;
    const q = search.toLowerCase();
    return cats
      .map((c) => ({
        ...c,
        materials: c.materials.filter(
          (m) => m.name.toLowerCase().includes(q) || m.key.includes(q)
        ),
      }))
      .filter((c) => c.materials.length > 0);
  }, [group, search]);

  const totals = useMemo(() => {
    let totalKg = 0;
    let materialCount = 0;
    let unverifiedCount = 0;
    let highImpact: { kg: number; name: string } | null = null;

    BUILDER_GROUPS.forEach((g) => {
      g.categories.forEach((c) => {
        c.materials.forEach((m) => {
          const e = entries[m.key];
          const qty = e?.qty;
          let factor = e?.factor;
          if (factor == null) factor = m.factor ?? undefined;
          if (typeof qty !== 'number' || qty <= 0 || factor == null) return;
          let kg = qty * factor;
          if (c.gradeAware && m.grade) {
            const repId = replacements[m.grade];
            const rep = CEMENT_REPLACEMENT_OPTIONS.find((r) => r.id === repId);
            if (rep) kg *= rep.reductionFactor;
          }
          totalKg += kg;
          materialCount++;
          if (e?.source === 'User Defined') unverifiedCount++;
          if (!highImpact || kg > highImpact.kg) highImpact = { kg, name: m.name };
        });
      });
    });
    return { totalT: totalKg / 1000, materialCount, unverifiedCount, highImpact };
  }, [entries, replacements]);

  const handleSave = () => {
    const rows: WorkbenchRow[] = [];
    BUILDER_GROUPS.forEach((g) => {
      g.categories.forEach((c) => {
        c.materials.forEach((m) => {
          const e = entries[m.key];
          if (!e || typeof e.qty !== 'number' || e.qty <= 0) return;
          let factor = e.factor != null ? e.factor : m.factor;
          if (factor == null) return;
          if (c.gradeAware && m.grade) {
            const repId = replacements[m.grade];
            const rep = CEMENT_REPLACEMENT_OPTIONS.find((r) => r.id === repId);
            if (rep) factor *= rep.reductionFactor;
          }
          const cat = TAXONOMY[m.category];
          const a1a3 = e.qty * factor;
          rows.push({
            id: `manual_${m.key}`,
            category: m.category,
            group: cat.group,
            group_display: cat.groupDisplay,
            material: m.name,
            qty: e.qty,
            unit: m.unit,
            a1a3_kgco2e: a1a3,
            factor_kgco2e_per_unit: factor,
            breakdown: {},
            source: 'manual',
            factor_source: e.source ?? m.source,
            custom_note: e.customNote ?? null,
            needs_factor: false,
            grade: m.grade ?? null,
            line_items: [],
            transport_km: null,
            replacement_age: null,
            price: e.price ?? null,
            price_unit: e.priceUnit ?? null,
            product_name: e.productName ?? null,
            product_brand: e.brand ?? null,
          });
        });
      });
    });

    if (rows.length === 0) return;

    const byGroup: Record<string, number> = {};
    const byCategory: Record<string, number> = {};
    let totalKg = 0;
    rows.forEach((r) => {
      byGroup[r.group] = (byGroup[r.group] || 0) + r.a1a3_kgco2e;
      byCategory[r.category] = (byCategory[r.category] || 0) + r.a1a3_kgco2e;
      totalKg += r.a1a3_kgco2e;
    });

    const meta: WorkbenchMeta = {
      source_file: 'Manual BoQ',
      processed_at: new Date().toISOString(),
      totals: {
        a1a3_kgco2e: totalKg,
        a1a3_tco2e: totalKg / 1000,
        by_group: byGroup,
        by_category: byCategory,
      },
      warnings: [],
    };

    seed(rows, meta, []);
    navigate('/workbench');
  };

  return (
    <div className="px-3 pb-10 min-h-screen">
      <div className="pt-4 mb-3">
        <button
          onClick={() => navigate('/')}
          className="flex items-center gap-1.5 text-[13px] text-gray-500 hover:text-gray-800 transition mb-4"
        >
          <BackArrow /> Back
        </button>
        <div className="flex items-start justify-between gap-4">
          <div>
            <h1 className="text-[24px] font-bold text-gray-900">BoQ Builder</h1>
            <p className="text-[13px] text-gray-500 mt-1 max-w-2xl">
              Indian-context categories — civil works, masonry, finishes, envelope, MEP, site &
              external. Pick an EPD-backed product or enter a custom factor. Leave a material blank
              and we'll skip it.
            </p>
          </div>
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search materials…"
            className="text-[12.5px] px-3 py-2 border border-gray-300 rounded-md w-64 focus:outline-none focus:border-[#916AAC]"
          />
        </div>
      </div>

      {/* Group tabs */}
      <div className="flex gap-2 mb-5 border-b border-gray-200 flex-wrap">
        {BUILDER_GROUPS.map((g) => {
          const active = g.code === activeGroup;
          const matCount = g.categories.reduce((s, c) => s + c.materials.length, 0);
          return (
            <button
              key={g.code}
              onClick={() => setActiveGroup(g.code)}
              className={`px-4 py-2.5 text-[13px] font-semibold border-b-2 transition-all flex items-center gap-2 ${
                active ? '' : 'border-transparent text-gray-500 hover:text-gray-800 hover:border-gray-300'
              }`}
              style={active ? { borderColor: g.accent, color: g.accent } : {}}
            >
              {g.name}
              <Counter count={matCount} accent={active ? g.accent : '#9CA3AF'} />
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-12 gap-5">
        {/* Material list */}
        <div className="col-span-9">
          <div className="text-[11.5px] text-gray-500 mb-3">{group?.description}</div>

          {filteredCategories.map((cat) => (
            <div key={cat.code} className="mb-5">
              <div className="flex items-center gap-2 mb-1">
                <h3 className="text-[14px] font-bold text-gray-900">{cat.name}</h3>
                <span className="text-[11px] text-gray-400">· {cat.materials.length} materials</span>
              </div>
              {cat.note && <div className="text-[11px] text-gray-500 mb-2">{cat.note}</div>}

              <div className="bg-white border border-gray-200 rounded-lg overflow-hidden">
                <table className="w-full text-[12.5px]">
                  <thead className="bg-gray-50">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold text-[10.5px] uppercase tracking-wider text-gray-500">
                        Material
                      </th>
                      {cat.gradeAware && (
                        <th
                          className="text-left px-3 py-2 font-semibold text-[10.5px] uppercase tracking-wider text-gray-500"
                          style={{ width: 200 }}
                        >
                          Cement Replacement
                        </th>
                      )}
                      <th
                        className="text-left px-3 py-2 font-semibold text-[10.5px] uppercase tracking-wider text-gray-500"
                        style={{ width: 240 }}
                      >
                        Factor / Product
                      </th>
                      <th
                        className="text-right px-3 py-2 font-semibold text-[10.5px] uppercase tracking-wider text-gray-500"
                        style={{ width: 140 }}
                      >
                        Quantity
                      </th>
                      <th
                        className="text-right px-3 py-2 font-semibold text-[10.5px] uppercase tracking-wider text-gray-500"
                        style={{ width: 90 }}
                      >
                        tCO₂e
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {cat.materials.map((m, i) => {
                      const e = entries[m.key] || {};
                      const factor = e.factor != null ? e.factor : m.factor;
                      const source = e.source ?? (factor != null ? m.source : null);
                      const qty = e.qty;
                      let kg =
                        typeof qty === 'number' && qty > 0 && factor != null ? qty * factor : null;
                      if (cat.gradeAware && kg != null && m.grade) {
                        const repId = replacements[m.grade];
                        const rep = CEMENT_REPLACEMENT_OPTIONS.find((r) => r.id === repId);
                        if (rep) kg *= rep.reductionFactor;
                      }
                      const calc = kg != null ? kg / 1000 : null;
                      const isLast = i === cat.materials.length - 1;

                      return (
                        <tr
                          key={m.key}
                          className={`hover:bg-gray-50/50 ${!isLast ? 'border-b border-gray-50' : ''}`}
                        >
                          <td className="px-3 py-2">
                            <div className="font-medium text-gray-900">{m.name}</div>
                          </td>
                          {cat.gradeAware && (
                            <td className="px-3 py-2">
                              {m.grade ? (
                                <div className="flex flex-col gap-0.5">
                                  <select
                                    value={replacements[m.grade] || 'none'}
                                    onChange={(ev) =>
                                      setReplacements((prev) => ({
                                        ...prev,
                                        [m.grade!]: ev.target.value,
                                      }))
                                    }
                                    className="text-[11.5px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#916AAC] bg-white text-[#374151] w-full cursor-pointer"
                                  >
                                    {CEMENT_REPLACEMENT_OPTIONS.map((o) => (
                                      <option key={o.id} value={o.id}>
                                        {o.label}
                                      </option>
                                    ))}
                                  </select>
                                  {replacements[m.grade] && replacements[m.grade] !== 'none' && (
                                    <div className="text-[10px] text-[#065F46] font-semibold px-0.5">
                                      {Math.round(
                                        (1 -
                                          (CEMENT_REPLACEMENT_OPTIONS.find(
                                            (r) => r.id === replacements[m.grade!]
                                          )?.reductionFactor ?? 1)) *
                                          100
                                      )}
                                      % reduction applied
                                    </div>
                                  )}
                                </div>
                              ) : (
                                <span className="text-gray-300">—</span>
                              )}
                            </td>
                          )}
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-2">
                              <MaterialFactorPicker
                                category={m.category}
                                material={m.name}
                                grade={m.grade ?? null}
                                unit={m.unit}
                                currentFactor={factor ?? null}
                                currentSource={source}
                                customNote={e.customNote ?? null}
                                factorUnit={m.factorUnit}
                                onCustomFactor={(payload) => setCustomFactor(m, payload)}
                                onSelectProduct={(payload) => setMaterialFactorFromProduct(m, payload)}
                              />
                              {e.productName && (
                                <span className="text-[10.5px] text-gray-500 truncate max-w-[110px]" title={e.productName}>
                                  {e.productName}
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-1.5 justify-end">
                              <input
                                type="number"
                                min="0"
                                value={qty ?? ''}
                                onChange={(ev) => setQty(m.key, ev.target.value)}
                                placeholder="0"
                                className="w-20 text-right text-[12px] px-2 py-1 border border-gray-200 rounded focus:outline-none focus:border-[#916AAC]"
                              />
                              <span className="text-[10.5px] text-gray-500 w-9">{m.unit}</span>
                            </div>
                          </td>
                          <td className="px-3 py-2 text-right">
                            {calc !== null ? (
                              <span className="font-bold text-[#6B4F8A]">{calc.toFixed(2)}</span>
                            ) : (
                              <span className="text-gray-300">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ))}

          {filteredCategories.length === 0 && (
            <div className="text-center py-16 text-[13px] text-gray-400 border border-dashed border-gray-200 rounded-lg">
              No materials match "{search}" in {group?.name}.
            </div>
          )}
        </div>

        {/* Sticky summary */}
        <div className="col-span-3">
          <div className="sticky top-20 space-y-4">
            <div className="bg-white border border-gray-200 rounded-lg p-4">
              <div className="text-[10.5px] uppercase tracking-wider text-gray-400 font-semibold mb-2">
                Live A1–A3 estimate
              </div>
              <div className="flex items-baseline gap-1.5 mb-1">
                <span className="text-[28px] font-bold text-gray-900">
                  {Math.round(totals.totalT).toLocaleString()}
                </span>
                <span className="text-[12px] text-gray-500">tCO₂e</span>
              </div>
              <div className="text-[11px] text-gray-500">{totals.materialCount} materials entered</div>
              {totals.unverifiedCount > 0 && (
                <div className="mt-2 inline-flex items-center gap-1 text-[10.5px] font-semibold text-[#B91C1C] bg-[#FEE2E2] px-1.5 py-0.5 rounded">
                  <span className="w-1 h-1 bg-[#EF4444] rounded-full" />
                  {totals.unverifiedCount} factor{totals.unverifiedCount > 1 ? 's' : ''} not verified
                </div>
              )}
              {totals.highImpact && (
                <div className="mt-3 pt-3 border-t border-gray-100">
                  <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold mb-1">
                    Top contributor
                  </div>
                  <div className="text-[12px] font-semibold text-gray-900 truncate">
                    {(totals.highImpact as { kg: number; name: string }).name}
                  </div>
                  <div className="text-[11px] text-gray-500">
                    {((totals.highImpact as { kg: number; name: string }).kg / 1000).toFixed(2)} tCO₂e
                  </div>
                </div>
              )}
            </div>

            <div className="bg-gradient-to-br from-[#916AAC]/8 to-[#7CA3EE]/8 border border-[#916AAC]/20 rounded-lg p-4">
              <button
                onClick={handleSave}
                disabled={totals.materialCount === 0}
                className="w-full px-3 py-2 bg-[#916AAC] hover:bg-[#7d5594] disabled:bg-gray-300 disabled:cursor-not-allowed text-white text-[12.5px] font-semibold rounded-md inline-flex items-center justify-center gap-1.5"
              >
                Open in Workbench
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="white"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <line x1="5" y1="12" x2="19" y2="12" />
                  <polyline points="12 5 19 12 12 19" />
                </svg>
              </button>
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-3 text-[11.5px] text-gray-600">
              <div className="font-semibold text-gray-900 text-[12px] mb-2">Source legend</div>
              {(['EPD', 'EDGE', 'IFC', 'User Defined'] as const).map((s) => (
                <div key={s} className="flex items-center justify-between mb-1.5 last:mb-0">
                  <SourceBadge source={s} />
                  <span className="text-[10.5px] text-gray-500">
                    {s === 'EPD'
                      ? 'Verified product EPD'
                      : s === 'EDGE'
                      ? 'EDGE library'
                      : s === 'IFC'
                      ? 'IFC library'
                      : 'User-entered, unverified'}
                  </span>
                </div>
              ))}
            </div>

            <div className="bg-white border border-gray-200 rounded-lg p-3 text-[11px] text-gray-500">
              <div className="font-semibold text-gray-700 text-[12px] mb-1.5">Active group</div>
              <div className="flex items-center gap-2">
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ background: GROUP_META[activeGroup].accent }}
                />
                <span>{GROUP_META[activeGroup].display}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
