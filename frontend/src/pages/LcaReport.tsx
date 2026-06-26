import { useNavigate } from 'react-router-dom';
import { useWorkbench } from '../context/WorkbenchContext';
import { GROUP_META } from '../data/taxonomy';
import type { GroupSlug } from '../data/taxonomy';
import ScenarioPresetSelector from '../components/lifecycle/ScenarioPresetSelector';
import numberWithCommas from '../utils/numberWithCommas';

// ── Helpers ──────────────────────────────────────────────────────────────────

function StageBar({ stages }: { stages: { key: string; label: string; tco2e: number; accent: string }[] }) {
  const total = stages.reduce((s, x) => s + Math.max(0, x.tco2e), 0);
  if (total <= 0) return (
    <div className="bg-white border border-gray-200 rounded-lg p-8 text-center text-[12px] text-gray-400">
      No emissions data yet — upload a BoQ to populate.
    </div>
  );
  return (
    <div>
      <div className="flex h-7 rounded-md overflow-hidden border border-gray-200 bg-gray-50">
        {stages.map((s) => {
          const w = (Math.max(0, s.tco2e) / total) * 100;
          if (w < 0.4) return null;
          return (
            <div
              key={s.key}
              title={`${s.label}: ${numberWithCommas(Math.round(s.tco2e))} tCO₂e`}
              style={{ width: `${w}%`, background: s.accent }}
              className="text-[10px] text-white font-semibold flex items-center justify-center"
            >
              {w > 6 && s.key.toUpperCase()}
            </div>
          );
        })}
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-3">
        {stages.map((s) => (
          <div key={s.key} className="flex items-center gap-1.5 text-[10.5px]">
            <span className="w-2.5 h-2.5 rounded-sm shrink-0" style={{ background: s.accent }} />
            <span className="text-gray-700 font-semibold">{s.label}</span>
            <span className="ml-auto text-gray-500">{numberWithCommas(Math.round(s.tco2e))} tCO₂e</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function GroupDonut({ entries, totalKg }: { entries: { group: GroupSlug; accent: string; tco2e: number }[]; totalKg: number }) {
  const R = 70;
  const C = 2 * Math.PI * R;
  const total = entries.reduce((s, e) => s + Math.max(0, e.tco2e), 0);
  if (total <= 0) return null;
  let acc = 0;
  return (
    <div className="flex items-center gap-5">
      <svg width="180" height="180" viewBox="-90 -90 180 180">
        <circle cx="0" cy="0" r={R} fill="none" stroke="#F3F4F6" strokeWidth="22" />
        {entries.map((e) => {
          const frac = Math.max(0, e.tco2e) / total;
          if (frac <= 0) return null;
          const dash = C * frac;
          const offset = C * acc;
          acc += frac;
          return (
            <circle
              key={e.group}
              cx="0" cy="0" r={R}
              fill="none"
              stroke={e.accent}
              strokeWidth="22"
              strokeDasharray={`${dash} ${C - dash}`}
              strokeDashoffset={-offset}
              transform="rotate(-90)"
            />
          );
        })}
        <text x="0" y="-2" textAnchor="middle" fontSize="13" fontWeight="700" fill="#111827">
          {(totalKg / 1000).toFixed(1)}
        </text>
        <text x="0" y="13" textAnchor="middle" fontSize="9" fill="#6B7280">tCO₂e A1–A4</text>
      </svg>
      <div className="flex-1 min-w-0">
        {entries.map((e) => {
          const pct = (e.tco2e / total) * 100;
          const gm = GROUP_META[e.group];
          return (
            <div key={e.group} className="flex items-center gap-2 text-[11px] py-0.5">
              <span className="w-2.5 h-2.5 rounded-sm shrink-0" style={{ background: e.accent }} />
              <span className="text-gray-700 font-semibold flex-1 truncate">{gm?.display ?? e.group}</span>
              <span className="text-gray-500">{numberWithCommas(Math.round(e.tco2e))} tCO₂e</span>
              <span className="text-gray-400 w-10 text-right">{pct.toFixed(0)}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function SourcesMix({ mix }: { mix: Record<string, number> }) {
  const total = Object.values(mix).reduce((s, n) => s + n, 0);
  if (total === 0) return null;
  const COLOR: Record<string, string> = {
    EPD: '#26E0A3',
    EDGE: '#7CA3EE',
    IFC: '#1E40AF',
    Default: '#F59E0B',
    'User Defined': '#EF4444',
    Other: '#9CA3AF',
  };
  return (
    <div>
      <div className="flex h-3 rounded-full overflow-hidden bg-gray-100">
        {Object.entries(mix).map(([k, v]) => {
          const w = (v / total) * 100;
          if (w < 0.5) return null;
          return <div key={k} title={`${k}: ${v}`} style={{ width: `${w}%`, background: COLOR[k] ?? '#9CA3AF' }} />;
        })}
      </div>
      <div className="grid grid-cols-2 md:grid-cols-3 gap-1 mt-2">
        {Object.entries(mix).map(([k, v]) => v > 0 && (
          <div key={k} className="flex items-center gap-1.5 text-[10.5px]">
            <span className="w-2.5 h-2.5 rounded-sm" style={{ background: COLOR[k] ?? '#9CA3AF' }} />
            <span className="text-gray-700 font-semibold flex-1">{k}</span>
            <span className="text-gray-500">{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function KpiBig({ label, value, unit, sub, accent }: { label: string; value: string; unit: string; sub?: string; accent: string }) {
  return (
    <div
      className="bg-white border border-gray-200 rounded-xl p-5"
      style={{ borderLeftWidth: 5, borderLeftColor: accent }}
    >
      <div className="text-[10.5px] uppercase tracking-wider text-gray-400 font-semibold mb-1.5">{label}</div>
      <div className="flex items-baseline gap-1.5">
        <span className="text-[32px] font-bold text-gray-900 leading-none">{value}</span>
        <span className="text-[12px] text-gray-500">{unit}</span>
      </div>
      {sub && <div className="text-[11px] text-gray-500 mt-1">{sub}</div>}
    </div>
  );
}

// ── Page ─────────────────────────────────────────────────────────────────────

export default function LcaReport() {
  const navigate = useNavigate();
  const wb = useWorkbench();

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
  const basePerSqm = wb.projectMeta.builtUpArea > 0
    ? Math.round((wb.baselineTotals.lifecycle * 1000) / wb.projectMeta.builtUpArea)
    : 0;
  const savings = wb.baselineTotals.lifecycle - wb.liveLifetimeTco2e;
  const savingsPct = wb.baselineTotals.lifecycle > 0 ? (savings / wb.baselineTotals.lifecycle) * 100 : 0;

  return (
    <div className="px-6 pb-10 max-w-[1280px] mx-auto">

      {/* Header */}
      <div className="pt-6 pb-4 flex items-start justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-[20px] font-bold text-gray-900">Carbon Dashboard</h1>
          <p className="text-[12px] text-gray-400 mt-0.5">
            {wb.projectMeta.projectName} · {numberWithCommas(wb.projectMeta.builtUpArea)} m² · {wb.years} year lifecycle
          </p>
        </div>
        <div className="flex items-center gap-3">
          <ScenarioPresetSelector />
          <button
            onClick={() => navigate('/workbench')}
            className="text-[12px] font-semibold text-[#6B4F8A] hover:text-[#916AAC] inline-flex items-center gap-1"
          >
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/>
            </svg>
            Back to Workbench
          </button>
        </div>
      </div>

      {/* Big KPIs */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3 mb-5">
        <KpiBig
          label={`Lifecycle total (${wb.years} yr)`}
          value={numberWithCommas(Math.round(wb.liveLifetimeTco2e))}
          unit="tCO₂e"
          sub={`${numberWithCommas(totalPerSqm)} kgCO₂e per m²`}
          accent="#6B4F8A"
        />
        <KpiBig
          label="A1–A5 Embodied"
          value={numberWithCommas(Math.round(wb.liveTotalA1A3 + wb.liveTotalA4 + wb.a5Tco2e))}
          unit="tCO₂e"
          sub={`${numberWithCommas(Math.round(wb.liveTotalA1A3))} A1–A3 · ${numberWithCommas(Math.round(wb.liveTotalA4))} A4 · ${numberWithCommas(Math.round(wb.a5Tco2e))} A5`}
          accent="#916AAC"
        />
        <KpiBig
          label="B6 + B7 Operational"
          value={numberWithCommas(Math.round(wb.b6Tco2e + wb.b7Tco2e))}
          unit="tCO₂e"
          sub={`Energy ${numberWithCommas(Math.round(wb.b6Tco2e))} · Water ${numberWithCommas(Math.round(wb.b7Tco2e))}`}
          accent="#E29578"
        />
        <KpiBig
          label="Estimated material cost"
          value={wb.pricedRowCount > 0 ? numberWithCommas(Math.round(wb.liveTotalCostInr)) : '—'}
          unit={wb.pricedRowCount > 0 ? '₹' : ''}
          sub={wb.pricedRowCount > 0
            ? `From ${wb.pricedRowCount} marketplace-priced row${wb.pricedRowCount === 1 ? '' : 's'} — partial, not a full BoQ cost`
            : 'Pick a marketplace product on a row to start pricing'}
          accent="#0EA5A8"
        />
      </div>

      {/* Base vs current */}
      <div className="bg-white border border-gray-200 rounded-xl px-5 py-4 mb-5 flex items-center justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-5 flex-wrap">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold mb-0.5">Base case (no optimization)</div>
            <div className="text-[18px] font-bold text-gray-500">
              {numberWithCommas(Math.round(wb.baselineTotals.lifecycle))}
              <span className="text-[11px] text-gray-400 font-normal ml-1">tCO₂e · {basePerSqm} kg/m²</span>
            </div>
          </div>
          <div className="text-gray-300 text-[18px]">→</div>
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold mb-0.5">Your design (with scenario)</div>
            <div className="text-[18px] font-bold text-gray-900">
              {numberWithCommas(Math.round(wb.liveLifetimeTco2e))}
              <span className="text-[11px] text-gray-500 font-normal ml-1">tCO₂e · {totalPerSqm} kg/m²</span>
            </div>
          </div>
          {wb.baselineTotals.lifecycle > 0 && Math.abs(savings) > 0.5 && (
            <div
              className="px-2.5 py-1.5 rounded-md text-[11.5px] font-semibold inline-flex items-center gap-1"
              style={{
                background: savings >= 0 ? 'rgba(38, 224, 163, 0.12)' : 'rgba(229, 62, 62, 0.12)',
                color: savings >= 0 ? '#0F766E' : '#9F1D1D',
              }}
            >
              <span>{savings >= 0 ? '↓' : '↑'}</span>
              {numberWithCommas(Math.round(Math.abs(savings)))} tCO₂e
              <span className="text-[10.5px] font-normal opacity-80">
                ({savings >= 0 ? '−' : '+'}{Math.abs(savingsPct).toFixed(1)}%)
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Stage breakdown */}
      <div className="bg-white border border-gray-200 rounded-xl p-5 mb-5">
        <div className="text-[13px] font-bold text-gray-900 mb-3">Lifecycle stage breakdown</div>
        <StageBar stages={wb.stageBreakdown} />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-5">
        {/* Group donut */}
        <div className="bg-white border border-gray-200 rounded-xl p-5">
          <div className="text-[13px] font-bold text-gray-900 mb-3">A1–A4 by material group</div>
          {wb.liveBreakdown.length > 0 ? (
            <GroupDonut
              entries={wb.liveBreakdown.map((e) => ({
                ...e,
                accent: GROUP_META[e.group]?.accent ?? '#9CA3AF',
              }))}
              totalKg={(wb.liveTotalA1A3 + wb.liveTotalA4) * 1000}
            />
          ) : (
            <div className="text-[12px] text-gray-400 italic">No material data yet</div>
          )}
        </div>

        {/* Sources mix */}
        <div className="bg-white border border-gray-200 rounded-xl p-5">
          <div className="text-[13px] font-bold text-gray-900 mb-1">Emission-factor sources</div>
          <div className="text-[11px] text-gray-500 mb-3">User-defined factors are flagged "Not verified".</div>
          <SourcesMix mix={wb.sourcesMix} />
        </div>
      </div>

      {/* Detail table by stage */}
      <div className="bg-white border border-gray-200 rounded-xl p-5">
        <div className="text-[13px] font-bold text-gray-900 mb-3">Per-stage detail</div>
        <table className="w-full text-[12px]">
          <thead>
            <tr className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold border-b border-gray-100">
              <th className="text-left py-2">Stage</th>
              <th className="text-right py-2">tCO₂e</th>
              <th className="text-right py-2">% of lifecycle</th>
              <th className="text-right py-2">kg/m²</th>
              <th className="text-left py-2 pl-4">Edit in</th>
            </tr>
          </thead>
          <tbody>
            {wb.stageBreakdown.map((s) => {
              const pct = wb.liveLifetimeTco2e > 0 ? (s.tco2e / wb.liveLifetimeTco2e) * 100 : 0;
              const perSqm = wb.projectMeta.builtUpArea > 0
                ? (s.tco2e * 1000) / wb.projectMeta.builtUpArea
                : 0;
              return (
                <tr key={s.key} className="border-b border-gray-50">
                  <td className="py-2">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-sm" style={{ background: s.accent }} />
                      <span className="text-gray-800 font-semibold">{s.label}</span>
                    </div>
                  </td>
                  <td className="py-2 text-right font-medium text-gray-700">{numberWithCommas(Math.round(s.tco2e))}</td>
                  <td className="py-2 text-right text-gray-500">{pct.toFixed(1)}%</td>
                  <td className="py-2 text-right text-gray-500">{perSqm.toFixed(1)}</td>
                  <td className="py-2 pl-4">
                    <button
                      onClick={() => navigate(`/workbench?tab=${s.tab}`)}
                      className="text-[11px] font-semibold text-[#6B4F8A] hover:text-[#916AAC]"
                    >
                      {s.tab === 'materials' ? 'Materials' : s.tab === 'operations' ? 'Operations' : 'End of Life'} ›
                    </button>
                  </td>
                </tr>
              );
            })}
            <tr className="border-t-2 border-gray-200">
              <td className="py-2 font-bold text-gray-900">Lifecycle total</td>
              <td className="py-2 text-right font-bold text-gray-900">{numberWithCommas(Math.round(wb.liveLifetimeTco2e))}</td>
              <td className="py-2 text-right text-gray-500">100%</td>
              <td className="py-2 text-right text-gray-500">{totalPerSqm}</td>
              <td />
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
