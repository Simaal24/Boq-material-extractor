import numberWithCommas from '../../utils/numberWithCommas';
import { useWorkbench } from '../../context/WorkbenchContext';

export default function A5ConstructionStrip() {
  const { construction, updateConstruction, a5Tco2e, a5DerivedPerSqm, projectMeta } = useWorkbench();
  const isBenchmark = construction.mode === 'benchmark';

  return (
    <div className="bg-white border border-gray-200 rounded-lg p-4 mb-4">
      <div className="flex items-start justify-between gap-4 flex-wrap">
        <div className="min-w-0">
          <div className="text-[13px] font-semibold text-gray-900 mb-0.5">Construction emissions (A5)</div>
          <div className="text-[11px] text-gray-500">Equipment + transport-on-site + temporary works</div>
        </div>

        <div className="inline-flex items-center bg-gray-100 rounded-md p-0.5">
          {[
            { id: 'benchmark' as const, label: 'Benchmark' },
            { id: 'past_project' as const, label: 'From past project' },
          ].map((opt) => {
            const active = construction.mode === opt.id;
            return (
              <button
                key={opt.id}
                onClick={() => updateConstruction({ mode: opt.id })}
                className={`px-3 py-1 rounded text-[11.5px] font-semibold transition-all ${
                  active ? 'bg-white text-[#6B4F8A] shadow-sm' : 'text-gray-500 hover:text-gray-700'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="mt-3 grid grid-cols-12 gap-4 items-end">
        {isBenchmark ? (
          <div className="col-span-7">
            <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold block mb-1">
              Per-m² benchmark
            </label>
            <div className="flex items-center gap-2">
              <input
                type="range" min="10" max="100" step="1"
                value={construction.benchmarkPerSqm}
                onChange={(e) => updateConstruction({ benchmarkPerSqm: parseFloat(e.target.value) })}
                className="flex-1 accent-[#7CA3EE]"
              />
              <input
                type="number" min="0" step="1"
                value={construction.benchmarkPerSqm}
                onChange={(e) => updateConstruction({ benchmarkPerSqm: parseFloat(e.target.value) || 0 })}
                className="w-20 text-right text-[12px] px-2 py-1 border border-gray-200 rounded focus:outline-none focus:border-[#7CA3EE]"
              />
              <span className="text-[11px] text-gray-500">kgCO₂e/m²</span>
            </div>
          </div>
        ) : (
          <>
            <div className="col-span-3">
              <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold block mb-1">Electricity (past)</label>
              <div className="flex items-center gap-1.5">
                <input
                  type="number" min="0" value={construction.electricityKwh}
                  onChange={(e) => updateConstruction({ electricityKwh: e.target.value })}
                  placeholder="0"
                  className="flex-1 text-right text-[12px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#7CA3EE]"
                />
                <span className="text-[10.5px] text-gray-500">kWh</span>
              </div>
            </div>
            <div className="col-span-3">
              <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold block mb-1">Diesel (past)</label>
              <div className="flex items-center gap-1.5">
                <input
                  type="number" min="0" value={construction.dieselL}
                  onChange={(e) => updateConstruction({ dieselL: e.target.value })}
                  placeholder="0"
                  className="flex-1 text-right text-[12px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#7CA3EE]"
                />
                <span className="text-[10.5px] text-gray-500">L</span>
              </div>
            </div>
            <div className="col-span-3">
              <label className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold block mb-1">Past project area</label>
              <div className="flex items-center gap-1.5">
                <input
                  type="number" min="0" value={construction.pastArea}
                  onChange={(e) => updateConstruction({ pastArea: e.target.value })}
                  placeholder="0"
                  className="flex-1 text-right text-[12px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#7CA3EE]"
                />
                <span className="text-[10.5px] text-gray-500">m²</span>
              </div>
            </div>
            <div className="col-span-3 text-[11px] text-gray-500">
              {a5DerivedPerSqm != null
                ? <>Derived: <span className="font-bold text-gray-800">{a5DerivedPerSqm.toFixed(1)}</span> kgCO₂e/m²</>
                : <span className="text-gray-400">Fill the three fields to derive a per-m² rate</span>}
            </div>
          </>
        )}

        <div className="col-span-5 text-right">
          <div className="text-[10.5px] uppercase tracking-wider text-gray-400 font-semibold">A5 total</div>
          <div className="text-[20px] font-bold text-[#7CA3EE] leading-tight">
            {numberWithCommas(Math.round(a5Tco2e))}
            <span className="text-[11px] text-gray-500 font-normal ml-1">tCO₂e</span>
          </div>
          <div className="text-[10px] text-gray-400">applied to {numberWithCommas(projectMeta.builtUpArea)} m²</div>
        </div>
      </div>
    </div>
  );
}
