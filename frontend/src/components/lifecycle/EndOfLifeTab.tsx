import numberWithCommas from '../../utils/numberWithCommas';
import { useWorkbench } from '../../context/WorkbenchContext';
import { EOL_INTERVENTIONS } from '../../data/lifecycleInterventions';
import InterventionList from './InterventionList';
import NumberInput from './NumberInput';

export default function EndOfLifeTab() {
  const wb = useWorkbench();
  const {
    endOfLife, updateEndOfLife,
    c1Tco2e, c2Tco2e, c3c4Tco2e,
    totalWasteTonnes,
    eolInterventions, toggleIntervention,
    cBase, cAdjusted,
  } = wb;
  const totalC = c1Tco2e + c2Tco2e + c3c4Tco2e;

  return (
    <div>
      <section className="bg-white border border-gray-200 rounded-lg p-5 mb-4">
        <div className="flex items-start justify-between mb-4 gap-4 flex-wrap">
          <div>
            <div className="text-[15px] font-bold text-gray-900">End of life (C1–C4)</div>
            <div className="text-[11.5px] text-gray-500 mt-0.5">
              Demolition + waste transport. C3–C4 processing is not estimated yet — waste-stream-specific factors are project dependent.
            </div>
          </div>
          <div className="bg-gradient-to-br from-[#0EA5A8]/8 to-[#0EA5A8]/3 border border-[#0EA5A8]/30 rounded-lg p-3 text-right">
            <div className="text-[10px] uppercase tracking-wider text-[#0F766E] font-semibold">Total C1–C4</div>
            <div className="flex items-baseline gap-1 justify-end">
              <span className="text-[24px] font-bold text-[#0EA5A8] leading-none">{numberWithCommas(Math.round(totalC))}</span>
              <span className="text-[12px] text-gray-600">tCO₂e</span>
            </div>
            {cBase > 0 && Math.abs(cBase - totalC) > 1 && (
              <div className="text-[10px] text-[#0a8060] mt-1">
                {cAdjusted.factor < 1 ? '−' : '+'}{Math.round(Math.abs(1 - cAdjusted.factor) * 100)}% vs base via interventions
              </div>
            )}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <div className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold mb-1">C1 — Demolition energy</div>
            <NumberInput
              value={endOfLife.demolitionFactor}
              onChange={(v) => updateEndOfLife({ demolitionFactor: v })}
              unit="kgCO₂e/m² — no default, enter a project value"
              width="w-20" step="0.1"
            />
          </div>
          <div>
            <div className="text-[10.5px] uppercase tracking-wider text-gray-500 font-semibold mb-1">C2 — Waste transport distance</div>
            <NumberInput
              value={endOfLife.transportKm}
              onChange={(v) => updateEndOfLife({ transportKm: v })}
              unit="km — no default, enter a project value"
              width="w-20" step="1"
            />
          </div>
        </div>
        {(endOfLife.demolitionFactor === 0 || endOfLife.transportKm === 0) && (
          <div className="mt-3 bg-[#FEF3C7] border border-[#F59E0B]/30 rounded px-2.5 py-1.5 text-[10.5px] text-[#92400E]">
            C1/C2 are 0 until you enter project-specific values above — there's no authentic default for these yet.
          </div>
        )}

        <div className="mt-4 pt-3 border-t border-gray-100 text-[11px] text-gray-500">
          Total demolition waste from this project:{' '}
          <span className="font-semibold text-gray-700">{numberWithCommas(Math.round(totalWasteTonnes))} t</span>
        </div>
      </section>

      <section className="bg-white border border-gray-200 rounded-lg p-5">
        <div className="text-[13.5px] font-bold text-gray-900 mb-1">EoL interventions</div>
        <div className="text-[11px] text-gray-500 mb-3">
          Recycling agreements & design choices that adjust the C-stage totals proportionally.
        </div>
        <InterventionList
          interventions={EOL_INTERVENTIONS}
          activeIds={eolInterventions}
          onToggle={(id) => toggleIntervention('eol', id)}
          accent="#0EA5A8"
        />
      </section>
    </div>
  );
}
