import numberWithCommas from '../../utils/numberWithCommas';
import { useWorkbench } from '../../context/WorkbenchContext';
import { B6_INTERVENTIONS, B7_INTERVENTIONS } from '../../data/lifecycleInterventions';
import EstimatedMeasuredToggle from './EstimatedMeasuredToggle';
import InterventionList from './InterventionList';
import NumberInput from './NumberInput';

function ImpactDelta({ base, current, accent }: { base: number; current: number; accent: string }) {
  if (base === 0) return null;
  const diff = current - base;
  if (Math.abs(diff) < 0.5) return null;
  const sign = diff < 0 ? '−' : '+';
  return (
    <span
      className="text-[10.5px] font-semibold px-1.5 py-0.5 rounded"
      style={{ background: `${accent}15`, color: accent }}
    >
      {sign}{numberWithCommas(Math.abs(Math.round(diff)))} tCO₂e vs base
    </span>
  );
}

function B1Section() {
  const { b1Refrigerant, setB1Refrigerant, b1Tco2e } = useWorkbench();
  return (
    <section className="bg-white border border-gray-200 rounded-lg p-4 mb-4">
      <div className="flex items-start justify-between gap-3 flex-wrap">
        <div className="min-w-0">
          <div className="text-[13.5px] font-bold text-gray-900">B1 — Use phase (refrigerants, off-gassing)</div>
          <div className="text-[11px] text-gray-500 mt-0.5">Typically zero for residential. Enter total if HVAC refrigerant leak applies.</div>
        </div>
        <NumberInput value={b1Refrigerant} onChange={setB1Refrigerant} unit="tCO₂e over lifetime" />
      </div>
      <div className="text-[11px] text-gray-500 mt-2">
        B1 contribution: <span className="font-bold text-gray-800">{numberWithCommas(Math.round(b1Tco2e))}</span> tCO₂e
      </div>
    </section>
  );
}

function B2B3Section() {
  const { b2b3MaintenancePct, setB2b3MaintenancePct, b2b3Tco2e, years } = useWorkbench();
  return (
    <section className="bg-white border border-gray-200 rounded-lg p-4 mb-4">
      <div className="flex items-start justify-between gap-3 flex-wrap">
        <div className="min-w-0">
          <div className="text-[13.5px] font-bold text-gray-900">B2–B3 — Maintenance & repair</div>
          <div className="text-[11px] text-gray-500 mt-0.5">
            Maintenance and repair carbon over {years} years, entered as a % of A1–A3 materials. Default 0 — add a value if you have a service-contract estimate.
          </div>
        </div>
        <NumberInput value={b2b3MaintenancePct} onChange={setB2b3MaintenancePct} unit="% of A1–A3" />
      </div>
      <div className="text-[11px] text-gray-500 mt-2">
        B2–B3 contribution: <span className="font-bold text-gray-800">{numberWithCommas(Math.round(b2b3Tco2e))}</span> tCO₂e
      </div>
    </section>
  );
}

function B4B5Section() {
  const { liveTotalB4B5, years } = useWorkbench();
  return (
    <section className="bg-[#FFAA7A]/5 border border-[#FFAA7A]/30 rounded-lg p-4 mb-4">
      <div className="flex items-start justify-between gap-3 flex-wrap">
        <div className="flex-1 min-w-0">
          <div className="text-[13.5px] font-bold text-gray-900">B4–B5 — Replacement & refurbishment</div>
          <div className="text-[11px] text-gray-500 mt-0.5">
            Driven by each material's replacement age set in the Materials tab.
          </div>
        </div>
        <div className="text-right">
          <div className="text-[10px] uppercase tracking-wider text-[#92400E] font-semibold">Over {years} years</div>
          <div className="flex items-baseline gap-1 justify-end">
            <span className="text-[22px] font-bold text-[#92400E]">{numberWithCommas(Math.round(liveTotalB4B5))}</span>
            <span className="text-[11px] text-gray-500">tCO₂e</span>
          </div>
        </div>
      </div>
    </section>
  );
}

function B6Section() {
  const wb = useWorkbench();
  const { operations, updateOperations, b6Tco2e, b6Base, b6Adjusted, b6Interventions, toggleIntervention, years } = wb;
  return (
    <section className="bg-white border border-gray-200 rounded-lg p-5 mb-4">
      <div className="flex items-start justify-between mb-4 flex-wrap gap-3">
        <div>
          <div className="text-[15px] font-bold text-gray-900">B6 — Operational energy</div>
          <div className="text-[11.5px] text-gray-500 mt-0.5">The dominant contributor over building lifetime</div>
        </div>
        <EstimatedMeasuredToggle value={operations.mode} onChange={(m) => updateOperations({ mode: m })} />
      </div>

      <div className="grid grid-cols-12 gap-5">
        <div className="col-span-7">
          {operations.mode === 'estimated' ? (
            <>
              <div className="grid grid-cols-3 gap-3 mb-4 pb-4 border-b border-gray-100">
                <div>
                  <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold mb-1">EPI</div>
                  <NumberInput value={operations.epi} onChange={(v) => updateOperations({ epi: v })} unit="kWh/m²/yr" width="w-20" />
                </div>
                <div>
                  <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold mb-1">Grid factor</div>
                  <NumberInput value={operations.gridFactor} onChange={(v) => updateOperations({ gridFactor: v })} unit="kgCO₂/kWh" width="w-20" />
                </div>
                <div>
                  <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold mb-1">Built-up</div>
                  <div className="text-[12px] text-gray-700 pt-1.5">{numberWithCommas(wb.projectMeta.builtUpArea)} m²</div>
                </div>
              </div>
              <div className="text-[11px] uppercase tracking-wider text-gray-500 font-semibold mb-2">Interventions — toggle to apply</div>
              <InterventionList
                interventions={B6_INTERVENTIONS}
                activeIds={b6Interventions}
                onToggle={(id) => toggleIntervention('b6', id)}
                accent="#E29578"
              />
            </>
          ) : (
            <div className="border-2 border-dashed border-gray-300 rounded-lg p-5 text-center text-[12px] text-gray-500">
              Measured mode — paste annual kWh into operations.measured.annualKwh in your workflow. (Upload UI coming soon.)
            </div>
          )}
        </div>

        <div className="col-span-5">
          <div className="bg-gradient-to-br from-[#E29578]/8 to-[#E29578]/3 border border-[#E29578]/30 rounded-lg p-4 text-center">
            <div className="text-[10px] uppercase tracking-wider text-[#92400E] font-semibold mb-1">B6 over {years} years</div>
            <div className="flex items-baseline justify-center gap-1.5">
              <span className="text-[32px] font-bold text-[#E29578] leading-none">{numberWithCommas(Math.round(b6Tco2e))}</span>
              <span className="text-[13px] text-gray-600">tCO₂e</span>
            </div>
            <div className="mt-2 text-[11px] text-gray-500 leading-snug">
              Base: <span className="font-bold text-gray-700">{numberWithCommas(Math.round(b6Base))}</span> tCO₂e<br />
              Demand factor: {(b6Adjusted.demandFactor * 100).toFixed(0)}% · Grid offset: {Math.round((1 - b6Adjusted.effectiveGridFactor / operations.gridFactor) * 100)}%
            </div>
            <div className="mt-2"><ImpactDelta base={b6Base} current={b6Tco2e} accent="#0a8060" /></div>
          </div>
        </div>
      </div>
    </section>
  );
}

function B7Section() {
  const wb = useWorkbench();
  const { operations, updateOperations, b7Tco2e, b7Base, b7Adjusted, b7Interventions, toggleIntervention, years } = wb;
  return (
    <section className="bg-white border border-gray-200 rounded-lg p-5">
      <div className="flex items-start justify-between mb-3 flex-wrap gap-3">
        <div>
          <div className="text-[14px] font-bold text-gray-900">B7 — Operational water</div>
          <div className="text-[11.5px] text-gray-500 mt-0.5">Pumping + treatment over {years} years</div>
        </div>
        <EstimatedMeasuredToggle value={operations.mode} onChange={(m) => updateOperations({ mode: m })} />
      </div>

      {operations.mode === 'estimated' && (
        <div className="grid grid-cols-3 gap-3 mb-4 pb-3 border-b border-gray-100">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold mb-1">L per person/day</div>
            <NumberInput value={operations.waterPerPersonLpd} onChange={(v) => updateOperations({ waterPerPersonLpd: v })} unit="L/p/d" width="w-20" />
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold mb-1">Occupants</div>
            <NumberInput
              value={Math.round(operations.occupantsPerSqm * wb.projectMeta.builtUpArea)}
              onChange={(v) => updateOperations({ occupantsPerSqm: wb.projectMeta.builtUpArea > 0 ? v / wb.projectMeta.builtUpArea : 0 })}
              unit="people" width="w-20"
            />
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold mb-1">Treatment factor</div>
            <div className="text-[12px] text-gray-700 pt-1.5">{operations.waterFactor} kgCO₂e/L</div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-12 gap-5">
        <div className="col-span-7">
          <div className="text-[11px] uppercase tracking-wider text-gray-500 font-semibold mb-2">Interventions</div>
          <InterventionList
            interventions={B7_INTERVENTIONS}
            activeIds={b7Interventions}
            onToggle={(id) => toggleIntervention('b7', id)}
            accent="#26E0A3"
          />
        </div>
        <div className="col-span-5">
          <div className="bg-[#26E0A3]/10 border border-[#26E0A3]/30 rounded-lg p-4 text-center">
            <div className="text-[10px] uppercase tracking-wider text-[#065F46] font-semibold mb-1">B7 over {years} years</div>
            <div className="flex items-baseline justify-center gap-1.5">
              <span className="text-[26px] font-bold text-[#0a8060]">{numberWithCommas(Math.round(b7Tco2e))}</span>
              <span className="text-[12px] text-gray-600">tCO₂e</span>
            </div>
            <div className="mt-1.5 text-[10.5px] text-gray-500">
              Base: {numberWithCommas(Math.round(b7Base))} tCO₂e · {(b7Adjusted.demandFactor * 100).toFixed(0)}% demand
            </div>
            <div className="mt-1.5"><ImpactDelta base={b7Base} current={b7Tco2e} accent="#0a8060" /></div>
          </div>
        </div>
      </div>
    </section>
  );
}

export default function OperationsTab() {
  return (
    <div>
      <B1Section />
      <B2B3Section />
      <B4B5Section />
      <B6Section />
      <B7Section />
    </div>
  );
}
