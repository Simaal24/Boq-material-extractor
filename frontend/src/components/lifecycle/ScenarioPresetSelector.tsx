import { useWorkbench } from '../../context/WorkbenchContext';
import { SCENARIO_PRESETS, CUSTOM_SCENARIO, SCENARIO_ORDER } from '../../data/defaultLifecycle';

const PILL_BG: Record<string, { bg: string; color: string; dot: string }> = {
  baseline:      { bg: '#F3F4F6', color: '#374151', dot: '#9CA3AF' },
  best_practice: { bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  igbc_nz:       { bg: '#D1FAE5', color: '#065F46', dot: '#26E0A3' },
  custom:        { bg: '#FEE2E2', color: '#B91C1C', dot: '#EE8D8E' },
};

export default function ScenarioPresetSelector() {
  const { scenario, applyScenario } = useWorkbench();
  const current = SCENARIO_PRESETS[scenario] || CUSTOM_SCENARIO;
  const tone = PILL_BG[scenario] || PILL_BG.custom;

  return (
    <div className="flex items-center gap-2">
      <span className="text-[10.5px] uppercase tracking-wider text-gray-400 font-semibold">Scenario</span>
      <div className="relative">
        <select
          value={scenario}
          onChange={(e) => applyScenario(e.target.value)}
          className="appearance-none text-[12px] font-semibold pl-7 pr-7 py-1.5 rounded-md cursor-pointer focus:outline-none border"
          style={{ background: tone.bg, color: tone.color, borderColor: tone.dot }}
          title={current.description}
        >
          {SCENARIO_ORDER.map((id) => (
            <option key={id} value={id}>
              {(SCENARIO_PRESETS[id] || CUSTOM_SCENARIO).label}
            </option>
          ))}
        </select>
        <span
          className="absolute left-2 top-1/2 -translate-y-1/2 w-2 h-2 rounded-full pointer-events-none"
          style={{ background: tone.dot }}
        />
        <svg
          className="absolute right-1.5 top-1/2 -translate-y-1/2 pointer-events-none"
          width="12" height="12" viewBox="0 0 24 24" fill="none" stroke={tone.color}
          strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"
        >
          <polyline points="6 9 12 15 18 9" />
        </svg>
      </div>
    </div>
  );
}
