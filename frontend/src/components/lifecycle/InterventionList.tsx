import type { Intervention } from '../../data/lifecycleInterventions';

interface Props {
  interventions: Intervention[];
  activeIds: Set<string>;
  onToggle: (id: string) => void;
  accent?: string;
  emptyLabel?: string;
}

export default function InterventionList({
  interventions, activeIds, onToggle, accent = '#E29578', emptyLabel,
}: Props) {
  if (!interventions?.length) {
    return <div className="text-[12px] text-gray-400 italic">{emptyLabel ?? 'No interventions configured'}</div>;
  }
  return (
    <div className="flex flex-col gap-1.5">
      {interventions.map((i) => {
        const active = activeIds.has(i.id);
        const impactPct = i.demand
          ? Math.round(i.demand * 100)
          : i.gridOffset
          ? Math.round(i.gridOffset * 100)
          : i.delta
          ? Math.round(Math.abs(i.delta) * 100)
          : 0;
        const impactSign = i.delta && i.delta > 0 ? '+' : '−';

        return (
          <button
            key={i.id}
            onClick={() => onToggle(i.id)}
            className={`flex items-center gap-3 px-3 py-2.5 rounded-md border text-left transition-all ${
              active ? 'shadow-sm' : 'border-gray-200 hover:border-gray-300 bg-white'
            }`}
            style={active ? { borderColor: accent, background: `${accent}10` } : {}}
          >
            <div
              className={`w-4 h-4 rounded flex-shrink-0 flex items-center justify-center transition-all ${
                active ? 'border-2' : 'border border-gray-300'
              }`}
              style={active ? { borderColor: accent, background: accent } : {}}
            >
              {active && (
                <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                  <polyline points="20 6 9 17 4 12" />
                </svg>
              )}
            </div>

            <div className="flex-1 min-w-0">
              <div className="flex items-baseline gap-1.5 flex-wrap">
                <span className={`text-[12.5px] font-semibold ${active ? 'text-gray-900' : 'text-gray-700'}`}>
                  {i.label}
                </span>
                {i.category && (
                  <span className="text-[9px] uppercase tracking-wider text-gray-400 font-semibold">{i.category}</span>
                )}
              </div>
              {i.description && (
                <div className="text-[10.5px] text-gray-500 leading-snug mt-0.5">{i.description}</div>
              )}
            </div>

            <div
              className="text-[11px] font-bold flex-shrink-0 px-2 py-1 rounded inline-flex items-center gap-0.5"
              style={{ background: active ? `${accent}25` : '#F3F4F6', color: active ? accent : '#6B7280' }}
            >
              {impactSign}{impactPct}%
            </div>
          </button>
        );
      })}
    </div>
  );
}
