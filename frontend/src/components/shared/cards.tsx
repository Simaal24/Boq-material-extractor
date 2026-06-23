export function SummaryCard({ label, value, unit, sub, accent }: {
  label: string;
  value: string | number;
  unit?: string;
  sub?: string;
  accent: string;
}) {
  return (
    <div className="bg-white border rounded-lg p-4" style={{ borderLeftWidth: 4, borderLeftColor: accent, borderTopColor: '#e5e7eb', borderRightColor: '#e5e7eb', borderBottomColor: '#e5e7eb' }}>
      <div className="text-[10.5px] uppercase tracking-wider text-gray-400 font-semibold mb-2">{label}</div>
      <div className="flex items-baseline gap-1.5">
        <span className="text-[22px] font-bold text-gray-900 font-lato">{value}</span>
        {unit && <span className="text-[12px] text-gray-500">{unit}</span>}
      </div>
      {sub && <div className="text-[11px] text-gray-500 mt-1">{sub}</div>}
    </div>
  );
}

export function KpiCard({ label, value, unit, sub, accent, onClick }: {
  label: string;
  value: string | number;
  unit?: string;
  sub?: string;
  accent: string;
  onClick?: () => void;
}) {
  return (
    <div
      onClick={onClick}
      className={`bg-white border rounded-lg p-3 ${onClick ? 'cursor-pointer hover:shadow-md transition-shadow' : ''}`}
      style={{ borderLeftWidth: 4, borderLeftColor: accent, borderTopColor: '#e5e7eb', borderRightColor: '#e5e7eb', borderBottomColor: '#e5e7eb' }}
    >
      <div className="text-[10px] uppercase tracking-wider text-gray-400 font-semibold mb-1">{label}</div>
      <div className="flex items-baseline gap-1">
        <span className="text-[20px] font-bold text-gray-900 font-lato leading-tight">{value}</span>
        {unit && <span className="text-[11px] text-gray-500">{unit}</span>}
      </div>
      {sub && <div className="text-[10px] text-gray-500 mt-0.5">{sub}</div>}
    </div>
  );
}

export function Stat({ value, label, color }: { value: string; label: string; color: string }) {
  return (
    <div className="text-center">
      <div className="text-[18px] font-bold font-lato" style={{ color }}>{value}</div>
      <div className="text-[10.5px] uppercase tracking-wider text-gray-500 mt-0.5">{label}</div>
    </div>
  );
}
