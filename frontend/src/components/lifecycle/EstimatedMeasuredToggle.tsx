interface Props {
  value: 'estimated' | 'measured';
  onChange: (v: 'estimated' | 'measured') => void;
}

export default function EstimatedMeasuredToggle({ value, onChange }: Props) {
  return (
    <div className="inline-flex items-center bg-gray-100 rounded-md p-0.5">
      {[
        { id: 'estimated' as const, label: 'Estimated', sub: 'rule-based' },
        { id: 'measured'  as const, label: 'Measured',  sub: 'for certification' },
      ].map((opt) => {
        const active = value === opt.id;
        return (
          <button
            key={opt.id}
            onClick={() => onChange(opt.id)}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-[12px] font-semibold transition-all ${
              active ? 'bg-white text-[#6B4F8A] shadow-sm' : 'text-gray-500 hover:text-gray-700'
            }`}
          >
            {opt.label}
            <span className={`text-[10px] font-normal ${active ? 'text-gray-500' : 'text-gray-400'}`}>· {opt.sub}</span>
          </button>
        );
      })}
    </div>
  );
}
