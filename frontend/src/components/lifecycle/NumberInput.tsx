interface Props {
  value: number | string;
  onChange: (v: number) => void;
  unit?: string;
  placeholder?: string;
  width?: string;
  step?: string;
  min?: string;
  accent?: string;
}

export default function NumberInput({
  value, onChange, unit, placeholder = '0', width = 'w-24', step = '0.01', min = '0', accent = '#916AAC',
}: Props) {
  return (
    <div className="inline-flex items-center gap-1.5">
      <input
        type="number"
        min={min}
        step={step}
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(parseFloat(e.target.value) || 0)}
        className={`${width} text-right text-[12px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none bg-white`}
        style={{ borderColor: undefined }}
        onFocus={(e) => { e.currentTarget.style.borderColor = accent; }}
        onBlur={(e) => { e.currentTarget.style.borderColor = ''; }}
      />
      {unit && <span className="text-[11px] text-gray-500 whitespace-nowrap">{unit}</span>}
    </div>
  );
}
