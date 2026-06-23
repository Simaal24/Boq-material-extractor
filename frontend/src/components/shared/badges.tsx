import { SOURCE_BADGES } from '../../data/materialTaxonomy';

export function ConfidenceBadge({ level }: { level: string }) {
  const styles: Record<string, { bg: string; color: string; label: string }> = {
    high: { bg: '#D1FAE5', color: '#065F46', label: 'High' },
    medium: { bg: '#FEF3C7', color: '#92400E', label: 'Med' },
    low: { bg: '#FEE2E2', color: '#B91C1C', label: 'Low' },
  };
  const s = styles[level] || styles.medium;
  return (
    <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded" style={{ background: s.bg, color: s.color }}>
      {s.label}
    </span>
  );
}

export function SourceBadge({ source }: { source: string }) {
  const badge = SOURCE_BADGES[source];
  if (!badge) return null;
  return (
    <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded inline-flex items-center gap-1" style={{ background: badge.bg, color: badge.color }}>
      <span className="w-1 h-1 rounded-full" style={{ background: badge.dot }}></span>
      {badge.label}
    </span>
  );
}
