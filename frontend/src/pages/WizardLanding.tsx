import { useNavigate } from 'react-router-dom';
import { PathIcon } from '../components/shared/icons';
import { Stat } from '../components/shared/cards';

const PATHS = [
  {
    id: 'upload',
    title: 'Upload BoQ',
    tagline: 'Excel / CSV',
    description: 'Auto-detect columns, map every line item to material categories, and calculate embodied carbon using verified emission factors.',
    accent: '#916AAC',
    accentBg: 'rgba(145, 106, 172, 0.08)',
    icon: 'upload',
    pill: 'Uses your real quantities',
    pillColor: '#5B21B6',
    pillBg: '#EDE9FE',
    target: '/upload',
  },
  {
    id: 'manual',
    title: 'BoQ Builder',
    tagline: '80+ materials',
    description: 'Browse civil works, masonry, finishes, envelope, MEP, and site work. Enter quantities and pick EPD-backed products.',
    accent: '#7CA3EE',
    accentBg: 'rgba(124, 163, 238, 0.08)',
    icon: 'edit',
    pill: 'Best for design or audit',
    pillColor: '#1E40AF',
    pillBg: '#DBEAFE',
    target: '/builder',
  },
];

export default function WizardLanding() {
  const navigate = useNavigate();

  return (
    <div className="pb-8 px-6 max-w-[820px] mx-auto">
      <style>{`
        @keyframes lcaFadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
        .lca-card { animation: lcaFadeUp 0.45s ease-out backwards; }
        .lca-card:hover { transform: translateY(-2px); box-shadow: 0 8px 28px rgba(0,0,0,0.07); }
      `}</style>

      {/* Hero */}
      <div className="pt-8 pb-5 border-b border-gray-100">
        <h1 className="text-[22px] font-bold text-gray-900 mb-1">
          Lifecycle Carbon Assessment
        </h1>
        <p className="text-[13px] text-gray-400">
          A1–C4 embodied carbon · audit-ready · EPD-backed
        </p>
      </div>

      {/* Stats */}
      <div className="py-4 border-b border-gray-100 flex items-center gap-8">
        <Stat value="A1–C4" label="Stages" color="#916AAC" />
        <Stat value="80+" label="Materials" color="#7CA3EE" />
        <Stat value="1,200+" label="EPDs" color="#26E0A3" />
        <Stat value="< 60s" label="To insight" color="#E29578" />
      </div>

      {/* Path cards */}
      <div className="grid grid-cols-2 gap-4 pt-5">
        {PATHS.map((p, idx) => (
          <button
            key={p.id}
            onClick={() => navigate(p.target)}
            className="lca-card group text-left bg-white border rounded-xl p-5 transition-all duration-300 hover:border-gray-300 relative overflow-hidden"
            style={{ borderColor: '#e5e7eb', animationDelay: `${idx * 0.07}s` }}
          >
            <div className="absolute top-0 left-0 right-0 h-[3px]" style={{ background: p.accent }} />

            <div className="flex items-center justify-between mb-4">
              <div className="w-9 h-9 rounded-lg flex items-center justify-center" style={{ background: p.accentBg }}>
                <PathIcon kind={p.icon} color={p.accent} />
              </div>
              <span className="text-[9px] font-semibold uppercase tracking-wider text-gray-400">
                {p.tagline}
              </span>
            </div>

            <h3 className="text-[15px] font-bold text-gray-900 mb-1.5">{p.title}</h3>
            <p className="text-[12px] text-gray-500 leading-relaxed mb-4">{p.description}</p>

            <span
              className="inline-flex text-[10px] font-semibold px-2 py-0.5 rounded mb-4"
              style={{ color: p.pillColor, background: p.pillBg }}
            >
              {p.pill}
            </span>

            <div className="flex items-center justify-between pt-3 border-t border-gray-100">
              <span className="text-[12px] font-semibold" style={{ color: p.accent }}>Start</span>
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke={p.accent} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="group-hover:translate-x-1 transition-transform">
                <line x1="5" y1="12" x2="19" y2="12"/>
                <polyline points="12 5 19 12 12 19"/>
              </svg>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
