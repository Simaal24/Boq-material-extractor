import { useNavigate } from 'react-router-dom';
import { BackArrow } from '../components/shared/icons';

export default function LcaReport() {
  const navigate = useNavigate();

  return (
    <div className="px-3 pb-10">
      <button
        onClick={() => navigate('/workbench')}
        className="flex items-center gap-1.5 text-[13px] text-gray-500 hover:text-gray-800 transition mb-6 mt-4"
      >
        <BackArrow /> Back to Workbench
      </button>

      <div className="max-w-4xl mx-auto text-center py-20">
        <div className="w-16 h-16 rounded-2xl bg-green-50 flex items-center justify-center mx-auto mb-6">
          <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#26E0A3" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
            <polyline points="14 2 14 8 20 8"/>
            <line x1="16" y1="13" x2="8" y2="13"/>
            <line x1="16" y1="17" x2="8" y2="17"/>
            <polyline points="10 9 9 9 8 9"/>
          </svg>
        </div>
        <h1 className="text-[28px] font-bold text-gray-900 mb-3">LCA Report</h1>
        <p className="text-[13px] text-gray-500 max-w-lg mx-auto">
          Audit-ready lifecycle assessment report with stage breakdown,
          material detail tables, and print-friendly styling.
        </p>
        <div className="mt-8 inline-flex items-center gap-2 text-[13px] text-gray-400 bg-gray-50 px-4 py-2 rounded-lg">
          Coming in the next update
        </div>
      </div>
    </div>
  );
}
