import { useNavigate } from 'react-router-dom';
import { BackArrow } from '../components/shared/icons';

export default function MaterialLibrary() {
  const navigate = useNavigate();

  return (
    <div className="px-3 pb-10">
      <button
        onClick={() => navigate('/')}
        className="flex items-center gap-1.5 text-[13px] text-gray-500 hover:text-gray-800 transition mb-6 mt-4"
      >
        <BackArrow /> Back
      </button>

      <div className="max-w-4xl mx-auto text-center py-20">
        <div className="w-16 h-16 rounded-2xl bg-blue-50 flex items-center justify-center mx-auto mb-6">
          <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#7CA3EE" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7"/>
            <path d="M18.5 2.5a2.121 2.121 0 113 3L12 15l-4 1 1-4 9.5-9.5z"/>
          </svg>
        </div>
        <h1 className="text-[28px] font-bold text-gray-900 mb-3">BoQ Builder</h1>
        <p className="text-[13px] text-gray-500 max-w-lg mx-auto">
          Browse the full material library — civil works, masonry, finishes, envelope, MEP, and site work.
          Enter exact quantities and pick EPD-backed products.
        </p>
        <div className="mt-8 inline-flex items-center gap-2 text-[13px] text-gray-400 bg-gray-50 px-4 py-2 rounded-lg">
          Coming in the next update
        </div>
      </div>
    </div>
  );
}
