import { BrowserRouter, Routes, Route, useNavigate, useLocation } from 'react-router-dom';
import SDLogo from './assets/SDLogoNew.svg';
import { WorkbenchProvider } from './context/WorkbenchContext';
import WizardLanding from './pages/WizardLanding';
import BoqUploadPage from './pages/BoqUploadPage';
import MaterialLibrary from './pages/MaterialLibrary';
import LifecycleWorkbench from './pages/LifecycleWorkbench';
import LcaReport from './pages/LcaReport';

function AppShell() {
  const navigate = useNavigate();
  const location = useLocation();
  const isHome = location.pathname === '/';

  return (
    <div className="min-h-screen flex flex-col" style={{ backgroundColor: '#fafafa', fontFamily: 'Lato, sans-serif' }}>
      {/* Header — mirrors SD+ NavBar: white, 60px, SD logo left, subtle shadow */}
      <header
        className="bg-white w-full sticky top-0 z-50"
        style={{ height: 60, boxShadow: '0 1px 0 #e5e7eb' }}
      >
        <div
          className="max-w-7xl mx-auto px-6 h-full flex items-center justify-between"
        >
          <button
            onClick={() => navigate('/')}
            className="flex items-center hover:opacity-75 transition-opacity"
          >
            <img src={SDLogo} alt="SD+" style={{ height: 26 }} />
          </button>

{!isHome ? (
            <button
              onClick={() => navigate('/')}
              className="text-[13px] font-semibold text-gray-400 hover:text-gray-700 transition-colors"
            >
              Home
            </button>
          ) : (
            <div style={{ width: 48 }} />
          )}
        </div>
      </header>

      <main className="flex-grow w-full">
        <div className="w-full max-w-[1100px] mx-auto">
          <Routes>
            <Route path="/" element={<WizardLanding />} />
            <Route path="/upload" element={<BoqUploadPage />} />
            <Route path="/builder" element={<MaterialLibrary />} />
            <Route path="/workbench" element={<LifecycleWorkbench />} />
            <Route path="/report" element={<LcaReport />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}

function App() {
  return (
    <BrowserRouter>
      <WorkbenchProvider>
        <AppShell />
      </WorkbenchProvider>
    </BrowserRouter>
  );
}

export default App;
