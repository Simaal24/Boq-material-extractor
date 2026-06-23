import React, { useState, useRef, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import axios from 'axios';
import { TAXONOMY } from '../data/taxonomy';

const API = 'http://127.0.0.1:5000';

const PHASES = [
  { id: 'uploading',  label: 'Uploading file',       detail: 'Sending to server and parsing structure' },
  { id: 'analyzing',  label: 'Analysing BoQ',         detail: 'Detecting columns, extracting line items via AI' },
  { id: 'carbon',     label: 'Calculating carbon',    detail: 'A1–A3 emission factors × quantities' },
];

function PhaseRow({ phase, idx, currentIdx }: { phase: typeof PHASES[0]; idx: number; currentIdx: number }) {
  const done = idx < currentIdx;
  const active = idx === currentIdx;
  return (
    <div className={`flex items-center gap-3 py-1.5 transition-all duration-300 ${active ? 'opacity-100' : done ? 'opacity-60' : 'opacity-25'}`}>
      <div
        className="w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 transition-all"
        style={{ background: done ? '#26E0A3' : active ? '#916AAC' : '#E5E7EB' }}
      >
        {done ? (
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="20 6 9 17 4 12"/>
          </svg>
        ) : active ? (
          <div className="w-1.5 h-1.5 bg-white rounded-full animate-pulse" />
        ) : (
          <span className="text-[9px] font-bold text-gray-400">{idx + 1}</span>
        )}
      </div>
      <div className="flex-1 min-w-0">
        <div className={`text-[12px] font-semibold ${active ? 'text-gray-900' : done ? 'text-gray-600' : 'text-gray-400'}`}>
          {phase.label}
        </div>
        {active && <div className="text-[11px] text-gray-400">{phase.detail}</div>}
      </div>
      {active && (
        <div className="flex gap-0.5">
          {[0, 0.2, 0.4].map((d) => (
            <span key={d} className="w-1 h-1 bg-[#916AAC] rounded-full" style={{ animation: `lcaDot 1.2s infinite ${d}s` }} />
          ))}
        </div>
      )}
    </div>
  );
}

function CategoryBadge({ slug }: { slug: string }) {
  const tax = TAXONOMY[slug as keyof typeof TAXONOMY];
  const accent = tax?.groupAccent ?? '#9CA3AF';
  const label = tax?.display ?? slug;
  return (
    <span
      className="inline-block text-[9px] font-semibold px-1.5 py-0.5 rounded"
      style={{ color: accent, background: accent + '18' }}
    >
      {label}
    </span>
  );
}

export default function BoqUploadPage() {
  const navigate = useNavigate();
  const [stage, setStage] = useState<'empty' | 'processing' | 'error'>('empty');
  const [fileName, setFileName] = useState('');
  const [fileSize, setFileSize] = useState('');
  const [phaseIdx, setPhaseIdx] = useState(0);
  const [liveRows, setLiveRows] = useState<any[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const processFile = useCallback(async (file: File) => {
    setFileName(file.name);
    setFileSize((file.size / 1024).toFixed(1) + ' KB');
    setStage('processing');
    setPhaseIdx(0);
    setLiveRows([]);
    setErrorMsg('');

    try {
      // ── Step 1: Upload ────────────────────────────────────────────────────
      const formData = new FormData();
      formData.append('file', file);
      const uploadRes = await axios.post(`${API}/api/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      const analysis = (uploadRes.data as any)?.analysis;
      const filePath: string = analysis?.file_path ?? '';
      const worksheets: any[] = analysis?.worksheets ?? [];

      setPhaseIdx(1);

      const selectedSheets: string[] = worksheets
        .filter((ws: any) => ws?.has_boq || ws?.column_mappings?.validation_status === 'SUCCESS')
        .map((ws: any) => ws.name);
      if (selectedSheets.length === 0) {
        worksheets.slice(0, 3).forEach((ws: any) => selectedSheets.push(ws.name));
      }

      // ── Step 2: Process (extract + carbon in one call) ────────────────────
      const processRes = await axios.post(`${API}/api/process`, {
        file_path: filePath,
        selected_worksheets: selectedSheets,
      });

      setPhaseIdx(2);

      const payload = processRes.data as any;
      const rows: any[] = payload?.rows ?? [];

      // Stream rows into live table
      for (let i = 0; i < Math.min(rows.length, 20); i++) {
        setLiveRows((prev) => [...prev, rows[i]]);
        await new Promise((r) => setTimeout(r, 80));
      }
      if (rows.length > 20) setLiveRows(rows);

      await new Promise((r) => setTimeout(r, 600));
      setPhaseIdx(3);
      await new Promise((r) => setTimeout(r, 400));

      // Navigate to workbench with the full payload + item details
      const itemDetails = payload?.item_details ?? [];
      navigate('/workbench', {
        state: { payload, itemDetails, fileName: file.name, filePath },
      });
    } catch (err: any) {
      console.error('Processing error:', err);
      setErrorMsg(err?.response?.data?.error || err?.message || 'Processing failed');
      setStage('error');
    }
  }, [navigate]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) processFile(file);
  }, [processFile]);

  const reset = () => {
    setStage('empty');
    setFileName('');
    setFileSize('');
    setPhaseIdx(0);
    setLiveRows([]);
    setErrorMsg('');
  };

  return (
    <div className="pb-8 px-6 max-w-[820px] mx-auto">
      <style>{`
        @keyframes lcaDot { 0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); } 40% { opacity: 1; transform: scale(1); } }
        @keyframes lcaRowIn { from { opacity: 0; transform: translateX(-6px); } to { opacity: 1; transform: translateX(0); } }
        .lca-row { animation: lcaRowIn 0.25s ease-out backwards; }
      `}</style>

      {/* ── EMPTY STATE ──────────────────────────────────────────────────────── */}
      {stage === 'empty' && (
        <div className="pt-6">
          <div className="text-center mb-6">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#916AAC]/[0.08] border border-[#916AAC]/20 mb-4">
              <span className="w-1.5 h-1.5 rounded-full bg-[#26E0A3] animate-pulse" />
              <span className="text-[10px] font-bold tracking-wider uppercase text-[#6B4F8A]">A1 → C4 in seconds</span>
            </div>
            <h1 className="text-[34px] font-bold text-gray-900 leading-tight tracking-tight mb-2">
              True{' '}
              <span className="bg-gradient-to-r from-[#916AAC] via-[#7CA3EE] to-[#26E0A3] bg-clip-text text-transparent">
                one-click
              </span>{' '}
              LCA.
            </h1>
            <p className="text-[13px] text-gray-500 max-w-md mx-auto">
              Drop your BoQ and we handle the rest — column detection, material mapping, and A1–A3 carbon calculation.
            </p>
          </div>

          <div
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            className={`relative border-2 border-dashed rounded-2xl p-8 text-center cursor-pointer transition-all ${
              dragOver
                ? 'border-[#916AAC] bg-[#916AAC]/[0.08] shadow-lg'
                : 'border-gray-200 hover:border-[#916AAC]/50 bg-white hover:bg-[#916AAC]/[0.03] hover:shadow-md'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".xlsx,.xls,.csv,.xlsm"
              className="hidden"
              onChange={(e) => { const f = e.target.files?.[0]; if (f) processFile(f); }}
            />
            <div className="inline-flex items-center justify-center w-14 h-14 rounded-full bg-[#916AAC]/10 mb-3">
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#916AAC" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/>
                <polyline points="17 8 12 3 7 8"/>
                <line x1="12" y1="3" x2="12" y2="15"/>
              </svg>
            </div>
            <div className="text-[14px] font-bold text-gray-900 mb-1">
              {dragOver ? 'Release to upload' : 'Drop your BoQ here'}
            </div>
            <div className="text-[12px] text-gray-500 mb-3">
              or <span className="text-[#6B4F8A] font-semibold">click to browse</span>
            </div>
            <div className="flex flex-wrap items-center justify-center gap-1.5">
              {['.xlsx', '.xls', '.csv', '.xlsm'].map((ext) => (
                <span key={ext} className="text-[10px] font-mono font-semibold bg-gray-100 text-gray-500 px-2 py-0.5 rounded">
                  {ext}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── PROCESSING STATE ─────────────────────────────────────────────────── */}
      {stage === 'processing' && (
        <div className="pt-5">
          <div className="grid grid-cols-12 gap-4">
            {/* Left: file info + phases */}
            <div className="col-span-4 space-y-3">
              <div className="bg-white border border-gray-200 rounded-lg p-3">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded bg-[#26E0A3]/10 flex items-center justify-center flex-shrink-0">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0a8060" strokeWidth="1.8">
                      <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
                      <polyline points="14 2 14 8 20 8"/>
                    </svg>
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="text-[12px] font-semibold text-gray-900 truncate">{fileName}</div>
                    <div className="text-[11px] text-gray-400">{fileSize}</div>
                  </div>
                </div>
              </div>

              <div className="bg-white border border-gray-200 rounded-lg p-3">
                <div className="text-[9.5px] uppercase tracking-wider text-gray-400 font-semibold mb-2">Processing</div>
                {PHASES.map((p, i) => <PhaseRow key={p.id} phase={p} idx={i} currentIdx={phaseIdx} />)}
              </div>
            </div>

            {/* Right: live rows table */}
            <div className="col-span-8">
              <div className="bg-white border border-gray-200 rounded-lg overflow-hidden">
                <div className="px-3 py-2.5 border-b border-gray-100 flex items-center justify-between">
                  <div>
                    <div className="text-[12px] font-semibold text-gray-900">Live mapping</div>
                    <div className="text-[11px] text-gray-400">{liveRows.length} rows</div>
                  </div>
                  {phaseIdx >= 2 && (
                    <span className="text-[10px] font-semibold text-[#26E0A3]">Carbon calculated</span>
                  )}
                </div>
                <div className="overflow-y-auto" style={{ maxHeight: 380 }}>
                  <table className="w-full text-[11px]">
                    <thead className="bg-gray-50 sticky top-0">
                      <tr>
                        {['Material', 'Category', 'Qty', 'kgCO₂e'].map((h) => (
                          <th key={h} className={`px-3 py-2 font-semibold text-[9.5px] uppercase tracking-wider text-gray-400 ${h === 'Qty' || h === 'kgCO₂e' ? 'text-right' : 'text-left'}`}>
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {liveRows.map((row, i) => (
                        <tr key={row.id || i} className="lca-row border-b border-gray-50 hover:bg-gray-50/50" style={{ animationDelay: `${Math.min(i, 20) * 0.03}s` }}>
                          <td className="px-3 py-2">
                            <div className="font-medium text-gray-800 truncate max-w-[140px]">{row.material}</div>
                          </td>
                          <td className="px-3 py-2">
                            <CategoryBadge slug={row.category} />
                          </td>
                          <td className="px-3 py-2 text-right font-medium text-gray-700">
                            {row.qty?.toLocaleString()} {row.unit}
                          </td>
                          <td className="px-3 py-2 text-right">
                            {row.needs_factor ? (
                              <span className="text-amber-500 font-medium">—</span>
                            ) : (
                              <span className="font-semibold text-gray-800">
                                {row.a1a3_kgco2e > 0 ? row.a1a3_kgco2e.toLocaleString(undefined, { maximumFractionDigits: 0 }) : '0'}
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                      {phaseIdx < 3 && liveRows.length === 0 && (
                        <tr>
                          <td colSpan={4} className="px-3 py-6 text-center text-[11px] text-gray-400">
                            <span className="inline-flex items-center gap-1.5">
                              {[0, 0.2, 0.4].map((d) => (
                                <span key={d} className="w-1 h-1 bg-gray-300 rounded-full" style={{ animation: `lcaDot 1.2s infinite ${d}s` }} />
                              ))}
                              Extracting items…
                            </span>
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── ERROR STATE ──────────────────────────────────────────────────────── */}
      {stage === 'error' && (
        <div className="flex flex-col items-center justify-center py-16 text-center">
          <div className="w-12 h-12 mx-auto mb-4 rounded-full bg-red-50 flex items-center justify-center">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#EF4444" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>
            </svg>
          </div>
          <h2 className="text-[17px] font-bold text-gray-900 mb-1">Processing failed</h2>
          <p className="text-[12px] text-gray-500 mb-5 max-w-sm">{errorMsg}</p>
          <button
            onClick={reset}
            className="px-4 py-2 bg-[#916AAC] hover:bg-[#7d5594] text-white text-[13px] font-semibold rounded-lg transition-colors"
          >
            Try again
          </button>
        </div>
      )}
    </div>
  );
}
