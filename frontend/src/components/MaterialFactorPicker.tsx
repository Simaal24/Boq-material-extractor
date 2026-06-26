import { useEffect, useRef, useState } from 'react';
import { fetchMarketplaceProducts, type MarketplaceLookup, type MarketplaceProduct } from '../lib/marketplace';
import { densityForUnit } from '../lib/lifecycleCalc';

// Marketplace carbon factors are quoted per-tonne or per-kg; BOQ rows are
// quantified per their own unit (cum, m², MT, ...). Applying a per-tonne
// number directly to a per-cum row would silently understate/overstate the
// row by the material's density — so convert via the same density table A4
// transport already uses, keeping the whole app's density assumptions in sync.
function convertFactorToRowUnit(carbonFactor: number, carbonUnit: string | null, rowUnit: string): number {
  if (!carbonUnit) return carbonFactor;
  const tonnesPerRowUnit = densityForUnit(rowUnit);
  if (carbonUnit === 'kgCO2e/t') return carbonFactor * tonnesPerRowUnit;
  if (carbonUnit === 'kgCO2e/kg') return carbonFactor * tonnesPerRowUnit * 1000;
  // kgCO2e/m² or kgCO2e/L: only meaningful when the row's own unit matches
  // that dimension already (area rows, paint by litre) — apply as-is.
  return carbonFactor;
}

// Source badge styles ported from SD+ casa (materialTaxonomy.js)
export const SOURCE_BADGES: Record<
  string,
  { label: string; bg: string; color: string; dot: string }
> = {
  EPD:            { label: 'EPD-verified', bg: '#D1FAE5', color: '#065F46', dot: '#26E0A3' },
  EDGE:           { label: 'EDGE',         bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  IFC:            { label: 'IFC',          bg: '#DBEAFE', color: '#1E40AF', dot: '#7CA3EE' },
  Default:        { label: 'Default',      bg: '#FEF3C7', color: '#92400E', dot: '#F59E0B' },
  'User Defined': { label: 'Not verified', bg: '#FEE2E2', color: '#B91C1C', dot: '#EF4444' },
};

function SourceBadge({ source }: { source: string }) {
  const cfg = SOURCE_BADGES[source] ?? SOURCE_BADGES.Default;
  return (
    <span
      className="inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded"
      style={{ background: cfg.bg, color: cfg.color }}
    >
      <span className="w-1 h-1 rounded-full" style={{ background: cfg.dot }} />
      {cfg.label}
    </span>
  );
}

function ProductRow({ p }: { p: MarketplaceProduct }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <div className="min-w-0">
        <div className="text-[12px] font-semibold text-gray-800 truncate">{p.sku_name ?? p.catalog_sku_id ?? 'Unknown product'}</div>
        {p.brand && <div className="text-[10.5px] text-gray-500 truncate">{p.brand}</div>}
      </div>
      <div className="text-right shrink-0">
        {p.carbon_factor != null ? (
          <div className="text-[11.5px] font-semibold text-[#6B4F8A]">{p.carbon_factor} {p.carbon_unit}</div>
        ) : (
          <div className="text-[10.5px] text-gray-400">No carbon data</div>
        )}
        {p.price != null && <div className="text-[10.5px] text-gray-500">₹{p.price.toLocaleString()}</div>}
      </div>
    </div>
  );
}

interface Props {
  currentFactor: number | null;
  currentSource: string | null;
  customNote?: string | null;
  factorUnit: string;
  onCustomFactor: (payload: { factor: number; note: string | null }) => void;
  onSelectProduct: (payload: {
    factor: number; unit: string | null; price: number | null; priceUnit: string | null;
    productName: string; productBrand: string | null;
  }) => void;
  category: string;
  material: string;
  grade?: string | null;
  unit: string;
  disabled?: boolean;
}

// Compact picker for setting a material's emission factor.
// EPD Product tab fetches live products from the marketplace catalogue,
// scoped to the row's category. Custom Factor tab mirrors the SD+ casa pattern.
export default function MaterialFactorPicker({
  currentFactor,
  currentSource,
  customNote,
  factorUnit,
  onCustomFactor,
  onSelectProduct,
  category,
  material,
  grade,
  unit,
  disabled,
}: Props) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<'product' | 'custom'>('custom');
  const [customVal, setCustomVal] = useState('');
  const [noteVal, setNoteVal] = useState('');
  const [lookup, setLookup] = useState<MarketplaceLookup | null>(null);
  const [loading, setLoading] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', close);
    return () => document.removeEventListener('mousedown', close);
  }, []);

  const toggle = () => {
    if (open) {
      setOpen(false);
      return;
    }
    setOpen(true);
    setTab('custom');
    setCustomVal(currentFactor != null ? String(currentFactor) : '');
    setNoteVal(customNote ?? '');
  };

  const openProductTab = () => {
    setTab('product');
    if (!lookup && !loading) {
      setLoading(true);
      fetchMarketplaceProducts(category, material, grade).then((res) => {
        setLookup(res);
        setLoading(false);
      });
    }
  };

  const handleSelectProduct = (p: MarketplaceProduct) => {
    if (p.carbon_factor == null) return;
    const convertedFactor = convertFactorToRowUnit(p.carbon_factor, p.carbon_unit, unit);
    onSelectProduct({
      factor: convertedFactor,
      unit: p.carbon_unit,
      price: p.price,
      priceUnit: null,
      productName: p.sku_name ?? p.catalog_sku_id ?? 'Unknown product',
      productBrand: p.brand,
    });
    setOpen(false);
  };

  const submitCustom = () => {
    const v = parseFloat(customVal);
    if (isNaN(v) || v < 0) return;
    onCustomFactor({ factor: v, note: noteVal.trim() || null });
    setOpen(false);
  };

  const source = currentSource ?? (currentFactor != null ? 'Default' : null);
  const displayFactor =
    currentFactor != null ? `${currentFactor.toFixed(3)} ${factorUnit}` : null;

  return (
    <div ref={ref} className="relative inline-block" style={{ opacity: disabled ? 0.5 : 1 }}>
      <button
        type="button"
        onClick={toggle}
        disabled={disabled}
        className="flex items-center gap-2 text-left bg-transparent border-none p-0 cursor-pointer"
      >
        {currentFactor == null ? (
          <span className="text-[11.5px] font-semibold text-[#916AAC] border border-dashed border-[#916AAC]/50 rounded px-2 py-0.5 bg-[#916AAC]/5 hover:bg-[#916AAC]/10 transition-colors whitespace-nowrap">
            + Select factor
          </span>
        ) : (
          <div className="flex items-center gap-2">
            <span className="text-[12px] font-semibold text-[#6B4F8A] border-b border-dashed border-[#6B4F8A]/40 leading-tight">
              {displayFactor}
            </span>
            {source && <SourceBadge source={source} />}
          </div>
        )}
      </button>

      {open && (
        <div
          className="absolute z-[9999] top-full right-0 mt-1 bg-white border border-gray-200 rounded-lg shadow-xl"
          style={{ width: 320, boxShadow: '0 10px 40px rgba(0,0,0,0.15), 0 2px 8px rgba(0,0,0,0.08)' }}
        >
          <div className="flex border-b border-gray-100 text-[11.5px] font-semibold bg-gray-50">
            <button
              onClick={openProductTab}
              className={`flex-1 px-3 py-2 ${
                tab === 'product'
                  ? 'text-[#6B4F8A] border-b-2 border-[#916AAC] bg-white'
                  : 'text-gray-500'
              }`}
            >
              EPD Product
            </button>
            <button
              onClick={() => setTab('custom')}
              className={`flex-1 px-3 py-2 ${
                tab === 'custom'
                  ? 'text-[#6B4F8A] border-b-2 border-[#916AAC] bg-white'
                  : 'text-gray-500'
              }`}
            >
              Custom Factor
            </button>
          </div>

          {tab === 'product' && (
            <div className="max-h-[320px] overflow-y-auto p-2">
              {loading && (
                <div className="text-[11.5px] text-gray-400 text-center py-6">Loading marketplace products…</div>
              )}
              {!loading && lookup && !lookup.mapped && (
                <div className="text-[11px] text-gray-400 text-center py-6 px-2">
                  No marketplace category mapped for this material yet.
                </div>
              )}
              {!loading && lookup?.mapped && lookup.products.length === 0 && (
                <div className="text-[11px] text-gray-400 text-center py-6 px-2">
                  No products found in {lookup.marketplace_category}.
                </div>
              )}
              {!loading && lookup?.suggestion && (
                <button
                  onClick={() => handleSelectProduct(lookup.suggestion!)}
                  className="w-full text-left mb-2 p-2.5 rounded-lg border-2 border-[#26E0A3] bg-[#26E0A3]/8 hover:bg-[#26E0A3]/15 transition-colors"
                >
                  <div className="text-[10px] font-semibold text-[#0a8060] uppercase tracking-wide mb-1">
                    Suggested match — click to apply
                  </div>
                  <ProductRow p={lookup.suggestion} />
                </button>
              )}
              {!loading && lookup?.products.map((p) => (
                <button
                  key={p.id}
                  onClick={() => handleSelectProduct(p)}
                  disabled={p.carbon_factor == null}
                  className="w-full text-left mb-1 p-2.5 rounded-lg hover:bg-gray-50 border border-gray-100 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  <ProductRow p={p} />
                </button>
              ))}
            </div>
          )}

          {tab === 'custom' && (
            <div className="p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-gray-500 font-semibold mb-1.5">
                Custom emission factor
              </div>
              <div className="flex items-center gap-1.5 mb-2.5">
                <input
                  type="number"
                  min="0"
                  step="0.001"
                  value={customVal}
                  onChange={(e) => setCustomVal(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') submitCustom();
                    if (e.key === 'Escape') setOpen(false);
                  }}
                  placeholder="0.000"
                  className="flex-1 text-[14px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#916AAC]"
                  autoFocus
                />
                <span className="text-[11px] text-gray-500 whitespace-nowrap">{factorUnit}</span>
              </div>
              <input
                type="text"
                value={noteVal}
                onChange={(e) => setNoteVal(e.target.value)}
                placeholder="Source / note (optional)"
                className="w-full text-[11.5px] px-2 py-1.5 border border-gray-200 rounded focus:outline-none focus:border-[#916AAC] mb-2.5"
              />
              <div className="bg-[#FEF3C7] border border-[#F59E0B]/30 rounded px-2 py-1.5 mb-2.5 text-[10.5px] text-[#92400E] leading-snug">
                <strong>Not verified.</strong> Upload an EPD PDF later to mark this factor as verified.
              </div>
              <button
                onClick={submitCustom}
                disabled={!customVal || isNaN(parseFloat(customVal))}
                className="w-full px-3 py-1.5 bg-[#916AAC] hover:bg-[#7d5594] disabled:bg-gray-300 disabled:cursor-not-allowed text-white text-[12px] font-semibold rounded"
              >
                Use this factor
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
