// Thin client for the backend's /api/marketplace/products endpoint, which
// proxies the Strapi product catalogue (price + embodied carbon per SKU).

const API = 'http://127.0.0.1:5000';

export interface MarketplaceProduct {
  id: string;
  catalog_sku_id: string | null;
  sku_name: string | null;
  brand: string | null;
  price: number | null;
  category: string | null;
  subcategory: string | null;
  carbon_factor: number | null;
  carbon_unit: string | null;
}

export interface MarketplaceLookup {
  mapped: boolean;
  marketplace_category: string | null;
  marketplace_subcategory: string | null;
  products: MarketplaceProduct[];
  suggestion: MarketplaceProduct | null;
}

const EMPTY_LOOKUP: MarketplaceLookup = {
  mapped: false,
  marketplace_category: null,
  marketplace_subcategory: null,
  products: [],
  suggestion: null,
};

export async function fetchMarketplaceProducts(
  category: string,
  material: string,
  grade?: string | null
): Promise<MarketplaceLookup> {
  try {
    const params = new URLSearchParams({ category, material: material || '' });
    if (grade) params.set('grade', grade);
    const res = await fetch(`${API}/api/marketplace/products?${params.toString()}`);
    if (!res.ok) return EMPTY_LOOKUP;
    return await res.json();
  } catch {
    return EMPTY_LOOKUP;
  }
}
