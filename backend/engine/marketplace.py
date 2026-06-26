"""
Marketplace — Strapi product catalogue integration.

Talks directly to the Strapi GraphQL endpoint (the same one the sibling SD+ casa
app's Node backend proxies through `/v2/marketplace/*`), using the same
`getProducts(...)` custom resolver shape. No fuzzy matching happens upstream —
Strapi only filters by exact category name — so suggestion scoring happens here.

MARKETPLACE_CATEGORY_MAP was built from a live `categories` query against
Strapi (22 categories confirmed) cross-referenced with which of our 33
taxonomy slugs have a real product category to match against. Slugs with no
sensible catalogue match (waterproofing, cladding, mep_electrical,
mep_plumbing, mep_fire, site_*, etc.) are intentionally absent — those rows
keep today's manual-only behaviour.
"""

import os
import re
import time
import logging
import requests

logger = logging.getLogger(__name__)

STRAPI_URL = os.getenv("STRAPI_URL", "https://product-catalogue.sdplus.io/graphql")
STRAPI_TOKEN = os.getenv("STRAPI_TOKEN", "")

# ── BOQ taxonomy slug -> (Strapi category name, Strapi subcategory name | None) ──
MARKETPLACE_CATEGORY_MAP: dict[str, tuple[str, str | None]] = {
    "concrete_structural":    ("Cement", "RMC"),
    "concrete_foundations":   ("Cement", "PCC"),
    "rebar":                  ("Steel", "Rebar"),
    "structural_steel":       ("Steel", None),
    "formwork":                ("Wall Finishes and Boards", "Conventional Shuttering"),

    "masonry_brick":          ("Wall Blocks", None),
    "masonry_block_aac":      ("Wall Blocks", None),
    "masonry_block_concrete": ("Wall Blocks", None),
    "masonry_block_flyash":   ("Wall Blocks", None),
    "plaster_cement":         ("Cement", "Plastering"),

    "flooring_vitrified":     ("Flooring", None),
    "flooring_ceramic":       ("Flooring", None),
    "flooring_granite":       ("Flooring", None),
    "flooring_marble":        ("Flooring", None),
    "flooring_timber":        ("Flooring", None),
    "paint_interior":         ("Paints", "Interior Paint"),
    "paint_exterior":         ("Paints", "Exterior Paint"),

    "glazing_window":         ("Glazing", "Windows"),
    "glazing_facade":         ("Glazing", "Facade Glazing"),
    "roofing":                ("Roof Solutions", "Cool Roof"),

    "mep_hvac":                ("HVAC", None),
}

_TTL_SECONDS = 3600
_cache: dict[tuple[str, str | None], tuple[float, list[dict]]] = {}


def is_mapped(category_slug: str) -> bool:
    return category_slug in MARKETPLACE_CATEGORY_MAP


def get_marketplace_category(category_slug: str) -> tuple[str, str | None] | None:
    return MARKETPLACE_CATEGORY_MAP.get(category_slug)


# ── Strapi GraphQL client ─────────────────────────────────────────────────────

def _build_get_products_query(category: str, subcategory: str | None) -> str:
    args = ['page:1', 'pagesize:50', f'categoryQuery:"{category}"']
    if subcategory:
        args.append(f'subCategoryQuery:"{subcategory}"')
    args.append('identifiers:""')
    args_str = ", ".join(args)
    return f"""query Q {{
  getProducts({args_str}) {{
    totalproducts
    products {{
      id
      catalog_sku_id
      sku_name
      price
      brand {{ id name }}
      category {{ id name }}
      subcategory {{ id name }}
      environmental_impact_climate_health
    }}
  }}
}}"""


def fetch_products(category: str, subcategory: str | None) -> list[dict]:
    """Fetch raw products for a Strapi category (+ optional subcategory). Returns
    [] on any failure — never raises — so the route can degrade gracefully."""
    if not STRAPI_TOKEN:
        logger.warning("Marketplace: STRAPI_TOKEN not configured, skipping fetch")
        return []
    try:
        query = _build_get_products_query(category, subcategory)
        resp = requests.post(
            STRAPI_URL,
            json={"query": query},
            headers={"Authorization": f"Bearer {STRAPI_TOKEN}"},
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        if "errors" in payload:
            logger.error(f"Marketplace: Strapi returned errors: {payload['errors']}")
            return []
        return payload.get("data", {}).get("getProducts", {}).get("products", []) or []
    except Exception as e:
        logger.error(f"Marketplace: fetch_products failed for {category}/{subcategory}: {e}")
        return []


def fetch_products_cached(category: str, subcategory: str | None) -> list[dict]:
    key = (category, subcategory)
    now = time.time()
    cached = _cache.get(key)
    if cached and (now - cached[0]) < _TTL_SECONDS:
        return cached[1]
    products = fetch_products(category, subcategory)
    if products:
        _cache[key] = (now, products)
    return products


# ── Product normalisation ─────────────────────────────────────────────────────

# Ported from SD+ casa's MaterialFactorPicker.jsx EC_KEYS parser.
_EC_KEYS: list[tuple[str, str]] = [
    ("Embodied carbon (kg CO2-eq/tonne)**", "kgCO2e/t"),
    ("Embodied carbon (kg CO2-eq/tonne)", "kgCO2e/t"),
    ("Embodied carbon generic (kg CO2-eq/tonne)**", "kgCO2e/t"),
    ("Embodied carbon generic (kg CO2-eq/tonne)", "kgCO2e/t"),
    ("Embodied carbon (kg CO2-eq/m2)", "kgCO2e/m²"),
    ("Embodied carbon (kg CO2-eq/kg)", "kgCO2e/kg"),
    ("Embodied carbon (kg CO2-eq/L)", "kgCO2e/L"),
]


def extract_embodied_carbon(product: dict) -> dict | None:
    import json
    raw = product.get("environmental_impact_climate_health")
    if not raw:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return None
    if not isinstance(raw, dict):
        return None
    for key, unit in _EC_KEYS:
        val = raw.get(key)
        if val in (None, ""):
            continue
        try:
            return {"value": float(str(val).replace(",", "")), "unit": unit}
        except (ValueError, TypeError):
            continue
    return None


def parse_price(raw) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.upper() == "NA":
        return None
    s = s.replace(",", "").replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def normalize_product(raw: dict) -> dict:
    ec = extract_embodied_carbon(raw)
    brand = (raw.get("brand") or {}).get("name")
    category = (raw.get("category") or {}).get("name")
    subcategory = (raw.get("subcategory") or {}).get("name")
    return {
        "id": raw.get("id"),
        "catalog_sku_id": raw.get("catalog_sku_id"),
        "sku_name": raw.get("sku_name"),
        "brand": brand,
        "price": parse_price(raw.get("price")),
        "category": category,
        "subcategory": subcategory,
        "carbon_factor": ec["value"] if ec else None,
        "carbon_unit": ec["unit"] if ec else None,
    }


# ── Suggestion scoring ─────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def suggest_best_match(products: list[dict], material: str, grade: str | None) -> dict | None:
    """Token-overlap scoring between (material, grade) and (sku_name, brand).
    Returns the top scorer only if it clears a confidence floor, else None —
    never forces a suggestion the user didn't earn a reasonable signal for."""
    candidates = [p for p in products if p.get("carbon_factor") is not None]
    if not candidates:
        return None

    text = f"{material or ''} {grade or ''}".lower()
    tokens = set(_TOKEN_RE.findall(text))
    if not tokens:
        return None

    best, best_score = None, 0
    for p in candidates:
        haystack = f"{p.get('sku_name') or ''} {p.get('brand') or ''}".lower()
        hay_tokens = set(_TOKEN_RE.findall(haystack))
        score = len(tokens & hay_tokens)
        if grade and grade.lower() in haystack:
            score += 3
        if score > best_score:
            best_score, best = score, p

    return best if best_score >= 1 else None
