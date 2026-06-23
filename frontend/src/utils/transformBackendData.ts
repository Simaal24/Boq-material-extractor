import type { ConsolidatedRow } from '../data/sampleBoqMapping';
import { MATERIAL_GROUPS } from '../data/materialTaxonomy';

const CATEGORY_MAP: Record<string, { groupCode: string; categoryCode: string }> = {
  STRUCTURE_CONCRETE: { groupCode: 'CIVIL', categoryCode: 'CIVIL_CONCRETE' },
  REINFORCEMENT_STEEL: { groupCode: 'CIVIL', categoryCode: 'CIVIL_STEEL' },
  STEEL_WORKS: { groupCode: 'CIVIL', categoryCode: 'CIVIL_STEEL' },
  MASONRY_WALL: { groupCode: 'MASONRY', categoryCode: 'MASONRY_WALL' },
  PLASTERING_WORK: { groupCode: 'MASONRY', categoryCode: 'PLASTERING' },
  FLOORING_TILE: { groupCode: 'FINISHES', categoryCode: 'FLOORING' },
  PAINTING_FINISHING: { groupCode: 'FINISHES', categoryCode: 'PAINTS' },
  WATERPROOFING_MEMBRANE: { groupCode: 'FINISHES', categoryCode: 'PAINTS' },
  JOINERY_DOORS: { groupCode: 'ENVELOPE', categoryCode: 'DOORS_WINDOWS' },
  GLAZING: { groupCode: 'ENVELOPE', categoryCode: 'GLAZING' },
  MEP_ELECTRICAL: { groupCode: 'MEP', categoryCode: 'ELECTRICAL' },
  MEP_PLUMBING: { groupCode: 'MEP', categoryCode: 'PLUMBING' },
  EXCAVATION_EARTHWORK: { groupCode: 'EXTERNAL', categoryCode: 'PAVING' },
};

function findGroupInfo(groupCode: string) {
  const g = MATERIAL_GROUPS.find((m) => m.code === groupCode);
  return g ? { name: g.name, accent: g.accent } : { name: 'Other', accent: '#9CA3AF' };
}

function findCategoryName(groupCode: string, categoryCode: string) {
  const g = MATERIAL_GROUPS.find((m) => m.code === groupCode);
  const c = g?.categories.find((cat) => cat.code === categoryCode);
  return c?.name || 'General';
}

function detectGrade(item: any): string | null {
  const grade = item.Grade || item.extracted_grade || '';
  if (!grade) return null;
  const match = grade.match(/M\s*(\d+)/i);
  return match ? `M${match[1]}` : grade;
}

function getDefaultFactor(groupCode: string, categoryCode: string, grade: string | null): number {
  const g = MATERIAL_GROUPS.find((m) => m.code === groupCode);
  const c = g?.categories.find((cat) => cat.code === categoryCode);
  if (c && grade) {
    const mat = c.materials.find((m) => m.grade === grade);
    if (mat?.factor) return mat.factor;
  }
  if (c?.materials.length) {
    const withFactor = c.materials.find((m) => m.factor != null);
    if (withFactor?.factor) return withFactor.factor;
  }
  return 100;
}

export interface BackendItem {
  id: string;
  Category: string;
  Material: string;
  Grade: string;
  Specifications: string;
  Unit: string;
  Quantity: number | string;
  originalRow: string;
  worksheetName?: string;
  carbon?: number;
  carbon_breakdown?: Record<string, number>;
  carbon_metadata?: Record<string, any>;
}

export function transformToConsolidatedRows(items: BackendItem[]): ConsolidatedRow[] {
  const grouped = new Map<string, {
    items: BackendItem[];
    groupCode: string;
    categoryCode: string;
    grade: string | null;
    material: string;
  }>();

  items.forEach((item) => {
    const category = item.Category || 'OTHERS';
    const mapping = CATEGORY_MAP[category] || { groupCode: 'EXTERNAL', categoryCode: 'PAVING' };
    const grade = detectGrade(item);
    const key = `${mapping.groupCode}_${mapping.categoryCode}_${item.Material || category}_${grade || ''}`;

    if (!grouped.has(key)) {
      grouped.set(key, {
        items: [],
        groupCode: mapping.groupCode,
        categoryCode: mapping.categoryCode,
        grade,
        material: item.Material || category,
      });
    }
    grouped.get(key)!.items.push(item);
  });

  const rows: ConsolidatedRow[] = [];
  let idx = 0;

  grouped.forEach((group) => {
    const { groupCode, categoryCode, grade, material } = group;
    const groupInfo = findGroupInfo(groupCode);
    const categoryName = findCategoryName(groupCode, categoryCode);

    const totalQty = group.items.reduce((s, item) => {
      const q = typeof item.Quantity === 'number' ? item.Quantity : parseFloat(String(item.Quantity)) || 0;
      return s + q;
    }, 0);

    if (totalQty <= 0) return;

    const totalCarbon = group.items.reduce((s, item) => s + (item.carbon || 0), 0);
    const carbonFactor = totalCarbon > 0 && totalQty > 0
      ? Math.round((totalCarbon / totalQty) * 10) / 10
      : getDefaultFactor(groupCode, categoryCode, grade);

    const unit = group.items[0]?.Unit || 'nos';

    const children = group.items.map((item) => ({
      description: item.originalRow || item.Material || 'Line item',
      qty: typeof item.Quantity === 'number' ? item.Quantity : parseFloat(String(item.Quantity)) || 0,
      unit: item.Unit || unit,
      section: item.worksheetName || 'General',
    }));

    rows.push({
      id: `boq_${idx++}`,
      sdGroup: groupInfo.name,
      sdGroupAccent: groupInfo.accent,
      sdCategory: categoryName,
      mappedMaterial: material,
      grade,
      unit,
      totalQty: Math.round(totalQty * 100) / 100,
      marketplaceCategory: null,
      productMatch: null,
      productBrand: null,
      carbonFactor,
      carbonUnit: `kgCO2e/${unit}`,
      factorSource: totalCarbon > 0 ? 'EDGE' : 'Default',
      confidence: totalCarbon > 0 ? 'high' : 'medium',
      children,
    });
  });

  return rows.sort((a, b) => {
    const order = ['Civil Works', 'Masonry & Plaster', 'Finishes', 'Envelope', 'MEP Services', 'External Works', 'Other'];
    return order.indexOf(a.sdGroup) - order.indexOf(b.sdGroup);
  });
}

export function buildSummaryFromRows(rows: ConsolidatedRow[], fileName: string) {
  const totalTco2e = rows.reduce((s, r) => s + (r.totalQty * r.carbonFactor) / 1000, 0);
  const totalChildren = rows.reduce((s, r) => s + r.children.length, 0);
  const highConf = rows.filter((r) => r.confidence === 'high').length;
  const medConf = rows.filter((r) => r.confidence === 'medium').length;

  return {
    totalLineItems: totalChildren,
    mappedLineItems: totalChildren,
    consolidatedRows: rows.length,
    highConfidence: highConf,
    mediumConfidence: medConf,
    unmapped: 0,
    epdVerified: highConf,
    totalEmbodiedTco2e: Math.round(totalTco2e * 10) / 10,
    perSqmKgCO2e: 0,
    builtUpArea: 50000,
    projectName: fileName.replace(/\.[^.]+$/, ''),
    boqLineItems: totalChildren,
  };
}
