import React, { useState, useEffect } from 'react';
import axios from 'axios';

interface CoefficientEditorProps {
  category: string;
  coefficients: any;
  onSave: (coefficients: any) => void;
  onCancel: () => void;
  dynamicCoeffSummary?: any;
}

// ============================================================================
// REUSABLE UI COMPONENTS
// ============================================================================

interface InputFieldProps {
  label: string;
  value: number | string;
  onChange: (value: any) => void;
  type?: 'number' | 'text';
  step?: string;
  min?: number;
  max?: number;
  unit?: string;
  disabled?: boolean;
  placeholder?: string;
  helpText?: string;
}

const InputField: React.FC<InputFieldProps> = ({
  label,
  value,
  onChange,
  type = 'number',
  step = '0.01',
  min,
  max,
  unit,
  disabled = false,
  placeholder,
  helpText
}) => {
  return (
    <div className="grid grid-cols-3 gap-4 items-center">
      <label className="text-sm font-medium text-gray-700">
        {label} {unit && <span className="text-gray-500">({unit})</span>}
      </label>
      <input
        type={type}
        value={value}
        onChange={(e) => onChange(type === 'number' ? parseFloat(e.target.value) || 0 : e.target.value)}
        className={`text-sm p-2 border rounded-md ${disabled ? 'bg-gray-100 cursor-not-allowed' : ''}`}
        step={step}
        min={min}
        max={max}
        disabled={disabled}
        placeholder={placeholder}
        onFocus={(e) => e.target.select()}
      />
      {helpText ? (
        <span className="text-xs text-gray-500">{helpText}</span>
      ) : (
        <div></div>
      )}
    </div>
  );
};

interface SelectFieldProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: { value: string; label: string }[];
  helpText?: string;
}

const SelectField: React.FC<SelectFieldProps> = ({ label, value, onChange, options, helpText }) => {
  return (
    <div className="grid grid-cols-3 gap-4 items-center">
      <label className="text-sm font-medium text-gray-700">{label}</label>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="text-sm p-2 border rounded-md"
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
      {helpText && <span className="text-xs text-gray-500">{helpText}</span>}
    </div>
  );
};

// ============================================================================
// DYNAMIC MATERIALS SECTION (Individual Items - NO Aggregation)
// ============================================================================

interface DynamicMaterialsProps {
  category: string;
  dynamicMaterials: any;
  dynamicCoeffValues: any;
  setDynamicCoeffValues: (values: any) => void;
}

const DynamicMaterialsSection: React.FC<DynamicMaterialsProps> = ({
  category,
  dynamicMaterials,
  dynamicCoeffValues,
  setDynamicCoeffValues
}) => {
  if (!dynamicMaterials || !dynamicMaterials.items || dynamicMaterials.items.length === 0) {
    return null;
  }

  // Group items by material_key for better organization
  const groupedItems: { [key: string]: any[] } = {};
  dynamicMaterials.items.forEach((item: any) => {
    if (!groupedItems[item.material_key]) {
      groupedItems[item.material_key] = [];
    }
    groupedItems[item.material_key].push(item);
  });

  const handleBulkApply = (materialKey: string, emissionFactor: number) => {
    const newValues = { ...dynamicCoeffValues };
    dynamicMaterials.items.forEach((item: any) => {
      if (item.material_key === materialKey) {
        newValues[item.item_id] = emissionFactor;
      }
    });
    setDynamicCoeffValues(newValues);
  };

  return (
    <div className="mb-8 p-6 bg-amber-50 border-2 border-amber-300 rounded-lg">
      <div className="flex items-start mb-4">
        <svg className="w-6 h-6 text-amber-600 mr-2 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"></path>
        </svg>
        <div>
          <h4 className="text-lg font-bold text-amber-900">User-Defined Materials</h4>
          <p className="text-sm text-amber-700 mt-1">
            The following materials were found in your BOQ but don't have predefined coefficients.
            Each item is listed individually with its specific quantity.
          </p>
          <p className="text-xs text-amber-600 mt-2 font-semibold">
            {dynamicMaterials.items_needing_input} of {dynamicMaterials.total_items} items need emission factors
          </p>
        </div>
      </div>

      <div className="space-y-6">
        {Object.entries(groupedItems).map(([materialKey, items]) => {
          const firstItem = items[0];
          const groupInfo = dynamicMaterials.grouped_by_material[materialKey];

          return (
            <div key={materialKey} className="bg-white border-2 border-amber-200 rounded-lg p-4">
              {/* Material Group Header */}
              <div className="flex justify-between items-start mb-4 pb-3 border-b border-amber-200">
                <div>
                  <h5 className="font-bold text-gray-900 text-lg">{firstItem.material}</h5>
                  <p className="text-sm text-gray-600 mt-1">
                    {items.length} item{items.length > 1 ? 's' : ''} • Total: {groupInfo.total_quantity.toFixed(2)} {firstItem.unit}
                  </p>
                </div>
                {groupInfo.has_default && (
                  <span className="bg-green-100 text-green-800 text-xs px-2 py-1 rounded font-semibold">
                    ✓ Defined
                  </span>
                )}
              </div>

              {/* Bulk Apply Section */}
              {items.length > 1 && (
                <div className="mb-4 p-3 bg-blue-50 border border-blue-200 rounded">
                  <div className="flex items-center gap-3">
                    <label className="text-sm font-semibold text-blue-900 whitespace-nowrap">
                      Apply to all {items.length} items:
                    </label>
                    <input
                      type="number"
                      placeholder={`Emission Factor (${firstItem.emission_factor_unit})`}
                      className="text-sm p-2 border border-blue-300 rounded flex-1"
                      step="0.01"
                      min="0"
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          const value = parseFloat((e.target as HTMLInputElement).value);
                          if (!isNaN(value) && value >= 0) {
                            handleBulkApply(materialKey, value);
                          }
                        }
                      }}
                    />
                    <button
                      onClick={(e) => {
                        const input = e.currentTarget.previousElementSibling as HTMLInputElement;
                        const value = parseFloat(input.value);
                        if (!isNaN(value) && value >= 0) {
                          handleBulkApply(materialKey, value);
                        }
                      }}
                      className="bg-blue-600 text-white px-4 py-2 rounded text-sm font-semibold hover:bg-blue-700 transition"
                    >
                      Apply
                    </button>
                  </div>
                </div>
              )}

              {/* Individual Items */}
              <div className="space-y-3">
                {items.map((item: any) => {
                  const emissionFactor = dynamicCoeffValues[item.item_id] || 0;
                  const estimatedCarbon = item.quantity * emissionFactor;

                  return (
                    <div key={item.item_id} className="p-3 bg-gray-50 border border-gray-200 rounded">
                      <div className="grid grid-cols-12 gap-3 items-center">
                        {/* Item Details */}
                        <div className="col-span-5">
                          <div className="text-sm font-medium text-gray-900">
                            {item.quantity.toFixed(2)} {item.unit}
                          </div>
                          {item.specification && (
                            <div className="text-xs text-gray-600 mt-1">
                              Spec: {item.specification}
                            </div>
                          )}
                          {item.grade && (
                            <div className="text-xs text-gray-600">
                              Grade: {item.grade}
                            </div>
                          )}
                        </div>

                        {/* Emission Factor Input */}
                        <div className="col-span-4">
                          <label className="text-xs text-gray-600 block mb-1">
                            Emission Factor ({item.emission_factor_unit})
                          </label>
                          <input
                            type="number"
                            value={emissionFactor || ''}
                            onChange={(e) => {
                              setDynamicCoeffValues((prev: any) => ({
                                ...prev,
                                [item.item_id]: parseFloat(e.target.value) || 0
                              }));
                            }}
                            placeholder="0.00"
                            className="w-full text-sm p-2 border border-gray-300 rounded"
                            step="0.01"
                            min="0"
                          />
                        </div>

                        {/* Calculated Carbon */}
                        <div className="col-span-3">
                          {emissionFactor > 0 ? (
                            <div className="text-right">
                              <div className="text-xs text-gray-600">Estimated Carbon:</div>
                              <div className="text-sm font-bold text-rose-600">
                                {estimatedCarbon.toFixed(2)} kg CO₂e
                              </div>
                              <div className="text-xs text-gray-500">
                                ({(estimatedCarbon / 1000).toFixed(3)} tons)
                              </div>
                            </div>
                          ) : (
                            <div className="text-xs text-gray-400 text-right">
                              Enter emission factor
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Calculation Formula */}
              <div className="mt-3 text-xs text-gray-500 bg-gray-50 p-2 rounded border border-gray-200">
                <strong>Formula:</strong> Carbon (kg CO₂e) = Quantity ({firstItem.unit}) × Emission Factor ({firstItem.emission_factor_unit})
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-4 text-sm text-amber-700 bg-amber-100 p-3 rounded">
        <strong>Note:</strong> Click "Save & Recalculate" to update the carbon calculations with your emission factors.
      </div>
    </div>
  );
};

// ============================================================================
// CONCRETE EDITOR
// ============================================================================

interface ConcreteEditorProps {
  coefficients: any;
  onUpdate: (coefficients: any) => void;
}

const ConcreteEditor: React.FC<ConcreteEditorProps> = ({ coefficients, onUpdate }) => {
  if (!coefficients.Concrete) return null;

  const handleCementitiousTotalChange = (grade: string, newTotal: number) => {
    const newCoeffs = JSON.parse(JSON.stringify(coefficients));
    const gradeData = newCoeffs.Concrete[grade];

    gradeData.cementitious_total = newTotal;

    const replacementPct = gradeData.replacement_percentage || 0;
    const replacementType = gradeData.replacement_type || 'fly_ash';

    const replacementQty = newTotal * (replacementPct / 100.0);
    const cementQty = newTotal - replacementQty;

    gradeData.cement.value = cementQty;

    if (replacementType === 'fly_ash') {
      gradeData.fly_ash.value = replacementQty;
      gradeData.ggbs.value = 0;
    } else if (replacementType === 'ggbs') {
      gradeData.ggbs.value = replacementQty;
      gradeData.fly_ash.value = 0;
    } else {
      gradeData.cement.value = newTotal;
      gradeData.fly_ash.value = 0;
      gradeData.ggbs.value = 0;
    }

    onUpdate(newCoeffs);
  };

  const handleReplacementTypeChange = (grade: string, replacementType: string) => {
    const newCoeffs = JSON.parse(JSON.stringify(coefficients));
    const gradeData = newCoeffs.Concrete[grade];

    gradeData.replacement_type = replacementType;

    const cementitousTotal = gradeData.cementitious_total || 0;
    const replacementPct = gradeData.replacement_percentage || 0;

    const replacementQty = cementitousTotal * (replacementPct / 100.0);
    const cementQty = cementitousTotal - replacementQty;

    if (replacementType === 'none') {
      gradeData.cement.value = cementitousTotal;
      gradeData.fly_ash.value = 0;
      gradeData.ggbs.value = 0;
    } else if (replacementType === 'fly_ash') {
      gradeData.cement.value = cementQty;
      gradeData.fly_ash.value = replacementQty;
      gradeData.ggbs.value = 0;
    } else if (replacementType === 'ggbs') {
      gradeData.cement.value = cementQty;
      gradeData.fly_ash.value = 0;
      gradeData.ggbs.value = replacementQty;
    }

    onUpdate(newCoeffs);
  };

  const handleReplacementPercentageChange = (grade: string, percentage: number) => {
    const newCoeffs = JSON.parse(JSON.stringify(coefficients));
    const gradeData = newCoeffs.Concrete[grade];

    gradeData.replacement_percentage = percentage;

    const cementitousTotal = gradeData.cementitious_total || 0;
    const replacementType = gradeData.replacement_type || 'fly_ash';

    const replacementQty = cementitousTotal * (percentage / 100.0);
    const cementQty = cementitousTotal - replacementQty;

    if (replacementType === 'none') {
      gradeData.cement.value = cementitousTotal;
      gradeData.fly_ash.value = 0;
      gradeData.ggbs.value = 0;
    } else if (replacementType === 'fly_ash') {
      gradeData.cement.value = cementQty;
      gradeData.fly_ash.value = replacementQty;
      gradeData.ggbs.value = 0;
    } else if (replacementType === 'ggbs') {
      gradeData.cement.value = cementQty;
      gradeData.fly_ash.value = 0;
      gradeData.ggbs.value = replacementQty;
    }

    onUpdate(newCoeffs);
  };

  const handleComponentChange = (grade: string, component: string, field: string, value: any) => {
    const newCoeffs = JSON.parse(JSON.stringify(coefficients));
    const gradeData = newCoeffs.Concrete[grade];

    if (field === 'value') {
      gradeData[component].value = parseFloat(value) || 0;
    } else if (field === 'emissionFactor') {
      gradeData[component].emissionFactor = parseFloat(value) || 0;
    } else if (field === 'source') {
      gradeData[component].source = value;
    }

    onUpdate(newCoeffs);
  };

  return (
    <div>
      {Object.keys(coefficients.Concrete).map((grade) => {
        const gradeData = coefficients.Concrete[grade];
        const gradeDisplay = grade === 'M25_DEFAULT' ? 'M25 (Default - No Grade Specified)' : grade;

        return (
          <div key={grade} className="mb-8 p-4 bg-gray-50 rounded-lg">
            <h5 className="font-semibold text-gray-800 mb-4 text-lg">Grade: {gradeDisplay}</h5>

            {grade === 'M25_DEFAULT' && (
              <p className="text-xs text-amber-600 mb-3 bg-amber-50 p-2 rounded border border-amber-200">
                ⚠️ This grade is used for concrete items without a specified grade
              </p>
            )}

            {/* Cementitious Material Configuration */}
            <div className="mb-4 p-3 bg-white rounded border border-gray-200">
              <h6 className="text-sm font-semibold text-gray-700 mb-3">Cementitious Material</h6>

              <div className="space-y-3">
                <InputField
                  label="Total Cementitious Material"
                  value={gradeData.cementitious_total ?? 0}
                  onChange={(value) => handleCementitiousTotalChange(grade, value)}
                  unit="kg/cum"
                  helpText="Split between cement and replacement"
                />

                <div className="grid grid-cols-2 gap-4">
                  <SelectField
                    label="Replacement Type"
                    value={gradeData.replacement_type || 'fly_ash'}
                    onChange={(value) => handleReplacementTypeChange(grade, value)}
                    options={[
                      { value: 'none', label: 'No Replacement' },
                      { value: 'fly_ash', label: 'Fly Ash' },
                      { value: 'ggbs', label: 'GGBS' }
                    ]}
                  />
                  <InputField
                    label="Replacement %"
                    value={gradeData.replacement_percentage ?? 20}
                    onChange={(value) => handleReplacementPercentageChange(grade, value)}
                    min={0}
                    max={100}
                    disabled={gradeData.replacement_type === 'none'}
                  />
                </div>
              </div>
            </div>

            {/* Component Details */}
            <div className="grid grid-cols-5 gap-x-4 pb-2 border-b mb-2 text-xs font-semibold text-gray-500">
              <div className="col-span-2">Component</div>
              <div className="text-right">Qty (kg/cum)</div>
              <div className="text-right">Emission Factor</div>
              <div className="text-center">Source</div>
            </div>
            <div className="space-y-2">
              {['cement', 'fly_ash', 'ggbs', 'm_sand', 'aggregate', 'admixture'].map((comp) => {
                const data = gradeData[comp];
                if (!data) return null;

                const isReplacementActive =
                  (comp === 'fly_ash' && gradeData.replacement_type === 'fly_ash' && data.value > 0) ||
                  (comp === 'ggbs' && gradeData.replacement_type === 'ggbs' && data.value > 0);

                const isActive =
                  comp === 'cement' || comp === 'm_sand' || comp === 'aggregate' || comp === 'admixture' || isReplacementActive;

                const isAutoCalculated = comp === 'cement' || comp === 'fly_ash' || comp === 'ggbs';

                return (
                  <div key={comp} className={`grid grid-cols-5 gap-x-4 items-center ${!isActive ? 'opacity-40' : ''}`}>
                    <span className="text-sm text-gray-800 col-span-2 capitalize">{comp.replace('_', ' ')}</span>
                    <input
                      type="number"
                      value={data.value?.toFixed(2) || 0}
                      disabled={isAutoCalculated}
                      onChange={(e) => handleComponentChange(grade, comp, 'value', e.target.value)}
                      className="text-sm p-1 border rounded-md text-right disabled:bg-gray-100 disabled:cursor-not-allowed"
                      title={isAutoCalculated ? 'Auto-calculated from cementitious settings' : 'Editable'}
                      step="0.01"
                    />
                    <input
                      type="number"
                      value={data.emissionFactor || 0}
                      onChange={(e) => handleComponentChange(grade, comp, 'emissionFactor', e.target.value)}
                      className="text-sm p-1 border rounded-md text-right"
                      step="0.001"
                    />
                    <input
                      type="text"
                      value={data.source || ''}
                      onChange={(e) => handleComponentChange(grade, comp, 'source', e.target.value)}
                      className="text-sm p-1 border rounded-md text-center"
                    />
                  </div>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
};

// ============================================================================
// GENERIC CATEGORY EDITOR (for Masonry, Plastering, Flooring, Steel)
// ============================================================================

interface GenericCategoryEditorProps {
  category: string;
  categoryKey: string;
  coefficients: any;
  onUpdate: (coefficients: any) => void;
}

const GenericCategoryEditor: React.FC<GenericCategoryEditorProps> = ({
  category,
  categoryKey,
  coefficients,
  onUpdate
}) => {
  if (!coefficients[categoryKey]) return null;

  const handleUpdate = (path: string[], value: any) => {
    const newCoeffs = JSON.parse(JSON.stringify(coefficients));
    let current = newCoeffs[categoryKey];

    for (let i = 0; i < path.length - 1; i++) {
      current = current[path[i]];
    }

    current[path[path.length - 1]] = value;
    onUpdate(newCoeffs);
  };

  const renderMaterialSection = (materialKey: string, materialData: any) => {
    return (
      <div key={materialKey} className="mb-6 p-4 bg-gray-50 rounded-lg">
        <h5 className="font-semibold text-gray-800 mb-4 text-lg capitalize">
          {materialKey.replace(/_/g, ' ')}
        </h5>

        <div className="space-y-4">
          {Object.entries(materialData).map(([key, data]: [string, any]) => {
            // Skip non-editable fields
            if (key === 'material_data' || key === 'custom_materials') return null;

            // Handle nested objects (density, emissionFactor)
            if (typeof data === 'object' && data !== null && !Array.isArray(data)) {
              return (
                <div key={key} className="space-y-2">
                  {data.value !== undefined && (
                    <InputField
                      label={`${key.replace(/_/g, ' ')} Value`}
                      value={data.value}
                      onChange={(value) => handleUpdate([materialKey, key, 'value'], value)}
                      unit={data.unit}
                      step="0.01"
                    />
                  )}
                  {data.emissionFactor !== undefined && (
                    <InputField
                      label={`${key.replace(/_/g, ' ')} Emission Factor`}
                      value={data.emissionFactor}
                      onChange={(value) => handleUpdate([materialKey, key, 'emissionFactor'], value)}
                      unit={data.unit}
                      step="0.001"
                    />
                  )}
                  {data.source !== undefined && (
                    <InputField
                      label="Source"
                      value={data.source}
                      onChange={(value) => handleUpdate([materialKey, key, 'source'], value)}
                      type="text"
                    />
                  )}
                </div>
              );
            }

            // Handle simple fields
            if (typeof data === 'number') {
              return (
                <InputField
                  key={key}
                  label={key.replace(/_/g, ' ')}
                  value={data}
                  onChange={(value) => handleUpdate([materialKey, key], value)}
                  step={key.includes('thickness') ? '0.01' : '0.001'}
                />
              );
            }

            if (typeof data === 'string') {
              return (
                <InputField
                  key={key}
                  label={key.replace(/_/g, ' ')}
                  value={data}
                  onChange={(value) => handleUpdate([materialKey, key], value)}
                  type="text"
                />
              );
            }

            return null;
          })}
        </div>
      </div>
    );
  };

  return (
    <div>
      {Object.entries(coefficients[categoryKey]).map(([materialKey, materialData]: [string, any]) => {
        if (typeof materialData !== 'object' || materialData === null) return null;
        return renderMaterialSection(materialKey, materialData);
      })}
    </div>
  );
};

// ============================================================================
// MAIN COEFFICIENT EDITOR COMPONENT
// ============================================================================

const CoefficientEditor: React.FC<CoefficientEditorProps> = ({
  category,
  coefficients,
  onSave,
  onCancel,
  dynamicCoeffSummary,
}) => {
  const [localCoeffs, setLocalCoeffs] = useState(coefficients);
  const [dynamicMaterials, setDynamicMaterials] = useState<any>(null);
  const [dynamicCoeffValues, setDynamicCoeffValues] = useState<any>({});
  const [saving, setSaving] = useState(false);

  // Reset local coefficients when props change
  useEffect(() => {
    setLocalCoeffs(coefficients);
  }, [coefficients]);

  // Fetch dynamic materials for this category
  useEffect(() => {
    const fetchDynamicMaterials = async () => {
      if (!category) return;

      try {
        const response = await axios.get(
          `http://127.0.0.1:5000/api/carbon/dynamic-coefficients/${category}`
        );
        console.log('Dynamic materials for', category, response.data);
        setDynamicMaterials(response.data.data);

        // Initialize dynamic coeff values from existing user inputs
        const initialValues: any = {};
        response.data.data.items.forEach((item: any) => {
          initialValues[item.item_id] = item.emission_factor;
        });
        setDynamicCoeffValues(initialValues);
      } catch (error) {
        console.error('Error fetching dynamic materials:', error);
      }
    };

    fetchDynamicMaterials();
  }, [category]);

  const handleSaveDynamicCoefficients = async () => {
    try {
      await axios.post(
        `http://127.0.0.1:5000/api/carbon/dynamic-coefficients/${category}`,
        {
          coefficients: dynamicCoeffValues
        }
      );
      console.log('Dynamic coefficients saved successfully');
    } catch (error) {
      console.error('Error saving dynamic coefficients:', error);
      throw error;
    }
  };

  const handleSaveAll = async () => {
    try {
      setSaving(true);

      // Save dynamic coefficients first (if any)
      if (dynamicMaterials && dynamicMaterials.items && dynamicMaterials.items.length > 0) {
        await handleSaveDynamicCoefficients();
      }

      // Then save regular coefficients
      await onSave(localCoeffs);

      setSaving(false);
    } catch (error) {
      console.error('Error saving coefficients:', error);
      alert('Failed to save coefficients. Please try again.');
      setSaving(false);
    }
  };

  // Map category to appropriate editor
  const renderEditor = () => {
    switch (category) {
      case 'STRUCTURE_CONCRETE':
        return <ConcreteEditor coefficients={localCoeffs} onUpdate={setLocalCoeffs} />;

      case 'MASONRY_WALL':
        return <GenericCategoryEditor category="Masonry" categoryKey="Masonry" coefficients={localCoeffs} onUpdate={setLocalCoeffs} />;

      case 'PLASTERING_WORK':
        return <GenericCategoryEditor category="Plastering" categoryKey="Plastering" coefficients={localCoeffs} onUpdate={setLocalCoeffs} />;

      case 'FLOORING_TILE':
        return <GenericCategoryEditor category="Flooring" categoryKey="Flooring" coefficients={localCoeffs} onUpdate={setLocalCoeffs} />;

      case 'REINFORCEMENT_STEEL':
        return <GenericCategoryEditor category="Steel" categoryKey="Reinforcement_Steel" coefficients={localCoeffs} onUpdate={setLocalCoeffs} />;

      case 'STEEL_WORKS':
        return <GenericCategoryEditor category="Steel Works" categoryKey="Steel_Works" coefficients={localCoeffs} onUpdate={setLocalCoeffs} />;

      default:
        return (
          <div className="text-center text-gray-500 py-8">
            <p>No predefined coefficients for this category yet.</p>
            <p className="text-sm mt-2">User-defined materials will appear above if any are found.</p>
          </div>
        );
    }
  };

  return (
    <div>
      {/* Dynamic Materials Section (Individual Items - NO Aggregation) */}
      <DynamicMaterialsSection
        category={category}
        dynamicMaterials={dynamicMaterials}
        dynamicCoeffValues={dynamicCoeffValues}
        setDynamicCoeffValues={setDynamicCoeffValues}
      />

      {/* Predefined Coefficients Editor */}
      <div className="space-y-6">
        {renderEditor()}
      </div>

      {/* Action Buttons */}
      <div className="mt-8 flex justify-end space-x-4 pt-4 border-t border-gray-200">
        <button
          onClick={onCancel}
          className="bg-white text-gray-700 font-semibold py-2 px-6 rounded-lg border border-gray-300 hover:bg-gray-50 transition"
          disabled={saving}
        >
          Cancel
        </button>
        <button
          onClick={handleSaveAll}
          className="bg-rose-500 text-white font-semibold py-2 px-6 rounded-lg hover:bg-rose-600 transition shadow-sm disabled:opacity-50 disabled:cursor-not-allowed"
          disabled={saving}
        >
          {saving ? 'Saving...' : 'Save & Recalculate'}
        </button>
      </div>
    </div>
  );
};

export default CoefficientEditor;
