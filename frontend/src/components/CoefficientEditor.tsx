import React, { useState, useEffect } from 'react';

interface CoefficientEditorProps {
  category: string;
  coefficients: any;
  onSave: (coefficients: any) => void;
  onCancel: () => void;
}

const CoefficientEditor: React.FC<CoefficientEditorProps> = ({
  category,
  coefficients,
  onSave,
  onCancel,
}) => {
  const [localCoeffs, setLocalCoeffs] = useState(coefficients);

  // Reset local coefficients when props change
  useEffect(() => {
    setLocalCoeffs(coefficients);
  }, [coefficients]);

  /**
   * Handle changes to cementitious total quantity
   * Automatically recalculates cement/replacement split
   */
  const handleCementitiousTotalChange = (grade: string, newTotal: number) => {
    setLocalCoeffs((prev: any) => {
      const newCoeffs = JSON.parse(JSON.stringify(prev));
      const gradeData = newCoeffs.Concrete[grade];

      gradeData.cementitious_total = newTotal;

      // Recalculate split based on existing replacement settings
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
        // No replacement
        gradeData.cement.value = newTotal;
        gradeData.fly_ash.value = 0;
        gradeData.ggbs.value = 0;
      }

      return newCoeffs;
    });
  };

  /**
   * Handle replacement type change
   * Auto-updates quantities based on percentage
   */
  const handleReplacementTypeChange = (grade: string, replacementType: string) => {
    setLocalCoeffs((prev: any) => {
      const newCoeffs = JSON.parse(JSON.stringify(prev));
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

      return newCoeffs;
    });
  };

  /**
   * Handle replacement percentage change
   * Auto-updates quantities based on type
   */
  const handleReplacementPercentageChange = (grade: string, percentage: number) => {
    setLocalCoeffs((prev: any) => {
      const newCoeffs = JSON.parse(JSON.stringify(prev));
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

      return newCoeffs;
    });
  };

  /**
   * Handle component value changes (sand, aggregate, admixture, emission factors)
   */
  const handleComponentChange = (
    grade: string,
    component: string,
    field: 'value' | 'emissionFactor' | 'source',
    newValue: any
  ) => {
    setLocalCoeffs((prev: any) => {
      const newCoeffs = JSON.parse(JSON.stringify(prev));

      if (category === 'STRUCTURE_CONCRETE') {
        const gradeData = newCoeffs.Concrete[grade];

        if (field === 'value') {
          gradeData[component].value = parseFloat(newValue) || 0;
        } else if (field === 'emissionFactor') {
          gradeData[component].emissionFactor = parseFloat(newValue) || 0;
        } else if (field === 'source') {
          gradeData[component].source = newValue;
        }
      }

      return newCoeffs;
    });
  };

  return (
    <div>
      <div className="space-y-6">
        {category === 'STRUCTURE_CONCRETE' && localCoeffs.Concrete && (
          <div>
            {Object.keys(localCoeffs.Concrete).map((grade) => {
              const gradeData = localCoeffs.Concrete[grade];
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

                    {/* Total Cementitious - Now Editable */}
                    <div className="mb-3">
                      <label className="text-xs text-gray-600 mb-1 block">
                        Total Cementitious Material (kg/cum)
                      </label>
                      <input
                        type="number"
                        min="0"
                        step="0.1"
                        value={gradeData.cementitious_total ?? 0}
                        onChange={(e) => {
                          const value = e.target.value;
                          const numValue = value === '' ? 0 : parseFloat(value);
                          handleCementitiousTotalChange(grade, isNaN(numValue) ? 0 : numValue);
                        }}
                        className="w-full p-2 border rounded-md text-sm"
                        onFocus={(e) => e.target.select()}
                      />
                      <p className="text-xs text-gray-500 mt-1">
                        Will be split between cement and replacement material
                      </p>
                    </div>

                    {/* Cement Replacement Configuration */}
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <label className="text-xs text-gray-600 mb-1 block">Replacement Type</label>
                        <select
                          value={gradeData.replacement_type || 'fly_ash'}
                          onChange={(e) => handleReplacementTypeChange(grade, e.target.value)}
                          className="w-full p-2 border rounded-md text-sm"
                        >
                          <option value="none">No Replacement</option>
                          <option value="fly_ash">Fly Ash</option>
                          <option value="ggbs">GGBS</option>
                        </select>
                      </div>
                      <div>
                        <label className="text-xs text-gray-600 mb-1 block">
                          Replacement % (of cementitious)
                        </label>
                        <input
                          type="number"
                          min="0"
                          max="100"
                          step="1"
                          value={gradeData.replacement_percentage ?? 20}
                          onChange={(e) => {
                            const value = e.target.value;
                            // Allow empty string for editing, convert to 0 when parsing
                            const numValue = value === '' ? 0 : parseFloat(value);
                            handleReplacementPercentageChange(grade, isNaN(numValue) ? 0 : numValue);
                          }}
                          className="w-full p-2 border rounded-md text-sm"
                          disabled={gradeData.replacement_type === 'none'}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Component Details - All Editable */}
                  <div className="grid grid-cols-5 gap-x-4 pb-2 border-b mb-2">
                    <label className="text-xs font-semibold text-gray-500 col-span-2">Component</label>
                    <label className="text-xs font-semibold text-gray-500 text-right">
                      Qty (kg/cum)
                    </label>
                    <label className="text-xs font-semibold text-gray-500 text-right">
                      Emission Factor
                    </label>
                    <label className="text-xs font-semibold text-gray-500 text-center">Source</label>
                  </div>
                  <div className="space-y-2">
                    {['cement', 'fly_ash', 'ggbs', 'm_sand', 'aggregate', 'admixture'].map((comp) => {
                      const data = gradeData[comp];
                      if (!data) return null;

                      const isReplacementActive =
                        (comp === 'fly_ash' &&
                          gradeData.replacement_type === 'fly_ash' &&
                          data.value > 0) ||
                        (comp === 'ggbs' && gradeData.replacement_type === 'ggbs' && data.value > 0);

                      const isActive =
                        comp === 'cement' ||
                        comp === 'm_sand' ||
                        comp === 'aggregate' ||
                        comp === 'admixture' ||
                        isReplacementActive;

                      const isAutoCalculated = comp === 'cement' || comp === 'fly_ash' || comp === 'ggbs';

                      return (
                        <div
                          key={comp}
                          className={`grid grid-cols-5 gap-x-4 items-center ${
                            !isActive ? 'opacity-40' : ''
                          }`}
                        >
                          <span className="text-sm text-gray-800 col-span-2 capitalize">
                            {comp.replace('_', ' ')}
                          </span>
                          <input
                            type="number"
                            value={data.value?.toFixed(2) || 0}
                            disabled={isAutoCalculated}
                            onChange={(e) => handleComponentChange(grade, comp, 'value', e.target.value)}
                            className="text-sm p-1 border rounded-md text-right disabled:bg-gray-100 disabled:cursor-not-allowed"
                            title={
                              isAutoCalculated ? 'Auto-calculated from cementitious settings' : 'Editable'
                            }
                            step="0.01"
                          />
                          <input
                            type="number"
                            value={data.emissionFactor || 0}
                            onChange={(e) =>
                              handleComponentChange(grade, comp, 'emissionFactor', e.target.value)
                            }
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
        )}

        {category === 'MASONRY_WALL' && localCoeffs.Masonry && (
          <div>
            {Object.entries(localCoeffs.Masonry).map(([blockType, blockData]: [string, any]) => (
              <div key={blockType} className="mb-6 p-4 bg-gray-50 rounded-lg">
                <h5 className="font-semibold text-gray-800 mb-4 text-lg capitalize">
                  {blockType.replace('_', ' ')}
                </h5>

                {/* Editable Parameters */}
                <div className="space-y-4">
                  {/* Density */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Density ({blockData.density?.unit || 'kg/m3'})
                    </label>
                    <input
                      type="number"
                      value={blockData.density?.value || 2200}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Masonry[blockType].density.value = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="10"
                    />
                    <input
                      type="text"
                      value={blockData.density?.source || 'EDGE'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Masonry[blockType].density.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>

                  {/* Emission Factor */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Emission Factor ({blockData.emissionFactor?.unit || 'kg CO₂e/kg'})
                    </label>
                    <input
                      type="number"
                      value={blockData.emissionFactor?.value || 0.16}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Masonry[blockType].emissionFactor.value = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.01"
                    />
                    <input
                      type="text"
                      value={blockData.emissionFactor?.source || 'IFC'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Masonry[blockType].emissionFactor.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>

                  {/* Thickness */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Thickness (m)
                    </label>
                    <input
                      type="number"
                      value={blockData.default_thickness || 0.1}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Masonry[blockType].default_thickness = parseFloat(e.target.value) || 0.1;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.01"
                    />
                    <span className="text-xs text-gray-500">
                      Auto-extracted from specification or uses this default
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {category === 'PLASTERING_WORK' && localCoeffs.Plastering && (
          <div>
            {Object.entries(localCoeffs.Plastering).map(([plasterType, plasterData]: [string, any]) => (
              <div key={plasterType} className="mb-6 p-4 bg-gray-50 rounded-lg">
                <h5 className="font-semibold text-gray-800 mb-4 text-lg capitalize">
                  {plasterType.replace('_', ' ')}
                </h5>

                {/* Editable Parameters */}
                <div className="space-y-4">
                  {/* Cement Emission Factor */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Cement Emission Factor ({plasterData.cement?.unit || 'kg CO₂e/kg'})
                    </label>
                    <input
                      type="number"
                      value={plasterData.cement?.emissionFactor || 0.82}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Plastering[plasterType].cement.emissionFactor = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.01"
                    />
                    <input
                      type="text"
                      value={plasterData.cement?.source || 'IFC'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Plastering[plasterType].cement.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>

                  {/* Sand Emission Factor */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Sand Emission Factor ({plasterData.sand?.unit || 'kg CO₂e/kg'})
                    </label>
                    <input
                      type="number"
                      value={plasterData.sand?.emissionFactor || 0.005}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Plastering[plasterType].sand.emissionFactor = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.001"
                    />
                    <input
                      type="text"
                      value={plasterData.sand?.source || 'IFC'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Plastering[plasterType].sand.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>

                  {/* Thickness */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Thickness (mm)
                    </label>
                    <input
                      type="number"
                      value={plasterData.default_thickness_mm || 12}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Plastering[plasterType].default_thickness_mm = parseInt(e.target.value) || 12;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="1"
                    />
                    <span className="text-xs text-gray-500">
                      Auto-extracted from specification or uses this default
                    </span>
                  </div>

                  {/* Mix Ratio */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Mix Ratio
                    </label>
                    <select
                      value={plasterData.default_mix_ratio || '1:6'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Plastering[plasterType].default_mix_ratio = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                    >
                      <option value="1:4">1:4</option>
                      <option value="1:6">1:6</option>
                    </select>
                    <span className="text-xs text-gray-500">
                      Auto-extracted from grade or uses this default
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {category === 'FLOORING_TILE' && localCoeffs.Flooring && (
          <div>
            {/* Default RMT Width */}
            <div className="mb-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
              <h5 className="font-semibold text-blue-800 mb-3 text-base">RMT to SQM Conversion</h5>
              <div className="grid grid-cols-3 gap-4 items-center">
                <label className="text-sm font-medium text-gray-700">
                  Default Width (m)
                </label>
                <input
                  type="number"
                  value={localCoeffs.Flooring.default_rmt_width || 0.1}
                  onChange={(e) => {
                    const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                    newCoeffs.Flooring.default_rmt_width = parseFloat(e.target.value) || 0.1;
                    setLocalCoeffs(newCoeffs);
                  }}
                  className="text-sm p-2 border rounded-md"
                  step="0.01"
                />
                <span className="text-xs text-gray-500">
                  Used to convert RMT to sqm: RMT × Width = sqm
                </span>
              </div>
            </div>

            {/* Vitrified Tiles */}
            {localCoeffs.Flooring.vitrified_tiles && (
              <div className="mb-6 p-4 bg-gray-50 rounded-lg">
                <h5 className="font-semibold text-gray-800 mb-4 text-lg">Vitrified Tiles</h5>
                <div className="space-y-4">
                  {/* Density */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Density ({localCoeffs.Flooring.vitrified_tiles.density?.unit || 'kg/m2'})
                    </label>
                    <input
                      type="number"
                      value={localCoeffs.Flooring.vitrified_tiles.density?.value || 24}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Flooring.vitrified_tiles.density.value = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.1"
                    />
                    <input
                      type="text"
                      value={localCoeffs.Flooring.vitrified_tiles.density?.source || 'EDGE'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Flooring.vitrified_tiles.density.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>

                  {/* Emission Factor */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Emission Factor ({localCoeffs.Flooring.vitrified_tiles.emissionFactor?.unit || 'kg CO₂e/kg'})
                    </label>
                    <input
                      type="number"
                      value={localCoeffs.Flooring.vitrified_tiles.emissionFactor?.value || 0.68}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Flooring.vitrified_tiles.emissionFactor.value = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.01"
                    />
                    <input
                      type="text"
                      value={localCoeffs.Flooring.vitrified_tiles.emissionFactor?.source || 'EDGE'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Flooring.vitrified_tiles.emissionFactor.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>
                </div>
              </div>
            )}

            {/* Granite */}
            {localCoeffs.Flooring.granite && (
              <div className="mb-6 p-4 bg-gray-50 rounded-lg">
                <h5 className="font-semibold text-gray-800 mb-4 text-lg">Granite</h5>
                <div className="space-y-4">
                  {/* Emission Factor */}
                  <div className="grid grid-cols-3 gap-4 items-center">
                    <label className="text-sm font-medium text-gray-700">
                      Emission Factor ({localCoeffs.Flooring.granite.emissionFactor?.unit || 'kg CO₂e/m2'})
                    </label>
                    <input
                      type="number"
                      value={localCoeffs.Flooring.granite.emissionFactor?.value || 24}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Flooring.granite.emissionFactor.value = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      step="0.1"
                    />
                    <input
                      type="text"
                      value={localCoeffs.Flooring.granite.emissionFactor?.source || 'American EPD'}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Flooring.granite.emissionFactor.source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="text-sm p-2 border rounded-md"
                      placeholder="Source"
                    />
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {category === 'Finishing' && localCoeffs.Finishing && (
          <div className="space-y-3">
            {Object.entries(localCoeffs.Finishing).map(([key, data]: [string, any]) => (
              <div key={key}>
                <label className="text-sm font-medium text-gray-600 mb-1 block">
                  {key} ({data.unit})
                </label>
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <input
                      type="number"
                      value={data.value}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Finishing[key].value = parseFloat(e.target.value) || 0;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="w-full text-sm p-1 border rounded-md"
                    />
                  </div>
                  <div>
                    <input
                      type="text"
                      value={data.source}
                      onChange={(e) => {
                        const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                        newCoeffs.Finishing[key].source = e.target.value;
                        setLocalCoeffs(newCoeffs);
                      }}
                      className="w-full text-sm p-1 border rounded-md"
                    />
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {category === 'REINFORCEMENT_STEEL' && localCoeffs.Reinforcement_Steel && (
          <div>
            <div className="grid grid-cols-4 gap-x-4 pb-2 border-b mb-2">
              <label className="text-xs font-semibold text-gray-500 col-span-2">Material</label>
              <label className="text-xs font-semibold text-gray-500 text-right">Emission Factor</label>
              <label className="text-xs font-semibold text-gray-500 text-center">Source</label>
            </div>
            <div className="space-y-2">
              {Object.entries(localCoeffs.Reinforcement_Steel).map(([component, data]: [string, any]) => (
                <div key={component} className="grid grid-cols-4 gap-x-4 items-center">
                  <span className="text-sm text-gray-800 col-span-2 capitalize">
                    {component.replace('_', ' ')}
                  </span>
                  <input
                    type="number"
                    value={data.emissionFactor || 0}
                    onChange={(e) => {
                      const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                      newCoeffs.Reinforcement_Steel[component].emissionFactor = parseFloat(e.target.value) || 0;
                      setLocalCoeffs(newCoeffs);
                    }}
                    className="text-sm p-1 border rounded-md text-right"
                    step="0.1"
                  />
                  <input
                    type="text"
                    value={data.source || ''}
                    onChange={(e) => {
                      const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                      newCoeffs.Reinforcement_Steel[component].source = e.target.value;
                      setLocalCoeffs(newCoeffs);
                    }}
                    className="text-sm p-1 border rounded-md text-center"
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        {category === 'STEEL_WORKS' && localCoeffs.Steel_Works && (
          <div>
            <div className="grid grid-cols-4 gap-x-4 pb-2 border-b mb-2">
              <label className="text-xs font-semibold text-gray-500 col-span-2">Material</label>
              <label className="text-xs font-semibold text-gray-500 text-right">Emission Factor</label>
              <label className="text-xs font-semibold text-gray-500 text-center">Source</label>
            </div>
            <div className="space-y-2">
              {Object.entries(localCoeffs.Steel_Works).map(([component, data]: [string, any]) => (
                <div key={component} className="grid grid-cols-4 gap-x-4 items-center">
                  <span className="text-sm text-gray-800 col-span-2 capitalize">
                    {component.replace('_', ' ')}
                  </span>
                  <input
                    type="number"
                    value={data.emissionFactor || 0}
                    onChange={(e) => {
                      const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                      newCoeffs.Steel_Works[component].emissionFactor = parseFloat(e.target.value) || 0;
                      setLocalCoeffs(newCoeffs);
                    }}
                    className="text-sm p-1 border rounded-md text-right"
                    step="0.1"
                  />
                  <input
                    type="text"
                    value={data.source || ''}
                    onChange={(e) => {
                      const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                      newCoeffs.Steel_Works[component].source = e.target.value;
                      setLocalCoeffs(newCoeffs);
                    }}
                    className="text-sm p-1 border rounded-md text-center"
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        {category === 'Other' && localCoeffs.Other && (
          <div>
            <div className="grid grid-cols-4 gap-x-4 pb-2 border-b mb-2">
              <label className="text-xs font-semibold text-gray-500 col-span-2">Material</label>
              <label className="text-xs font-semibold text-gray-500 text-right">Emission Factor</label>
              <label className="text-xs font-semibold text-gray-500 text-center">Source</label>
            </div>
            <div className="space-y-2">
              {Object.entries(localCoeffs.Other).map(([material, data]: [string, any]) => (
                <div key={material} className="grid grid-cols-4 gap-x-4 items-center">
                  <span className="text-sm text-gray-800 col-span-2">
                    {material} ({data.unit})
                  </span>
                  <input
                    type="number"
                    value={data.value}
                    onChange={(e) => {
                      const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                      newCoeffs.Other[material].value = parseFloat(e.target.value) || 0;
                      setLocalCoeffs(newCoeffs);
                    }}
                    className="text-sm p-1 border rounded-md text-right"
                  />
                  <input
                    type="text"
                    value={data.source}
                    onChange={(e) => {
                      const newCoeffs = JSON.parse(JSON.stringify(localCoeffs));
                      newCoeffs.Other[material].source = e.target.value;
                      setLocalCoeffs(newCoeffs);
                    }}
                    className="text-sm p-1 border rounded-md text-center"
                  />
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="mt-8 flex justify-end space-x-4">
        <button
          onClick={onCancel}
          className="bg-white text-gray-700 font-semibold py-2 px-6 rounded-lg border border-gray-300 hover:bg-gray-50 transition"
        >
          Cancel
        </button>
        <button
          onClick={() => onSave(localCoeffs)}
          className="bg-rose-500 text-white font-semibold py-2 px-6 rounded-lg hover:bg-rose-600 transition shadow-sm"
        >
          Save
        </button>
      </div>
    </div>
  );
};

export default CoefficientEditor;
