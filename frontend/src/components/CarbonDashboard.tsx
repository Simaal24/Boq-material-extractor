import React, { useState, useEffect, useMemo } from 'react';
import api from '../api';
import Modal from './Modal';
import CoefficientEditor from './CoefficientEditor';

interface CarbonDashboardProps {
  summaryData: any;
  onReset: () => void;
  onReviewData: () => void;
  onViewSummary: () => void;
}

const CarbonDashboard: React.FC<CarbonDashboardProps> = ({ summaryData, onReset, onReviewData, onViewSummary }) => {
  const [openCategory, setOpenCategory] = useState<string | null>(null);
  const [coefficients, setCoefficients] = useState<any>({});
  const [isCoeffModalOpen, setIsCoeffModalOpen] = useState(false);
  const [editingCategory, setEditingCategory] = useState<string | null>(null);
  const [carbonData, setCarbonData] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  // Fetch coefficients and calculate carbon on mount
  useEffect(() => {
    const initializeCarbonAnalysis = async () => {
      try {
        setLoading(true);

        // Calculate carbon emissions first (this initializes the grades)
        const carbonResponse = await api.post<any>('/api/carbon/calculate', {
          summary_data: summaryData.summary_data || summaryData.summary || []
        });

        setCarbonData(carbonResponse.data.carbon_data || []);

        // Fetch coefficients AFTER calculation (now they're initialized)
        const coeffResponse = await api.get<any>('/api/carbon/coefficients');
        console.log('Fetched coefficients:', coeffResponse.data.coefficients);
        setCoefficients(coeffResponse.data.coefficients);

        setLoading(false);
      } catch (error) {
        console.error('Error initializing carbon analysis:', error);
        setLoading(false);
      }
    };

    initializeCarbonAnalysis();
  }, [summaryData]);

  const handleOpenCoeffEditor = (category: string) => {
    setEditingCategory(category);
    setIsCoeffModalOpen(true);
  };

  const handleSaveCoefficients = async (newCoeffs: any) => {
    try {
      // Update coefficients on backend
      await api.post('/api/carbon/coefficients', {
        coefficients: newCoeffs
      });

      setCoefficients(newCoeffs);

      // Recalculate carbon with new coefficients
      const carbonResponse = await api.post<any>('/api/carbon/calculate', {
        summary_data: summaryData.summary_data || summaryData.summary || []
      });

      setCarbonData(carbonResponse.data.carbon_data || []);
      setIsCoeffModalOpen(false);
    } catch (error) {
      console.error('Error updating coefficients:', error);
      alert('Failed to update coefficients');
    }
  };

  const groupedData = useMemo(() => {
    if (!carbonData.length) return [];

    // Group by category exactly as it comes from summary - NO REMAPPING
    const groups = carbonData.reduce((acc: any, item: any) => {
      const category = item.Category || 'OTHERS';

      if (!acc[category]) {
        acc[category] = [];
      }

      acc[category].push(item);
      return acc;
    }, {});

    const result = Object.entries(groups).map(([category, items]: [string, any]) => {
      const totalCarbon = items.reduce((sum: number, i: any) => sum + (i.carbon || 0), 0);
      return { category, items, totalCarbon };
    });

    // Sort by total carbon descending
    return result.sort((a, b) => b.totalCarbon - a.totalCarbon);
  }, [carbonData]);

  const totalCarbon = useMemo(() => {
    return groupedData.reduce((sum, { totalCarbon }) => sum + totalCarbon, 0);
  }, [groupedData]);

  const notCounted = carbonData.filter(item => item.carbon_status === 'not_counted').length;
  const assumed = carbonData.filter(item => item.carbon_status === 'assumed').length;

  const toggleCategory = (category: string) => {
    setOpenCategory(openCategory === category ? null : category);
  };

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center p-10">
        <div className="animate-spin rounded-full h-16 w-16 border-t-4 border-b-4 border-rose-500"></div>
        <p className="text-lg text-gray-600 mt-4">Calculating carbon emissions...</p>
      </div>
    );
  }

  return (
    <div className="w-full max-w-5xl mx-auto">
      <Modal
        isOpen={isCoeffModalOpen}
        onClose={() => setIsCoeffModalOpen(false)}
        title={`Edit Coefficients for ${editingCategory}`}
      >
        <CoefficientEditor
          category={editingCategory || ''}
          coefficients={coefficients}
          onSave={handleSaveCoefficients}
          onCancel={() => setIsCoeffModalOpen(false)}
        />
      </Modal>

      <div className="flex flex-wrap justify-between items-center mb-6 gap-4">
        <div>
          <h2 className="text-2xl font-semibold text-gray-800">Carbon Dashboard</h2>
          <p className="text-gray-500">An overview of the estimated carbon footprint.</p>
        </div>
        <div className="flex space-x-2">
          <button
            onClick={onViewSummary}
            className="bg-white text-gray-700 font-semibold py-2 px-4 rounded-lg border border-gray-300 hover:bg-gray-50 transition"
          >
            View Summary Sheet
          </button>
          <button
            onClick={onReviewData}
            className="bg-white text-rose-600 font-semibold py-2 px-4 rounded-lg border border-rose-300 hover:bg-rose-50 transition"
          >
            View Verification Sheet
          </button>
        </div>
      </div>

      {(notCounted > 0 || assumed > 0) && (
        <div role="status" className="bg-amber-50 border border-amber-300 text-amber-900 rounded-xl p-4 mb-6 text-sm">
          <p className="font-semibold">This total is incomplete or uses assumptions.</p>
          <ul className="list-disc ml-5 mt-1">
            {notCounted > 0 && <li>Materials left out of the total: {notCounted}</li>}
            {assumed > 0 && <li>Materials worked out with a default value: {assumed}</li>}
          </ul>
          <p className="mt-1">Open a category below to see the reason for each one.</p>
        </div>
      )}

      <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-200 mb-8">
        <div className="grid md:grid-cols-2 gap-8 items-center">
          <div>
            <div className="flex items-center mb-6">
              <div className="bg-rose-100 p-4 rounded-full flex items-center justify-center h-16 w-16">
                <span className="text-xl font-bold text-rose-600">
                  CO<sub>2</sub>
                </span>
              </div>
              <div className="ml-4">
                <p className="text-sm text-gray-500">Total Estimated Carbon Footprint</p>
                <p className="text-3xl font-bold text-gray-800">
                  {(totalCarbon / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} Ton CO
                  <sub>2</sub>e
                </p>
              </div>
            </div>
          </div>
          <div>
            <h4 className="text-sm font-semibold text-gray-600 mb-3">Emissions by Category</h4>
            <div className="space-y-2">
              {groupedData.map(({ category, totalCarbon: categoryCarbon }) => (
                <div key={category} className="grid grid-cols-4 items-center gap-2">
                  <span className="text-sm text-gray-600 col-span-1 truncate">{category}</span>
                  <div className="col-span-3 bg-gray-200 rounded-full h-5">
                    <div
                      className="bg-rose-500 h-5 rounded-full flex items-center justify-end px-2 text-white text-xs font-bold"
                      style={{
                        width: totalCarbon > 0 ? `${(categoryCarbon / totalCarbon) * 100}%` : '0%',
                      }}
                    >
                      {totalCarbon > 0 ? `${((categoryCarbon / totalCarbon) * 100).toFixed(1)}%` : '0%'}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl shadow-sm border border-gray-200">
        <div className="flex justify-between items-center px-6 py-4 border-b border-gray-200">
          <h4 className="text-sm font-semibold text-gray-600 uppercase tracking-wider flex-1">
            Category
          </h4>
          <h4 className="text-sm font-semibold text-gray-600 uppercase tracking-wider w-40 text-center">
            Ton CO<sub>2</sub>e
          </h4>
          <div className="w-12 text-center"></div>
        </div>
        <div className="divide-y divide-gray-200">
          {groupedData.map(({ category, items, totalCarbon }) => (
            <div key={category}>
              <div
                onClick={() => toggleCategory(category)}
                className="w-full flex justify-between items-center p-6 cursor-pointer hover:bg-gray-50"
              >
                <span className="font-semibold text-lg text-gray-700 flex-1">{category}</span>
                <div className="flex items-center w-40 justify-center">
                  <span className="font-semibold text-gray-800">
                    {(totalCarbon / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                  </span>
                </div>
                <div className="w-12 flex justify-end items-center space-x-2">
                  {(category === 'STRUCTURE_CONCRETE' || category === 'REINFORCEMENT_STEEL' || category === 'STEEL_WORKS' || category === 'MASONRY_WALL' || category === 'PLASTERING_WORK' || category === 'FLOORING_TILE') && (
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleOpenCoeffEditor(category);
                      }}
                      className="p-1 text-gray-400 hover:text-rose-600 rounded-full hover:bg-rose-100 transition-colors"
                      title={`Edit ${category.toLowerCase().replace('_', ' ')} coefficients`}
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth="2"
                          d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z"
                        ></path>
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth="2"
                          d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"
                        ></path>
                      </svg>
                    </button>
                  )}
                  <svg
                    className={`w-5 h-5 transform transition-transform text-gray-500 ${
                      openCategory === category ? 'rotate-180' : ''
                    }`}
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth="2"
                      d="M19 9l-7 7-7-7"
                    ></path>
                  </svg>
                </div>
              </div>
              {openCategory === category && (
                <div className="p-4 bg-gray-50 border-t border-gray-200">
                  <div className="overflow-x-auto">
                    <table className="min-w-full">
                      <thead className="bg-gray-100">
                        <tr>
                          <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                            Material
                          </th>
                          <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                            Grade
                          </th>
                          <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                            Quantity
                          </th>
                          <th className="px-6 py-3 text-center text-xs font-medium text-gray-500 uppercase tracking-wider">
                            Ton CO<sub>2</sub>e
                          </th>
                        </tr>
                      </thead>
                      <tbody className="bg-white divide-y divide-gray-200">
                        {items.map((item: any, index: number) => (
                          <tr key={index}>
                            <td className="px-6 py-4 whitespace-nowrap text-sm font-medium text-gray-900">
                              {item.Material}
                              {item.Specification && (
                                <span className="text-gray-500 font-normal"> ({item.Specification})</span>
                              )}
                              {(item.carbon_notes || []).map((note: string) => (
                                <p key={note} className="text-xs font-normal text-amber-800 whitespace-normal max-w-md">
                                  {note}
                                </p>
                              ))}
                            </td>
                            <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                              {item.Grade}
                            </td>
                            <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500 text-right">
                              {(item.summedQuantity || item.Quantity || 0).toFixed(2)} {item.Unit}
                            </td>
                            <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-800 text-center font-semibold">
                              {item.carbon_status === 'not_counted'
                                ? 'Not counted'
                                : ((item.carbon || 0) / 1000).toLocaleString(undefined, {
                                    maximumFractionDigits: 2,
                                  })}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="mt-8 text-center">
        <button
          onClick={onReset}
          className="bg-rose-500 hover:bg-rose-600 text-white font-semibold py-2 px-6 rounded-lg transition shadow-sm"
        >
          Analyze Another File
        </button>
      </div>
    </div>
  );
};

export default CarbonDashboard;
