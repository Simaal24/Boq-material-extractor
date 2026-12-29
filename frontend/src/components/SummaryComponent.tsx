import React from 'react';
import * as XLSX from 'xlsx';

interface SummaryItem {
  Category: string;
  Material: string;
  Grade: string;
  Specification?: string;
  Unit: string;
  Quantity: number;
}

interface SummaryComponentProps {
  summaryData: {
    summary?: SummaryItem[];
    summary_data?: any[];
    timestamp?: string;
    summary_groups?: number;
    total_quantity?: number;
    input_rows?: number;
  };
  onReset: () => void;
  onBack: () => void;
}

const SummaryComponent: React.FC<SummaryComponentProps> = ({ summaryData, onReset, onBack }) => {
  // Handle case where summaryData might not have the expected structure
  const summaryItems = summaryData?.summary || summaryData?.summary_data || [];
  const summaryGroups = summaryData?.summary_groups || summaryItems.length;

  const downloadSummaryExcel = () => {
    const exportData: Record<string, string | number>[] = summaryItems.map(item => ({
      Category: item.Category,
      Material: item.Material,
      Grade: item.Grade,
      Specification: item.Specification || '',
      Unit: item.Unit,
      Quantity: typeof item.Quantity === 'number' ? item.Quantity.toFixed(2) : item.Quantity || 0
    }));

    const ws = XLSX.utils.json_to_sheet(exportData);
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, ws, 'Material Summary');
    
    // Auto-size columns
    const colWidths = Object.keys(exportData[0] || {}).map(key => ({
      wch: Math.max(key.length, ...exportData.map(row => String(row[key] || '').length))
    }));
    ws['!cols'] = colWidths;
    
    const fileName = `material_summary_${new Date().toISOString().slice(0, 10).replace(/-/g, '')}.xlsx`;
    XLSX.writeFile(wb, fileName);
  };

  return (
    <div className="text-center max-w-6xl mx-auto">
      <h2 className="text-3xl font-bold text-gray-800 mb-4">Summary Generated Successfully!</h2>
      
      <div className="bg-white rounded-lg shadow-lg p-6 mb-6">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
          <div className="bg-teal-50 rounded-lg p-4">
            <h3 className="text-lg font-semibold text-teal-800">Material Groups</h3>
            <p className="text-2xl font-bold text-teal-600">{summaryGroups}</p>
          </div>
        </div>
      </div>

      {summaryItems.length > 0 ? (
        <div className="overflow-x-auto bg-white rounded-lg shadow">
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-50">
              <tr>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Category</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Material</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Unit</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Grade / size</th>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">Quantity</th>
              </tr>
            </thead>
            <tbody className="bg-white divide-y divide-gray-200">
              {summaryItems.map((row, index) => (
                <tr key={index} className={index % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                  <td className="px-6 py-4 whitespace-nowrap text-sm font-medium text-gray-900">{row.Category}</td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-700">{row.Material}</td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-700">{row.Unit}</td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-700">{[row.Grade, row.Specification].filter(Boolean).join(', ')}</td>
                  <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-900 text-right font-medium">
                    {typeof row.Quantity === 'number' ? row.Quantity.toFixed(2) : row.Quantity || 0}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="bg-white rounded-lg shadow p-8">
          <p className="text-gray-500">No summary data available.</p>
        </div>
      )}

      <div className="mt-8 flex justify-center space-x-4">
        <button 
          onClick={onBack}
          className="bg-gray-200 text-gray-700 font-bold py-3 px-8 rounded-lg hover:bg-gray-300 transition-all shadow-md"
        >
          Back
        </button>
        <button 
          onClick={downloadSummaryExcel}
          className="bg-blue-500 text-white font-bold py-3 px-8 rounded-lg hover:bg-blue-600 transition-all shadow-md"
        >
          Download Excel
        </button>
        <button 
          onClick={onReset} 
          className="bg-teal-500 hover:bg-teal-600 text-white font-bold py-3 px-8 rounded-lg transition-all shadow-md"
        >
          Start Over
        </button>
      </div>
    </div>
  );
};

export default SummaryComponent;