interface RiskLegendProps {
  bins?: { edges: number[]; labels: string[] };
}

const RiskLegend = ({ bins }: RiskLegendProps) => {
  // Default bins if not provided
  const defaultBins = {
    edges: [0, 3.0, 4.0, 5.0, 10.0],
    labels: ['Low', 'Moderate', 'High', 'Severe'],
  };

  const riskBins = bins || defaultBins;
  const colors = ['#10b981', '#f59e0b', '#ef4444', '#991b1b']; // green, yellow, red, dark red

  return (
    <div className="bg-white rounded-lg shadow-md p-4">
      <h3 className="text-lg font-semibold mb-3">Risk Levels</h3>
      <div className="space-y-2">
        {riskBins.labels.map((label, index) => (
          <div key={index} className="flex items-center space-x-3">
            <div
              className="w-6 h-6 rounded"
              style={{ backgroundColor: colors[index] }}
            />
            <div className="flex-1">
              <span className="font-medium">{label}</span>
              <span className="text-gray-600 text-sm ml-2">
                ({riskBins.edges[index]} - {riskBins.edges[index + 1]} magnitude)
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

export default RiskLegend;

