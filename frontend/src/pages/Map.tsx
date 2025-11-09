import { useEffect, useState } from 'react';
import MapView from '../components/MapView';
import RiskLegend from '../components/RiskLegend';
import { api } from '../api/client';
import type { HistoryRecord, RiskZone } from '../types';

const Map = () => {
  const [historyRecords, setHistoryRecords] = useState<HistoryRecord[]>([]);
  const [riskZones, setRiskZones] = useState<RiskZone[]>([]);
  const [showRiskZones, setShowRiskZones] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [minMag, setMinMag] = useState(3.0);

  useEffect(() => {
    const fetchData = async () => {
      try {
        setLoading(true);
        const startDate = new Date();
        startDate.setFullYear(startDate.getFullYear() - 1); // Last year

        const historyData = await api.getHistory({
          start: startDate.toISOString().split('T')[0],
          min_mag: minMag,
          limit: 1000,
        });
        setHistoryRecords(historyData.records);

        if (showRiskZones) {
          const riskData = await api.getRiskZones({
            grid_size: 0.5,
            lookback_weeks: 12,
          });
          setRiskZones(riskData.zones);
        }
      } catch (err: any) {
        setError('Backend not available. Please ensure the backend server is running.');
        console.error('Error fetching data:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, [minMag, showRiskZones]);

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-8">
        <div className="mb-6">
          <h1 className="text-3xl font-bold text-gray-900 mb-4">🗺️ Earthquake Map</h1>
          
          {/* Controls */}
          <div className="bg-white rounded-lg shadow-md p-4 mb-4">
            <div className="flex flex-wrap items-center gap-4">
              <div className="flex items-center space-x-2">
                <label className="text-sm font-medium">Min Magnitude:</label>
                <input
                  type="number"
                  min="0"
                  max="10"
                  step="0.1"
                  value={minMag}
                  onChange={(e) => setMinMag(parseFloat(e.target.value))}
                  className="border rounded px-2 py-1 w-20"
                />
              </div>
              <label className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  checked={showRiskZones}
                  onChange={(e) => setShowRiskZones(e.target.checked)}
                  className="rounded"
                />
                <span className="text-sm font-medium">Show Risk Zones</span>
              </label>
            </div>
          </div>

          {error && (
            <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4 mb-4">
              <p className="text-yellow-800">{error}</p>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
            {/* Map */}
            <div className="lg:col-span-3">
              <div className="bg-white rounded-lg shadow-md p-4" style={{ height: '600px' }}>
                {loading ? (
                  <div className="flex items-center justify-center h-full">
                    <div className="text-center">
                      <div className="inline-block animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
                      <p className="mt-2 text-gray-600">Loading map...</p>
                    </div>
                  </div>
                ) : (
                  <MapView
                    historyRecords={historyRecords}
                    riskZones={riskZones}
                    showRiskZones={showRiskZones}
                    center={[28.6, 77.2]}
                    zoom={5}
                  />
                )}
              </div>
            </div>

            {/* Legend */}
            <div className="lg:col-span-1">
              <RiskLegend />
              <div className="mt-4 bg-white rounded-lg shadow-md p-4">
                <h3 className="text-lg font-semibold mb-2">Map Info</h3>
                <p className="text-sm text-gray-600">
                  Markers show historical earthquakes. Color indicates magnitude, radius indicates depth.
                </p>
                <p className="text-sm text-gray-600 mt-2">
                  {historyRecords.length} records loaded
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Map;

