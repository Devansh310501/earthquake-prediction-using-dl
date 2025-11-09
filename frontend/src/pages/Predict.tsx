import { useState } from 'react';
import { api } from '../api/client';
import type { PredictionResponse } from '../types';

const Predict = () => {
  const [formData, setFormData] = useState({
    lat: 28.6,
    lon: 77.2,
    depth: 10,
    timestamp: '',
  });
  const [enableAlerts, setEnableAlerts] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const data = await api.predict({
        lat: formData.lat,
        lon: formData.lon,
        depth: formData.depth,
        timestamp: formData.timestamp || undefined,
        enable_alerts: enableAlerts,
      });
      setPrediction(data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Backend not available. Please ensure the backend server is running.');
      console.error('Error making prediction:', err);
    } finally {
      setLoading(false);
    }
  };

  const getRiskColor = (risk: string): string => {
    const riskMap: { [key: string]: string } = {
      Low: 'bg-green-500',
      Moderate: 'bg-yellow-500',
      High: 'bg-orange-500',
      Severe: 'bg-red-500',
    };
    return riskMap[risk] || 'bg-gray-500';
  };

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-8">🔮 Predict Earthquake Magnitude</h1>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Form */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-xl font-semibold mb-4">Input Parameters</h2>
            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Latitude (-90 to 90)
                </label>
                <input
                  type="number"
                  min="-90"
                  max="90"
                  step="0.0001"
                  value={formData.lat}
                  onChange={(e) => setFormData({ ...formData, lat: parseFloat(e.target.value) })}
                  className="w-full border rounded px-3 py-2"
                  required
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Longitude (-180 to 180)
                </label>
                <input
                  type="number"
                  min="-180"
                  max="180"
                  step="0.0001"
                  value={formData.lon}
                  onChange={(e) => setFormData({ ...formData, lon: parseFloat(e.target.value) })}
                  className="w-full border rounded px-3 py-2"
                  required
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Depth (km, 0-700)
                </label>
                <input
                  type="number"
                  min="0"
                  max="700"
                  step="0.1"
                  value={formData.depth}
                  onChange={(e) => setFormData({ ...formData, depth: parseFloat(e.target.value) })}
                  className="w-full border rounded px-3 py-2"
                  required
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Timestamp (optional, YYYY-MM-DD)
                </label>
                <input
                  type="date"
                  value={formData.timestamp}
                  onChange={(e) => setFormData({ ...formData, timestamp: e.target.value })}
                  className="w-full border rounded px-3 py-2"
                />
              </div>

              <div className="flex items-center space-x-2 p-3 bg-gray-50 rounded border">
                <input
                  type="checkbox"
                  id="enableAlerts"
                  checked={enableAlerts}
                  onChange={(e) => setEnableAlerts(e.target.checked)}
                  disabled={true}
                  className="rounded disabled:opacity-50 disabled:cursor-not-allowed"
                />
                <label htmlFor="enableAlerts" className="text-sm font-medium text-gray-700 flex-1">
                  Enable Alerts
                  <span className="ml-2 text-xs text-gray-500">(Coming soon - backend not yet hooked)</span>
                </label>
              </div>

              <button
                type="submit"
                disabled={loading}
                className="w-full bg-blue-600 text-white py-2 px-4 rounded hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {loading ? 'Predicting...' : 'Predict'}
              </button>
            </form>

            {error && (
              <div className="mt-4 bg-red-50 border border-red-200 rounded-lg p-4">
                <p className="text-red-800">{error}</p>
              </div>
            )}
          </div>

          {/* Results */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-xl font-semibold mb-4">Prediction Results</h2>
            {prediction ? (
              <div className="space-y-4">
                <div className="text-center">
                  <div className={`inline-block px-6 py-3 rounded-lg text-white text-2xl font-bold ${getRiskColor(prediction.risk_label)}`}>
                    {prediction.predicted_magnitude.toFixed(2)}
                  </div>
                  <p className="text-sm text-gray-600 mt-2">Predicted Magnitude</p>
                </div>

                <div className="border-t pt-4">
                  <div className="flex justify-between items-center mb-2">
                    <span className="text-gray-600">Risk Level:</span>
                    <span className={`font-semibold px-3 py-1 rounded ${getRiskColor(prediction.risk_label)} text-white`}>
                      {prediction.risk_label}
                    </span>
                  </div>

                  <div className="mb-4">
                    <div className="flex justify-between items-center mb-1">
                      <span className="text-gray-600">Confidence:</span>
                      <span className="font-semibold">{(prediction.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2.5">
                      <div
                        className="bg-blue-600 h-2.5 rounded-full transition-all"
                        style={{ width: `${prediction.confidence * 100}%` }}
                      />
                    </div>
                  </div>

                  <div className="space-y-2 text-sm">
                    <div className="flex justify-between">
                      <span className="text-gray-600">Model:</span>
                      <span className="font-medium">{prediction.model_name.toUpperCase()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-600">Lookback Steps:</span>
                      <span className="font-medium">{prediction.lookback_used}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-600">Exact Sequence:</span>
                      <span className="font-medium">{prediction.found_exact_sequence ? 'Yes' : 'No'}</span>
                    </div>
                    {prediction.alert_sent !== null && (
                      <div className="flex justify-between mt-2 pt-2 border-t">
                        <span className="text-gray-600">Alert Sent:</span>
                        <span className={`font-medium ${prediction.alert_sent ? 'text-green-600' : 'text-gray-500'}`}>
                          {prediction.alert_sent ? 'Yes' : 'No (threshold not met or not configured)'}
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-center text-gray-500 py-12">
                <p>Submit the form to see prediction results</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default Predict;

