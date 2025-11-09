import { useEffect, useState } from 'react';
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { api } from '../api/client';
import type { ModelMetrics, HistoryRecord } from '../types';

const Analytics = () => {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        setLoading(true);
        const [metricsData, historyData] = await Promise.all([
          api.getModelMetrics(),
          api.getHistory({ limit: 1000 }),
        ]);
        setMetrics(metricsData);
        setHistory(historyData.records);
      } catch (err: any) {
        setError('Backend not available. Please ensure the backend server is running.');
        console.error('Error fetching data:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, []);

  // Process history data for charts
  const magnitudeOverTime = history
    .map((record) => ({
      date: new Date(record.timestamp).toLocaleDateString(),
      magnitude: record.mag,
    }))
    .slice(-50); // Last 50 records

  const magnitudeDistribution = history.reduce((acc: { [key: string]: number }, record) => {
    const magRange = Math.floor(record.mag);
    const key = `${magRange}-${magRange + 1}`;
    acc[key] = (acc[key] || 0) + 1;
    return acc;
  }, {});

  const distributionData = Object.entries(magnitudeDistribution).map(([range, count]) => ({
    range,
    count,
  }));

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <div className="inline-block animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
          <p className="mt-4 text-gray-600">Loading analytics...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen bg-gray-50">
        <div className="container mx-auto px-4 py-8">
          <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4">
            <p className="text-yellow-800">{error}</p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-8">📊 Analytics</h1>

        {/* Model Metrics */}
        {metrics && (
          <div className="bg-white rounded-lg shadow-md p-6 mb-8">
            <h2 className="text-2xl font-semibold mb-4">Model Performance Metrics</h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div>
                <h3 className="text-lg font-medium mb-2">CNN-LSTM</h3>
                {metrics.metrics.cnn_lstm && (
                  <div className="space-y-2">
                    <p>MAE: {metrics.metrics.cnn_lstm.mae.toFixed(3)}</p>
                    <p>RMSE: {metrics.metrics.cnn_lstm.rmse.toFixed(3)}</p>
                    <p>MAPE: {metrics.metrics.cnn_lstm.mape.toFixed(2)}%</p>
                  </div>
                )}
              </div>
              <div>
                <h3 className="text-lg font-medium mb-2">XGBoost</h3>
                {metrics.metrics.xgboost && (
                  <div className="space-y-2">
                    <p>MAE: {metrics.metrics.xgboost.mae.toFixed(3)}</p>
                    <p>RMSE: {metrics.metrics.xgboost.rmse.toFixed(3)}</p>
                    <p>MAPE: {metrics.metrics.xgboost.mape.toFixed(2)}%</p>
                  </div>
                )}
              </div>
            </div>
            <div className="mt-4 pt-4 border-t">
              <p className="text-sm text-gray-600">
                Serving Model: <span className="font-semibold">{metrics.serving_model.toUpperCase()}</span>
              </p>
              <p className="text-sm text-gray-600">
                Version: <span className="font-semibold">{metrics.version}</span>
              </p>
            </div>
          </div>
        )}

        {/* Charts */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Magnitude Over Time */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-xl font-semibold mb-4">Magnitude Over Time</h2>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={magnitudeOverTime}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="date" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="magnitude" stroke="#8884d8" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Magnitude Distribution */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-xl font-semibold mb-4">Magnitude Distribution</h2>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={distributionData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="range" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Bar dataKey="count" fill="#8884d8" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Analytics;

