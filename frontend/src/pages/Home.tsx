import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import MetricCard from '../components/MetricCard';
import { api } from '../api/client';
import type { ModelMetrics } from '../types';

const Home = () => {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const data = await api.getModelMetrics();
        setMetrics(data);
      } catch (err: any) {
        setError('Backend not available. Please ensure the backend server is running on http://localhost:8000');
        console.error('Error fetching metrics:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchMetrics();
  }, []);

  const servingModel = metrics?.serving_model || 'N/A';
  const servingMetrics = metrics?.metrics[servingModel as keyof typeof metrics.metrics];
  const mae = servingMetrics?.mae?.toFixed(3) || 'N/A';
  const rmse = servingMetrics?.rmse?.toFixed(3) || 'N/A';
  const mape = servingMetrics?.mape?.toFixed(2) || 'N/A';

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-8">
        {/* Hero Section */}
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold text-gray-900 mb-4">
            🌍 Earthquake Magnitude Prediction
          </h1>
          <p className="text-xl text-gray-600 max-w-2xl mx-auto">
            Predict earthquake magnitudes using advanced Machine Learning and Deep Learning models.
            Explore historical data, make predictions, and analyze risk zones.
          </p>
        </div>

        {/* Quick Metrics */}
        <div className="mb-8">
          <h2 className="text-2xl font-semibold mb-4">Model Performance</h2>
          {loading ? (
            <div className="text-center py-8">
              <div className="inline-block animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
              <p className="mt-2 text-gray-600">Loading metrics...</p>
            </div>
          ) : error ? (
            <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4">
              <p className="text-yellow-800">{error}</p>
              <p className="text-sm text-yellow-700 mt-2">
                To start the backend, run: <code className="bg-yellow-100 px-2 py-1 rounded">cd backend && uvicorn main:app --reload</code>
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
              <MetricCard
                title="Serving Model"
                value={servingModel.toUpperCase()}
                icon="🤖"
              />
              <MetricCard
                title="Mean Absolute Error"
                value={mae}
                subtitle="Lower is better"
                icon="📊"
              />
              <MetricCard
                title="Root Mean Squared Error"
                value={rmse}
                subtitle="Lower is better"
                icon="📈"
              />
              <MetricCard
                title="Mean Absolute % Error"
                value={`${mape}%`}
                subtitle="Lower is better"
                icon="📉"
              />
            </div>
          )}
        </div>

        {/* Quick Actions */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-12">
          <Link
            to="/map"
            className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow"
          >
            <h3 className="text-xl font-semibold mb-2">🗺️ Explore Map</h3>
            <p className="text-gray-600">
              View historical earthquake data on an interactive map with risk zones.
            </p>
          </Link>
          <Link
            to="/predict"
            className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow"
          >
            <h3 className="text-xl font-semibold mb-2">🔮 Make Prediction</h3>
            <p className="text-gray-600">
              Predict earthquake magnitude for a specific location and depth.
            </p>
          </Link>
          <Link
            to="/analytics"
            className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow"
          >
            <h3 className="text-xl font-semibold mb-2">📊 View Analytics</h3>
            <p className="text-gray-600">
              Analyze earthquake patterns and model performance metrics.
            </p>
          </Link>
        </div>
      </div>
    </div>
  );
};

export default Home;

