import { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { ModelMetrics } from '../types';

const Insights = () => {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const data = await api.getModelMetrics();
        setMetrics(data);
      } catch (err: any) {
        setError('Backend not available. Please ensure the backend server is running.');
        console.error('Error fetching metrics:', err);
      } finally {
        setLoading(false);
      }
    };

    fetchMetrics();
  }, []);

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <div className="inline-block animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600"></div>
          <p className="mt-4 text-gray-600">Loading insights...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-8">💡 Insights</h1>

        {error && (
          <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4 mb-8">
            <p className="text-yellow-800">{error}</p>
          </div>
        )}

        <div className="space-y-8">
          {/* Model Explanation */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-2xl font-semibold mb-4">Model Architecture</h2>
            <div className="space-y-4">
              <div>
                <h3 className="text-lg font-medium mb-2">CNN-LSTM Model</h3>
                <p className="text-gray-600">
                  The CNN-LSTM model combines 1D Convolutional layers for feature extraction
                  with LSTM layers for temporal sequence modeling. This architecture is well-suited
                  for time series prediction tasks like earthquake magnitude forecasting.
                </p>
                <ul className="list-disc list-inside mt-2 text-gray-600 space-y-1">
                  <li>1D Convolutional layer for spatial feature extraction</li>
                  <li>MaxPooling for dimensionality reduction</li>
                  <li>LSTM layer for temporal pattern recognition</li>
                  <li>Dense layers for final prediction</li>
                </ul>
              </div>
              <div className="mt-4">
                <h3 className="text-lg font-medium mb-2">XGBoost Model</h3>
                <p className="text-gray-600">
                  XGBoost (Extreme Gradient Boosting) is an ensemble learning method that
                  aggregates predictions from multiple decision trees. It's particularly
                  effective for tabular data and provides good interpretability.
                </p>
              </div>
            </div>
          </div>

          {/* Limitations */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-2xl font-semibold mb-4">Limitations</h2>
            <ul className="list-disc list-inside space-y-2 text-gray-600">
              <li>
                <strong>Data Quality:</strong> Predictions depend on historical data quality
                and completeness. Areas with sparse historical data may have less accurate predictions.
              </li>
              <li>
                <strong>Temporal Patterns:</strong> The model learns from historical patterns
                and may not capture unprecedented events or sudden changes in seismic activity.
              </li>
              <li>
                <strong>Geographic Scope:</strong> Model performance may vary by region
                depending on training data distribution.
              </li>
              <li>
                <strong>Uncertainty:</strong> Earthquake prediction is inherently uncertain.
                The model provides probabilistic estimates, not deterministic predictions.
              </li>
              <li>
                <strong>Feature Dependencies:</strong> Predictions rely on input features
                (latitude, longitude, depth, temporal features). Missing or inaccurate inputs
                will affect prediction quality.
              </li>
            </ul>
          </div>

          {/* Data Sources */}
          <div className="bg-white rounded-lg shadow-md p-6">
            <h2 className="text-2xl font-semibold mb-4">Data Sources</h2>
            <div className="space-y-4">
              <div>
                <h3 className="text-lg font-medium mb-2">USGS (United States Geological Survey)</h3>
                <p className="text-gray-600">
                  The USGS provides comprehensive earthquake data including magnitude, location,
                  depth, and timing information. Data is collected from seismic monitoring
                  stations worldwide.
                </p>
                <a
                  href="https://www.usgs.gov/"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-blue-600 hover:underline mt-2 inline-block"
                >
                  Visit USGS →
                </a>
              </div>
              <div>
                <h3 className="text-lg font-medium mb-2">IRIS (Incorporated Research Institutions for Seismology)</h3>
                <p className="text-gray-600">
                  IRIS provides seismic data and services for the research community.
                  The dataset includes earthquake events with detailed metadata.
                </p>
                <a
                  href="https://ds.iris.edu/"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-blue-600 hover:underline mt-2 inline-block"
                >
                  Visit IRIS →
                </a>
              </div>
            </div>
          </div>

          {/* Model Metrics */}
          {metrics && (
            <div className="bg-white rounded-lg shadow-md p-6">
              <h2 className="text-2xl font-semibold mb-4">Training & Test Metrics</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div>
                  <h3 className="text-lg font-medium mb-3">CNN-LSTM Performance</h3>
                  {metrics.metrics.cnn_lstm && (
                    <div className="space-y-2">
                      <div className="flex justify-between">
                        <span className="text-gray-600">Mean Absolute Error (MAE):</span>
                        <span className="font-semibold">{metrics.metrics.cnn_lstm.mae.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-gray-600">Root Mean Squared Error (RMSE):</span>
                        <span className="font-semibold">{metrics.metrics.cnn_lstm.rmse.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-gray-600">Mean Absolute % Error (MAPE):</span>
                        <span className="font-semibold">{metrics.metrics.cnn_lstm.mape.toFixed(2)}%</span>
                      </div>
                    </div>
                  )}
                </div>
                <div>
                  <h3 className="text-lg font-medium mb-3">XGBoost Performance</h3>
                  {metrics.metrics.xgboost && (
                    <div className="space-y-2">
                      <div className="flex justify-between">
                        <span className="text-gray-600">Mean Absolute Error (MAE):</span>
                        <span className="font-semibold">{metrics.metrics.xgboost.mae.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-gray-600">Root Mean Squared Error (RMSE):</span>
                        <span className="font-semibold">{metrics.metrics.xgboost.rmse.toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-gray-600">Mean Absolute % Error (MAPE):</span>
                        <span className="font-semibold">{metrics.metrics.xgboost.mape.toFixed(2)}%</span>
                      </div>
                    </div>
                  )}
                </div>
              </div>
              <div className="mt-6 pt-6 border-t">
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <span className="text-gray-600">Serving Model:</span>
                    <span className="font-semibold">{metrics.serving_model.toUpperCase()}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Model Version:</span>
                    <span className="font-semibold">{metrics.version}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Lookback Steps:</span>
                    <span className="font-semibold">{metrics.lookback_steps}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Scaler Type:</span>
                    <span className="font-semibold">{metrics.scaler_type}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Created At:</span>
                    <span className="font-semibold">{new Date(metrics.created_at).toLocaleString()}</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default Insights;

