import axios from 'axios';
import type {
  PredictionRequest,
  PredictionResponse,
  ModelMetrics,
  HistoryResponse,
  RiskZonesResponse
} from '../types';

const baseURL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const apiClient = axios.create({
  baseURL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 30000,
});

// Request interceptor for error handling
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.code === 'ECONNREFUSED' || error.message.includes('Network Error')) {
      console.error('Backend not available. Please ensure the backend server is running on', baseURL);
    }
    return Promise.reject(error);
  }
);

export const api = {
  // Health check
  health: async () => {
    const response = await apiClient.get('/health');
    return response.data;
  },

  // Model metrics
  getModelMetrics: async (): Promise<ModelMetrics> => {
    try {
      const response = await apiClient.get('/predict/model-metrics');
      return response.data;
    } catch (error) {
      console.error('Error fetching model metrics:', error);
      throw error;
    }
  },

  // Predict
  predict: async (data: PredictionRequest): Promise<PredictionResponse> => {
    try {
      const response = await apiClient.post('/predict', data);
      return response.data;
    } catch (error) {
      console.error('Error making prediction:', error);
      throw error;
    }
  },

  // History
  getHistory: async (params?: {
    start?: string;
    end?: string;
    min_mag?: number;
    min_lon?: number;
    min_lat?: number;
    max_lon?: number;
    max_lat?: number;
    limit?: number;
  }): Promise<HistoryResponse> => {
    try {
      const response = await apiClient.get('/history', { params });
      return response.data;
    } catch (error) {
      console.error('Error fetching history:', error);
      throw error;
    }
  },

  // Risk zones
  getRiskZones: async (params?: {
    grid_size?: number;
    min_lon?: number;
    min_lat?: number;
    max_lon?: number;
    max_lat?: number;
    lookback_weeks?: number;
  }): Promise<RiskZonesResponse> => {
    try {
      const response = await apiClient.get('/risk/zones', { params });
      return response.data;
    } catch (error) {
      console.error('Error fetching risk zones:', error);
      throw error;
    }
  },
};

export default apiClient;

