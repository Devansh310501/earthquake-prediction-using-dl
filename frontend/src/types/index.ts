export interface PredictionRequest {
  lat: number;
  lon: number;
  depth: number;
  timestamp?: string;
  enable_alerts?: boolean;
}

export interface PredictionResponse {
  predicted_magnitude: number;
  risk_label: string;
  confidence: number;
  model_name: string;
  lookback_used: number;
  found_exact_sequence: boolean;
  alert_sent?: boolean | null;
}

export interface ModelMetrics {
  serving_model: string;
  metrics: {
    cnn_lstm?: {
      mae: number;
      rmse: number;
      mape: number;
    };
    xgboost?: {
      mae: number;
      rmse: number;
      mape: number;
    };
  };
  feature_list: string[];
  scaler_type: string;
  lookback_steps: number;
  version: string;
  created_at: string;
}

export interface HistoryRecord {
  latitude: number;
  longitude: number;
  depth: number;
  mag: number;
  timestamp: string;
  [key: string]: any;
}

export interface HistoryResponse {
  count: number;
  records: HistoryRecord[];
}

export interface RiskZone {
  lon: number;
  lat: number;
  depth: number;
  avg_magnitude: number;
  risk_label: string;
  confidence: number;
  grid_lon: number;
  grid_lat: number;
}

export interface RiskZonesResponse {
  count: number;
  zones: RiskZone[];
  grid_size: number;
  lookback_weeks: number;
}

