# Earthquake Prediction using ML and DL

## Description

This project aims to predict earthquake magnitudes using machine learning and deep learning techniques. The project utilizes seismic data from two major sources: the United States Geological Survey (USGS) and the International Research Institute of Seismology (IRIS). The study focuses on earthquake events in the Turkey region, predicting earthquakes with magnitudes equal to or exceeding 3.0.

## ⚠️ Important Scientific Limitations

**This is a research project and should NOT be used for actual earthquake prediction or emergency planning.**

### Key Limitations:

1. **Uncertainty**: Earthquake prediction is inherently uncertain. The model provides probabilistic estimates based on historical patterns, not deterministic predictions.

2. **Risk Assessment, Not Exact Prediction**: The model estimates **risk levels** and **probable magnitude ranges**, not exact predictions of when or where earthquakes will occur.

3. **Historical Patterns Only**: The model learns from historical data and may not capture unprecedented events or sudden changes in seismic activity.

4. **Data Quality Dependencies**: Predictions depend on historical data quality and completeness. Areas with sparse historical data may have less accurate predictions.

5. **Geographic Scope**: Model performance may vary by region depending on training data distribution.

6. **No Early Warning**: This model does NOT provide early warning capabilities. It analyzes historical patterns, not real-time seismic activity.

**Use this project for educational and research purposes only. For actual earthquake preparedness, consult official geological survey organizations.**

## Quick Start with Makefile

The easiest way to run the project is using the provided Makefile:

```bash
# Install all dependencies
make install

# Train the models
make train

# Start the backend API (in one terminal)
make api

# Start the frontend (in another terminal)
make web

# Or use Docker Compose to run everything
make up
```

### Available Make Commands

- `make help` - Show all available commands
- `make install` - Install all dependencies (backend + frontend)
- `make train` - Train the ML models
- `make api` - Start the backend API server
- `make web` - Start the frontend development server
- `make up` - Start all services with Docker Compose
- `make down` - Stop Docker Compose services
- `make build` - Build frontend for production
- `make clean` - Clean build artifacts

## End-to-End Run Steps

### Option 1: Using Makefile (Recommended)

1. **Install dependencies:**
   ```bash
   make install
   ```

2. **Train the models:**
   ```bash
   make train
   ```
   This will:
   - Load and preprocess the data
   - Engineer features
   - Train CNN-LSTM and XGBoost models
   - Evaluate models and select the best one
   - Save models to `model/saved/`

3. **Start the backend API:**
   ```bash
   make api
   ```
   The API will be available at `http://localhost:8000`

4. **Start the frontend (in a new terminal):**
   ```bash
   make web
   ```
   The frontend will be available at `http://localhost:5173`

### Option 2: Using Docker Compose

1. **Start all services:**
   ```bash
   make up
   # or
   docker-compose up --build
   ```

2. **Access the services:**
   - Frontend: `http://localhost:5173`
   - Backend API: `http://localhost:8000`
   - API Docs: `http://localhost:8000/docs`

### Option 3: Manual Setup

See the detailed setup instructions below.

## Quick Start

### Running Locally

#### Backend Setup

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the FastAPI server:**
   ```bash
   cd backend
   uvicorn main:app --reload --port 8000
   ```
   
   The API will be available at `http://localhost:8000`
   - API Documentation: `http://localhost:8000/docs`
   - Alternative docs: `http://localhost:8000/redoc`

#### Frontend Setup

1. **Initialize the project (if not already done):**
   ```bash
   cd frontend
   npm init -y
   ```

2. **Install dependencies:**
   ```bash
   npm install
   ```

3. **Install dependencies and run the development server:**
   ```bash
   npm ci
   npm run dev
   ```
   
   The frontend will be available at `http://localhost:5173`

4. **Run tests:**
   ```bash
   npm test
   ```

### Interactive Earthquake Map Features

The application includes an interactive map that displays real-time earthquake data from the USGS feed:

**Features:**
- **Real-time Data**: Fetches live earthquake data from USGS GeoJSON feeds
- **Filtering**: Filter earthquakes by minimum magnitude (0-10)
- **Feed Selection**: Choose from last hour, day, or week of earthquake data
- **Visualization Modes**: 
  - Standard markers with color-coded risk scores
  - Clustering mode for better performance with many markers
  - Heatmap mode (coming soon)
- **Risk Scoring**: Each earthquake is assigned a risk score (0-100) based on magnitude and depth
- **Interactive Popups**: Click on markers to see detailed information including magnitude, depth, location, and risk score

**Map Controls (Top-Right Panel):**
- **Min Magnitude**: Filter earthquakes by minimum magnitude (0-10)
- **Clustering Toggle**: Enable/disable marker clustering
- **Heatmap Toggle**: Enable/disable heatmap visualization
- **Feed Selector**: Choose between last hour, day, or week

**⚠️ Map Data Disclaimer:**
- The map displays historical and recent earthquake data from USGS
- Data is for informational and educational purposes only
- This is NOT an early warning system
- Always consult official sources (USGS, local geological surveys) for emergency planning
- Map data may have delays and should not be used for real-time decision making

### Running with Docker Compose

1. **Start all services:**
   ```bash
   docker-compose up --build
   ```

2. **Run in detached mode:**
   ```bash
   docker-compose up -d --build
   ```

3. **Stop services:**
   ```bash
   docker-compose down
   ```

4. **View logs:**
   ```bash
   docker-compose logs -f
   ```

**Services:**
- Backend API: `http://localhost:8000`
- Frontend: `http://localhost:5173`

## Project Overview

The project compares the effectiveness of both traditional machine learning and deep learning approaches for earthquake magnitude prediction. Four different models were implemented and evaluated:

- **Deep Learning Models**: LSTM (Long Short-Term Memory) and BiLSTM (Bidirectional LSTM)
- **Machine Learning Models**: XGBoost (Extreme Gradient Boosting) and CatBoost (Categorical Boosting)

## Data Sources

- **USGS Dataset** (`Raw_Data_USGS.csv`): Earthquake data from the United States Geological Survey
- **IRIS Dataset** (`Raw_Data_IRIS.csv`): Earthquake data from the International Research Institute of Seismology
- **Merged Dataset** (`merged.csv`): Combined and processed dataset ready for modeling

## Data Processing Pipeline

### 1. Data Integration
- Merged USGS and IRIS datasets
- Standardized timestamp formats (converted to UNIX timestamps)
- Removed duplicate earthquake events recorded by both sources

### 2. Data Cleaning
- Removed data from 1907-1975 due to lack of sophisticated seismographs that could record lower magnitude earthquakes
- Final dataset spans from 1976 to 2023
- Resampled data by week to create time series format

### 3. Feature Engineering
- Extracted temporal features: month, day of year, day of month
- Created cyclical features using sine and cosine transformations for:
  - Year (4-year cycle)
  - Month (12-month cycle)
  - Week (7-day cycle)
- Features used: latitude, longitude, depth, year, timestamp, and derived temporal features

### 4. Data Validation
- Train set: 1976-2020 (2,346 samples)
- Test set: 2021-2023 (118 samples)
- Maintained temporal order to preserve time series characteristics

## Models Implemented

### Deep Learning Models

#### LSTM (Long Short-Term Memory)
- Architecture: Single LSTM layer (32 units) → Dropout (0.2) → Dense layer (1 unit)
- Total parameters: 6,049
- Optimizer: Adam (learning rate: 0.01)
- Loss function: Mean Absolute Error (MAE)

#### BiLSTM (Bidirectional LSTM)
- Architecture: 
  - Bidirectional LSTM (32 units, return_sequences=True) → Dropout (0.2)
  - Bidirectional LSTM (64 units) → Dropout (0.2) → Dense layer (1 unit)
- Total parameters: 78,209
- Optimizer: Adam (learning rate: 0.01)
- Loss function: Mean Absolute Error (MAE)

### Machine Learning Models

#### XGBoost
- Extreme Gradient Boosting algorithm
- Includes regularization to prevent overfitting
- Well-suited for limited data scenarios

#### CatBoost
- Categorical Boosting algorithm
- Handles categorical features effectively

## Results

The XGBoost model achieved the best performance among all models tested:

**XGBoost Performance Metrics:**
- Mean Absolute Error (MAE): 0.34
- Mean Squared Error (MSE): 0.22
- Root Mean Squared Error (RMSE): 0.47
- Mean Absolute Percentage Error (MAPE): 0.079 (7.9%)

**Key Findings:**
- XGBoost outperformed both deep learning models (LSTM and BiLSTM) and CatBoost
- The superior performance is attributed to:
  1. Boosting methods require less data and fewer features, making them well-suited for limited data availability
  2. XGBoost's regularization term controls model complexity, preventing overfitting and improving generalization

## Technical Stack

- **Data Processing**: pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn, XGBoost, CatBoost
- **Deep Learning**: TensorFlow/Keras
- **Scientific Computing**: SciPy
- **Date/Time Manipulation**: datetime

## Project Structure

This is a full-stack application for earthquake magnitude prediction with the following structure:

```
earthquake-predictor/
├── frontend/                                         # Frontend application (to be implemented)
├── backend/                                          # Backend API server (to be implemented)
├── model/                                            # Trained models and model utilities
│   ├── config/                                       # Model configuration files
│   │   ├── data_config.yaml                         # Data processing configuration
│   │   └── train_config.yaml                        # Training configuration
│   └── saved/                                        # Saved model files (gitignored)
├── data/                                             # Dataset files
│   ├── Raw_Data_USGS.csv                            # USGS earthquake data
│   ├── Raw_Data_IRIS.csv                            # IRIS earthquake data
│   └── merged.csv                                   # Processed and merged dataset
├── notebooks/                                        # Jupyter notebooks for analysis
│   └── End_To_End_Earthquake_Magnitude_Prediction.ipynb  # Main notebook with complete pipeline
├── .gitignore                                        # Git ignore rules
├── requirements.txt                                  # Python dependencies
├── docker-compose.yml                                # Docker Compose configuration
├── Dockerfile.backend                                # Backend Dockerfile
├── Dockerfile.frontend                               # Frontend Dockerfile
└── README.md                                         # This file
```

### Directory Descriptions

- **`frontend/`**: User interface for interacting with the earthquake prediction system (web application)
- **`backend/`**: RESTful API server that handles prediction requests and serves the ML models
- **`model/`**: Trained model files, model serialization utilities, and prediction functions
- **`data/`**: Raw and processed earthquake datasets from USGS and IRIS
- **`notebooks/`**: Jupyter notebooks containing data analysis, model training, and experimentation

## Key Insights

1. **Data Quality Matters**: Removing pre-1975 data significantly improved model performance due to better seismograph technology
2. **Feature Engineering**: Cyclical encoding of temporal features helps capture seasonal and periodic patterns
3. **Model Selection**: For this specific problem with limited data, traditional ML (XGBoost) outperformed deep learning approaches
4. **Time Series Considerations**: Proper train/test split maintaining temporal order is crucial for time series prediction

## Full-Stack Architecture

This project is being developed as a full-stack application with the following architecture:

### Components

1. **Frontend**: Interactive web interface for users to input earthquake parameters and view predictions
2. **Backend**: RESTful API server that processes requests and serves predictions
3. **Model Layer**: Trained ML models (XGBoost, LSTM, BiLSTM, CatBoost) for earthquake magnitude prediction
4. **Data Layer**: Historical earthquake data from USGS and IRIS

### Workflow

1. User inputs earthquake parameters (latitude, longitude, depth, timestamp) through the frontend
2. Frontend sends request to backend API
3. Backend processes the input, applies feature engineering, and loads the appropriate model
4. Model generates prediction for earthquake magnitude
5. Backend returns prediction to frontend
6. Frontend displays the result to the user

## Example API Requests

### Health Check
```bash
curl http://localhost:8000/health
```

### Get Historical Data
```bash
curl "http://localhost:8000/history?start=2018-01-01&min_mag=3"
```

### Make a Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "lat": 28.6,
    "lon": 77.2,
    "depth": 10,
    "timestamp": "2023-01-01"
  }'
```

### Get Model Metrics
```bash
curl http://localhost:8000/predict/model-metrics
```

### Get Risk Zones
```bash
curl "http://localhost:8000/risk/zones?grid_size=0.5&lookback_weeks=12"
```

## Screenshots

### Home Page
![Home Page](docs/screenshots/home.png)
*Home page showing model metrics and quick navigation*

### Map View
![Map View](docs/screenshots/map.png)
*Interactive map with historical earthquake data and risk zones*

### Prediction Interface
![Prediction](docs/screenshots/predict.png)
*Prediction form and results display*

### Analytics Dashboard
![Analytics](docs/screenshots/analytics.png)
*Charts showing magnitude trends and distributions*

### Insights Page
![Insights](docs/screenshots/insights.png)
*Model explanation, limitations, and data sources*

*Note: Screenshots are placeholders. Add actual screenshots to `docs/screenshots/` directory.*

## Scientific Limitations and Disclaimers

### What This Model Does

- Estimates **probable magnitude ranges** based on historical patterns
- Provides **risk level assessments** (Low, Moderate, High, Severe)
- Analyzes **historical earthquake data** to identify patterns
- Offers **probabilistic predictions** with confidence scores

### What This Model Does NOT Do

- ❌ **Predict exact earthquake timing** - The model cannot predict when earthquakes will occur
- ❌ **Provide early warning** - This is not a real-time early warning system
- ❌ **Guarantee accuracy** - Predictions are probabilistic estimates with inherent uncertainty
- ❌ **Replace official sources** - Should not be used for emergency planning or decision-making
- ❌ **Account for all factors** - Many geological factors are not included in the model

### Uncertainty and Risk Assessment

1. **Probabilistic Nature**: All predictions are probabilistic. The model provides:
   - Estimated magnitude ranges
   - Risk level categories
   - Confidence scores (0-1 scale)

2. **Historical Patterns**: The model learns from historical data. It cannot:
   - Predict unprecedented events
   - Account for sudden geological changes
   - Capture all contributing factors

3. **Data Limitations**: Predictions depend on:
   - Quality and completeness of historical data
   - Geographic coverage of training data
   - Temporal distribution of events

4. **Model Limitations**: The model has:
   - Limited feature set (location, depth, temporal features)
   - Training data from specific regions
   - Performance metrics that indicate prediction error ranges

### Recommended Use Cases

✅ **Educational purposes** - Learning about ML/DL applications  
✅ **Research** - Exploring earthquake patterns and trends  
✅ **Risk awareness** - Understanding general risk levels in regions  
✅ **Data visualization** - Exploring historical earthquake data  

❌ **Emergency planning** - Use official geological survey data  
❌ **Real-time warnings** - Use official early warning systems  
❌ **Decision making** - Consult with geological experts  
❌ **Public safety** - Rely on official sources  

### For Actual Earthquake Preparedness

- Consult official sources: [USGS](https://www.usgs.gov/), [IRIS](https://ds.iris.edu/)
- Follow local emergency management guidelines
- Use official early warning systems where available
- Consult with geological experts for specific concerns

## Future Work

- **Frontend Development**: Build a modern web interface using React/Vue.js for user interaction ✅
- **Backend Development**: Implement FastAPI/Flask REST API for serving predictions ✅
- **Model Deployment**: Serialize and deploy the best-performing model (XGBoost) for production use ✅
- **Real-time Integration**: Integrate with live data feeds from earthquake monitoring centers for real-time prediction
- **Model Monitoring**: Implement model performance monitoring and retraining pipelines
- **API Documentation**: Create comprehensive API documentation using OpenAPI/Swagger ✅
- **Enhanced Features**: Add more sophisticated risk assessment and visualization tools
- **Model Improvements**: Experiment with additional features and architectures

## References

- [Gutenberg-Richter Law](https://en.wikipedia.org/wiki/Gutenberg%E2%80%93Richter_law) - Relationship between earthquake magnitude and frequency
- [USGS](https://www.usgs.gov/) - United States Geological Survey
- [IRIS](https://ds.iris.edu/ieb/index.html) - International Research Institute of Seismology

---

Have a nice read!
# earthquake-prediction-using-dl
