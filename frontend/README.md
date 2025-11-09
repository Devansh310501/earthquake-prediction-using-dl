# Earthquake Predictor Frontend

Vite + React + TypeScript + Tailwind CSS frontend for the Earthquake Prediction application.

## Setup

1. Install dependencies:
```bash
npm install
```

2. Create a `.env` file (optional):
```env
VITE_API_URL=http://localhost:8000
```

3. Start the development server:
```bash
npm run dev
```

The app will be available at `http://localhost:5173`

## Backend Requirements

The frontend requires the backend API to be running on `http://localhost:8000`.

To start the backend:
```bash
cd ../backend
uvicorn main:app --reload
```

If the backend is not available, the frontend will show placeholder messages and error notifications.

## Features

- **Home**: Overview with quick metrics from the model
- **Map**: Interactive Leaflet map with historical earthquake data and risk zones
- **Predict**: Form to predict earthquake magnitude for a specific location
- **Analytics**: Charts showing magnitude over time and distribution
- **Insights**: Model explanation, limitations, data sources, and metrics

## Build

```bash
npm run build
```

## Preview

```bash
npm run preview
```

