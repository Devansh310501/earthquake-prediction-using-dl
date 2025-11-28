import { useState } from 'react';
import EqMap from '../components/EqMap';

const Map = () => {
  const [minMagnitude, setMinMagnitude] = useState(0);
  const [showClustering, setShowClustering] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [feedType, setFeedType] = useState<'hour' | 'day' | 'week'>('day');

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-4">🗺️ Earthquake Map</h1>
        
        {/* Map Container with Control Panel */}
        <div className="relative bg-white rounded-lg shadow-md overflow-hidden" style={{ height: '80vh' }}>
          {/* Control Panel - Top Right */}
          <div className="absolute top-4 right-4 z-[1000] bg-white rounded-lg shadow-lg p-4 border border-gray-200 min-w-[200px]">
            <h3 className="text-sm font-semibold mb-3 text-gray-700">Map Controls</h3>
            
            {/* Magnitude Min Input */}
            <div className="mb-3">
              <label className="block text-xs font-medium text-gray-600 mb-1">
                Min Magnitude (0-10)
              </label>
              <input
                type="number"
                min="0"
                max="10"
                step="0.1"
                value={minMagnitude}
                onChange={(e) => setMinMagnitude(parseFloat(e.target.value) || 0)}
                className="w-full border rounded px-2 py-1 text-sm"
              />
            </div>
            
            {/* Clustering Toggle */}
            <div className="mb-3">
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showClustering}
                  onChange={(e) => setShowClustering(e.target.checked)}
                  className="rounded"
                />
                <span className="text-xs font-medium text-gray-700">Clustering</span>
              </label>
            </div>
            
            {/* Heatmap Toggle */}
            <div className="mb-3">
              <label className="flex items-center space-x-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  onChange={(e) => setShowHeatmap(e.target.checked)}
                  className="rounded"
                />
                <span className="text-xs font-medium text-gray-700">Heatmap</span>
              </label>
            </div>
            
            {/* Feed Selector */}
            <div>
              <label className="block text-xs font-medium text-gray-600 mb-1">
                Feed
              </label>
              <select
                value={feedType}
                onChange={(e) => setFeedType(e.target.value as 'hour' | 'day' | 'week')}
                className="w-full border rounded px-2 py-1 text-sm"
              >
                <option value="hour">Last Hour</option>
                <option value="day">Last Day</option>
                <option value="week">Last Week</option>
              </select>
            </div>
          </div>
          
          {/* Map */}
          <div className="h-full w-full">
            <EqMap
              feedType={feedType}
              minMagnitude={minMagnitude}
              showClustering={showClustering}
              showHeatmap={showHeatmap}
            />
          </div>
        </div>
      </div>
    </div>
  );
};

export default Map;

