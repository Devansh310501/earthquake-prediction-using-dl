import { useEffect, useState, useRef } from 'react';
import { MapContainer, TileLayer, GeoJSON, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

// Fix for default marker icon
delete (L.Icon.Default.prototype)._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-shadow.png',
});

/**
 * Calculate risk score based on magnitude and depth
 * @param {number} magnitude - Earthquake magnitude
 * @param {number} depth - Earthquake depth in km
 * @returns {number} Risk score from 0-100
 */
export const riskScore = (magnitude, depth) => {
  if (typeof magnitude !== 'number' || typeof depth !== 'number') {
    return 0;
  }
  
  // Base risk from magnitude (0-70 points)
  const magScore = Math.min(magnitude * 10, 70);
  
  // Depth penalty: shallower = higher risk (0-30 points)
  // Depth < 10km: 30 points, 10-35km: 20 points, 35-70km: 10 points, >70km: 0 points
  let depthScore = 0;
  if (depth < 10) {
    depthScore = 30;
  } else if (depth < 35) {
    depthScore = 20;
  } else if (depth < 70) {
    depthScore = 10;
  }
  
  return Math.min(Math.round(magScore + depthScore), 100);
};

/**
 * Parse GeoJSON data and filter by minimum magnitude
 * @param {Object} geoJsonData - GeoJSON feature collection
 * @param {number} minMagnitude - Minimum magnitude filter
 * @returns {Object} Filtered GeoJSON feature collection
 */
export const parseGeoJsonData = (geoJsonData, minMagnitude = 0) => {
  if (!geoJsonData || !geoJsonData.features) {
    return { type: 'FeatureCollection', features: [] };
  }
  
  const filteredFeatures = geoJsonData.features.filter((feature) => {
    const mag = feature.properties?.mag;
    return typeof mag === 'number' && mag >= minMagnitude;
  });
  
  return {
    ...geoJsonData,
    features: filteredFeatures,
  };
};

// Component to update map when data changes
function MapUpdater({ geoJsonData, minMagnitude }) {
  const map = useMap();
  
  useEffect(() => {
    if (geoJsonData && geoJsonData.features && geoJsonData.features.length > 0) {
      const bounds = L.geoJSON(geoJsonData).getBounds();
      if (bounds.isValid()) {
        map.fitBounds(bounds, { padding: [50, 50] });
      }
    }
  }, [geoJsonData, minMagnitude, map]);
  
  return null;
}

// GeoJSON layer component with styling
function GeoJsonLayer({ data, minMagnitude, showClustering, showHeatmap }) {
  const map = useMap();
  const layerRef = useRef(null);
  const clusterGroupRef = useRef(null);
  
  useEffect(() => {
    if (!data || !data.features) return;
    
    // Clear existing layers
    if (layerRef.current) {
      map.removeLayer(layerRef.current);
    }
    if (clusterGroupRef.current) {
      map.removeLayer(clusterGroupRef.current);
    }
    
    const filteredData = parseGeoJsonData(data, minMagnitude);
    
    if (filteredData.features.length === 0) return;
    
    const geoJsonLayer = L.geoJSON(filteredData, {
      pointToLayer: (feature, latlng) => {
        const mag = feature.properties?.mag || 0;
        const depth = feature.properties?.depth || 0;
        const score = riskScore(mag, depth);
        
        // Color based on risk score
        let color = '#10b981'; // green
        if (score >= 70) color = '#991b1b'; // dark red
        else if (score >= 50) color = '#ef4444'; // red
        else if (score >= 30) color = '#f59e0b'; // yellow
        
        // Size based on magnitude
        const radius = Math.max(4, Math.min(mag * 3, 15));
        
        return L.circleMarker(latlng, {
          radius,
          fillColor: color,
          color: '#fff',
          weight: 1,
          opacity: 1,
          fillOpacity: 0.7,
        });
      },
      onEachFeature: (feature, layer) => {
        const props = feature.properties || {};
        const mag = props.mag || 'N/A';
        const depth = props.depth || 'N/A';
        const place = props.place || 'Unknown location';
        const time = props.time ? new Date(props.time).toLocaleString() : 'N/A';
        const score = riskScore(mag, depth);
        
        const popupContent = `
          <div style="min-width: 200px;">
            <h3 style="margin: 0 0 8px 0; font-weight: bold;">${place}</h3>
            <p style="margin: 4px 0;"><strong>Magnitude:</strong> ${mag}</p>
            <p style="margin: 4px 0;"><strong>Depth:</strong> ${depth} km</p>
            <p style="margin: 4px 0;"><strong>Risk Score:</strong> ${score}/100</p>
            <p style="margin: 4px 0; font-size: 0.9em; color: #666;">${time}</p>
          </div>
        `;
        
        layer.bindPopup(popupContent);
      },
    });
    
    if (showClustering) {
      // Simple clustering using Leaflet's built-in methods
      // For advanced clustering, would need leaflet.markercluster plugin
      const markers = [];
      geoJsonLayer.eachLayer((layer) => {
        markers.push(layer);
      });
      
      // Group nearby markers
      const clusterGroup = L.layerGroup(markers);
      clusterGroupRef.current = clusterGroup;
      clusterGroup.addTo(map);
    } else {
      layerRef.current = geoJsonLayer;
      geoJsonLayer.addTo(map);
    }
    
    return () => {
      if (layerRef.current) {
        map.removeLayer(layerRef.current);
      }
      if (clusterGroupRef.current) {
        map.removeLayer(clusterGroupRef.current);
      }
    };
  }, [data, minMagnitude, showClustering, showHeatmap, map]);
  
  return null;
}

const EqMap = ({
  feedType = 'day',
  minMagnitude = 0,
  showClustering = false,
  showHeatmap = false,
}) => {
  const [geoJsonData, setGeoJsonData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  
  const feedUrls = {
    hour: 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson',
    day: 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson',
    week: 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson',
  };
  
  useEffect(() => {
    const fetchGeoJson = async () => {
      try {
        setLoading(true);
        setError(null);
        
        const url = feedUrls[feedType] || feedUrls.day;
        const response = await fetch(url);
        
        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        setGeoJsonData(data);
      } catch (err) {
        console.error('Error fetching GeoJSON:', err);
        setError(err.message || 'Failed to fetch earthquake data');
      } finally {
        setLoading(false);
      }
    };
    
    fetchGeoJson();
  }, [feedType]);
  
  if (loading) {
    return (
      <div className="flex items-center justify-center h-full bg-gray-100">
        <div className="text-center">
          <div className="inline-block animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600 mb-2"></div>
          <p className="text-gray-600">Loading earthquake data...</p>
        </div>
      </div>
    );
  }
  
  if (error) {
    return (
      <div className="flex items-center justify-center h-full bg-gray-100">
        <div className="text-center p-4 bg-red-50 border border-red-200 rounded-lg">
          <p className="text-red-800 font-semibold">Error loading map data</p>
          <p className="text-red-600 text-sm mt-2">{error}</p>
          <button
            onClick={() => window.location.reload()}
            className="mt-4 px-4 py-2 bg-red-600 text-white rounded hover:bg-red-700"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }
  
  return (
    <div className="h-[80vh] w-full">
      <MapContainer
        center={[20, 0]}
        zoom={2}
        style={{ height: '100%', width: '100%' }}
      >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      <MapUpdater geoJsonData={geoJsonData} minMagnitude={minMagnitude} />
      <GeoJsonLayer
        data={geoJsonData}
        minMagnitude={minMagnitude}
        showClustering={showClustering}
        showHeatmap={showHeatmap}
      />
    </MapContainer>
    </div>
  );
};

export default EqMap;

