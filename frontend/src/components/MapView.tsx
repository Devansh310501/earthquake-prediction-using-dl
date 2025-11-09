import { useEffect, useState } from 'react';
import { MapContainer, TileLayer, Marker, Popup, Circle, useMap } from 'react-leaflet';
import L from 'leaflet';
import type { HistoryRecord, RiskZone } from '../types';

// Fix for default marker icon
delete (L.Icon.Default.prototype as any)._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-shadow.png',
});

interface MapViewProps {
  historyRecords?: HistoryRecord[];
  riskZones?: RiskZone[];
  showRiskZones?: boolean;
  center?: [number, number];
  zoom?: number;
}

const MapView = ({
  historyRecords = [],
  riskZones = [],
  showRiskZones = false,
  center = [28.6, 77.2],
  zoom = 5,
}: MapViewProps) => {
  const getMagnitudeColor = (mag: number): string => {
    if (mag < 3.0) return '#10b981'; // green
    if (mag < 4.0) return '#f59e0b'; // yellow
    if (mag < 5.0) return '#ef4444'; // red
    return '#991b1b'; // dark red
  };

  const getRiskColor = (risk: string): string => {
    const riskMap: { [key: string]: string } = {
      Low: '#10b981',
      Moderate: '#f59e0b',
      High: '#ef4444',
      Severe: '#991b1b',
    };
    return riskMap[risk] || '#6b7280';
  };

  return (
    <div className="w-full h-full rounded-lg overflow-hidden shadow-lg">
      <MapContainer
        center={center}
        zoom={zoom}
        style={{ height: '100%', width: '100%' }}
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        
        {/* History markers */}
        {historyRecords.map((record, index) => (
          <Marker
            key={`history-${index}`}
            position={[record.latitude, record.longitude]}
          >
            <Popup>
              <div>
                <p className="font-semibold">Magnitude: {record.mag.toFixed(2)}</p>
                <p>Depth: {record.depth.toFixed(1)} km</p>
                <p>Date: {new Date(record.timestamp).toLocaleDateString()}</p>
              </div>
            </Popup>
            <Circle
              center={[record.latitude, record.longitude]}
              radius={record.depth * 1000} // Convert km to meters
              pathOptions={{
                color: getMagnitudeColor(record.mag),
                fillColor: getMagnitudeColor(record.mag),
                fillOpacity: 0.3,
              }}
            />
          </Marker>
        ))}

        {/* Risk zones */}
        {showRiskZones &&
          riskZones.map((zone, index) => (
            <Circle
              key={`risk-${index}`}
              center={[zone.lat, zone.lon]}
              radius={50000} // 50km radius
              pathOptions={{
                color: getRiskColor(zone.risk_label),
                fillColor: getRiskColor(zone.risk_label),
                fillOpacity: 0.4,
              }}
            >
              <Popup>
                <div>
                  <p className="font-semibold">Risk: {zone.risk_label}</p>
                  <p>Avg Magnitude: {zone.avg_magnitude.toFixed(2)}</p>
                  <p>Confidence: {(zone.confidence * 100).toFixed(1)}%</p>
                </div>
              </Popup>
            </Circle>
          ))}
      </MapContainer>
    </div>
  );
};

export default MapView;

