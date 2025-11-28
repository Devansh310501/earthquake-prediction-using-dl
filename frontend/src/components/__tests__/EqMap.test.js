import { describe, it, expect } from 'vitest';
import { riskScore, parseGeoJsonData } from '../EqMap';

describe('riskScore', () => {
  it('should calculate risk score correctly for high magnitude shallow earthquake', () => {
    const score = riskScore(7.5, 5);
    expect(score).toBeGreaterThanOrEqual(70);
    expect(score).toBeLessThanOrEqual(100);
  });

  it('should calculate risk score correctly for low magnitude deep earthquake', () => {
    const score = riskScore(2.0, 100);
    expect(score).toBeLessThan(30);
  });

  it('should return 0 for invalid inputs', () => {
    expect(riskScore(null, 10)).toBe(0);
    expect(riskScore(5, undefined)).toBe(0);
    expect(riskScore('invalid', 10)).toBe(0);
    expect(riskScore(5, 'invalid')).toBe(0);
  });

  it('should handle very high magnitude', () => {
    const score = riskScore(10, 1);
    expect(score).toBe(100); // Should cap at 100
  });

  it('should handle very deep earthquakes', () => {
    const score = riskScore(5.0, 200);
    expect(score).toBeLessThan(80); // Deep earthquakes have lower risk
  });

  it('should give higher score for shallow earthquakes', () => {
    const shallowScore = riskScore(5.0, 5);
    const deepScore = riskScore(5.0, 100);
    expect(shallowScore).toBeGreaterThan(deepScore);
  });

  it('should handle edge cases for depth thresholds', () => {
    const score1 = riskScore(5.0, 9.9); // Just below 10km
    const score2 = riskScore(5.0, 10.1); // Just above 10km
    expect(score1).toBeGreaterThan(score2);
  });
});

describe('parseGeoJsonData', () => {
  it('should filter features by minimum magnitude', () => {
    const geoJsonData = {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { mag: 2.5, depth: 10 },
          geometry: { type: 'Point', coordinates: [0, 0] },
        },
        {
          type: 'Feature',
          properties: { mag: 4.5, depth: 15 },
          geometry: { type: 'Point', coordinates: [1, 1] },
        },
        {
          type: 'Feature',
          properties: { mag: 3.0, depth: 20 },
          geometry: { type: 'Point', coordinates: [2, 2] },
        },
      ],
    };

    const filtered = parseGeoJsonData(geoJsonData, 3.0);
    expect(filtered.features).toHaveLength(2);
    expect(filtered.features.every(f => f.properties.mag >= 3.0)).toBe(true);
  });

  it('should return empty feature collection for null/undefined input', () => {
    expect(parseGeoJsonData(null, 0)).toEqual({
      type: 'FeatureCollection',
      features: [],
    });
    expect(parseGeoJsonData(undefined, 0)).toEqual({
      type: 'FeatureCollection',
      features: [],
    });
  });

  it('should return empty feature collection for data without features', () => {
    const invalidData = { type: 'FeatureCollection' };
    const result = parseGeoJsonData(invalidData, 0);
    expect(result.features).toEqual([]);
  });

  it('should handle features without magnitude property', () => {
    const geoJsonData = {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { depth: 10 },
          geometry: { type: 'Point', coordinates: [0, 0] },
        },
        {
          type: 'Feature',
          properties: { mag: 4.5 },
          geometry: { type: 'Point', coordinates: [1, 1] },
        },
      ],
    };

    const filtered = parseGeoJsonData(geoJsonData, 0);
    expect(filtered.features).toHaveLength(1);
    expect(filtered.features[0].properties.mag).toBe(4.5);
  });

  it('should preserve all features when minMagnitude is 0', () => {
    const geoJsonData = {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { mag: 1.0 },
          geometry: { type: 'Point', coordinates: [0, 0] },
        },
        {
          type: 'Feature',
          properties: { mag: 2.0 },
          geometry: { type: 'Point', coordinates: [1, 1] },
        },
      ],
    };

    const filtered = parseGeoJsonData(geoJsonData, 0);
    expect(filtered.features).toHaveLength(2);
  });

  it('should handle non-numeric magnitude values', () => {
    const geoJsonData = {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { mag: 'invalid' },
          geometry: { type: 'Point', coordinates: [0, 0] },
        },
        {
          type: 'Feature',
          properties: { mag: 4.5 },
          geometry: { type: 'Point', coordinates: [1, 1] },
        },
      ],
    };

    const filtered = parseGeoJsonData(geoJsonData, 0);
    expect(filtered.features).toHaveLength(1);
  });
});

