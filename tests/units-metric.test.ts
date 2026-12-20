import { describe, expect, it } from 'vitest';
import {
  clampGridSpacing,
  defaultGridUnit,
  formatDisplayLength,
  formatInches,
  formatLength,
  fromDisplayLength,
  gridUnitsForSystem,
  lengthUnitsForSystem,
  parseLength,
  parseLengthList,
} from '../src/core/units';
import {
  defaultTileUnitForSystem,
  formatTileMeta,
  formatTileSize,
  fromDisplayTileSize,
  tileUnitsForSystem,
} from '../src/app/textureUnits';

describe('metric units', () => {
  it('parses metric input and converts it to model inches', () => {
    expect(parseLength('50.8 cm', 'metric')).toBeCloseTo(20, 6);
    expect(parseLength('25.4 cm', 'metric')).toBeCloseTo(10, 6);
    expect(parseLength('254 mm', 'metric')).toBeCloseTo(10, 6);
    expect(parseLength('2 m', 'metric')).toBeCloseTo(78.740157, 5);
    expect(parseLength('1 m 50 cm', 'metric')).toBeCloseTo(150 / 2.54, 5);
    expect(parseLength('10', 'metric')).toBeCloseTo(10 / 2.54, 6);
    expect(parseLength('10', 'imperial')).toBe(10);
    expect(parseLength('50.8 cm', 'imperial')).toBeCloseTo(20, 6);
    expect(parseLengthList('30 cm, 60 cm', 'metric')).toEqual([
      expect.closeTo(30 / 2.54, 6),
      expect.closeTo(60 / 2.54, 6),
    ]);
  });

  it('formats lengths and tool values in metric', () => {
    expect(formatLength(48, 4, 'metric')).toBe('121.92 cm');
    expect(formatLength(42, 2, 'metric')).toBe('106.68 cm');
    expect(formatLength(-18, 2, 'metric')).toBe('-45.72 cm');
    expect(formatLength(0, 2, 'metric')).toBe('0 cm');
    expect(formatInches(24, 2, 'metric')).toBe('60.96 cm');
    expect(formatInches(24, 2, 'imperial')).toBe('24"');
    expect(formatDisplayLength(12, 'ft')).toBe('1');
    expect(formatDisplayLength(1, 'cm')).toBe('2.54');
    expect(fromDisplayLength(1, 'm')).toBeCloseTo(39.370079, 5);
  });

  it('offers unit choices and converts grid spacing values', () => {
    expect(lengthUnitsForSystem('imperial')).toEqual(['in', 'ft']);
    expect(lengthUnitsForSystem('metric')).toEqual(['cm', 'm']);
    expect(gridUnitsForSystem('metric')).toEqual(['m', 'cm']);
    expect(defaultGridUnit(12, 'imperial')).toBe('ft');
    expect(defaultGridUnit(1, 'imperial')).toBe('in');
    expect(defaultGridUnit(12, 'metric')).toBe('cm');
    expect(defaultGridUnit(120, 'metric')).toBe('m');
    expect(clampGridSpacing(0.01)).toBe(0.25);
    expect(clampGridSpacing(1000)).toBe(240);
  });
});

describe('texture tile units', () => {
  it('converts tile sizes between display units and model inches', () => {
    expect(fromDisplayTileSize(2, 'ft')).toBe(24);
    expect(fromDisplayTileSize(60.96, 'cm')).toBeCloseTo(24, 6);
    expect(fromDisplayTileSize(0.6096, 'm')).toBeCloseTo(24, 5);
    expect(formatTileSize(24, 'cm')).toBe('60.96');
    expect(formatTileSize(24, 'm')).toBe('0.6096');
  });

  it('formats palette tile sizes in both unit systems', () => {
    expect(formatTileMeta(24, 24, 'imperial')).toBe('24"');
    expect(formatTileMeta(24, 12, 'imperial')).toBe('24" × 12"');
    expect(formatTileMeta(24, 24, 'metric')).toBe('60.96 cm');
    expect(formatTileMeta(24, 12, 'metric')).toBe('60.96 cm × 30.48 cm');
    expect(tileUnitsForSystem('imperial')).toEqual(['in', 'ft']);
    expect(tileUnitsForSystem('metric')).toEqual(['cm', 'm']);
    expect(defaultTileUnitForSystem('metric')).toBe('cm');
    expect(defaultTileUnitForSystem('imperial')).toBe('in');
  });
});
