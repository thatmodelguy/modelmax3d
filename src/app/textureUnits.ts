import {
  formatDisplayLength,
  fromDisplayLength,
  lengthUnitLabel,
  lengthUnitsForSystem,
  type LengthUnit,
  type UnitSystem,
} from '../core/units';

export type TileUnit = LengthUnit;

export function clampTileSize(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? Math.max(0.1, Math.min(10000, value)) : fallback;
}

export function tileUnitSuffix(unit: TileUnit): string {
  return unit;
}

export function tileUnitLabel(unit: TileUnit): string {
  return lengthUnitLabel(unit);
}

export function tileUnitsForSystem(system: UnitSystem): TileUnit[] {
  return lengthUnitsForSystem(system);
}

export function defaultTileUnitForSystem(system: UnitSystem): TileUnit {
  return system === 'metric' ? 'cm' : 'in';
}

export function fromDisplayTileSize(value: number, unit: TileUnit): number {
  return fromDisplayLength(value, unit);
}

export function formatTileSize(inches: number, unit: TileUnit): string {
  return formatDisplayLength(inches, unit, 4);
}

export function applyTileUnitInput(input: HTMLInputElement, unit: TileUnit): void {
  input.min = unit === 'ft' || unit === 'm' ? '0.01' : '0.1';
  input.step = unit === 'ft' || unit === 'm' ? '0.01' : '0.1';
}

/** One texture tile dimension for palette cards. */
export function formatTileSizeLabel(inches: number, system: UnitSystem): string {
  if (system === 'metric') return `${formatTileSize(inches, 'cm')} cm`;
  return `${Number(inches.toFixed(4))}"`;
}

/** Tile size text for palette cards: 24" or 60.96 × 30.48 cm. */
export function formatTileMeta(width: number, height: number, system: UnitSystem): string {
  if (Math.abs(width - height) < 1e-6) return formatTileSizeLabel(width, system);
  return `${formatTileSizeLabel(width, system)} × ${formatTileSizeLabel(height, system)}`;
}
