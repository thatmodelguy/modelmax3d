export type TileUnit = 'in' | 'ft';

const INCHES_PER_FOOT = 12;

export function clampTileSize(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? Math.max(0.1, Math.min(10000, value)) : fallback;
}

export function tileUnitSuffix(unit: TileUnit): string {
  return unit === 'ft' ? 'ft' : 'in';
}

export function fromDisplayTileSize(value: number, unit: TileUnit): number {
  return unit === 'ft' ? value * INCHES_PER_FOOT : value;
}

export function formatTileSize(inches: number, unit: TileUnit): string {
  const value = unit === 'ft' ? inches / INCHES_PER_FOOT : inches;
  return String(Number(value.toFixed(4)));
}

export function applyTileUnitInput(input: HTMLInputElement, unit: TileUnit): void {
  input.min = unit === 'ft' ? '0.01' : '0.1';
  input.step = unit === 'ft' ? '0.01' : '0.1';
}
