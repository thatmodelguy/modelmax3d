/**
 * Length input and output. The model stores all lengths in inches.
 * Imperial input accepts: 48", 4', 3' 6", 3.5', 48in, 4ft, plain numbers (inches).
 * Metric input accepts: 50 cm, 500 mm, 2 m, plain numbers (centimeters).
 * Explicit unit suffixes work in both unit systems.
 */

export type UnitSystem = 'imperial' | 'metric';
export type LengthUnit = 'in' | 'ft' | 'cm' | 'm';

export const MIN_GRID_SPACING = 0.25;
export const MAX_GRID_SPACING = 240;

const FOOT_UNITS = new Set(["'", 'ft', 'feet', 'foot']);
const INCH_UNITS = new Set(['"', 'in', 'inch', 'inches']);
const MM_UNITS = new Set(['mm', 'millimeter', 'millimeters']);
const CM_UNITS = new Set(['cm', 'centimeter', 'centimeters']);
const METER_UNITS = new Set(['m', 'meter', 'meters', 'metre', 'metres']);

const INCHES_PER_FOOT = 12;
const CM_PER_INCH = 2.54;

export function isUnitSystem(value: unknown): value is UnitSystem {
  return value === 'imperial' || value === 'metric';
}

/** Inches in one unit of the given length unit. */
export function lengthUnitFactor(unit: LengthUnit): number {
  switch (unit) {
    case 'ft':
      return INCHES_PER_FOOT;
    case 'cm':
      return 1 / CM_PER_INCH;
    case 'm':
      return 100 / CM_PER_INCH;
    default:
      return 1;
  }
}

/** Selectable length units for the unit system. */
export function lengthUnitsForSystem(system: UnitSystem): LengthUnit[] {
  return system === 'metric' ? ['cm', 'm'] : ['in', 'ft'];
}

/** Selectable grid spacing units for the unit system, largest first. */
export function gridUnitsForSystem(system: UnitSystem): LengthUnit[] {
  return system === 'metric' ? ['m', 'cm'] : ['ft', 'in'];
}

/** Unit to show for a grid spacing value in the chosen unit system. */
export function defaultGridUnit(inches: number, system: UnitSystem): LengthUnit {
  if (system === 'metric') return inches * CM_PER_INCH >= 100 ? 'm' : 'cm';
  return inches >= INCHES_PER_FOOT ? 'ft' : 'in';
}

export function lengthUnitLabel(unit: LengthUnit): string {
  switch (unit) {
    case 'ft':
      return 'Feet';
    case 'cm':
      return 'Centimeters';
    case 'm':
      return 'Meters';
    default:
      return 'Inches';
  }
}

export function lengthUnitSuffix(unit: LengthUnit): string {
  return unit;
}

export function toDisplayLength(inches: number, unit: LengthUnit): number {
  return inches / lengthUnitFactor(unit);
}

export function fromDisplayLength(value: number, unit: LengthUnit): number {
  return value * lengthUnitFactor(unit);
}

/** Format a length in a specific unit without the suffix, for editable inputs. */
export function formatDisplayLength(inches: number, unit: LengthUnit, decimals = 4): string {
  const rounded = Number(toDisplayLength(inches, unit).toFixed(decimals));
  return String(Math.abs(rounded) < 1e-12 ? 0 : rounded);
}

export function clampGridSpacing(inches: number): number {
  return Math.max(MIN_GRID_SPACING, Math.min(MAX_GRID_SPACING, inches));
}

export function normalizeUnitText(input: string): string {
  return input
    .trim()
    .toLowerCase()
    .replace(/[\u2019\u2032]/g, "'")
    .replace(/[\u201d\u2033]/g, '"')
    .replace(/\u00a0/g, ' ');
}

/** Parse one length. Returns inches, or null when the text is not a length. */
export function parseLength(input: string, system: UnitSystem = 'imperial'): number | null {
  let s = normalizeUnitText(input);
  if (!s) return null;
  let sign = 1;
  if (s.startsWith('-')) {
    sign = -1;
    s = s.slice(1).trim();
  } else if (s.startsWith('+')) {
    s = s.slice(1).trim();
  }
  if (s.includes('-')) return null;

  const token =
    /\s*(\d+\.?\d*|\.\d+)\s*(?:(millimeters?|centimeters?|meters?|metres?|feet|foot|inches|inch|mm|cm|ft|in|m|'|")\s*)?/y;
  let total = 0;
  let count = 0;
  let pos = 0;
  while (pos < s.length) {
    token.lastIndex = pos;
    const m = token.exec(s);
    if (!m) break;
    const value = parseFloat(m[1]);
    const unit = m[2];
    if (unit && FOOT_UNITS.has(unit)) total += value * INCHES_PER_FOOT;
    else if (unit && INCH_UNITS.has(unit)) total += value;
    else if (unit && MM_UNITS.has(unit)) total += value / (CM_PER_INCH * 10);
    else if (unit && CM_UNITS.has(unit)) total += value / CM_PER_INCH;
    else if (unit && METER_UNITS.has(unit)) total += (value * 100) / CM_PER_INCH;
    else if (!unit) total += system === 'metric' ? value / CM_PER_INCH : value;
    else return null;
    count++;
    pos = token.lastIndex;
  }
  if (count === 0) return null;
  if (s.slice(pos).trim() !== '') return null;
  return sign * total;
}

/**
 * Parse a list of lengths. Commas separate values ("24, 36, 48" or "2', 3', 4'").
 * Without commas, whitespace separates values ("24 36 48").
 */
export function parseLengthList(input: string, system: UnitSystem = 'imperial'): number[] | null {
  const t = input.trim();
  if (!t) return null;
  const parts = t.includes(',')
    ? t.split(',').map((p) => p.trim())
    : t.split(/\s+/);
  if (parts.some((p) => p.length === 0)) return null;
  const out: number[] = [];
  for (const part of parts) {
    const v = parseLength(part, system);
    if (v === null) return null;
    out.push(v);
  }
  return out;
}

/** Format inches in the selected unit system. Imperial: 42 -> 3' 6"; metric: 42 -> 106.68 cm. */
export function formatLength(inches: number, decimals = 4, system: UnitSystem = 'imperial'): string {
  const sign = inches < 0 ? '-' : '';
  if (system === 'metric') {
    const places = Math.max(2, Math.min(4, Math.round(decimals)));
    const rounded = Number((Math.abs(inches) * CM_PER_INCH).toFixed(places));
    return `${sign}${String(Math.abs(rounded) < 1e-12 ? 0 : rounded)} cm`;
  }
  const rounded = Number(Math.abs(inches).toFixed(decimals));
  const feet = Math.floor(rounded / 12 + 1e-9);
  const rem = Number((rounded - feet * 12).toFixed(decimals));
  const trim = (n: number) => String(n);
  if (feet === 0) return `${sign}${trim(rem)}"`;
  if (rem === 0) return `${sign}${feet}'`;
  return `${sign}${feet}' ${trim(rem)}"`;
}

/** Format inches in compact form. Imperial: 42 -> 42.00"; metric: 42 -> 106.68 cm. */
export function formatInches(inches: number, places = 2, system: UnitSystem = 'imperial'): string {
  const sign = inches < 0 ? '-' : '';
  const value = Number((Math.abs(inches) * (system === 'metric' ? CM_PER_INCH : 1)).toFixed(places));
  return `${sign}${Math.abs(value) < 1e-12 ? 0 : value}${system === 'metric' ? ' cm' : '"'}`;
}
