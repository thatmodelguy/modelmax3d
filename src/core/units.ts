/**
 * Length input and output. The model stores all lengths in inches.
 * Accepted input: 48", 4', 3' 6", 3.5', 48in, 4ft, plain numbers (inches).
 */

const FOOT_UNITS = new Set(["'", 'ft', 'feet', 'foot']);
const INCH_UNITS = new Set(['"', 'in', 'inch', 'inches']);

export function normalizeUnitText(input: string): string {
  return input
    .trim()
    .toLowerCase()
    .replace(/[\u2019\u2032]/g, "'")
    .replace(/[\u201d\u2033]/g, '"')
    .replace(/\u00a0/g, ' ');
}

/** Parse one length. Returns inches, or null when the text is not a length. */
export function parseLength(input: string): number | null {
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

  const token = /\s*(\d+\.?\d*|\.\d+)\s*(?:(feet|foot|ft|inches|inch|in|'|")\s*)?/y;
  let total = 0;
  let count = 0;
  let pos = 0;
  while (pos < s.length) {
    token.lastIndex = pos;
    const m = token.exec(s);
    if (!m) break;
    const value = parseFloat(m[1]);
    const unit = m[2];
    if (unit && FOOT_UNITS.has(unit)) total += value * 12;
    else if (!unit || INCH_UNITS.has(unit)) total += value;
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
export function parseLengthList(input: string): number[] | null {
  const t = input.trim();
  if (!t) return null;
  const parts = t.includes(',')
    ? t.split(',').map((p) => p.trim())
    : t.split(/\s+/);
  if (parts.some((p) => p.length === 0)) return null;
  const out: number[] = [];
  for (const part of parts) {
    const v = parseLength(part);
    if (v === null) return null;
    out.push(v);
  }
  return out;
}

/** Format inches as feet and inches, for example 42 -> 3' 6". */
export function formatLength(inches: number, decimals = 4): string {
  const sign = inches < 0 ? '-' : '';
  const rounded = Number(Math.abs(inches).toFixed(decimals));
  const feet = Math.floor(rounded / 12 + 1e-9);
  const rem = Number((rounded - feet * 12).toFixed(decimals));
  const trim = (n: number) => String(n);
  if (feet === 0) return `${sign}${trim(rem)}"`;
  if (rem === 0) return `${sign}${feet}'`;
  return `${sign}${feet}' ${trim(rem)}"`;
}

/** Format inches as decimal inches, for example 42 -> 42.00". */
export function formatInches(inches: number, places = 2): string {
  const v = Number(inches.toFixed(places));
  return `${v}"`;
}
