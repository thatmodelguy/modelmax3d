/** Font metadata needed from the Local Font Access API. */
export interface LocalFontData {
  family: string;
}

interface LocalFontWindow extends Window {
  queryLocalFonts?: () => Promise<LocalFontData[]>;
}

/** Common fonts used when the browser cannot list local fonts. */
export const FALLBACK_TEXT_FONTS: readonly string[] = [
  'Arial',
  'Calibri',
  'Cambria',
  'Consolas',
  'Courier New',
  'Georgia',
  'Impact',
  'Segoe UI',
  'Tahoma',
  'Times New Roman',
  'Trebuchet MS',
  'Verdana',
];

/** Unique, case-insensitive sorted font family names from local font data. */
export function uniqueFontFamilies(fonts: readonly LocalFontData[]): string[] {
  const seen = new Set<string>();
  const families: string[] = [];
  for (const font of fonts) {
    const family = typeof font?.family === 'string' ? font.family.trim() : '';
    if (!family) continue;
    const key = family.toLocaleLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    families.push(family);
  }
  families.sort((a, b) => a.localeCompare(b, undefined, { sensitivity: 'base' }));
  return families;
}

/**
 * Ask the browser for installed font families. Returns null when the Local Font
 * Access API is not available. Call this from a user gesture.
 */
export function queryLocalFontFamilies(): Promise<string[]> | null {
  if (typeof window === 'undefined') return null;
  const query = (window as LocalFontWindow).queryLocalFonts;
  if (typeof query !== 'function') return null;
  try {
    return query.call(window).then(uniqueFontFamilies);
  } catch {
    return null;
  }
}
