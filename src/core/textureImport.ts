import type { TextureMapKey } from '../view/textures';

export interface DetectedTextureSet {
  name: string;
  /** File index for each detected map. */
  maps: Partial<Record<TextureMapKey, number>>;
}

const MAP_TOKENS: Record<string, TextureMapKey> = {
  basecolor: 'baseColor',
  basecolour: 'baseColor',
  albedo: 'baseColor',
  diffuse: 'baseColor',
  color: 'baseColor',
  colour: 'baseColor',
  col: 'baseColor',
  bc: 'baseColor',
  diff: 'baseColor',
  normal: 'normal',
  normals: 'normal',
  nrm: 'normal',
  nor: 'normal',
  n: 'normal',
  roughness: 'roughness',
  rough: 'roughness',
  rgh: 'roughness',
  r: 'roughness',
  metalness: 'metalness',
  metallic: 'metalness',
  metal: 'metalness',
  met: 'metalness',
  m: 'metalness',
  ao: 'ao',
  ambientocclusion: 'ao',
  occlusion: 'ao',
  occ: 'ao',
  ambient: 'ao',
  height: 'height',
  displacement: 'height',
  disp: 'height',
  bump: 'height',
  h: 'height',
};

const PAIR_TOKENS: Record<string, TextureMapKey> = {
  basecolor: 'baseColor',
  basecolour: 'baseColor',
  ambientocclusion: 'ao',
};

function stemOf(filename: string): string {
  return filename.replace(/\.[^.]+$/, '');
}

function splitTokens(stem: string): string[] {
  return stem.split(/[^a-zA-Z0-9]+/).filter(Boolean);
}

interface MapTokenMatch {
  kind: TextureMapKey;
  start: number;
  count: 1 | 2;
}

/** Find the first map word in a file name, checking joined pairs first. */
function findMapToken(tokens: string[]): MapTokenMatch | null {
  const lower = tokens.map((token) => token.toLowerCase());
  for (let i = 0; i + 1 < lower.length; i++) {
    const kind = PAIR_TOKENS[`${lower[i]}${lower[i + 1]}`];
    if (kind) return { kind, start: i, count: 2 };
  }
  for (let i = 0; i < lower.length; i++) {
    const kind = MAP_TOKENS[lower[i]];
    if (kind) return { kind, start: i, count: 1 };
  }
  return null;
}

/** Guess which PBR map a file is from its name. */
export function guessTextureMapKind(filename: string): TextureMapKey | null {
  return findMapToken(splitTokens(stemOf(filename)))?.kind ?? null;
}

/**
 * Group chosen image files into texture sets and guess each map from the file name.
 * A file with no map word in its name is treated as a base color image.
 */
export function detectTextureSets(filenames: string[]): DetectedTextureSet[] {
  const sets = new Map<string, DetectedTextureSet>();
  for (let i = 0; i < filenames.length; i++) {
    const stem = stemOf(filenames[i]);
    const tokens = splitTokens(stem);
    const match = findMapToken(tokens);
    const baseTokens = match
      ? tokens.filter((_, index) => index < match.start || index >= match.start + match.count)
      : tokens;
    const baseName = baseTokens.length > 0 ? baseTokens.join(' ') : stem;
    const key = baseName.toLowerCase();
    let set = sets.get(key);
    if (!set) {
      set = { name: baseName, maps: {} };
      sets.set(key, set);
    }
    const mapKind = match?.kind ?? 'baseColor';
    if (set.maps[mapKind] !== undefined) {
      let n = 2;
      let nextKey = `${key} (${n})`;
      while (sets.has(nextKey)) {
        n++;
        nextKey = `${key} (${n})`;
      }
      set = { name: `${baseName} (${n})`, maps: {} };
      sets.set(nextKey, set);
    }
    set.maps[mapKind] = i;
  }
  return [...sets.values()];
}
