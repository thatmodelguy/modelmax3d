import type { TextureMapKey } from '../view/textures';
import { splitLooseEdgesAtVertices } from './ops';
import { Scene } from './scene';

export const PROJECT_FORMAT = 'modelmax3d-project';
export const PROJECT_VERSION = 1;

export interface ProjectTextureFile {
  type: string;
  data: string;
}

export interface ProjectTextureData {
  id: string;
  name: string;
  category?: string;
  tileWidth: number;
  tileHeight: number;
  lockTile: boolean;
  /** Opacity from 0 to 1. Missing or 1 means opaque. */
  opacity?: number;
  /** Colorized tint color (#rrggbb) multiplied with the image when not baked. */
  tint?: string;
  /** True to draw the texture on both sides (reference image planes). */
  doubleSided?: boolean;
  /** True to discard transparent image pixels (alpha cutout). */
  cutout?: boolean;
  files: Partial<Record<TextureMapKey, ProjectTextureFile>>;
}

export interface ProjectColorData {
  id: string;
  name: string;
  color: string;
  /** Opacity from 0 to 1. Missing or 1 means opaque. */
  opacity?: number;
}

export interface ProjectFileData {
  format: typeof PROJECT_FORMAT;
  version: typeof PROJECT_VERSION;
  name: string;
  scene: unknown;
  textures: ProjectTextureData[];
  colors?: ProjectColorData[];
}

const TEXTURE_KEYS: TextureMapKey[] = ['baseColor', 'normal', 'roughness', 'metalness', 'ao', 'height'];

function cleanName(raw: unknown, fallback: string): string {
  return typeof raw === 'string' && raw.trim() ? raw.trim() : fallback;
}

function cleanTile(raw: unknown, fallback: number): number {
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? Math.max(0.1, Math.min(10000, value)) : fallback;
}

function isValidBase64(value: string): boolean {
  return value.length > 0 && value.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(value);
}

function parseOpacity(raw: unknown): number | undefined {
  const value = Number(raw);
  if (raw === undefined || raw === null || raw === '' || !Number.isFinite(value)) return undefined;
  return Math.max(0, Math.min(1, value));
}

function parseTextures(raw: unknown): ProjectTextureData[] {
  if (!Array.isArray(raw)) return [];
  const out: ProjectTextureData[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const id = typeof record.id === 'string' ? record.id.trim() : '';
    const filesRaw = record.files;
    if (!id || seen.has(id) || !filesRaw || typeof filesRaw !== 'object') continue;
    const files: Partial<Record<TextureMapKey, ProjectTextureFile>> = {};
    const source = filesRaw as Record<string, unknown>;
    for (const key of TEXTURE_KEYS) {
      const entry = source[key];
      if (!entry || typeof entry !== 'object') continue;
      const file = entry as Record<string, unknown>;
      if (typeof file.data !== 'string' || !isValidBase64(file.data)) continue;
      files[key] = {
        type: typeof file.type === 'string' && file.type ? file.type : 'application/octet-stream',
        data: file.data,
      };
    }
    if (!files.baseColor) continue;
    seen.add(id);
    const lockTile = record.lockTile === true;
    const tileWidth = cleanTile(record.tileWidth, 24);
    const category = typeof record.category === 'string' && record.category.trim() ? record.category.trim() : undefined;
    const opacity = parseOpacity(record.opacity);
    const tintRaw = typeof record.tint === 'string' ? record.tint.trim() : '';
    const tint = /^#[0-9a-fA-F]{6}$/.test(tintRaw) ? tintRaw.toLowerCase() : undefined;
    const texture: ProjectTextureData = {
      id,
      name: cleanName(record.name, 'Texture'),
      category,
      tileWidth,
      tileHeight: lockTile ? tileWidth : cleanTile(record.tileHeight, 24),
      lockTile,
      files,
    };
    if (opacity !== undefined) texture.opacity = opacity;
    if (tint) texture.tint = tint;
    if (record.doubleSided === true) texture.doubleSided = true;
    if (record.cutout === true) texture.cutout = true;
    out.push(texture);
  }
  return out;
}

function parseColors(raw: unknown): ProjectColorData[] {
  if (!Array.isArray(raw)) return [];
  const out: ProjectColorData[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const id = typeof record.id === 'string' ? record.id.trim() : '';
    const color = typeof record.color === 'string' ? record.color.trim() : '';
    if (!id || seen.has(id) || !/^#[0-9a-fA-F]{6}$/.test(color)) continue;
    seen.add(id);
    const opacity = parseOpacity(record.opacity);
    const colorItem: ProjectColorData = {
      id,
      name: cleanName(record.name, 'Color'),
      color: color.toLowerCase(),
    };
    if (opacity !== undefined) colorItem.opacity = opacity;
    out.push(colorItem);
  }
  return out;
}

/**
 * Build the JSON text for a Model Max 3-D project file. A project file stores
 * only the scene geometry and custom colors. The `textures` argument is kept
 * for callers of the old API and is ignored: texture images live in the
 * program texture library, not in project files.
 */
export function buildProjectFile(
  scene: Scene,
  name: string,
  textures: ProjectTextureData[] = [],
  colors: ProjectColorData[] = [],
): string {
  void textures;
  const data: ProjectFileData = {
    format: PROJECT_FORMAT,
    version: PROJECT_VERSION,
    name: cleanName(name, 'model'),
    scene: JSON.parse(scene.serialize()),
    textures: [],
  };
  if (colors.length > 0) data.colors = colors;
  return JSON.stringify(data);
}

export interface ParsedProjectFile {
  scene: Scene;
  name: string;
  textures: ProjectTextureData[];
  colors: ProjectColorData[];
}

/**
 * Read a project file. Throws an Error with a short message when the file is not valid.
 * Older project files can contain embedded texture images; read them so those
 * files still open.
 */
export function parseProjectFile(text: string): ParsedProjectFile {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error('The file is not valid JSON.');
  }
  if (!raw || typeof raw !== 'object') throw new Error('This is not a Model Max 3-D project file.');
  const data = raw as Record<string, unknown>;
  if (data.format !== PROJECT_FORMAT) {
    throw new Error('This is not a Model Max 3-D project file.');
  }
  if (data.version !== PROJECT_VERSION) {
    throw new Error('This project file version is not supported.');
  }
  if (!data.scene || typeof data.scene !== 'object') {
    throw new Error('The project file has no model data.');
  }
  const sceneData = data.scene as Record<string, unknown>;
  if (!sceneData.root || typeof sceneData.root !== 'object') {
    throw new Error('The project file model data is damaged.');
  }
  let scene: Scene;
  try {
    scene = Scene.deserialize(JSON.stringify(data.scene));
  } catch {
    throw new Error('The project file model data is damaged.');
  }
  // Split old loose lines where an arc or line end already touches them, so
  // the lines connect and erase or Follow Me can work on single segments.
  const meshes = new Set([scene.root.mesh]);
  for (const def of scene.definitions.values()) meshes.add(def.mesh);
  for (const mesh of meshes) splitLooseEdgesAtVertices(mesh);
  return {
    scene,
    name: cleanName(data.name, 'model'),
    textures: parseTextures(data.textures),
    colors: parseColors(data.colors),
  };
}

/** Encode bytes as base64 for storage in the JSON project file. */
export function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x2000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function base64ToBytes(text: string): Uint8Array {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
