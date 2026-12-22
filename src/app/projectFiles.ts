import {
  PROJECT_FORMAT,
  PROJECT_VERSION,
  bytesToBase64,
  type ProjectColorData,
  type ProjectTextureData,
} from '../core/projectFile';
import { WINDOW_MATERIALS } from '../core/window';
import type { Scene } from '../core/scene';
import {
  BASIC_COLORS,
  TEXTURE_MAP_KEYS,
  type TextureEntry,
  type TexturePalette,
  type TextureMapKey,
} from '../view/textures';

/**
 * Raw image bytes per streamed base64 chunk. A multiple of 3 keeps every chunk a
 * complete base64 group, so the chunks can be joined without re-encoding.
 */
export const PROJECT_SAVE_CHUNK_BYTES = 3 * 256 * 1024;

/** File name from a full or partial project path, without the project extension. */
export function projectBaseName(raw: string): string {
  const trimmed = raw.replace(/\\/g, '/').split('/').pop() ?? raw;
  return trimmed
    .replace(/\.modelmax\.json$/i, '')
    .replace(/\.json$/i, '')
    .replace(/\.(skp|skb)$/i, '')
    .trim() || 'model';
}

/** Safe file name for downloads and exports. */
export function sanitizeFileName(raw: string): string {
  const name = raw.replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '_').trim();
  return name || 'model';
}

/** Project file name for a project title. */
export function projectFileName(projectName: string): string {
  return `${sanitizeFileName(projectName)}.modelmax.json`;
}

/** Download a generated file from the browser. */
export function downloadFile(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function textureMeta(entry: TextureEntry): Omit<ProjectTextureData, 'files'> {
  const texture: Omit<ProjectTextureData, 'files'> = {
    id: entry.id,
    name: entry.name,
    category: entry.category,
    tileWidth: entry.tileWidth,
    tileHeight: entry.tileHeight,
    lockTile: entry.lockTile,
  };
  if (entry.opacity < 1) texture.opacity = entry.opacity;
  if (entry.tint) texture.tint = entry.tint;
  if (entry.doubleSided) texture.doubleSided = true;
  if (entry.cutout) texture.cutout = true;
  return texture;
}

function collectProjectColors(palette: TexturePalette): ProjectColorData[] {
  const colors: ProjectColorData[] = [];
  for (const entry of palette.entries.values()) {
    if (entry.kind !== 'color') continue;
    const opacity = entry.opacity ?? 1;
    const builtin = [...BASIC_COLORS, ...WINDOW_MATERIALS].find((color) => color.id === entry.id);
    const builtinOpacity = builtin && 'opacity' in builtin ? builtin.opacity ?? 1 : 1;
    if (
      builtin &&
      builtin.name === entry.name &&
      builtin.color.toLowerCase() === entry.color.toLowerCase() &&
      builtinOpacity === opacity
    ) {
      continue;
    }
    const color: ProjectColorData = { id: entry.id, name: entry.name, color: entry.color };
    if (opacity < 1) color.opacity = opacity;
    colors.push(color);
  }
  return colors;
}

/** Collect palette textures and non-built-in colors for the project file. */
export async function collectProjectPaletteData(
  palette: TexturePalette,
): Promise<{ textures: ProjectTextureData[]; colors: ProjectColorData[] }> {
  const textures: ProjectTextureData[] = [];
  for (const entry of palette.entries.values()) {
    if (entry.kind !== 'texture') continue;
    const files: ProjectTextureData['files'] = {};
    for (const key of TEXTURE_MAP_KEYS) {
      const blob = entry.files[key];
      if (!blob) continue;
      const bytes = new Uint8Array(await blob.arrayBuffer());
      files[key] = { type: blob.type || 'application/octet-stream', data: bytesToBase64(bytes) };
    }
    if (!files.baseColor) continue;
    textures.push({ ...textureMeta(entry), files });
  }
  return { textures, colors: collectProjectColors(palette) };
}

/** Read one blob part as base64 text without a data URL prefix. */
async function readBlobBase64(blob: Blob): Promise<string> {
  if (typeof FileReader !== 'undefined') {
    const url = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
      reader.onerror = () => reject(reader.error ?? new Error('The texture file could not be read.'));
      reader.readAsDataURL(blob);
    });
    const comma = url.indexOf(',');
    return comma >= 0 ? url.slice(comma + 1) : '';
  }
  const bytes = new Uint8Array(await blob.arrayBuffer());
  return bytesToBase64(bytes);
}

/** Yield the base64 text of a blob in pieces so no huge string is built at once. */
async function* blobBase64Chunks(blob: Blob): AsyncGenerator<string> {
  if (blob.size <= PROJECT_SAVE_CHUNK_BYTES) {
    yield await readBlobBase64(blob);
    return;
  }
  for (let offset = 0; offset < blob.size; offset += PROJECT_SAVE_CHUNK_BYTES) {
    yield await readBlobBase64(blob.slice(offset, offset + PROJECT_SAVE_CHUNK_BYTES));
  }
}

/**
 * Build the JSON text of a project file in pieces. A large project can be saved
 * while the window stays responsive: each texture image is read and encoded in
 * small chunks instead of one long synchronous base64 and JSON pass.
 */
export async function* projectFileChunks(
  scene: Scene,
  projectName: string,
  palette: TexturePalette,
): AsyncGenerator<string> {
  const name = sanitizeFileName(projectName);
  const colors = collectProjectColors(palette);
  const sceneText = scene.serialize();
  yield `{"format":${JSON.stringify(PROJECT_FORMAT)},"version":${PROJECT_VERSION},"name":${JSON.stringify(name)},"scene":`;
  for (let i = 0; i < sceneText.length; i += PROJECT_SAVE_CHUNK_BYTES) {
    yield sceneText.slice(i, i + PROJECT_SAVE_CHUNK_BYTES);
  }
  yield ',"textures":[';
  let firstTexture = true;
  for (const entry of palette.entries.values()) {
    if (entry.kind !== 'texture') continue;
    if (!entry.files.baseColor) continue;
    const head = JSON.stringify(textureMeta(entry));
    yield `${firstTexture ? '' : ','}${head.slice(0, -1)},"files":{`;
    firstTexture = false;
    let firstFile = true;
    for (const key of TEXTURE_MAP_KEYS as TextureMapKey[]) {
      const blob = entry.files[key];
      if (!blob) continue;
      const type = blob.type || 'application/octet-stream';
      yield `${firstFile ? '' : ','}${JSON.stringify(key)}:{"type":${JSON.stringify(type)},"data":"`;
      firstFile = false;
      for await (const piece of blobBase64Chunks(blob)) yield piece;
      yield '"}';
    }
    yield '}}';
  }
  yield ']';
  if (colors.length > 0) yield `,"colors":${JSON.stringify(colors)}`;
  yield '}';
}
