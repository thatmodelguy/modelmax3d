import {
  buildProjectFile,
  bytesToBase64,
  type ProjectColorData,
  type ProjectTextureData,
} from '../core/projectFile';
import { WINDOW_MATERIALS } from '../core/window';
import type { Scene } from '../core/scene';
import {
  BASIC_COLORS,
  TEXTURE_MAP_KEYS,
  type TexturePalette,
} from '../view/textures';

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
    const texture: ProjectTextureData = {
      id: entry.id,
      name: entry.name,
      category: entry.category,
      tileWidth: entry.tileWidth,
      tileHeight: entry.tileHeight,
      lockTile: entry.lockTile,
      files,
    };
    if (entry.opacity < 1) texture.opacity = entry.opacity;
    if (entry.tint) texture.tint = entry.tint;
    if (entry.doubleSided) texture.doubleSided = true;
    if (entry.cutout) texture.cutout = true;
    textures.push(texture);
  }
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
  return { textures, colors };
}

/** Build the JSON text and file name for the saved project. */
export async function createProjectFile(
  scene: Scene,
  projectName: string,
  palette: TexturePalette,
): Promise<{ filename: string; text: string }> {
  const name = sanitizeFileName(projectName);
  const { textures, colors } = await collectProjectPaletteData(palette);
  return {
    filename: `${name}.modelmax.json`,
    text: buildProjectFile(scene, name, textures, colors),
  };
}
