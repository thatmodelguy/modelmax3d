import { PROJECT_FORMAT, PROJECT_VERSION, type ProjectColorData } from '../core/projectFile';
import { WINDOW_MATERIALS } from '../core/window';
import type { Scene } from '../core/scene';
import { BASIC_COLORS, type TexturePalette } from '../view/textures';

/**
 * Text chunk size for streamed project saves. Scene text is written in pieces
 * so a large model does not build one huge string at once.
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

/**
 * Project files store geometry and project colors only. Texture images live in
 * the program texture library, so they are never copied into a project file.
 */
export async function collectProjectPaletteData(
  palette: TexturePalette,
): Promise<{ textures: never[]; colors: ProjectColorData[] }> {
  return { textures: [], colors: collectProjectColors(palette) };
}

/**
 * Build the JSON text of a project file in pieces. A project file holds the
 * scene geometry and custom colors. It does not embed texture images; the
 * program texture library holds those.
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
  yield ',"textures":[]';
  if (colors.length > 0) yield `,"colors":${JSON.stringify(colors)}`;
  yield '}';
}
