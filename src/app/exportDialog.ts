import {
  buildExportScene,
  DEFAULT_EXPORT_COLOR,
  exportMtl,
  exportObj,
  exportedTextureFiles,
  type ExportMaterialInfo,
  type ExportSceneData,
  type ExportSelection,
  type ExportTextureInfo,
  type ExportUnit,
} from '../core/exportModel';
import { exportFbx } from '../core/fbxExport';
import { bytesToBase64 } from '../core/projectFile';
import type { Scene } from '../core/scene';
import {
  convertTextureForExport,
  exportTextureFileName,
  type ExportTextureFormat,
} from '../core/textureExport';
import { TEXTURE_MAP_KEYS, type TextureMapKey, type TexturePalette } from '../view/textures';
import type {
  DesktopBridge,
  DesktopExportExtraFile,
  DesktopExportPayload,
} from './desktopBridge';
import { downloadFile, sanitizeFileName } from './projectFiles';

/** Data and actions the export dialog needs from the app. */
export interface ExportDialogHost {
  scene: Scene;
  palette: TexturePalette;
  desktop: DesktopBridge | null;
  projectName: string;
  selectedFaceIds: readonly number[];
  exportDialog: HTMLElement;
  exportNameInput: HTMLInputElement;
  exportScopeInput: HTMLSelectElement;
  exportFormatInput: HTMLSelectElement;
  exportUnitsInput: HTMLSelectElement;
  exportTextureFormatInput: HTMLSelectElement;
  exportIncludeHiddenInput: HTMLInputElement;
  exportHelpEl: HTMLElement;
  exportErrorEl: HTMLElement;
  currentSelectedGroupIds(): number[];
  hasSceneContent: boolean;
  flash(text: string): void;
  showHint(text: string): void;
}

const EXPORT_HELP_BASE =
  'Every group and component is exported as a separate object. Nested groups keep their hierarchy. Choose Selection only to export just the selected groups, components, or selected faces. Units and scale are written into the file so the model keeps its size in other programs.';
const BROWSER_EXPORT_HELP = `${EXPORT_HELP_BASE} Textures are also downloaded as separate files in the chosen format.`;
const DESKTOP_EXPORT_HELP = `${EXPORT_HELP_BASE} Textures are saved as separate files beside the model in the chosen format.`;

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.trim().replace(/^#/, '');
  const full = clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean;
  if (!/^[0-9a-fA-F]{6}$/.test(full)) return DEFAULT_EXPORT_COLOR;
  return [
    parseInt(full.slice(0, 2), 16) / 255,
    parseInt(full.slice(2, 4), 16) / 255,
    parseInt(full.slice(4, 6), 16) / 255,
  ];
}

function textureFileExtension(mimeType: string | undefined): string {
  switch ((mimeType ?? '').toLowerCase()) {
    case 'image/jpeg':
    case 'image/jpg':
      return 'jpg';
    case 'image/webp':
      return 'webp';
    case 'image/bmp':
      return 'bmp';
    case 'image/tga':
      return 'tga';
    default:
      return 'png';
  }
}

type ExportTextureMapSet = Partial<Record<TextureMapKey, ExportTextureInfo>>;

function exportMaterialInfo(
  palette: TexturePalette,
  materialId: string | null,
  textures: ReadonlyMap<string, ExportTextureMapSet>,
): ExportMaterialInfo {
  if (!materialId) return { name: 'Default', color: DEFAULT_EXPORT_COLOR };
  const entry = palette.entries.get(materialId);
  if (!entry) return { name: materialId, color: DEFAULT_EXPORT_COLOR };
  if (entry.kind === 'color') {
    return { name: entry.name, color: hexToRgb(entry.color), opacity: entry.opacity ?? 1 };
  }
  const maps = textures.get(entry.id) ?? {};
  return {
    name: entry.name,
    color: entry.tint ? hexToRgb(entry.tint) : [1, 1, 1],
    opacity: entry.opacity ?? 1,
    texture: maps.baseColor ?? null,
    maps,
  };
}

/** Read and encode every map image of the current palette for export. */
async function collectExportTextures(
  palette: TexturePalette,
  format: ExportTextureFormat,
): Promise<Map<string, ExportTextureMapSet>> {
  const textures = new Map<string, ExportTextureMapSet>();
  for (const entry of palette.entries.values()) {
    if (entry.kind !== 'texture') continue;
    const maps: ExportTextureMapSet = {};
    for (const key of TEXTURE_MAP_KEYS) {
      const blob = entry.files[key];
      if (!blob) continue;
      const sourceMime = blob.type || 'image/png';
      const named = blob as Blob & { name?: unknown };
      const rawName =
        typeof named.name === 'string' && named.name.trim()
          ? named.name
          : key === 'baseColor'
            ? `${entry.name}.${textureFileExtension(sourceMime)}`
            : `${entry.name}_${key}.${textureFileExtension(sourceMime)}`;
      const bytes = new Uint8Array(await blob.arrayBuffer());
      const encoded = await convertTextureForExport(bytes, sourceMime, format);
      if (!encoded) {
        const label =
          key === 'baseColor'
            ? `texture "${entry.name}"`
            : `texture "${entry.name}" ${key} map`;
        throw new Error(`Could not convert ${label} to ${format.toUpperCase()}.`);
      }
      maps[key] = {
        filename: exportTextureFileName(rawName, format),
        bytes: encoded.bytes,
        mimeType: encoded.mimeType,
        tileWidth: entry.tileWidth,
        tileHeight: entry.tileHeight,
      };
    }
    if (maps.baseColor) textures.set(entry.id, maps);
  }
  return textures;
}

function currentExportSelection(host: ExportDialogHost): ExportSelection | null {
  const groupIds = [...new Set(host.currentSelectedGroupIds())];
  if (groupIds.length > 0) return { groupIds };
  if (host.selectedFaceIds.length > 0) {
    return { faceNodeId: host.scene.activeGroup.id, faceIds: [...host.selectedFaceIds] };
  }
  return null;
}

function hasExportGeometry(nodes: ExportSceneData['roots']): boolean {
  return nodes.some(
    (node) =>
      (!!node.mesh && node.mesh.materialIndices.length > 0) || hasExportGeometry(node.children),
  );
}

export function openExportDialog(host: ExportDialogHost): void {
  if (!host.hasSceneContent) {
    host.flash('There is nothing to export.');
    return;
  }
  host.exportErrorEl.textContent = '';
  host.exportHelpEl.textContent = host.desktop ? DESKTOP_EXPORT_HELP : BROWSER_EXPORT_HELP;
  host.exportNameInput.value = sanitizeFileName(host.projectName);
  host.exportDialog.classList.remove('hidden');
}

export function closeExportDialog(host: ExportDialogHost): void {
  host.exportDialog.classList.add('hidden');
}

export async function confirmExportDialog(host: ExportDialogHost): Promise<void> {
  const scope = host.exportScopeInput.value === 'selection' ? 'selection' : 'all';
  const selection = scope === 'selection' ? (currentExportSelection(host) ?? undefined) : undefined;
  if (scope === 'selection' && !selection) {
    host.exportErrorEl.textContent =
      'Select a group, component, or faces first, or choose Entire model.';
    return;
  }
  const format = host.exportFormatInput.value === 'fbx' ? 'fbx' : 'obj';
  const rawUnits = host.exportUnitsInput.value;
  const units: ExportUnit = rawUnits === 'cm' || rawUnits === 'm' ? rawUnits : 'in';
  const textureFormat: ExportTextureFormat =
    host.exportTextureFormatInput.value === 'dds' ? 'dds' : 'png';
  const includeHidden = host.exportIncludeHiddenInput.checked;
  try {
    const exportTextures = await collectExportTextures(host.palette, textureFormat);
    const data = buildExportScene(host.scene, {
      includeHidden,
      materialSource: (id) => exportMaterialInfo(host.palette, id, exportTextures),
      selection,
    });
    if (data.roots.length === 0 || !hasExportGeometry(data.roots)) {
      host.exportErrorEl.textContent =
        scope === 'selection'
          ? 'The selection has no visible faces to export.'
          : 'There is no visible geometry to export.';
      return;
    }
    const requested = host.exportNameInput.value.trim() || host.projectName;
    const base =
      sanitizeFileName(requested).replace(/\.(obj|fbx)$/i, '') || sanitizeFileName(host.projectName);
    const filename = `${base}.${format}`;
    const textureFiles = exportedTextureFiles(data);
    if (host.desktop) {
      const extras: DesktopExportExtraFile[] = [];
      let main: DesktopExportPayload;
      if (format === 'obj') {
        const mtlName = `${base}.mtl`;
        const text = exportObj(data, {
          units,
          ...(textureFiles.length > 0 ? { mtlFileName: mtlName } : {}),
        });
        if (textureFiles.length > 0) {
          extras.push({ filename: mtlName, encoding: 'utf8', data: exportMtl(data) });
        }
        for (const file of textureFiles) {
          extras.push({
            filename: file.filename,
            encoding: 'base64',
            data: bytesToBase64(file.bytes),
          });
        }
        main = { encoding: 'utf8', data: text };
      } else {
        for (const file of textureFiles) {
          extras.push({
            filename: file.filename,
            encoding: 'base64',
            data: bytesToBase64(file.bytes),
          });
        }
        main = { encoding: 'base64', data: bytesToBase64(exportFbx(data, units)) };
      }
      const saved = await host.desktop.saveExportFiles({
        format,
        suggestedName: filename,
        main,
        extras,
      });
      if (!saved) {
        host.showHint('Export cancelled.');
        return;
      }
      closeExportDialog(host);
      const folder = saved.directory || saved.path.split(/[\\/]/).slice(0, -1).join('\\');
      const location = folder ? ` Files saved in ${folder}.` : '';
      host.showHint(
        scope === 'selection'
          ? `Exported ${filename} from the selection.${location}`
          : `Exported ${filename}. Groups and components are separate objects.${location}`,
      );
      return;
    }
    const downloadTextures = (): void => {
      for (const file of textureFiles) {
        const buffer = file.bytes.buffer.slice(
          file.bytes.byteOffset,
          file.bytes.byteOffset + file.bytes.byteLength,
        ) as ArrayBuffer;
        downloadFile(file.filename, new Blob([buffer], { type: file.mimeType }));
      }
    };
    if (format === 'obj') {
      const mtlName = `${base}.mtl`;
      const text = exportObj(data, {
        units,
        ...(textureFiles.length > 0 ? { mtlFileName: mtlName } : {}),
      });
      if (textureFiles.length > 0) {
        downloadFile(mtlName, new Blob([exportMtl(data)], { type: 'text/plain;charset=utf-8' }));
        downloadTextures();
      }
      downloadFile(filename, new Blob([text], { type: 'text/plain;charset=utf-8' }));
    } else {
      const bytes = exportFbx(data, units);
      const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      downloadFile(filename, new Blob([buffer], { type: 'application/octet-stream' }));
      downloadTextures();
    }
    closeExportDialog(host);
    host.showHint(
      scope === 'selection'
        ? `Exported ${filename} from the selection.`
        : `Exported ${filename}. Groups and components are separate objects.`,
    );
  } catch (error) {
    const detail = error instanceof Error && error.message ? error.message : 'The export failed.';
    host.exportErrorEl.textContent = detail;
  }
}
