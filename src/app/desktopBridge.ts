import type { TextureMapKey } from '../view/textures';
import type { DesktopMenuAction } from '../../desktop/appMenu.cjs';

export type { DesktopMenuAction };

export interface DesktopOpenResult {
  path: string;
  text: string;
}

export interface DesktopSaveRequest {
  text: string;
  suggestedName: string;
  existingPath: string | null;
  saveAs?: boolean;
}

export interface DesktopSaveResult {
  path: string;
}

export interface DesktopSkpFile {
  name: string;
  data: Uint8Array;
}

export interface DesktopImageFile {
  name: string;
  data: Uint8Array;
}
export interface DesktopProjectSaveStartRequest {
  suggestedName: string;
  existingPath: string | null;
  saveAs?: boolean;
}

export interface DesktopProjectSaveStartResult {
  id: number;
  path: string;
}

export interface DesktopExportPayload {
  encoding: 'utf8' | 'base64';
  data: string;
}

export interface DesktopExportExtraFile extends DesktopExportPayload {
  filename: string;
}

export interface DesktopExportRequest {
  format: 'obj' | 'fbx';
  suggestedName: string;
  main: DesktopExportPayload;
  extras: DesktopExportExtraFile[];
}

export interface DesktopExportResult {
  path: string;
  directory: string;
  files: string[];
}

export interface DesktopTextureFile {
  name: string;
  type: string;
  /** Image bytes encoded as base64. */
  data: string;
}

export interface DesktopTexture {
  id: string;
  name: string;
  category?: string;
  tileWidth: number;
  tileHeight: number;
  lockTile: boolean;
  opacity?: number;
  tint?: string;
  doubleSided?: boolean;
  cutout?: boolean;
  files: Partial<Record<TextureMapKey, DesktopTextureFile>>;
}

/** Native hooks exposed by the Electron preload script. */
export interface DesktopBridge {
  openProject(): Promise<DesktopOpenResult | null>;
  openProjectPath(filePath: string): Promise<DesktopOpenResult | null>;
  /** Native SketchUp model picker. Optional: old preloads do not have it. */
  openSkpFile?(): Promise<DesktopSkpFile | null>;
  /** Native image picker. Optional: old preloads do not have it. */
  openImageFile?(): Promise<DesktopImageFile | null>;
  saveProject(request: DesktopSaveRequest): Promise<DesktopSaveResult | null>;
  /** Start a streamed project save. Optional: old preloads do not have it. */
  saveProjectBegin?(request: DesktopProjectSaveStartRequest): Promise<DesktopProjectSaveStartResult | null>;
  saveProjectWrite?(id: number, chunk: string): Promise<void>;
  saveProjectFinish?(id: number): Promise<DesktopSaveResult | null>;
  saveProjectCancel?(id: number): Promise<void>;
  saveExportFiles(request: DesktopExportRequest): Promise<DesktopExportResult | null>;
  setDirty(dirty: boolean): void;
  getSetting(key: string): string | null;
  setSetting(key: string, value: string): void;
  loadTextureLibrary(): Promise<DesktopTexture[]>;
  saveTexture(request: DesktopTexture): Promise<void>;
  deleteTexture(id: string): Promise<void>;
  onMenuAction?(callback: (action: DesktopMenuAction, filePath?: string) => void): void;
  onSaveBeforeClose(callback: () => boolean | Promise<boolean>): void;
}

interface DesktopWindow extends Window {
  modelmaxDesktop?: DesktopBridge;
}

export function getDesktopBridge(): DesktopBridge | null {
  if (typeof window === 'undefined') return null;
  const bridge = (window as DesktopWindow).modelmaxDesktop;
  return bridge && typeof bridge === 'object' ? bridge : null;
}
