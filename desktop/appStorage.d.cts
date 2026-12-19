export interface AppDataPaths {
  root: string;
  profile: string;
  settings: string;
  library: string;
  textures: string;
}

export interface StoredTextureFileFs {
  readFile(path: string, encoding: 'utf8' | 'base64'): Promise<string>;
  writeFile(path: string, data: string, encoding: 'utf8' | 'base64'): Promise<void>;
  mkdir(path: string, options: { recursive: boolean }): Promise<unknown>;
  rm(path: string, options: { force?: boolean; recursive?: boolean }): Promise<unknown>;
}

export interface StorageTextureFile {
  name: string;
  type: string;
  data: string;
}

export interface StorageTextureRequest {
  id: string;
  name: string;
  category?: string;
  tileWidth: number;
  tileHeight: number;
  lockTile: boolean;
  opacity?: number;
  tint?: string;
  files: Partial<Record<'baseColor' | 'normal' | 'roughness' | 'metalness' | 'ao' | 'height', StorageTextureFile>>;
}

export interface StorageTextureResult {
  id: string;
  name: string;
  category: string;
  tileWidth: number;
  tileHeight: number;
  lockTile: boolean;
  opacity?: number;
  tint?: string;
  files: Partial<Record<'baseColor' | 'normal' | 'roughness' | 'metalness' | 'ao' | 'height', StorageTextureFile>>;
}

export interface AppStorage {
  paths: AppDataPaths;
  init(): Promise<void>;
  getSettings(): Record<string, string>;
  setSetting(key: string, value: string): Promise<void>;
  loadTextures(): Promise<StorageTextureResult[]>;
  saveTexture(request: StorageTextureRequest): Promise<void>;
  deleteTexture(id: string): Promise<void>;
}

export const APP_FOLDER_NAME: string;
export function appDataPaths(documentsPath: string): AppDataPaths;
export function createAppStorage(paths: AppDataPaths, fs: StoredTextureFileFs): AppStorage;
