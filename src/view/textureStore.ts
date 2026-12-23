import { base64ToBytes, bytesToBase64 } from '../core/projectFile';
import {
  getDesktopBridge,
  type DesktopTexture,
  type DesktopTextureFile,
} from '../app/desktopBridge';
import { TEXTURE_MAP_KEYS, type TextureFiles } from './textures';

export interface StoredTexture {
  id: string;
  name: string;
  /** Missing on older stored textures; treat it as Textures. */
  category?: string;
  tileWidth: number;
  tileHeight: number;
  lockTile: boolean;
  opacity?: number;
  tint?: string;
  doubleSided?: boolean;
  cutout?: boolean;
  files: TextureFiles;
}

const DB_NAME = 'modelmax3d';
const STORE_NAME = 'textures';

let desktopQueue: Promise<void> = Promise.resolve();

function openDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const request = indexedDB.open(DB_NAME, 1);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function withStore<T>(
  mode: IDBTransactionMode,
  work: (store: IDBObjectStore) => IDBRequest,
  fallback: T,
): Promise<T> {
  return openDb().then((db) => {
    if (!db) return fallback;
    return new Promise<T>((resolve) => {
      let finished = false;
      const done = (value: T): void => {
        if (finished) return;
        finished = true;
        db.close();
        resolve(value);
      };
      try {
        const tx = db.transaction(STORE_NAME, mode);
        tx.oncomplete = () => done(fallback);
        tx.onerror = () => done(fallback);
        tx.onabort = () => done(fallback);
        const request = work(tx.objectStore(STORE_NAME));
        if (mode === 'readonly') {
          request.onsuccess = () => done((request.result as T) ?? fallback);
          request.onerror = () => done(fallback);
        }
      } catch {
        done(fallback);
      }
    });
  });
}

function mimeExtension(type: string): string {
  switch (type.toLowerCase()) {
    case 'image/jpeg':
      return 'jpg';
    case 'image/webp':
      return 'webp';
    case 'image/gif':
      return 'gif';
    case 'image/avif':
      return 'avif';
    case 'image/bmp':
      return 'bmp';
    case 'image/svg+xml':
      return 'svg';
    default:
      return 'png';
  }
}

function makeStoredFile(file: DesktopTextureFile): Blob {
  const bytes = base64ToBytes(file.data);
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const type = file.type || 'application/octet-stream';
  if (typeof File !== 'undefined') {
    try {
      return new File([buffer], file.name, { type });
    } catch {
      // Fall through to a named Blob.
    }
  }
  const blob = new Blob([buffer], { type });
  try {
    Object.defineProperty(blob, 'name', { value: file.name });
  } catch {
    // The export fallback uses the texture name when no file name is present.
  }
  return blob;
}

function fromDesktopTexture(item: DesktopTexture): StoredTexture | null {
  if (!item || typeof item.id !== 'string' || !item.id) return null;
  const files = {} as TextureFiles;
  for (const key of TEXTURE_MAP_KEYS) {
    const file = item.files?.[key];
    if (file) files[key] = makeStoredFile(file);
  }
  if (!files.baseColor) return null;
  return {
    id: item.id,
    name: item.name,
    ...(typeof item.category === 'string' ? { category: item.category } : {}),
    tileWidth: item.tileWidth,
    tileHeight: item.tileHeight,
    lockTile: item.lockTile,
    ...(item.opacity !== undefined ? { opacity: item.opacity } : {}),
    ...(item.tint ? { tint: item.tint } : {}),
    ...(item.doubleSided === true ? { doubleSided: true } : {}),
    ...(item.cutout === true ? { cutout: true } : {}),
    files,
  };
}

async function toDesktopTexture(item: StoredTexture): Promise<DesktopTexture> {
  const files: DesktopTexture['files'] = {};
  for (const key of TEXTURE_MAP_KEYS) {
    const blob = item.files[key];
    if (!blob) continue;
    const named = blob as Blob & { name?: unknown };
    const name =
      typeof named.name === 'string' && named.name.trim()
        ? named.name.trim()
        : `${item.name || 'texture'}.${mimeExtension(blob.type)}`;
    const bytes = new Uint8Array(await blob.arrayBuffer());
    files[key] = {
      name,
      type: blob.type || 'application/octet-stream',
      data: bytesToBase64(bytes),
    };
  }
  return {
    id: item.id,
    name: item.name,
    ...(item.category !== undefined ? { category: item.category } : {}),
    tileWidth: item.tileWidth,
    tileHeight: item.tileHeight,
    lockTile: item.lockTile,
    ...(item.opacity !== undefined ? { opacity: item.opacity } : {}),
    ...(item.tint ? { tint: item.tint } : {}),
    ...(item.doubleSided === true ? { doubleSided: true } : {}),
    ...(item.cutout === true ? { cutout: true } : {}),
    files,
  };
}

function queueDesktop(task: () => Promise<void>): Promise<void> {
  const run = desktopQueue.then(task);
  desktopQueue = run.catch(() => {});
  return run;
}

export async function loadStoredTextures(): Promise<StoredTexture[]> {
  const desktop = getDesktopBridge();
  if (!desktop) {
    return withStore<StoredTexture[]>('readonly', (store) => store.getAll(), []);
  }
  await desktopQueue;
  try {
    const saved = await desktop.loadTextureLibrary();
    if (!Array.isArray(saved)) return [];
    const result: StoredTexture[] = [];
    for (const item of saved) {
      const texture = fromDesktopTexture(item);
      if (texture) result.push(texture);
    }
    return result;
  } catch (error) {
    console.error('Could not load textures from Documents:', error);
    return [];
  }
}

export function saveStoredTexture(item: StoredTexture): Promise<void> {
  const desktop = getDesktopBridge();
  if (!desktop) {
    return withStore<void>('readwrite', (store) => store.put(item), undefined);
  }
  return queueDesktop(async () => {
    try {
      await desktop.saveTexture(await toDesktopTexture(item));
    } catch (error) {
      console.error('Could not save a texture in Documents:', error);
    }
  });
}

export function deleteStoredTexture(id: string): Promise<void> {
  const desktop = getDesktopBridge();
  if (!desktop) {
    return withStore<void>('readwrite', (store) => store.delete(id), undefined);
  }
  return queueDesktop(async () => {
    try {
      await desktop.deleteTexture(id);
    } catch (error) {
      console.error('Could not delete a texture in Documents:', error);
    }
  });
}
