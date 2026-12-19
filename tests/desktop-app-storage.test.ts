import { describe, expect, it } from 'vitest';
import {
  APP_FOLDER_NAME,
  appDataPaths,
  createAppStorage,
  type AppDataPaths,
  type StoredTextureFileFs,
} from '../desktop/appStorage.cjs';

interface MemoryFile {
  value: string;
}

interface MemoryFs {
  fs: StoredTextureFileFs;
  files: Map<string, MemoryFile>;
  dirs: Set<string>;
  failWrites: Set<string>;
}

function createMemoryFs(): MemoryFs {
  const files = new Map<string, MemoryFile>();
  const dirs = new Set<string>();
  const failWrites = new Set<string>();

  const fs: StoredTextureFileFs = {
    async readFile(filePath, encoding) {
      const file = files.get(filePath);
      if (!file) {
        throw Object.assign(new Error(`Missing file: ${filePath}`), { code: 'ENOENT' });
      }
      return encoding === 'base64' ? btoa(file.value) : file.value;
    },
    async writeFile(filePath, data, encoding) {
      if (failWrites.has(filePath)) throw new Error('Disk full');
      files.set(filePath, {
        value: encoding === 'base64' ? atob(data) : data,
      });
    },
    async mkdir(dirPath, options) {
      dirs.add(dirPath);
      if (!options.recursive) return;
      let current = dirPath;
      while (current) {
        const index = Math.max(current.lastIndexOf('\\'), current.lastIndexOf('/'));
        if (index <= 0) break;
        const parent = current.slice(0, index);
        if (/^[A-Za-z]:$/.test(parent)) {
          dirs.add(parent);
          break;
        }
        dirs.add(parent);
        current = parent;
      }
    },
    async rm(rmPath, options) {
      const prefixes = [`${rmPath}\\`, `${rmPath}/`];
      const exists =
        files.has(rmPath) ||
        dirs.has(rmPath) ||
        [...files.keys()].some((filePath) => prefixes.some((prefix) => filePath.startsWith(prefix)));
      if (files.has(rmPath)) files.delete(rmPath);
      for (const filePath of [...files.keys()]) {
        if (prefixes.some((prefix) => filePath.startsWith(prefix))) {
          if (!options.recursive) throw new Error('Cannot remove a folder without recursive');
          files.delete(filePath);
        }
      }
      for (const dirPath of [...dirs]) {
        if (dirPath === rmPath || prefixes.some((prefix) => dirPath.startsWith(prefix))) {
          dirs.delete(dirPath);
        }
      }
      if (!exists && !options.force) {
        throw Object.assign(new Error(`Missing path: ${rmPath}`), { code: 'ENOENT' });
      }
    },
  };

  return { fs, files, dirs, failWrites };
}

const DOCUMENTS = 'C:\\Users\\miche\\Documents';

function makeStorage(): {
  paths: AppDataPaths;
  storage: ReturnType<typeof createAppStorage>;
  memory: MemoryFs;
} {
  const memory = createMemoryFs();
  const paths = appDataPaths(DOCUMENTS);
  const storage = createAppStorage(paths, memory.fs);
  return { paths, storage, memory };
}

const PNG_BINARY = String.fromCharCode(137, 80, 78, 71, 13, 10, 26, 10);
const JPG_BINARY = String.fromCharCode(255, 216, 255, 219, 0, 67);
const PNG_BASE64 = btoa(PNG_BINARY);
const JPG_BASE64 = btoa(JPG_BINARY);

describe('desktop Documents storage', () => {
  it('puts the app folder and all storage paths inside Documents', () => {
    const paths = appDataPaths(DOCUMENTS);

    expect(APP_FOLDER_NAME).toBe('Model Max 3-D');
    expect(paths.root).toBe(`${DOCUMENTS}\\Model Max 3-D`);
    expect(paths.settings).toBe(`${paths.root}\\settings.json`);
    expect(paths.library).toBe(`${paths.root}\\texture-library.json`);
    expect(paths.textures).toBe(`${paths.root}\\Textures`);
    expect(paths.profile).toBe(`${paths.root}\\Profile`);
  });

  it('creates the folder and saves settings that load again on restart', async () => {
    const { paths, storage, memory } = makeStorage();
    await storage.init();
    expect(memory.dirs.has(paths.root)).toBe(true);
    expect(memory.dirs.has(paths.textures)).toBe(true);

    await storage.setSetting('modelmax3d.theme', 'dark');
    await storage.setSetting('modelmax3d.gridSnap', 'true');

    expect(storage.getSettings()).toEqual({
      'modelmax3d.theme': 'dark',
      'modelmax3d.gridSnap': 'true',
    });
    expect(JSON.parse(memory.files.get(paths.settings)?.value ?? '')).toEqual({
      'modelmax3d.theme': 'dark',
      'modelmax3d.gridSnap': 'true',
    });

    const reopened = createAppStorage(paths, memory.fs);
    await reopened.init();
    expect(reopened.getSettings()).toEqual({
      'modelmax3d.theme': 'dark',
      'modelmax3d.gridSnap': 'true',
    });
  });

  it('rejects invalid settings and keeps the old settings when a write fails', async () => {
    const { paths, storage, memory } = makeStorage();
    await storage.init();
    await storage.setSetting('modelmax3d.theme', 'light');
    await expect(storage.setSetting('', 'dark')).rejects.toThrow('The setting is not valid.');
    await expect(
      storage.setSetting('modelmax3d.theme', 5 as unknown as string),
    ).rejects.toThrow('The setting is not valid.');

    memory.failWrites.add(paths.settings);
    await expect(storage.setSetting('modelmax3d.theme', 'dark')).rejects.toThrow('Disk full');
    expect(storage.getSettings()).toEqual({ 'modelmax3d.theme': 'light' });
  });

  it('writes texture images and metadata as files and loads them again', async () => {
    const { paths, storage, memory } = makeStorage();
    await storage.init();

    await storage.saveTexture({
      id: 'tex-brick',
      name: 'Brick',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 20,
      lockTile: false,
      files: {
        baseColor: { name: 'Brick Color.png', type: 'image/png', data: PNG_BASE64 },
        normal: { name: 'Brick Normal.jpg', type: 'image/jpeg', data: JPG_BASE64 },
      },
    });

    expect(memory.files.get(`${paths.textures}\\tex-brick\\baseColor.png`)?.value).toBe(
      PNG_BINARY,
    );
    expect(memory.files.get(`${paths.textures}\\tex-brick\\normal.jpg`)?.value).toBe(
      JPG_BINARY,
    );

    const manifest = JSON.parse(memory.files.get(paths.library)?.value ?? '');
    expect(manifest.textures).toHaveLength(1);
    expect(manifest.textures[0]).toEqual(
      expect.objectContaining({
        id: 'tex-brick',
        name: 'Brick',
        category: 'Walls',
        tileWidth: 24,
        tileHeight: 20,
        lockTile: false,
      }),
    );
    expect(manifest.textures[0].files).toEqual({
      baseColor: { name: 'Brick Color.png', type: 'image/png', file: 'baseColor.png' },
      normal: { name: 'Brick Normal.jpg', type: 'image/jpeg', file: 'normal.jpg' },
    });
    expect(memory.files.get(paths.library)?.value).not.toContain(PNG_BASE64);

    const reopened = createAppStorage(paths, memory.fs);
    await reopened.init();
    await expect(reopened.loadTextures()).resolves.toEqual([
      {
        id: 'tex-brick',
        name: 'Brick',
        category: 'Walls',
        tileWidth: 24,
        tileHeight: 20,
        lockTile: false,
        files: {
          baseColor: { name: 'Brick Color.png', type: 'image/png', data: PNG_BASE64 },
          normal: { name: 'Brick Normal.jpg', type: 'image/jpeg', data: JPG_BASE64 },
        },
      },
    ]);
  });

  it('updates a texture, removes old map files, and deletes its folder', async () => {
    const { paths, storage, memory } = makeStorage();
    await storage.init();
    await storage.saveTexture({
      id: 'tex-brick',
      name: 'Brick',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: true,
      files: {
        baseColor: { name: 'Brick.png', type: 'image/png', data: PNG_BASE64 },
        normal: { name: 'Brick Normal.jpg', type: 'image/jpeg', data: JPG_BASE64 },
      },
    });

    await storage.saveTexture({
      id: 'tex-brick',
      name: 'Brick Updated',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: true,
      opacity: 0.5,
      tint: '#AABBCC',
      files: {
        baseColor: { name: 'Brick.jpg', type: 'image/jpeg', data: JPG_BASE64 },
      },
    });

    const textureFiles = [...memory.files.keys()]
      .filter((filePath) => filePath.startsWith(`${paths.textures}\\tex-brick\\`))
      .map((filePath) => filePath.slice(`${paths.textures}\\tex-brick\\`.length));
    expect(textureFiles).toEqual(['baseColor.jpg']);
    const updated = await storage.loadTextures();
    expect(updated).toHaveLength(1);
    expect(updated[0]).toEqual({
      id: 'tex-brick',
      name: 'Brick Updated',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: true,
      opacity: 0.5,
      tint: '#aabbcc',
      files: {
        baseColor: { name: 'Brick.jpg', type: 'image/jpeg', data: JPG_BASE64 },
      },
    });

    await storage.deleteTexture('tex-brick');
    expect(memory.dirs.has(`${paths.textures}\\tex-brick`)).toBe(false);
    await expect(storage.loadTextures()).resolves.toEqual([]);
    expect(JSON.parse(memory.files.get(paths.library)?.value ?? '').textures).toEqual([]);
  });

  it('skips a texture when its base color file is missing', async () => {
    const { paths, storage, memory } = makeStorage();
    await storage.init();
    await storage.saveTexture({
      id: 'tex-brick',
      name: 'Brick',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: true,
      files: {
        baseColor: { name: 'Brick.png', type: 'image/png', data: PNG_BASE64 },
      },
    });
    memory.files.delete(`${paths.textures}\\tex-brick\\baseColor.png`);

    const reopened = createAppStorage(paths, memory.fs);
    await reopened.init();
    await expect(reopened.loadTextures()).resolves.toEqual([]);
  });

  it('rejects invalid texture requests before writing files', async () => {
    const { paths, storage, memory } = makeStorage();
    await storage.init();

    await expect(
      storage.saveTexture({
        id: '../outside',
        name: 'Bad',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: true,
        files: {
          baseColor: { name: 'Bad.png', type: 'image/png', data: PNG_BASE64 },
        },
      }),
    ).rejects.toThrow('The texture request is not valid.');
    await expect(
      storage.saveTexture({
        id: 'tex-bad',
        name: 'Bad',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: true,
        files: {
          baseColor: { name: 'Bad.png', type: 'image/png', data: 'not base64' },
        },
      }),
    ).rejects.toThrow('The texture request is not valid.');
    await expect(storage.deleteTexture('../outside')).rejects.toThrow(
      'The texture id is not valid.',
    );
    expect([...memory.files.keys()].filter((filePath) => filePath.startsWith(paths.textures))).toEqual([]);
  });
});
