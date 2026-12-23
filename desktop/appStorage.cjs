const path = require('node:path');

const APP_FOLDER_NAME = 'Model Max 3-D';
const SETTINGS_FILE = 'settings.json';
const LIBRARY_FILE = 'texture-library.json';
const TEXTURES_DIR = 'Textures';
const PROFILE_DIR = 'Profile';
const TEXTURE_MAP_KEYS = ['baseColor', 'normal', 'roughness', 'metalness', 'ao', 'height'];
const EXTENSIONS_BY_TYPE = {
  'image/png': '.png',
  'image/jpeg': '.jpg',
  'image/webp': '.webp',
  'image/gif': '.gif',
  'image/avif': '.avif',
  'image/bmp': '.bmp',
  'image/svg+xml': '.svg',
};

function appDataPaths(documentsPath) {
  const root = path.join(documentsPath, APP_FOLDER_NAME);
  return {
    root,
    profile: path.join(root, PROFILE_DIR),
    settings: path.join(root, SETTINGS_FILE),
    library: path.join(root, LIBRARY_FILE),
    textures: path.join(root, TEXTURES_DIR),
  };
}

function isSafeName(value) {
  return (
    typeof value === 'string' &&
    value.length > 0 &&
    value.length <= 200 &&
    value !== '.' &&
    value !== '..' &&
    !/[\\/\u0000]/.test(value)
  );
}

function isValidSettingKey(key) {
  return typeof key === 'string' && key.length > 0 && key.length <= 200 && !/\u0000/.test(key);
}

function isBase64(value) {
  return (
    typeof value === 'string' &&
    value.length > 0 &&
    value.length % 4 === 0 &&
    /^[A-Za-z0-9+/]+={0,2}$/.test(value)
  );
}

function extensionFor(name, mimeType) {
  const mime = typeof mimeType === 'string' ? mimeType.toLowerCase() : '';
  if (EXTENSIONS_BY_TYPE[mime]) return EXTENSIONS_BY_TYPE[mime];
  const extension = typeof name === 'string' ? path.extname(name).toLowerCase() : '';
  return /^\.[a-z0-9]{1,10}$/.test(extension) ? extension : '.bin';
}

function cleanMetadata(item) {
  if (!item || typeof item !== 'object') return null;
  const id = typeof item.id === 'string' ? item.id.trim() : '';
  if (!isSafeName(id)) return null;
  const name = typeof item.name === 'string' && item.name.trim() ? item.name.trim() : 'Texture';
  const category =
    typeof item.category === 'string' && item.category.trim() ? item.category.trim() : 'Textures';
  const width = Number(item.tileWidth);
  const height = Number(item.tileHeight);
  const tileWidth = Number.isFinite(width) && width > 0 ? Math.max(0.1, Math.min(10000, width)) : 24;
  const tileHeight = Number.isFinite(height) && height > 0 ? Math.max(0.1, Math.min(10000, height)) : 24;
  const opacityRaw = Number(item.opacity);
  const opacity =
    item.opacity === undefined ||
    item.opacity === null ||
    !Number.isFinite(opacityRaw)
      ? undefined
      : Math.max(0, Math.min(1, opacityRaw));
  const tint =
    typeof item.tint === 'string' && /^#[0-9a-fA-F]{6}$/.test(item.tint)
      ? item.tint.toLowerCase()
      : undefined;
  return {
    id,
    name,
    category,
    tileWidth,
    tileHeight,
    lockTile: item.lockTile === true,
    ...(opacity !== undefined ? { opacity } : {}),
    ...(tint ? { tint } : {}),
    ...(item.doubleSided === true ? { doubleSided: true } : {}),
    ...(item.cutout === true ? { cutout: true } : {}),
  };
}

function cleanTextureFile(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (typeof raw.name !== 'string' || !raw.name.trim()) return null;
  if (typeof raw.data !== 'string' || !isBase64(raw.data)) return null;
  const type =
    typeof raw.type === 'string' && raw.type.trim()
      ? raw.type.trim()
      : 'application/octet-stream';
  return { name: raw.name.trim(), type, data: raw.data };
}

function parseTextureRequest(request) {
  const metadata = cleanMetadata(request);
  if (!metadata || !request.files || typeof request.files !== 'object') return null;
  const files = {};
  for (const key of TEXTURE_MAP_KEYS) {
    const raw = request.files[key];
    if (raw === undefined || raw === null) continue;
    const file = cleanTextureFile(raw);
    if (!file) return null;
    files[key] = file;
  }
  if (!files.baseColor) return null;
  return { ...metadata, files };
}

function parseManifestFile(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (!isSafeName(raw.file)) return null;
  const name =
    typeof raw.name === 'string' && raw.name.trim() ? raw.name.trim() : 'Texture image';
  const type =
    typeof raw.type === 'string' && raw.type.trim()
      ? raw.type.trim()
      : 'application/octet-stream';
  return { name, type, file: raw.file };
}

function parseManifestEntry(item) {
  const metadata = cleanMetadata(item);
  if (!metadata || !item.files || typeof item.files !== 'object') return null;
  const files = {};
  for (const key of TEXTURE_MAP_KEYS) {
    const file = parseManifestFile(item.files[key]);
    if (file) files[key] = file;
  }
  if (!files.baseColor) return null;
  return { ...metadata, files };
}

function createAppStorage(paths, fs) {
  let settings = {};
  let library = [];
  let settingsQueue = Promise.resolve();
  let libraryQueue = Promise.resolve();

  function serializeSettings(task) {
    const run = settingsQueue.then(task, task);
    settingsQueue = run.catch(() => {});
    return run;
  }

  function serializeLibrary(task) {
    const run = libraryQueue.then(task, task);
    libraryQueue = run.catch(() => {});
    return run;
  }

  async function readSettings() {
    try {
      const text = await fs.readFile(paths.settings, 'utf8');
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
      const result = {};
      for (const [key, value] of Object.entries(parsed)) {
        if (isValidSettingKey(key) && typeof value === 'string') result[key] = value;
      }
      return result;
    } catch (error) {
      if (!error || error.code !== 'ENOENT') {
        console.error('Could not read the Model Max 3-D settings file:', error);
      }
      return {};
    }
  }

  async function readLibrary() {
    try {
      const text = await fs.readFile(paths.library, 'utf8');
      const parsed = JSON.parse(text);
      const rawList = Array.isArray(parsed)
        ? parsed
        : parsed && typeof parsed === 'object' && Array.isArray(parsed.textures)
          ? parsed.textures
          : [];
      const result = [];
      const seen = new Set();
      for (const item of rawList) {
        const entry = parseManifestEntry(item);
        if (!entry || seen.has(entry.id)) continue;
        seen.add(entry.id);
        result.push(entry);
      }
      return result;
    } catch (error) {
      if (!error || error.code !== 'ENOENT') {
        console.error('Could not read the Model Max 3-D texture library:', error);
      }
      return [];
    }
  }

  async function writeLibrary(nextLibrary) {
    await fs.writeFile(
      paths.library,
      JSON.stringify({ version: 1, textures: nextLibrary }, null, 2),
      'utf8',
    );
    library = nextLibrary;
  }

  return {
    paths,

    async init() {
      await fs.mkdir(paths.root, { recursive: true });
      await fs.mkdir(paths.textures, { recursive: true });
      settings = await readSettings();
      library = await readLibrary();
    },

    getSettings() {
      return { ...settings };
    },

    setSetting(key, value) {
      return serializeSettings(async () => {
        if (!isValidSettingKey(key) || typeof value !== 'string') {
          throw new Error('The setting is not valid.');
        }
        const next = { ...settings, [key]: value };
        await fs.mkdir(paths.root, { recursive: true });
        await fs.writeFile(paths.settings, JSON.stringify(next, null, 2), 'utf8');
        settings = next;
      });
    },

    async loadTextures() {
      await libraryQueue;
      const results = [];
      for (const item of library) {
        const files = {};
        for (const key of TEXTURE_MAP_KEYS) {
          const manifestFile = item.files[key];
          if (!manifestFile) continue;
          const filePath = path.join(paths.textures, item.id, manifestFile.file);
          try {
            const data = await fs.readFile(filePath, 'base64');
            if (typeof data !== 'string' || !data) continue;
            files[key] = { name: manifestFile.name, type: manifestFile.type, data };
          } catch (error) {
            if (!error || error.code !== 'ENOENT') {
              console.error('Could not read a stored texture file:', filePath, error);
            }
          }
        }
        if (!files.baseColor) continue;
        const { id, name, category, tileWidth, tileHeight, lockTile, opacity, tint, doubleSided, cutout } = item;
        results.push({
          id,
          name,
          category,
          tileWidth,
          tileHeight,
          lockTile,
          ...(opacity !== undefined ? { opacity } : {}),
          ...(tint ? { tint } : {}),
          ...(doubleSided === true ? { doubleSided: true } : {}),
          ...(cutout === true ? { cutout: true } : {}),
          files,
        });
      }
      return results;
    },

    saveTexture(request) {
      return serializeLibrary(async () => {
        const texture = parseTextureRequest(request);
        if (!texture) throw new Error('The texture request is not valid.');
        const textureDir = path.join(paths.textures, texture.id);
        const previous = library.find((item) => item.id === texture.id);
        await fs.mkdir(textureDir, { recursive: true });
        const manifestFiles = {};
        const written = new Set();
        for (const key of TEXTURE_MAP_KEYS) {
          const file = texture.files[key];
          if (!file) continue;
          const diskName = `${key}${extensionFor(file.name, file.type)}`;
          await fs.writeFile(path.join(textureDir, diskName), file.data, 'base64');
          manifestFiles[key] = { name: file.name, type: file.type, file: diskName };
          written.add(diskName);
        }
        const { id, name, category, tileWidth, tileHeight, lockTile, opacity, tint, doubleSided, cutout } = texture;
        const entry = {
          id,
          name,
          category,
          tileWidth,
          tileHeight,
          lockTile,
          ...(opacity !== undefined ? { opacity } : {}),
          ...(tint ? { tint } : {}),
          ...(doubleSided === true ? { doubleSided: true } : {}),
          ...(cutout === true ? { cutout: true } : {}),
          files: manifestFiles,
        };
        const index = library.findIndex((item) => item.id === id);
        const nextLibrary =
          index >= 0 ? library.map((item, i) => (i === index ? entry : item)) : [...library, entry];
        await writeLibrary(nextLibrary);
        for (const oldFile of Object.values(previous?.files ?? {})) {
          if (!oldFile || written.has(oldFile.file)) continue;
          try {
            await fs.rm(path.join(textureDir, oldFile.file), { force: true });
          } catch (error) {
            console.error('Could not remove an old texture file:', oldFile.file, error);
          }
        }
      });
    },

    deleteTexture(id) {
      return serializeLibrary(async () => {
        if (!isSafeName(id)) throw new Error('The texture id is not valid.');
        const nextLibrary = library.filter((item) => item.id !== id);
        if (nextLibrary.length !== library.length) await writeLibrary(nextLibrary);
        try {
          await fs.rm(path.join(paths.textures, id), { recursive: true, force: true });
        } catch (error) {
          console.error('Could not remove a stored texture folder:', id, error);
        }
      });
    },
  };
}

module.exports = {
  APP_FOLDER_NAME,
  appDataPaths,
  createAppStorage,
};
