import { afterEach, describe, expect, it, vi } from 'vitest';
import type { DesktopBridge, DesktopTexture } from '../src/app/desktopBridge';
import {
  deleteStoredTexture,
  loadStoredTextures,
  saveStoredTexture,
} from '../src/view/textureStore';

const PNG_BYTES = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const PNG_BASE64 = btoa(String.fromCharCode(...PNG_BYTES));

function installBridge(overrides: Partial<DesktopBridge> = {}): DesktopBridge {
  const bridge: DesktopBridge = {
    openProject: vi.fn(),
    openProjectPath: vi.fn(),
    saveProject: vi.fn(),
    saveExportFiles: vi.fn(),
    setDirty: vi.fn(),
    getSetting: vi.fn(() => null),
    setSetting: vi.fn(),
    loadTextureLibrary: vi.fn(async () => []),
    saveTexture: vi.fn(async () => {}),
    deleteTexture: vi.fn(async () => {}),
    onSaveBeforeClose: vi.fn(),
    ...overrides,
  };
  vi.stubGlobal('window', { modelmaxDesktop: bridge });
  return bridge;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('desktop texture store', () => {
  it('loads textures from the Documents bridge as image files', async () => {
    const stored: DesktopTexture = {
      id: 'tex-brick',
      name: 'Brick',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 20,
      lockTile: false,
      files: {
        baseColor: { name: 'Brick Color.png', type: 'image/png', data: PNG_BASE64 },
      },
    };
    installBridge({ loadTextureLibrary: vi.fn(async () => [stored]) });

    const loaded = await loadStoredTextures();

    expect(loaded).toHaveLength(1);
    expect(loaded[0]).toMatchObject({
      id: 'tex-brick',
      name: 'Brick',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 20,
      lockTile: false,
    });
    const baseColor = loaded[0].files.baseColor as File;
    expect(baseColor.name).toBe('Brick Color.png');
    expect(baseColor.type).toBe('image/png');
    expect(new Uint8Array(await baseColor.arrayBuffer())).toEqual(PNG_BYTES);
  });

  it('saves texture metadata and base64 image data through the bridge', async () => {
    const bridge = installBridge();
    const file = new File([PNG_BYTES], 'Brick Color.png', { type: 'image/png' });

    await saveStoredTexture({
      id: 'tex-brick',
      name: 'Brick',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: true,
      opacity: 0.5,
      tint: '#aabbcc',
      files: { baseColor: file },
    });

    expect(bridge.saveTexture).toHaveBeenCalledTimes(1);
    expect(bridge.saveTexture).toHaveBeenCalledWith({
      id: 'tex-brick',
      name: 'Brick',
      category: 'Walls',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: true,
      opacity: 0.5,
      tint: '#aabbcc',
      files: {
        baseColor: { name: 'Brick Color.png', type: 'image/png', data: PNG_BASE64 },
      },
    });
  });

  it('keeps double-sided and cutout flags for stored library textures', async () => {
    const stored: DesktopTexture = {
      id: 'image-plane-abc',
      name: 'Reference',
      category: 'Reference Images',
      tileWidth: 48,
      tileHeight: 27,
      lockTile: false,
      doubleSided: true,
      cutout: true,
      files: {
        baseColor: { name: 'Reference.png', type: 'image/png', data: PNG_BASE64 },
      },
    };
    const bridge = installBridge({ loadTextureLibrary: vi.fn(async () => [stored]) });

    const loaded = await loadStoredTextures();
    expect(loaded[0].doubleSided).toBe(true);
    expect(loaded[0].cutout).toBe(true);

    await saveStoredTexture(loaded[0]);
    expect(bridge.saveTexture).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'image-plane-abc', doubleSided: true, cutout: true }),
    );
  });

  it('deletes textures through the bridge', async () => {
    const bridge = installBridge();
    await deleteStoredTexture('tex-brick');
    expect(bridge.deleteTexture).toHaveBeenCalledWith('tex-brick');
  });

  it('logs storage errors and keeps the app running', async () => {
    const errorLog = vi.spyOn(console, 'error').mockImplementation(() => {});
    const bridge = installBridge({
      loadTextureLibrary: vi.fn(async () => {
        throw new Error('Could not read textures');
      }),
      saveTexture: vi.fn(async () => {
        throw new Error('Disk full');
      }),
      deleteTexture: vi.fn(async () => {
        throw new Error('Disk full');
      }),
    });

    await expect(loadStoredTextures()).resolves.toEqual([]);
    const file = new File([PNG_BYTES], 'Brick.png', { type: 'image/png' });
    await expect(
      saveStoredTexture({
        id: 'tex-brick',
        name: 'Brick',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: true,
        files: { baseColor: file },
      }),
    ).resolves.toBeUndefined();
    await expect(deleteStoredTexture('tex-brick')).resolves.toBeUndefined();
    expect(bridge.saveTexture).toHaveBeenCalledTimes(1);
    expect(bridge.deleteTexture).toHaveBeenCalledTimes(1);
    expect(errorLog).toHaveBeenCalledTimes(3);
    errorLog.mockRestore();
  });
});
