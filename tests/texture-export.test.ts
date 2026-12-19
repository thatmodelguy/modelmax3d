import { describe, expect, it } from 'vitest';
import {
  convertTextureForExport,
  encodeDdsRgba,
  exportTextureFileName,
} from '../src/core/textureExport';

const PNG_RGBA = new Uint8Array([
  137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8,
  6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 255, 255,
  255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
  130,
]);

describe('texture export formats', () => {
  it('encodes uncompressed BGRA DDS data with a 128-byte header', () => {
    const rgba = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
    const dds = encodeDdsRgba(rgba, 2, 1);
    expect(dds.length).toBe(128 + 8);
    expect(new TextDecoder('latin1').decode(dds.slice(0, 4))).toBe('DDS ');
    const view = new DataView(dds.buffer, dds.byteOffset, dds.byteLength);
    expect(view.getUint32(4, true)).toBe(124);
    expect(view.getUint32(8, true)).toBe(0x100f);
    expect(view.getUint32(12, true)).toBe(1);
    expect(view.getUint32(16, true)).toBe(2);
    expect(view.getUint32(20, true)).toBe(8);
    expect(view.getUint32(76, true)).toBe(32);
    expect(view.getUint32(80, true)).toBe(0x41);
    expect(view.getUint32(84, true)).toBe(0);
    expect(view.getUint32(88, true)).toBe(32);
    expect(view.getUint32(92, true)).toBe(0x00ff0000);
    expect(view.getUint32(96, true)).toBe(0x0000ff00);
    expect(view.getUint32(100, true)).toBe(0x000000ff);
    expect(view.getUint32(104, true)).toBe(0xff000000);
    expect(view.getUint32(108, true)).toBe(0x1000);
    expect([...dds.slice(128)]).toEqual([30, 20, 10, 40, 70, 60, 50, 80]);
  });

  it('keeps PNG bytes when PNG is selected', async () => {
    const encoded = await convertTextureForExport(PNG_RGBA, 'image/png', 'png');
    expect(encoded).not.toBeNull();
    expect(encoded!.mimeType).toBe('image/png');
    expect(encoded!.bytes).toEqual(PNG_RGBA);
  });

  it('converts a PNG to DDS even without canvas APIs', async () => {
    const encoded = await convertTextureForExport(PNG_RGBA, 'image/png', 'dds');
    expect(encoded).not.toBeNull();
    expect(encoded!.mimeType).toBe('image/vnd-ms.dds');
    expect(encoded!.bytes.length).toBe(128 + 4);
    expect(new TextDecoder('latin1').decode(encoded!.bytes.slice(0, 4))).toBe('DDS ');
    const view = new DataView(encoded!.bytes.buffer, encoded!.bytes.byteOffset, encoded!.bytes.byteLength);
    expect(view.getUint32(12, true)).toBe(1);
    expect(view.getUint32(16, true)).toBe(1);
    expect(encoded!.bytes[131]).toBe(255);
  });

  it('replaces texture file extensions for the selected format', () => {
    expect(exportTextureFileName('Brick.png', 'dds')).toBe('Brick.dds');
    expect(exportTextureFileName('C:\\Textures\\Brick.jpg', 'png')).toBe('Brick.png');
    expect(exportTextureFileName('Brick', 'png')).toBe('Brick.png');
  });

  it('returns null for invalid image bytes', async () => {
    expect(await convertTextureForExport(new Uint8Array([1, 2, 3]), 'image/png', 'dds')).toBeNull();
    expect(await convertTextureForExport(new Uint8Array(), 'image/png', 'png')).toBeNull();
  });
});
