import { describe, expect, it } from 'vitest';
import { bakeTintedTexture, colorizeTextureRgba, hexToRgbBytes } from '../src/core/skpTint';

describe('SketchUp colorized texture tints', () => {
  it('parses #rrggbb and #rgb tint colors', () => {
    expect(hexToRgbBytes('#ffcc00')).toEqual([255, 204, 0]);
    expect(hexToRgbBytes('0a0')).toEqual([0, 170, 0]);
    expect(hexToRgbBytes('not-a-color')).toBeNull();
  });

  it('shifts a texture toward the tint color and keeps alpha', () => {
    const pixels = new Uint8Array([
      118, 119, 114, 200, 118, 119, 114, 128,
    ]);
    const out = colorizeTextureRgba(pixels, 2, 1, [68, 68, 66], 0, [118, 119, 114]);
    expect(out).toHaveLength(pixels.length);
    expect(out[0]).toBeGreaterThan(66);
    expect(out[0]).toBeLessThan(70);
    expect(out[1]).toBeGreaterThan(66);
    expect(out[1]).toBeLessThan(70);
    expect(out[2]).toBeGreaterThan(64);
    expect(out[2]).toBeLessThan(68);
    expect(out[3]).toBe(200);
    expect(out[7]).toBe(128);
  });

  it('applies both colorize modes to gray pixels', () => {
    const pixels = new Uint8Array([
      128, 128, 128, 255, 128, 128, 128, 255,
    ]);
    for (const type of [0, 1]) {
      const out = colorizeTextureRgba(pixels, 2, 1, [219, 204, 56], type);
      expect([...out.slice(0, 4)]).toEqual([...out.slice(4, 8)]);
      expect(out[0]).toBeGreaterThan(190);
      expect(out[1]).toBeGreaterThan(170);
      expect(out[2]).toBeLessThan(90);
    }
  });

  it('returns empty or null safely for invalid or unavailable inputs', async () => {
    expect(colorizeTextureRgba(new Uint8Array(0), 0, 0, [1, 2, 3], 0)).toHaveLength(0);
    expect(await bakeTintedTexture(new Uint8Array([1, 2, 3]), 'image/png', 'bad', 0)).toBeNull();
    expect(await bakeTintedTexture(new Uint8Array([1, 2, 3]), 'image/png', '#ffcc00', 0)).toBeNull();
  });
});
