import { afterEach, describe, expect, it, vi } from 'vitest';
import { Vector3 } from 'three';
import { App } from '../src/app';
import { buildTextModel, traceTextRegions, type TextPoint, type TextRegion } from '../src/core/textGeometry';
import { rasterizeTextForGeometry } from '../src/core/textRaster';
import { uniqueFontFamilies, FALLBACK_TEXT_FONTS } from '../src/core/textFonts';

function rectMask(
  width: number,
  height: number,
  rects: Array<{ x0: number; y0: number; x1: number; y1: number; value?: number }>,
): Uint8ClampedArray {
  const mask = new Uint8ClampedArray(width * height);
  for (const rect of rects) {
    const value = rect.value ?? 255;
    for (let y = rect.y0; y < rect.y1; y++) {
      for (let x = rect.x0; x < rect.x1; x++) mask[y * width + x] = value;
    }
  }
  return mask;
}

function square(cx: number, cy: number, half: number): TextPoint[] {
  return [
    { x: cx - half, y: cy - half },
    { x: cx + half, y: cy - half },
    { x: cx + half, y: cy + half },
    { x: cx - half, y: cy + half },
  ];
}

function faceCenter(points: Vector3[]): Vector3 {
  return points.reduce((sum, p) => sum.add(p), new Vector3()).multiplyScalar(1 / points.length);
}

describe('text contour tracing', () => {
  it('traces one solid rectangle to one region without holes', () => {
    const mask = rectMask(20, 20, [{ x0: 4, y0: 5, x1: 16, y1: 15 }]);
    const regions = traceTextRegions(mask, 20, 20);
    expect(regions).toHaveLength(1);
    expect(regions[0].holes).toHaveLength(0);
    const xs = regions[0].outer.map((p) => p.x);
    const ys = regions[0].outer.map((p) => p.y);
    expect(Math.min(...xs)).toBeCloseTo(4, 5);
    expect(Math.max(...xs)).toBeCloseTo(16, 5);
    expect(Math.min(...ys)).toBeCloseTo(5, 5);
    expect(Math.max(...ys)).toBeCloseTo(15, 5);
  });

  it('turns a ring into one region with one hole', () => {
    const mask = rectMask(30, 30, [
      { x0: 4, y0: 4, x1: 26, y1: 26 },
      { x0: 10, y0: 10, x1: 20, y1: 20, value: 0 },
    ]);
    const regions = traceTextRegions(mask, 30, 30);
    expect(regions).toHaveLength(1);
    expect(regions[0].holes).toHaveLength(1);
    const outerXs = regions[0].outer.map((p) => p.x);
    const holeXs = regions[0].holes[0].map((p) => p.x);
    expect(Math.min(...outerXs)).toBeCloseTo(4, 5);
    expect(Math.max(...outerXs)).toBeCloseTo(26, 5);
    expect(Math.min(...holeXs)).toBeCloseTo(10, 5);
    expect(Math.max(...holeXs)).toBeCloseTo(20, 5);
  });

  it('traces separate letters as separate regions in left-to-right order', () => {
    const mask = rectMask(50, 20, [
      { x0: 28, y0: 4, x1: 42, y1: 16 },
      { x0: 4, y0: 4, x1: 16, y1: 16 },
    ]);
    const regions = traceTextRegions(mask, 50, 20);
    expect(regions).toHaveLength(2);
    expect(Math.min(...regions[0].outer.map((p) => p.x))).toBeCloseTo(4, 5);
    expect(Math.min(...regions[1].outer.map((p) => p.x))).toBeCloseTo(28, 5);
  });

  it('classifies multiple holes and nested islands', () => {
    const mask = rectMask(40, 40, [
      { x0: 2, y0: 2, x1: 38, y1: 38 },
      { x0: 5, y0: 5, x1: 15, y1: 15, value: 0 },
      { x0: 25, y0: 25, x1: 35, y1: 35, value: 0 },
      { x0: 8, y0: 8, x1: 12, y1: 12 },
    ]);
    const regions = traceTextRegions(mask, 40, 40);
    expect(regions).toHaveLength(2);
    expect(regions[0].holes).toHaveLength(2);
    expect(regions[1].holes).toHaveLength(0);
    const islandXs = regions[1].outer.map((p) => p.x);
    expect(Math.min(...islandXs)).toBeCloseTo(8, 5);
    expect(Math.max(...islandXs)).toBeCloseTo(12, 5);
  });

  it('traces pixels that touch the mask border', () => {
    const regions = traceTextRegions(new Uint8ClampedArray(5 * 4).fill(255), 5, 4);
    expect(regions).toHaveLength(1);
    const xs = regions[0].outer.map((p) => p.x);
    const ys = regions[0].outer.map((p) => p.y);
    expect(Math.min(...xs)).toBeCloseTo(0, 5);
    expect(Math.max(...xs)).toBeCloseTo(5, 5);
    expect(Math.min(...ys)).toBeCloseTo(0, 5);
    expect(Math.max(...ys)).toBeCloseTo(4, 5);
  });

  it('ignores empty masks and tiny specks', () => {
    expect(traceTextRegions(new Uint8ClampedArray(100), 10, 10)).toEqual([]);
    const speck = rectMask(10, 10, [{ x0: 5, y0: 5, x1: 6, y1: 6 }]);
    expect(traceTextRegions(speck, 10, 10, { minArea: 1 })).toEqual([]);
  });

  it('supports thresholded soft alpha edges', () => {
    const mask = rectMask(20, 20, [{ x0: 4, y0: 4, x1: 16, y1: 16, value: 100 }]);
    expect(traceTextRegions(mask, 20, 20, { threshold: 128 })).toEqual([]);
    const regions = traceTextRegions(mask, 20, 20, { threshold: 64 });
    expect(regions).toHaveLength(1);
  });
});

describe('text geometry builder', () => {
  const region: TextRegion = { outer: square(50, 25, 25), holes: [] };

  it('builds a centered flat face facing +Z with CCW outer loops', () => {
    const model = buildTextModel({ regions: [region], scale: 0.1, mode: 'flat' });
    expect(model.faces.size).toBe(1);
    const face = [...model.faces.values()][0];
    expect(face.loops).toHaveLength(1);
    const normal = model.faceNormal(face);
    expect(normal.x).toBeCloseTo(0, 6);
    expect(normal.y).toBeCloseTo(0, 6);
    expect(normal.z).toBeCloseTo(1, 6);
    for (const v of model.vertices.values()) expect(v.z).toBeCloseTo(0, 6);
    const xs = [...model.vertices.values()].map((v) => v.x);
    const ys = [...model.vertices.values()].map((v) => v.y);
    expect(Math.min(...xs)).toBeCloseTo(-2.5, 6);
    expect(Math.max(...xs)).toBeCloseTo(2.5, 6);
    expect(Math.min(...ys)).toBeCloseTo(-2.5, 6);
    expect(Math.max(...ys)).toBeCloseTo(2.5, 6);
  });

  it('reorients a clockwise outer loop so the flat face still faces +Z', () => {
    const clockwise: TextRegion = { outer: [...square(50, 25, 25)].reverse(), holes: [] };
    const model = buildTextModel({ regions: [clockwise], scale: 0.1, mode: 'flat' });
    expect(model.faceNormal([...model.faces.values()][0]).z).toBeCloseTo(1, 6);
  });

  it('extrudes a closed box with outward normals from z = 0 to depth', () => {
    const model = buildTextModel({ regions: [region], scale: 0.1, mode: '3d', depth: 3 });
    expect(model.faces.size).toBe(6);
    expect(model.vertices.size).toBe(8);
    const zs = [...model.vertices.values()].map((v) => v.z);
    expect(Math.min(...zs)).toBeCloseTo(0, 6);
    expect(Math.max(...zs)).toBeCloseTo(3, 6);
    const solidCenter = new Vector3(0, 0, 1.5);
    let top = 0;
    let bottom = 0;
    for (const face of model.faces.values()) {
      const normal = model.faceNormal(face);
      const points = face.loops[0].map((id) => model.position(id));
      const center = faceCenter(points);
      expect(normal.dot(center.clone().sub(solidCenter))).toBeGreaterThan(0);
      if (normal.z > 0.99) top++;
      if (normal.z < -0.99) bottom++;
    }
    expect(top).toBe(1);
    expect(bottom).toBe(1);
  });

  it('cuts holes through 3D text caps and points hole walls into the opening', () => {
    const ring: TextRegion = {
      outer: square(50, 50, 40),
      holes: [square(50, 50, 15)],
    };
    const model = buildTextModel({ regions: [ring], scale: 0.1, mode: '3d', depth: 2 });
    expect(model.faces.size).toBe(10);
    const caps = [...model.faces.values()].filter((face) => face.loops.length === 2);
    expect(caps).toHaveLength(2);
    const holeCenter = new Vector3(0, 0, 1);
    let holeWalls = 0;
    for (const face of model.faces.values()) {
      if (face.loops.length !== 1) continue;
      const normal = model.faceNormal(face);
      if (Math.abs(normal.z) > 0.5) continue;
      const points = face.loops[0].map((id) => model.position(id));
      const center = faceCenter(points);
      const distanceFromCenter = Math.hypot(center.x, center.y);
      // Outer walls face away from the origin; hole walls face toward the hole at the origin.
      if (distanceFromCenter < 2.5) {
        holeWalls++;
        expect(normal.dot(holeCenter.clone().sub(center))).toBeGreaterThan(0);
      } else {
        expect(normal.dot(new Vector3(center.x, center.y, 0))).toBeGreaterThan(0);
      }
    }
    expect(holeWalls).toBe(4);
    const flatRing = buildTextModel({ regions: [ring], scale: 0.1, mode: 'flat' });
    const flatFace = [...flatRing.faces.values()][0];
    expect(flatFace.loops).toHaveLength(2);
  });

  it('returns an empty model for empty regions', () => {
    const model = buildTextModel({ regions: [], scale: 1, mode: 'flat' });
    expect(model.faces.size).toBe(0);
    expect(model.vertices.size).toBe(0);
  });
});

interface TestTextMetrics {
  width: number;
  ascent?: number;
  descent?: number;
}

function installFakeCanvas(measure: (text: string) => TestTextMetrics): void {
  let created = 0;
  vi.stubGlobal('document', {
    createElement: () => {
      const isProbe = created++ === 0;
      const canvas: { width: number; height: number; getContext: () => unknown } = {
        width: 300,
        height: 150,
        getContext: () => {
          if (isProbe) {
            return {
              font: '',
              measureText: (text: string) => {
                const m = measure(text);
                return {
                  width: m.width,
                  actualBoundingBoxAscent: m.ascent ?? 0,
                  actualBoundingBoxDescent: m.descent ?? 0,
                  actualBoundingBoxLeft: 0,
                  actualBoundingBoxRight: m.width,
                };
              },
            };
          }
          const data = new Uint8ClampedArray(Math.max(1, canvas.width * canvas.height * 4));
          return {
            font: '',
            textAlign: '',
            textBaseline: '',
            fillStyle: '',
            clearRect() {},
            fillText(text: string, x: number, baseline: number) {
              const m = measure(text);
              const top = Math.max(0, Math.round(baseline - (m.ascent ?? 0)));
              const bottom = Math.min(canvas.height, Math.round(baseline + (m.descent ?? 0)));
              const left = Math.max(0, Math.round(x));
              const right = Math.min(canvas.width, Math.round(x + m.width));
              for (let y = top; y < bottom; y++) {
                for (let px = left; px < right; px++) {
                  data[(y * canvas.width + px) * 4 + 3] = 255;
                }
              }
            },
            getImageData: () => ({ data }),
          };
        },
      };
      return canvas;
    },
  });
}

describe('text rasterization', () => {
  afterEach(() => vi.unstubAllGlobals());

  const metrics = (text: string): TestTextMetrics => {
    if (text === 'H') return { width: 100, ascent: 115 };
    if (text === 'Mg') return { width: 150, ascent: 115, descent: 35 };
    if (text === 'Å') return { width: 100, ascent: 150, descent: 0 };
    if (text === 'Wide') return { width: 40_000, ascent: 115, descent: 35 };
    return { width: 0 };
  };

  it('fits a tall accented glyph inside the canvas', () => {
    installFakeCanvas(metrics);
    const raster = rasterizeTextForGeometry('Å', 'Test Font');
    expect(raster).not.toBeNull();
    const ys = raster!.regions[0].outer.map((p) => p.y);
    expect(Math.min(...ys)).toBeCloseTo(16, 0);
  });

  it('rejects text that is too wide for a canvas', () => {
    installFakeCanvas(metrics);
    expect(rasterizeTextForGeometry('Wide', 'Test Font')).toBeNull();
  });

  it('rejects empty or whitespace-only text', () => {
    expect(rasterizeTextForGeometry('', 'Test Font')).toBeNull();
    expect(rasterizeTextForGeometry('  \n\t ', 'Test Font')).toBeNull();
  });
});

describe('text dialog edge cases', () => {
  afterEach(() => vi.unstubAllGlobals());

  function makeDialogApp(fields: Record<string, unknown>): {
    app: App;
    raw: Record<string, unknown>;
  } {
    const app = Object.create(App.prototype) as App;
    const raw = app as unknown as Record<string, unknown>;
    Object.assign(raw, fields);
    return { app, raw };
  }

  it('rejects empty text and focuses the text input', () => {
    const textErrorEl = { textContent: '' };
    const textValueInput = { value: '   ', focus: vi.fn() };
    const { app } = makeDialogApp({
      textDialog: { classList: { contains: () => false } },
      textErrorEl,
      textValueInput,
    });
    (app as unknown as { confirmTextDialog(): void }).confirmTextDialog();
    expect(textErrorEl.textContent).toBe('Type the text to create.');
    expect(textValueInput.focus).toHaveBeenCalledTimes(1);
  });

  it('rejects text when the active group is locked', () => {
    const textErrorEl = { textContent: '' };
    const { app } = makeDialogApp({
      textDialog: { classList: { contains: () => false } },
      textErrorEl,
      textValueInput: { value: 'HELLO', focus: vi.fn() },
      scene: { activeGroup: { isLocked: true } },
    });
    (app as unknown as { confirmTextDialog(): void }).confirmTextDialog();
    expect(textErrorEl.textContent).toBe('This group is locked. Unlock it in the Groups panel.');
  });

  it('reports a font file that fails to load and keeps the current font', async () => {
    const textErrorEl = { textContent: '' };
    const { app, raw } = makeDialogApp({
      textErrorEl,
      textFonts: [...FALLBACK_TEXT_FONTS],
      loadedTextFonts: [],
      textFontFamily: 'Arial',
    });
    class FailingFontFace {
      load(): Promise<never> {
        return Promise.reject(new Error('bad font'));
      }
    }
    vi.stubGlobal('FontFace', FailingFontFace);
    vi.stubGlobal('document', { fonts: { add: vi.fn() } });
    const file = {
      name: 'broken.ttf',
      arrayBuffer: async () => new ArrayBuffer(4),
    } as File;
    await (app as unknown as { loadTextFontFile(file: File): Promise<void> }).loadTextFontFile(
      file,
    );
    expect(textErrorEl.textContent).toBe(
      'Could not load that font file. Choose a TTF, OTF, WOFF, or WOFF2 font.',
    );
    expect(raw.loadedTextFonts).toEqual([]);
    expect(raw.textFontFamily).toBe('Arial');
  });
});

describe('text font helpers', () => {
  it('deduplicates and sorts local font families', () => {
    expect(
      uniqueFontFamilies([
        { family: 'Verdana' },
        { family: 'arial' },
        { family: 'Arial' },
        { family: '  ' },
        { family: 'Georgia' },
      ]),
    ).toEqual(['arial', 'Georgia', 'Verdana']);
    expect(FALLBACK_TEXT_FONTS).toContain('Arial');
  });
});
