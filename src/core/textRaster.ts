import type { Model } from './model';
import {
  buildTextModel,
  traceTextRegions,
  type TextGeometryMode,
  type TextRegion,
} from './textGeometry';

const TEXT_RASTER_FONT_PX = 160;
const TEXT_PADDING = 16;
const MAX_CANVAS_SIDE = 32767;
const MAX_CANVAS_AREA = 64_000_000;

export interface RasterizedText {
  regions: TextRegion[];
  /** Cap height of the font at TEXT_RASTER_FONT_PX. */
  capHeightPx: number;
}

function cssFontFamily(family: string): string {
  return `"${family.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

function fontString(family: string, fontPx: number): string {
  return `${fontPx}px ${cssFontFamily(family)}, sans-serif`;
}

function positiveMetric(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

function absoluteMetric(value: number): number {
  return Number.isFinite(value) ? Math.abs(value) : 0;
}

/**
 * Render text to an offscreen canvas and trace its alpha mask into vector
 * regions. Returns null when the text is empty or has no visible outlines.
 */
export function rasterizeTextForGeometry(
  text: string,
  fontFamily: string,
): RasterizedText | null {
  const normalized = text.replace(/\r\n?/g, '\n');
  if (normalized.trim().length === 0) return null;
  if (typeof document === 'undefined') return null;
  const family = fontFamily.trim() || 'Arial';
  const lines = normalized.split('\n');
  const font = fontString(family, TEXT_RASTER_FONT_PX);
  const probeCanvas = document.createElement('canvas');
  const probe = probeCanvas.getContext('2d', { willReadFrequently: true });
  if (!probe) return null;
  probe.font = font;
  const capHeightPx = positiveMetric(
    probe.measureText('H').actualBoundingBoxAscent,
    TEXT_RASTER_FONT_PX * 0.72,
  );
  const probeMetrics = probe.measureText('Mg');
  const fallbackAscent = positiveMetric(
    probeMetrics.actualBoundingBoxAscent,
    TEXT_RASTER_FONT_PX * 0.8,
  );
  const fallbackDescent = positiveMetric(
    probeMetrics.actualBoundingBoxDescent,
    TEXT_RASTER_FONT_PX * 0.22,
  );
  const lineMetrics = lines.map((line) => {
    const metrics = probe.measureText(line);
    const width = positiveMetric(metrics.width, 0);
    const hasInk = line.trim().length > 0;
    return {
      width,
      ascent: hasInk ? positiveMetric(metrics.actualBoundingBoxAscent, fallbackAscent) : 0,
      descent: hasInk ? positiveMetric(metrics.actualBoundingBoxDescent, fallbackDescent) : 0,
      left: absoluteMetric(metrics.actualBoundingBoxLeft),
      right: Math.max(width, absoluteMetric(metrics.actualBoundingBoxRight)),
    };
  });
  let maxAscent = 0;
  let maxDescent = 0;
  let leftExtent = 0;
  let rightExtent = 0;
  for (const metrics of lineMetrics) {
    if (metrics.ascent > maxAscent) maxAscent = metrics.ascent;
    if (metrics.descent > maxDescent) maxDescent = metrics.descent;
    if (metrics.left > leftExtent) leftExtent = metrics.left;
    if (metrics.right > rightExtent) rightExtent = metrics.right;
  }
  const lineHeight = Math.max(
    TEXT_RASTER_FONT_PX * 1.2,
    (fallbackAscent + fallbackDescent) * 1.15,
    (maxAscent + maxDescent) * 1.15,
  );
  let minTop = 0;
  let maxBottom = 0;
  for (let i = 0; i < lineMetrics.length; i++) {
    const metrics = lineMetrics[i];
    const top = i * lineHeight - metrics.ascent;
    const bottom = i * lineHeight + metrics.descent;
    if (top < minTop) minTop = top;
    if (bottom > maxBottom) maxBottom = bottom;
  }
  const baseline = TEXT_PADDING - minTop;
  const width = Math.ceil(leftExtent + rightExtent + TEXT_PADDING * 2);
  const height = Math.ceil(baseline + maxBottom + TEXT_PADDING);
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width < 1 ||
    height < 1 ||
    width > MAX_CANVAS_SIDE ||
    height > MAX_CANVAS_SIDE ||
    width * height > MAX_CANVAS_AREA
  ) {
    return null;
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.clearRect(0, 0, width, height);
  ctx.font = font;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = '#ffffff';
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].length > 0) {
      ctx.fillText(lines[i], TEXT_PADDING + leftExtent, baseline + i * lineHeight);
    }
  }
  const data = ctx.getImageData(0, 0, width, height).data;
  const alpha = new Uint8ClampedArray(width * height);
  let hasInk = false;
  for (let i = 0; i < alpha.length; i++) {
    const a = data[i * 4 + 3];
    alpha[i] = a;
    if (a >= 128) hasInk = true;
  }
  if (!hasInk) return null;
  const regions = traceTextRegions(alpha, width, height);
  if (regions.length === 0) return null;
  return { regions, capHeightPx };
}

/** Build a flat or 3D text model from a rasterized text result. */
export function buildTextModelFromRaster(
  raster: RasterizedText,
  options: { height: number; mode: TextGeometryMode; depth?: number },
): Model {
  const height = positiveMetric(options.height, 1);
  const capHeight = positiveMetric(raster.capHeightPx, 1);
  return buildTextModel({
    regions: raster.regions,
    scale: height / capHeight,
    mode: options.mode,
    depth: options.depth,
  });
}
