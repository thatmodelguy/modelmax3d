/**
 * SketchUp colorized textures: tint the texture pixels toward the material's
 * target color using SketchUp's HLS rules, then encode the result.
 */

export type RgbBytes = [number, number, number];

export function hexToRgbBytes(hex: string): RgbBytes | null {
  const clean = hex.trim().replace(/^#/, '');
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((char) => char + char)
          .join('')
      : clean;
  if (!/^[0-9a-fA-F]{6}$/.test(full)) return null;
  return [
    parseInt(full.slice(0, 2), 16),
    parseInt(full.slice(2, 4), 16),
    parseInt(full.slice(4, 6), 16),
  ];
}

function rgbToHsl(r: number, g: number, b: number): [number, number, number] {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const sum = max + min;
  const range = max - min;
  const l = sum / 2;
  if (min === max) return [0, l, 0];
  const s = l <= 0.5 ? range / sum : range / (2 - max - min);
  const rc = (max - r) / range;
  const gc = (max - g) / range;
  const bc = (max - b) / range;
  let h: number;
  if (r === max) h = bc - gc;
  else if (g === max) h = 2 + rc - bc;
  else h = 4 + gc - rc;
  h = (h / 6) % 1;
  if (h < 0) h += 1;
  return [h, l, s];
}

/**
 * Colorize RGBA pixels toward `targetRgb` (0..255 bytes).
 * `colorizeType` 0 shifts each pixel's hue; other values move it to the target hue.
 * Returns a new RGBA buffer and keeps each pixel's alpha. Width/height must be
 * positive and the buffer must hold width * height * 4 bytes.
 */
export function colorizeTextureRgba(
  rgba: Uint8Array,
  width: number,
  height: number,
  targetRgb: RgbBytes,
  colorizeType: number,
  avgRgb?: RgbBytes | null,
): Uint8Array {
  const nPx = width * height;
  if (width <= 0 || height <= 0 || rgba.length < nPx * 4) return new Uint8Array(0);
  const dst = new Uint8Array(nPx * 4);
  let avgR: number;
  let avgG: number;
  let avgB: number;
  if (avgRgb && avgRgb.length >= 3) {
    avgR = avgRgb[0] / 255;
    avgG = avgRgb[1] / 255;
    avgB = avgRgb[2] / 255;
  } else {
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let p = 0; p < nPx; p++) {
      const o = p * 4;
      sumR += rgba[o];
      sumG += rgba[o + 1];
      sumB += rgba[o + 2];
    }
    avgR = Math.floor(sumR / nPx) / 255;
    avgG = Math.floor(sumG / nPx) / 255;
    avgB = Math.floor(sumB / nPx) / 255;
  }
  const [avgH, avgL, avgS] = rgbToHsl(avgR, avgG, avgB);
  const [tgtH, tgtL, tgtS] = rgbToHsl(targetRgb[0] / 255, targetRgb[1] / 255, targetRgb[2] / 255);
  const fr = Math.fround;
  const isShift = (colorizeType | 0) === 0;
  const deltaH = fr(tgtH - avgH);
  const deltaL = fr(tgtL - avgL);
  const deltaS = fr(tgtS === 0 && avgS > 0 ? -1 : tgtS - avgS);
  const tgtHF = fr(tgtH);
  const ONE_SIXTH = fr(1 / 6);
  const ONE_THIRD = fr(1 / 3);
  const NEG_ONE_THIRD = fr(-1 / 3);
  const HALF = fr(0.5);
  const ONE = fr(1);
  const TWO = fr(2);
  const FOUR = fr(4);
  const SIX = fr(6);
  const MIN_L = fr(0.01);
  const UNDEF_H = fr(-1 / 360);
  const EPS = fr(1e-6);
  const SCALE_255 = fr(255);
  const OFFSETS = [ONE_THIRD, fr(0), NEG_ONE_THIRD];
  for (let p = 0; p < nPx; p++) {
    const src = p * 4;
    const srcR = rgba[src];
    const srcG = rgba[src + 1];
    const srcB = rgba[src + 2];
    const srcA = rgba[src + 3];
    const r = fr(srcR / SCALE_255);
    const g = fr(srcG / SCALE_255);
    const b = fr(srcB / SCALE_255);
    const cm = Math.max(r, g, b);
    const cn = Math.min(r, g, b);
    const rg = fr(cm - cn);
    const sum = fr(cm + cn);
    let lt = fr(sum * HALF);
    const colorful = rg > EPS;
    let st = fr(0);
    if (colorful) {
      const denom = lt <= HALF ? sum : fr(TWO - sum);
      st = fr(rg / denom);
    }
    let nh = tgtHF;
    if (isShift) {
      if (!colorful) {
        nh = UNDEF_H;
      } else {
        if (r === cm) nh = fr(fr(g - b) / rg);
        else if (g === cm) nh = fr(fr(fr(b - r) / rg) + TWO);
        else nh = fr(fr(fr(r - g) / rg) + FOUR);
        nh = fr(nh * ONE_SIXTH);
        nh = fr(nh - fr(Math.floor(nh)));
      }
      nh = fr(nh + deltaH);
      nh = fr(nh - fr(Math.floor(nh)));
    }
    lt = fr(lt + deltaL);
    if (lt < MIN_L) lt = MIN_L;
    else if (lt > ONE) lt = ONE;
    st = fr(st + deltaS);
    if (st < fr(0)) st = fr(0);
    else if (st > ONE) st = ONE;
    const m2 = lt > HALF ? fr(lt + fr(st * fr(ONE - lt))) : fr(lt + fr(lt * st));
    const m1 = fr(fr(lt * TWO) - m2);
    const span = fr(m2 - m1);
    const achromatic = st <= EPS;
    for (let ch = 0; ch < 3; ch++) {
      let t1 = nh;
      const off = OFFSETS[ch];
      if (off !== fr(0)) {
        t1 = fr(t1 + off);
        t1 = fr(t1 - fr(Math.floor(t1)));
      }
      t1 = fr(fr(t1 * SIX) - TWO);
      t1 = fr(TWO - Math.abs(t1));
      if (t1 < fr(0)) t1 = fr(0);
      else if (t1 > ONE) t1 = ONE;
      let val = lt;
      if (!achromatic) {
        val = t1 === ONE ? m2 : fr(fr(t1 * span) + m1);
      }
      val = fr(val * SCALE_255);
      if (val < fr(0)) val = fr(0);
      else if (val > SCALE_255) val = SCALE_255;
      dst[src + ch] = val | 0;
    }
    dst[src + 3] = srcA;
  }
  return dst;
}

export interface BakedTexture {
  bytes: Uint8Array;
  mimeType: string;
}

/**
 * Apply a colorized tint to an encoded texture with browser image APIs.
 * Returns null when the browser cannot decode or encode the image.
 */
export async function bakeTintedTexture(
  image: Uint8Array,
  mimeType: string,
  tintHex: string,
  colorizeType: number,
  avgRgb?: RgbBytes | null,
): Promise<BakedTexture | null> {
  const targetRgb = hexToRgbBytes(tintHex);
  if (!targetRgb) return null;
  if (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas === 'undefined') {
    return null;
  }
  let bitmap: ImageBitmap | null = null;
  try {
    const buffer = image.buffer.slice(image.byteOffset, image.byteOffset + image.byteLength) as ArrayBuffer;
    bitmap = await createImageBitmap(new Blob([buffer], { type: mimeType }));
    const width = bitmap.width;
    const height = bitmap.height;
    if (width <= 0 || height <= 0) return null;
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext('2d');
    if (!context) return null;
    context.drawImage(bitmap, 0, 0);
    const pixels = context.getImageData(0, 0, width, height);
    const source = new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength);
    const tinted = colorizeTextureRgba(source, width, height, targetRgb, colorizeType, avgRgb);
    if (tinted.length === 0) return null;
    pixels.data.set(tinted);
    context.putImageData(pixels, 0, 0);
    const outputType = mimeType === 'image/jpeg' ? 'image/jpeg' : 'image/png';
    const blob = await canvas.convertToBlob({ type: outputType, quality: 0.95 });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    if (bytes.length === 0) return null;
    return { bytes, mimeType: outputType };
  } catch {
    return null;
  } finally {
    bitmap?.close();
  }
}
