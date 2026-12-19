/** Encode export textures as separate PNG or uncompressed DDS files. */

export type ExportTextureFormat = 'png' | 'dds';

export interface EncodedExportTexture {
  bytes: Uint8Array;
  mimeType: string;
}

export function exportTextureExtension(format: ExportTextureFormat): 'png' | 'dds' {
  return format === 'dds' ? 'dds' : 'png';
}

export function exportTextureMime(format: ExportTextureFormat): string {
  return format === 'dds' ? 'image/vnd-ms.dds' : 'image/png';
}

/** Replace the filename extension with the selected export texture extension. */
export function exportTextureFileName(raw: string, format: ExportTextureFormat): string {
  const leaf = raw.split(/[\\/]/).pop()?.trim() || 'texture';
  const stem = leaf.replace(/\.[A-Za-z0-9]+$/, '') || 'texture';
  return `${stem}.${exportTextureExtension(format)}`;
}

/** Build a valid uncompressed 32-bit A8R8G8B8 DDS image from RGBA pixels. */
export function encodeDdsRgba(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const pixels = width * height;
  const out = new Uint8Array(128 + Math.max(0, pixels) * 4);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return out;
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x20534444, true); // "DDS "
  view.setUint32(4, 124, true); // DDS_HEADER size
  view.setUint32(8, 0x100f, true); // CAPS | HEIGHT | WIDTH | PITCH | PIXELFORMAT
  view.setUint32(12, height, true);
  view.setUint32(16, width, true);
  view.setUint32(20, width * 4, true);
  view.setUint32(24, 0, true); // depth
  view.setUint32(28, 1, true); // mipmap count
  view.setUint32(76, 32, true); // DDS_PIXELFORMAT size
  view.setUint32(80, 0x41, true); // DDPF_RGB | DDPF_ALPHAPIXELS
  view.setUint32(84, 0, true); // fourCC (uncompressed)
  view.setUint32(88, 32, true); // bits per pixel
  view.setUint32(92, 0x00ff0000, true); // red mask
  view.setUint32(96, 0x0000ff00, true); // green mask
  view.setUint32(100, 0x000000ff, true); // blue mask
  view.setUint32(104, 0xff000000, true); // alpha mask
  view.setUint32(108, 0x1000, true); // DDSCAPS_TEXTURE
  let dst = 128;
  for (let p = 0; p < pixels; p++) {
    const src = p * 4;
    out[dst++] = rgba[src + 2];
    out[dst++] = rgba[src + 1];
    out[dst++] = rgba[src];
    out[dst++] = rgba[src + 3];
  }
  return out;
}

interface RgbaImage {
  width: number;
  height: number;
  data: Uint8Array;
}

async function inflateBytes(bytes: Uint8Array): Promise<Uint8Array | null> {
  if (typeof DecompressionStream !== 'function' || typeof Response === 'undefined') return null;
  try {
    const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  } catch {
    return null;
  }
}

/** Minimal 8-bit PNG decoder used when browser canvas APIs are not available. */
async function decodePngRgba(bytes: Uint8Array): Promise<RgbaImage | null> {
  if (bytes.length < 8 || bytes[0] !== 137 || bytes[1] !== 80 || bytes[2] !== 78 || bytes[3] !== 71) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  let palette: Uint8Array | null = null;
  let transparency: Uint8Array | null = null;
  const idatParts: Uint8Array[] = [];
  while (offset + 12 <= bytes.length) {
    const length = view.getUint32(offset);
    const type = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7],
    );
    const start = offset + 8;
    const end = start + length;
    if (end + 4 > bytes.length) break;
    if (type === 'IHDR' && length >= 13) {
      width = view.getUint32(start);
      height = view.getUint32(start + 4);
      bitDepth = bytes[start + 8];
      colorType = bytes[start + 9];
      interlace = bytes[start + 12];
    } else if (type === 'PLTE') {
      palette = bytes.slice(start, end);
    } else if (type === 'tRNS') {
      transparency = bytes.slice(start, end);
    } else if (type === 'IDAT') {
      idatParts.push(bytes.subarray(start, end));
    } else if (type === 'IEND') {
      break;
    }
    offset = end + 4;
  }
  if (!width || !height || bitDepth !== 8 || interlace !== 0) return null;
  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : colorType === 0 || colorType === 3 ? 1 : 0;
  if (channels === 0) return null;
  if (colorType === 3 && !palette) return null;
  let idatLength = 0;
  for (const part of idatParts) idatLength += part.length;
  if (idatLength === 0) return null;
  const idat = new Uint8Array(idatLength);
  let idatOffset = 0;
  for (const part of idatParts) {
    idat.set(part, idatOffset);
    idatOffset += part.length;
  }
  const inflated = await inflateBytes(idat);
  if (!inflated) return null;
  const rowBytes = width * channels;
  if (inflated.length < height * (rowBytes + 1)) return null;
  const raw = new Uint8Array(height * rowBytes);
  for (let y = 0; y < height; y++) {
    const filter = inflated[y * (rowBytes + 1)];
    const src = y * (rowBytes + 1) + 1;
    const dst = y * rowBytes;
    const prev = dst - rowBytes;
    for (let x = 0; x < rowBytes; x++) {
      const value = inflated[src + x];
      const left = x >= channels ? raw[dst + x - channels] : 0;
      const up = y > 0 ? raw[prev + x] : 0;
      const upLeft = y > 0 && x >= channels ? raw[prev + x - channels] : 0;
      let prediction = 0;
      if (filter === 1) prediction = left;
      else if (filter === 2) prediction = up;
      else if (filter === 3) prediction = Math.floor((left + up) / 2);
      else if (filter === 4) {
        const p = left + up - upLeft;
        const pa = Math.abs(p - left);
        const pb = Math.abs(p - up);
        const pc = Math.abs(p - upLeft);
        prediction = pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
      } else if (filter !== 0) return null;
      raw[dst + x] = (value + prediction) & 0xff;
    }
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let p = 0; p < width * height; p++) {
    const src = p * channels;
    const dst = p * 4;
    if (colorType === 6) {
      rgba[dst] = raw[src];
      rgba[dst + 1] = raw[src + 1];
      rgba[dst + 2] = raw[src + 2];
      rgba[dst + 3] = raw[src + 3];
    } else if (colorType === 2) {
      rgba[dst] = raw[src];
      rgba[dst + 1] = raw[src + 1];
      rgba[dst + 2] = raw[src + 2];
      rgba[dst + 3] = 255;
    } else if (colorType === 0) {
      rgba[dst] = raw[src];
      rgba[dst + 1] = raw[src];
      rgba[dst + 2] = raw[src];
      rgba[dst + 3] = 255;
    } else if (colorType === 4) {
      rgba[dst] = raw[src];
      rgba[dst + 1] = raw[src];
      rgba[dst + 2] = raw[src];
      rgba[dst + 3] = raw[src + 1];
    } else {
      const index = raw[src] * 3;
      rgba[dst] = palette![index] ?? 0;
      rgba[dst + 1] = palette![index + 1] ?? 0;
      rgba[dst + 2] = palette![index + 2] ?? 0;
      rgba[dst + 3] = transparency && raw[src] < transparency.length ? transparency[raw[src]] : 255;
    }
  }
  return { width, height, data: rgba };
}

async function decodeWithCanvas(bytes: Uint8Array, mimeType: string): Promise<RgbaImage | null> {
  if (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas === 'undefined') return null;
  let bitmap: ImageBitmap | null = null;
  try {
    const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    bitmap = await createImageBitmap(new Blob([buffer], { type: mimeType }));
    const width = bitmap.width;
    const height = bitmap.height;
    if (width <= 0 || height <= 0) return null;
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext('2d');
    if (!context) return null;
    context.drawImage(bitmap, 0, 0);
    const pixels = context.getImageData(0, 0, width, height);
    return {
      width,
      height,
      data: new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength),
    };
  } catch {
    return null;
  } finally {
    bitmap?.close();
  }
}

async function encodePngWithCanvas(image: RgbaImage): Promise<Uint8Array | null> {
  if (typeof OffscreenCanvas === 'undefined') return null;
  try {
    const canvas = new OffscreenCanvas(image.width, image.height);
    const context = canvas.getContext('2d');
    if (!context) return null;
    const pixels = context.createImageData(image.width, image.height);
    pixels.data.set(image.data);
    context.putImageData(pixels, 0, 0);
    const blob = await canvas.convertToBlob({ type: 'image/png' });
    return new Uint8Array(await blob.arrayBuffer());
  } catch {
    return null;
  }
}

/**
 * Convert texture bytes to the selected export format.
 * PNG sources are kept byte-for-byte when PNG is selected.
 */
export async function convertTextureForExport(
  bytes: Uint8Array,
  mimeType: string,
  format: ExportTextureFormat,
): Promise<EncodedExportTexture | null> {
  const normalizedMime = (mimeType || 'image/png').toLowerCase();
  if (bytes.byteLength === 0) return null;
  if (format === 'png' && normalizedMime === 'image/png') {
    return { bytes, mimeType: 'image/png' };
  }
  const decoded =
    (await decodeWithCanvas(bytes, normalizedMime)) ??
    (normalizedMime === 'image/png' ? await decodePngRgba(bytes) : null);
  if (!decoded) return null;
  if (format === 'dds') {
    return {
      bytes: encodeDdsRgba(decoded.data, decoded.width, decoded.height),
      mimeType: exportTextureMime('dds'),
    };
  }
  const png = await encodePngWithCanvas(decoded);
  if (!png || png.byteLength === 0) return null;
  return { bytes: png, mimeType: 'image/png' };
}
