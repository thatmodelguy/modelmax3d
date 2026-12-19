export interface SkpImportStats {
  /** SketchUp file format version string, for example "{17.0.18899}". */
  version: string;
  faceCount: number;
  edgeCount: number;
  groupCount: number;
  componentCount: number;
  materialCount: number;
  textureCount: number;
}

/** One SketchUp material converted to a palette entry descriptor. */
export interface SkpImportMaterial {
  /** Palette entry id referenced by imported faces and group defaults. */
  id: string;
  name: string;
  kind: 'color' | 'texture';
  /** Solid color, or the fallback average color of a texture. */
  color: string;
  /** Texture tile width in model inches. */
  tileWidth: number;
  /** Texture tile height in model inches. */
  tileHeight: number;
  /** Effective opacity from SketchUp transparency and color alpha. 1 is opaque, 0 is invisible. */
  opacity: number;
  mimeType?: string;
  filename?: string;
  /** Encoded texture image bytes for kind "texture". */
  image?: Uint8Array;
  /** Target color of a colorized SketchUp texture when the image is not baked. */
  tint?: string;
  /** SketchUp colorize mode: 0 shifts hue, 1 sets the target hue. */
  colorizeType?: number;
  /** Average color stored with the source texture, used when baking a tint. */
  avgColor?: [number, number, number];
}

export interface SkpImportProgress {
  phase: 'parsing' | 'building';
  /** 0..1 when the current phase can estimate its total, otherwise null. */
  fraction: number | null;
  message: string;
}

export type SkpImportWorkerRequest = {
  type: 'import';
  buffer: ArrayBuffer;
};

export type SkpImportWorkerMessage =
  | { type: 'progress'; progress: SkpImportProgress }
  | { type: 'done'; serializedScene: string; stats: SkpImportStats; materials: SkpImportMaterial[] }
  | { type: 'error'; message: string };

export type SkpImportWorkerDone = Extract<SkpImportWorkerMessage, { type: 'done' }>;
