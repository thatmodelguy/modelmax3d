import * as THREE from 'three';

export type TextureMapKey = 'baseColor' | 'normal' | 'roughness' | 'metalness' | 'ao' | 'height';

export const TEXTURE_MAP_KEYS: TextureMapKey[] = ['baseColor', 'normal', 'roughness', 'metalness', 'ao', 'height'];

export const TEXTURE_MAP_LABELS: Record<TextureMapKey, string> = {
  baseColor: 'Base color',
  normal: 'Normal',
  roughness: 'Roughness',
  metalness: 'Metalness',
  ao: 'AO',
  height: 'Height',
};

export type TextureUrls = Partial<Record<TextureMapKey, string>> & { baseColor: string };
export type TextureFiles = Partial<Record<TextureMapKey, Blob>> & { baseColor: Blob };

export interface TextureSpec {
  kind: 'texture';
  id: string;
  name: string;
  /** Palette category name. Defaults to Textures. */
  category?: string;
  /** Width of one texture tile in model inches. */
  tileWidth: number;
  /** Height of one texture tile in model inches. */
  tileHeight: number;
  lockTile: boolean;
  urls: TextureUrls;
  files: TextureFiles;
  /** Optional opacity from 0 to 1. Defaults to 1 (opaque). */
  opacity?: number;
  /** Optional SketchUp colorized tint color (#rrggbb) multiplied with the image. */
  tint?: string;
  /** True to draw the same texture on both sides (reference image planes). */
  doubleSided?: boolean;
  /** True to discard transparent image pixels (alpha cutout). */
  cutout?: boolean;
}

export interface ColorSpec {
  kind: 'color';
  id: string;
  name: string;
  color: string;
  /** Optional opacity from 0 to 1. Defaults to 1 (opaque). */
  opacity?: number;
}

export type PaletteSpec = TextureSpec | ColorSpec;

export interface TextureEntry {
  kind: 'texture';
  id: string;
  name: string;
  category: string;
  tileWidth: number;
  tileHeight: number;
  lockTile: boolean;
  urls: TextureUrls;
  files: TextureFiles;
  opacity: number;
  tint?: string;
  doubleSided: boolean;
  cutout: boolean;
  textures: Partial<Record<TextureMapKey, THREE.Texture>> & { baseColor: THREE.Texture };
  material: THREE.MeshStandardMaterial;
}

export interface ColorEntry extends ColorSpec {
  kind: 'color';
  material: THREE.MeshLambertMaterial;
}

export type PaletteEntry = TextureEntry | ColorEntry;

/** Basic solid colors available in the paint palette. */
export const BASIC_COLORS: ReadonlyArray<{ id: string; name: string; color: string }> = [
  { id: 'color-white', name: 'White', color: '#ffffff' },
  { id: 'color-light-gray', name: 'Light Gray', color: '#d1d5db' },
  { id: 'color-gray', name: 'Gray', color: '#6b7280' },
  { id: 'color-dark-gray', name: 'Dark Gray', color: '#374151' },
  { id: 'color-black', name: 'Black', color: '#111827' },
  { id: 'color-red', name: 'Red', color: '#dc2626' },
  { id: 'color-orange', name: 'Orange', color: '#f97316' },
  { id: 'color-yellow', name: 'Yellow', color: '#facc15' },
  { id: 'color-lime', name: 'Lime', color: '#84cc16' },
  { id: 'color-green', name: 'Green', color: '#16a34a' },
  { id: 'color-teal', name: 'Teal', color: '#0d9488' },
  { id: 'color-cyan', name: 'Cyan', color: '#06b6d4' },
  { id: 'color-blue', name: 'Blue', color: '#2563eb' },
  { id: 'color-indigo', name: 'Indigo', color: '#4f46e5' },
  { id: 'color-purple', name: 'Purple', color: '#7c3aed' },
  { id: 'color-pink', name: 'Pink', color: '#ec4899' },
  { id: 'color-brown', name: 'Brown', color: '#92400e' },
  { id: 'color-tan', name: 'Tan', color: '#d6b48a' },
];

function clampOpacity(value: number | undefined): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 1;
  return Math.max(0, Math.min(1, value));
}

/** Loaded textures, colors, and their materials, keyed by palette id. */
export class TexturePalette {
  readonly entries = new Map<string, PaletteEntry>();
  /** Called when a texture image finishes loading, so the view can redraw. */
  onTextureLoad: (() => void) | null = null;
  private readonly loader = new THREE.TextureLoader();
  private maxAnisotropy = 1;

  setMaxAnisotropy(value: number): void {
    this.maxAnisotropy = Math.max(1, value);
  }

  addColor(spec: ColorSpec): ColorEntry {
    const opacity = clampOpacity(spec.opacity);
    const transparent = opacity < 1;
    const entry: ColorEntry = {
      ...spec,
      opacity,
      material: new THREE.MeshLambertMaterial({
        color: new THREE.Color(spec.color),
        side: transparent ? THREE.DoubleSide : THREE.FrontSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        transparent,
        opacity,
        depthWrite: !transparent,
      }),
    };
    this.entries.set(spec.id, entry);
    return entry;
  }

  addTexture(spec: TextureSpec): TextureEntry {
    const opacity = clampOpacity(spec.opacity);
    const transparent = opacity < 1;
    const cutout = spec.cutout === true;
    const doubleSided = spec.doubleSided === true || transparent;
    const tint =
      typeof spec.tint === 'string' && /^#[0-9a-fA-F]{6}$/.test(spec.tint)
        ? spec.tint.toLowerCase()
        : undefined;
    const textures: Partial<Record<TextureMapKey, THREE.Texture>> & { baseColor: THREE.Texture } = {
      baseColor: this.load(spec.urls.baseColor, true),
    };
    for (const key of TEXTURE_MAP_KEYS) {
      if (key === 'baseColor') continue;
      const url = spec.urls[key];
      if (url) textures[key] = this.load(url);
    }
    const params: THREE.MeshStandardMaterialParameters = {
      color: tint ? new THREE.Color(tint) : 0xffffff,
      map: textures.baseColor,
      roughness: textures.roughness ? 1 : 0.72,
      metalness: textures.metalness ? 1 : 0,
      side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      transparent,
      opacity,
      depthWrite: !transparent,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    };
    if (cutout) params.alphaTest = 0.5;
    if (textures.normal) params.normalMap = textures.normal;
    if (textures.roughness) params.roughnessMap = textures.roughness;
    if (textures.metalness) params.metalnessMap = textures.metalness;
    if (textures.ao) params.aoMap = textures.ao;
    if (textures.height) {
      params.bumpMap = textures.height;
      params.bumpScale = 0.02;
    }
    const entry: TextureEntry = {
      kind: 'texture',
      id: spec.id,
      name: spec.name,
      category: spec.category?.trim() || 'Textures',
      tileWidth: spec.tileWidth,
      tileHeight: spec.tileHeight,
      lockTile: spec.lockTile,
      opacity,
      urls: spec.urls,
      files: spec.files,
      doubleSided,
      cutout,
      ...(tint ? { tint } : {}),
      textures,
      material: new THREE.MeshStandardMaterial(params),
    };
    this.entries.set(spec.id, entry);
    return entry;
  }

  updateTexture(
    id: string,
    name: string,
    width: number,
    height: number,
    lock: boolean,
    category: string,
  ): boolean {
    const entry = this.entries.get(id);
    if (!entry || entry.kind !== 'texture') return false;
    entry.name = name.trim() || entry.name;
    entry.tileWidth = width;
    entry.tileHeight = height;
    entry.lockTile = lock;
    entry.category = category.trim() || 'Textures';
    return true;
  }

  private applyMapToMaterial(
    material: THREE.MeshStandardMaterial,
    key: TextureMapKey,
    texture: THREE.Texture | null,
  ): void {
    switch (key) {
      case 'baseColor':
        material.map = texture;
        break;
      case 'normal':
        material.normalMap = texture;
        break;
      case 'roughness':
        material.roughnessMap = texture;
        material.roughness = texture ? 1 : 0.72;
        break;
      case 'metalness':
        material.metalnessMap = texture;
        material.metalness = texture ? 1 : 0;
        break;
      case 'ao':
        material.aoMap = texture;
        break;
      case 'height':
        material.bumpMap = texture;
        material.bumpScale = texture ? 0.02 : 1;
        break;
    }
    material.needsUpdate = true;
  }

  replaceTextureMap(id: string, key: TextureMapKey, url: string, file: Blob): boolean {
    const entry = this.entries.get(id);
    if (!entry || entry.kind !== 'texture') return false;
    const texture = this.load(url, key === 'baseColor');
    entry.textures[key]?.dispose();
    entry.textures[key] = texture;
    entry.urls[key] = url;
    entry.files[key] = file;
    this.applyMapToMaterial(entry.material, key, texture);
    return true;
  }

  removeTextureMap(id: string, key: TextureMapKey): boolean {
    if (key === 'baseColor') return false;
    const entry = this.entries.get(id);
    if (!entry || entry.kind !== 'texture') return false;
    const texture = entry.textures[key];
    if (!texture) return false;
    texture.dispose();
    delete entry.textures[key];
    delete entry.urls[key];
    delete entry.files[key];
    this.applyMapToMaterial(entry.material, key, null);
    return true;
  }

  private load(url: string, srgb = false): THREE.Texture {
    const texture = this.loader.load(url, () => this.onTextureLoad?.());
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.anisotropy = this.maxAnisotropy;
    if (srgb) texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  }

  remove(id: string): void {
    const entry = this.entries.get(id);
    if (!entry) return;
    entry.material.dispose();
    if (entry.kind === 'texture') {
      for (const texture of Object.values(entry.textures)) texture?.dispose();
    }
    this.entries.delete(id);
  }

  dispose(): void {
    for (const id of [...this.entries.keys()]) this.remove(id);
  }
}
