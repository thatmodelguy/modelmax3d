import { Vector3 } from 'three';
import { skpUvBasis } from './meshGeometry';
import { Model } from './model';

/** How a new image plane is turned before it is placed. */
export type ImagePlaneOrientation = 'flat' | 'vertical-xz' | 'vertical-yz' | 'face';

/** Palette category used by imported reference image planes. */
export const IMAGE_PLANE_CATEGORY = 'Reference Images';

/** Palette id prefix for textures that belong to reference image planes. */
export const IMAGE_PLANE_PREFIX = 'image-plane-';

/** Default width of a new image plane in model inches. */
export const DEFAULT_IMAGE_WIDTH = 48;

/** Width limits for a new image plane in model inches. */
export const MIN_IMAGE_WIDTH = 1;
export const MAX_IMAGE_WIDTH = 10000;

export interface ImagePlaneSize {
  width: number;
  height: number;
}

export interface ImagePlaneFrame {
  u: Vector3;
  v: Vector3;
  normal: Vector3;
}

export interface BuildImagePlaneOptions {
  materialId: string;
  /** Plane width in model inches. */
  width: number;
  /** Plane height in model inches. */
  height: number;
  /** Direction the image faces. */
  normal: Vector3;
  /** Center point in model-local space. Defaults to the origin. */
  center?: Vector3;
}

export function clampImageWidth(value: number, fallback = DEFAULT_IMAGE_WIDTH): number {
  if (!Number.isFinite(value) || value <= 0) return fallback;
  return Math.max(MIN_IMAGE_WIDTH, Math.min(MAX_IMAGE_WIDTH, value));
}

/** Plane width and proportional height for an image with natural pixel size. */
export function imagePlaneSize(
  naturalWidth: number,
  naturalHeight: number,
  width: number,
): ImagePlaneSize {
  const w = clampImageWidth(width);
  if (
    !Number.isFinite(naturalWidth) ||
    !Number.isFinite(naturalHeight) ||
    naturalWidth <= 0 ||
    naturalHeight <= 0
  ) {
    return { width: w, height: w };
  }
  const height = Math.max(1e-4, w * (naturalHeight / naturalWidth));
  return { width: w, height };
}

/** True when a string is one of the image plane orientation presets. */
export function isImagePlaneOrientation(value: string): value is ImagePlaneOrientation {
  return (
    value === 'flat' ||
    value === 'vertical-xz' ||
    value === 'vertical-yz' ||
    value === 'face'
  );
}

/** Normal for an orientation preset. Match Face uses the hovered face normal when present. */
export function imagePlaneNormal(
  orientation: ImagePlaneOrientation,
  faceNormal?: Vector3 | null,
): Vector3 {
  if (orientation === 'vertical-xz') return new Vector3(0, -1, 0);
  if (orientation === 'vertical-yz') return new Vector3(1, 0, 0);
  if (orientation === 'face' && faceNormal && faceNormal.lengthSq() > 1e-12) {
    return faceNormal.clone().normalize();
  }
  return new Vector3(0, 0, 1);
}

/**
 * Orthonormal plane axes for an image facing `normal`: u x v = normal, with v
 * pointing up (world +Z) on vertical planes and along world +Y on flat planes.
 */
export function imagePlaneFrame(normal: Vector3): ImagePlaneFrame {
  const n = normal.lengthSq() > 1e-12 ? normal.clone().normalize() : new Vector3(0, 0, 1);
  const worldUp = new Vector3(0, 0, 1);
  const v = worldUp.clone().addScaledVector(n, -n.dot(worldUp));
  if (v.lengthSq() < 1e-8) {
    const worldNorth = new Vector3(0, 1, 0);
    v.copy(worldNorth).addScaledVector(n, -n.dot(worldNorth));
    if (v.lengthSq() < 1e-8) v.set(0, 1, 0);
  }
  v.normalize();
  const u = new Vector3().crossVectors(v, n).normalize();
  v.crossVectors(n, u).normalize();
  return { u, v, normal: n };
}

/** Corners in order bottom-left, bottom-right, top-right, top-left seen from the front. */
export function imagePlaneCorners(
  center: Vector3,
  width: number,
  height: number,
  normal: Vector3,
): Vector3[] {
  const { u, v } = imagePlaneFrame(normal);
  const halfW = width / 2;
  const halfH = height / 2;
  const corner = (su: number, sv: number): Vector3 =>
    center
      .clone()
      .addScaledVector(u, su * halfW)
      .addScaledVector(v, sv * halfH);
  return [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
}

/**
 * Build a single rectangular face centered at `center` with the image mapped
 * exactly once and upright. The palette texture tile is `width` by `height`.
 */
export function buildImagePlaneModel(options: BuildImagePlaneOptions): Model {
  const model = new Model();
  const width = Math.max(1e-4, options.width);
  const height = Math.max(1e-4, options.height);
  const center = options.center ?? new Vector3();
  const { u, v, normal } = imagePlaneFrame(options.normal);
  const corners = imagePlaneCorners(center, width, height, normal);
  const ids = corners.map((point) => model.addVertex(point));
  const p0 = corners[0];

  // The renderer evaluates UVs in the SketchUp face-plane basis. The stored
  // transform maps image-space coordinates (0..width, 0..height) to that
  // basis, so its inverse maps face points to the image with the bottom-left
  // corner at (0, 0) and the top-right corner at (width, height).
  const basis = skpUvBasis(normal);
  const uvTransform = [
    u.dot(basis.xr),
    u.dot(basis.yr),
    0,
    v.dot(basis.xr),
    v.dot(basis.yr),
    0,
    p0.dot(basis.xr),
    p0.dot(basis.yr),
    1,
  ];
  model.addFace([ids], false, 1, options.materialId, uvTransform);
  return model;
}
