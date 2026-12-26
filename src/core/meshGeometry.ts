import { Matrix4, Vector3 } from 'three';
import { CREASE_COS, ModelIndex, type FaceInfo, type Tri } from './indexing';
import { clampSmoothness, frameFromNormal, type Face } from './model';

/** SketchUp face-plane basis used for default texture projection. */
export function skpUvBasis(normal: Vector3): { xr: Vector3; yr: Vector3 } {
  const nx = normal.x;
  const ny = normal.y;
  const nz = normal.z;
  const cx = -ny;
  const cy = nx;
  const clen = Math.hypot(cx, cy);
  if (clen < 1e-3) {
    return {
      xr: new Vector3(nz >= 0 ? 1 : -1, 0, 0),
      yr: new Vector3(0, 1, 0),
    };
  }
  const xr = new Vector3(cx / clen, cy / clen, 0);
  const yr = new Vector3(
    ny * xr.z - nz * xr.y,
    nz * xr.x - nx * xr.z,
    nx * xr.y - ny * xr.x,
  );
  return { xr, yr };
}

/** Inverse of a row-major 3x3 matrix, or null when it is singular. */
export function tryInvert3(values: readonly number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = values;
  const det = determinant3(values);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  return [
    (e * i - f * h) * inv,
    (c * h - b * i) * inv,
    (b * f - c * e) * inv,
    (f * g - d * i) * inv,
    (a * i - c * g) * inv,
    (c * d - a * f) * inv,
    (d * h - e * g) * inv,
    (b * g - a * h) * inv,
    (a * e - b * d) * inv,
  ];
}

function invert3(values: number[]): number[] {
  return tryInvert3(values) ?? [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

function multiply3(a: number[], b: number[]): number[] {
  const out: number[] = [];
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      out.push(
        a[row * 3] * b[col] +
          a[row * 3 + 1] * b[3 + col] +
          a[row * 3 + 2] * b[6 + col],
      );
    }
  }
  return out;
}

function determinant3(values: readonly number[]): number {
  const [a, b, c, d, e, f, g, h, i] = values;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

/**
 * Remap a stored SketchUp face UV transform when its mesh points move through
 * `transform` (old local space to new local space).
 */
export function remapFaceUvTransform(
  uvTransform: readonly number[] | null | undefined,
  oldNormal: Vector3,
  transform: Matrix4,
  newNormal: Vector3,
): number[] | null {
  const values = validUvTransform(uvTransform);
  if (!values || Math.abs(transform.determinant()) < 1e-12) return null;
  if (oldNormal.lengthSq() < 1e-12 || newNormal.lengthSq() < 1e-12) return null;
  const inv = transform.clone().invert().elements;
  const oldBasis = skpUvBasis(oldNormal.clone().normalize());
  const newBasis = skpUvBasis(newNormal.clone().normalize());
  // p = L p' + t maps new local points back to old local points.
  const linearRow = (v: Vector3): Vector3 =>
    new Vector3(
      v.x * inv[0] + v.y * inv[1] + v.z * inv[2],
      v.x * inv[4] + v.y * inv[5] + v.z * inv[6],
      v.x * inv[8] + v.y * inv[9] + v.z * inv[10],
    );
  const a1 = linearRow(oldBasis.xr);
  const a2 = linearRow(oldBasis.yr);
  const origin = new Vector3(inv[12], inv[13], inv[14]);
  // Row-vector map from new face-plane coordinates to old face-plane coordinates.
  const toOld = [
    a1.dot(newBasis.xr),
    a2.dot(newBasis.xr),
    0,
    a1.dot(newBasis.yr),
    a2.dot(newBasis.yr),
    0,
    oldBasis.xr.dot(origin),
    oldBasis.yr.dot(origin),
    1,
  ];
  const remapped = multiply3(toOld, invert3(values));
  if (Math.abs(determinant3(remapped)) < 1e-12) return null;
  const next = invert3(remapped);
  return next.every((value) => Number.isFinite(value)) ? next : null;
}

/**
 * Remap a face UV transform when a face splits into a piece on another plane.
 * The pattern keeps the parent's projection along the parent normal, so points
 * on a shared seam get the same texture coordinates on both pieces.
 */
export function remapFaceUvTransformToPlane(
  uvTransform: readonly number[] | null | undefined,
  parentNormal: Vector3,
  pieceNormal: Vector3,
  piecePoint: Vector3,
): number[] | null {
  const values = validUvTransform(uvTransform);
  if (!values || parentNormal.lengthSq() < 1e-12 || pieceNormal.lengthSq() < 1e-12) return null;
  const parent = skpUvBasis(parentNormal.clone().normalize());
  const n1 = pieceNormal.clone().normalize();
  const piece = skpUvBasis(n1);
  const distance = piecePoint.dot(n1);
  // Row-vector map from piece face-plane coordinates to parent face-plane coordinates.
  const toParent = [
    piece.xr.dot(parent.xr),
    piece.xr.dot(parent.yr),
    0,
    piece.yr.dot(parent.xr),
    piece.yr.dot(parent.yr),
    0,
    distance * n1.dot(parent.xr),
    distance * n1.dot(parent.yr),
    1,
  ];
  const inv = tryInvert3(toParent);
  if (!inv) return null;
  const next = multiply3(values, inv);
  if (Math.abs(determinant3(next)) < 1e-12) return null;
  return next.every((value) => Number.isFinite(value)) ? next : null;
}

export interface Vec2 {
  x: number;
  y: number;
}

function validUvTransform(values: readonly number[] | null | undefined): number[] | null {
  if (!Array.isArray(values) || values.length < 9) return null;
  const next = values.slice(0, 9).map(Number);
  if (next.some((value) => !Number.isFinite(value))) return null;
  if (Math.abs(determinant3(next)) < 1e-12) return null;
  return next;
}

/**
 * Texture transform that keeps the face's current default projection. It is
 * used before the first manual texture move, rotation or scale.
 */
export function initialUvTransform(
  face: Pick<Face, 'uvTransform' | 'uvProjected'>,
  normal: Vector3,
): number[] {
  const existing = validUvTransform(face.uvTransform);
  if (existing) return existing;
  if (face.uvProjected) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const basis = skpUvBasis(normal);
  const frame = frameFromNormal(new Vector3(0, 0, 0), normal);
  return [
    frame.u.dot(basis.xr),
    frame.u.dot(basis.yr),
    0,
    frame.v.dot(basis.xr),
    frame.v.dot(basis.yr),
    0,
    0,
    0,
    1,
  ];
}

function applyUvMapping(values: readonly number[], x: number, y: number): Vec2 {
  const ux = x * values[0] + y * values[3] + values[6];
  const uy = x * values[1] + y * values[4] + values[7];
  let q = x * values[2] + y * values[5] + values[8];
  if (Math.abs(q) < 1e-12) q = 1;
  return { x: ux / q, y: uy / q };
}

/** Map a texture-space point in model units to face-plane coordinates (one tile is tileWidth by tileHeight). */
export function mapTexturePoint(transform: readonly number[], tx: number, ty: number): Vec2 {
  return applyUvMapping(transform, tx, ty);
}

/** Map a face-plane point to texture-space coordinates in model units. */
export function unmapPlanePoint(transform: readonly number[], px: number, py: number): Vec2 {
  return applyUvMapping(invert3(transform.slice(0, 9)), px, py);
}

function affineAround(linear: readonly number[], pivotX: number, pivotY: number): number[] {
  const tx = pivotX - (pivotX * linear[0] + pivotY * linear[3]);
  const ty = pivotY - (pivotX * linear[1] + pivotY * linear[4]);
  return [linear[0], linear[1], 0, linear[3], linear[4], 0, tx, ty, 1];
}

function composeAround(
  transform: readonly number[],
  linear: readonly number[],
  pivotX: number,
  pivotY: number,
): number[] {
  return multiply3(transform.slice(0, 9), affineAround(linear, pivotX, pivotY));
}

/** Move the texture pattern by a face-plane offset in model units. */
export function moveUvTransform(transform: readonly number[], dx: number, dy: number): number[] {
  return multiply3(transform.slice(0, 9), [1, 0, 0, 0, 1, 0, dx, dy, 1]);
}

/** Rotate the texture pattern around a face-plane point. */
export function rotateUvTransform(
  transform: readonly number[],
  angle: number,
  pivotX: number,
  pivotY: number,
): number[] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return composeAround(transform, [c, s, 0, -s, c, 0, 0, 0, 1], pivotX, pivotY);
}

/** Rotate the texture pattern in texture space around a texture-space point. */
export function rotateTextureSpaceUvTransform(
  transform: readonly number[],
  angle: number,
  pivotX: number,
  pivotY: number,
): number[] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const rotation = affineAround([c, s, 0, -s, c, 0], pivotX, pivotY);
  return multiply3(rotation, transform.slice(0, 9));
}

/** Scale the texture pattern around a texture-space point. */
export function scaleUvTransform(
  transform: readonly number[],
  scaleU: number,
  scaleV: number,
  pivotTextureX: number,
  pivotTextureY: number,
): number[] {
  const scale = affineAround(
    [scaleU, 0, 0, 0, scaleV, 0],
    pivotTextureX,
    pivotTextureY,
  );
  return multiply3(scale, transform.slice(0, 9));
}

/** Center of a face's outer loop in SketchUp face-plane coordinates. */
export function faceUvCenter(model: { position(id: number): Vector3 }, face: Face, normal: Vector3): Vec2 {
  const basis = skpUvBasis(normal);
  const loop = face.loops[0] ?? [];
  if (loop.length === 0) return { x: 0, y: 0 };
  let sx = 0;
  let sy = 0;
  for (const id of loop) {
    const p = model.position(id);
    sx += p.dot(basis.xr);
    sy += p.dot(basis.yr);
  }
  return { x: sx / loop.length, y: sy / loop.length };
}

export interface FaceUvData {
  ux: number;
  uy: number;
  uz: number;
  vx: number;
  vy: number;
  vz: number;
  inv: readonly number[] | null;
}

/** Per-face UV basis and inverse transform, reused for every triangle of the face. */
export function prepareFaceUv(fi: FaceInfo, transformOverride?: readonly number[] | null): FaceUvData {
  const face = fi.face;
  const uvTransform = transformOverride ?? face.uvTransform ?? null;
  if (uvTransform || face.uvProjected === true) {
    const basis = skpUvBasis(fi.normal);
    return {
      ux: basis.xr.x,
      uy: basis.xr.y,
      uz: basis.xr.z,
      vx: basis.yr.x,
      vy: basis.yr.y,
      vz: basis.yr.z,
      inv: uvTransform ? invert3(uvTransform.slice(0, 9)) : null,
    };
  }
  const frame = frameFromNormal(new Vector3(0, 0, 0), fi.normal);
  return {
    ux: frame.u.x,
    uy: frame.u.y,
    uz: frame.u.z,
    vx: frame.v.x,
    vy: frame.v.y,
    vz: frame.v.z,
    inv: null,
  };
}

function appendPointUv(
  p: Vector3,
  data: FaceUvData,
  su: number,
  sv: number,
  out: number[],
): void {
  const px = p.x * data.ux + p.y * data.uy + p.z * data.uz;
  const py = p.x * data.vx + p.y * data.vy + p.z * data.vz;
  const inv = data.inv;
  if (!inv) {
    out.push(px * su, py * sv);
    return;
  }
  const ux = px * inv[0] + py * inv[3] + inv[6];
  const uy = px * inv[1] + py * inv[4] + inv[7];
  let q = px * inv[2] + py * inv[5] + inv[8];
  if (Math.abs(q) < 1e-12) q = 1;
  out.push((ux / q) * su, (uy / q) * sv);
}

/** Append six UV numbers for one triangle using prepared face UV data. */
export function appendTriangleUvs(
  tri: Tri,
  data: FaceUvData,
  su: number,
  sv: number,
  out: number[],
): void {
  appendPointUv(tri.a, data, su, sv, out);
  appendPointUv(tri.b, data, su, sv, out);
  appendPointUv(tri.c, data, su, sv, out);
}

/** Tiled UVs for one indexed triangle as six numbers (u, v for three corners). */
export function triCornerUVs(
  index: ModelIndex,
  tri: Tri,
  tileWidth: number,
  tileHeight: number,
  transformOverride?: readonly number[],
): number[] {
  const fi = index.faces.get(tri.faceId);
  if (!fi) return [0, 0, 0, 0, 0, 0];
  const su = 1 / Math.max(tileWidth, 1e-6);
  const sv = 1 / Math.max(tileHeight, 1e-6);
  const out: number[] = [];
  appendTriangleUvs(tri, prepareFaceUv(fi, transformOverride), su, sv, out);
  return out;
}

/** Write one vertex normal for a smooth face, blended with smooth faces at the vertex. */
function writeSmoothNormal(
  slot: number,
  nxArr: Float32Array,
  nyArr: Float32Array,
  nzArr: Float32Array,
  smoothArr: Uint8Array,
  vertexFaces: (number[] | undefined)[],
  sharedArr: Uint8Array,
  sharedNX: Float32Array,
  sharedNY: Float32Array,
  sharedNZ: Float32Array,
  vertexId: number,
  smoothness: number,
  out: Float32Array,
  offset: number,
): void {
  const fx = nxArr[slot];
  const fy = nyArr[slot];
  const fz = nzArr[slot];
  if (sharedArr[vertexId]) {
    const bx = sharedNX[vertexId];
    const by = sharedNY[vertexId];
    const bz = sharedNZ[vertexId];
    if (smoothness === 1) {
      out[offset] = bx;
      out[offset + 1] = by;
      out[offset + 2] = bz;
      return;
    }
    const t = smoothness;
    const nx = bx * t + fx * (1 - t);
    const ny = by * t + fy * (1 - t);
    const nz = bz * t + fz * (1 - t);
    const lenSq = nx * nx + ny * ny + nz * nz;
    if (lenSq < 1e-12) {
      out[offset] = fx;
      out[offset + 1] = fy;
      out[offset + 2] = fz;
      return;
    }
    const inv = 1 / Math.sqrt(lenSq);
    out[offset] = nx * inv;
    out[offset + 1] = ny * inv;
    out[offset + 2] = nz * inv;
    return;
  }
  let bx = 0;
  let by = 0;
  let bz = 0;
  const incident = vertexFaces[vertexId];
  if (incident) {
    for (let i = 0; i < incident.length; i++) {
      const otherSlot = incident[i];
      if (!smoothArr[otherSlot]) continue;
      const nx = nxArr[otherSlot];
      const ny = nyArr[otherSlot];
      const nz = nzArr[otherSlot];
      if (nx * fx + ny * fy + nz * fz >= CREASE_COS - 1e-9) {
        bx += nx;
        by += ny;
        bz += nz;
      }
    }
  }
  const blendLenSq = bx * bx + by * by + bz * bz;
  if (blendLenSq < 1e-12) {
    bx = fx;
    by = fy;
    bz = fz;
  } else {
    const invBlend = 1 / Math.sqrt(blendLenSq);
    bx *= invBlend;
    by *= invBlend;
    bz *= invBlend;
  }
  const t = smoothness;
  const nx = bx * t + fx * (1 - t);
  const ny = by * t + fy * (1 - t);
  const nz = bz * t + fz * (1 - t);
  const lenSq = nx * nx + ny * ny + nz * nz;
  if (lenSq < 1e-12) {
    out[offset] = fx;
    out[offset + 1] = fy;
    out[offset + 2] = fz;
    return;
  }
  const inv = 1 / Math.sqrt(lenSq);
  out[offset] = nx * inv;
  out[offset + 1] = ny * inv;
  out[offset + 2] = nz * inv;
}

/**
 * Vertex normals for all face triangles. Flat faces use the face normal.
 * Smooth faces blend the normals of the smooth faces that share the vertex,
 * up to the crease angle, so sharp corners stay crisp.
 */
export function triNormals(index: ModelIndex, faceIds?: Set<number>): Float32Array {
  let count = 0;
  if (faceIds) {
    for (const t of index.tris) if (faceIds.has(t.faceId)) count++;
  } else {
    count = index.tris.length;
  }
  const out = new Float32Array(count * 9);
  const faceList = index.faceList;
  const faceCount = faceList.length;
  const smoothArr = new Uint8Array(faceCount);
  const smoothnessArr = new Float32Array(faceCount);
  const nxArr = new Float32Array(faceCount);
  const nyArr = new Float32Array(faceCount);
  const nzArr = new Float32Array(faceCount);
  for (let slot = 0; slot < faceCount; slot++) {
    const fi = faceList[slot];
    smoothArr[slot] = fi.face.smooth ? 1 : 0;
    smoothnessArr[slot] = clampSmoothness(fi.face.smoothness);
    nxArr[slot] = fi.normal.x;
    nyArr[slot] = fi.normal.y;
    nzArr[slot] = fi.normal.z;
  }
  const vertexSlots = index.vertexFaceSlots;
  const vertexCount = Math.max(index.model.nextVertexId, vertexSlots.length);
  // A shared corner normal applies when every smooth face at a vertex is
  // inside the crease angle of every other one. This is the common case.
  const sharedArr = new Uint8Array(vertexCount);
  const sharedNX = new Float32Array(vertexCount);
  const sharedNY = new Float32Array(vertexCount);
  const sharedNZ = new Float32Array(vertexCount);
  for (let v = 0; v < vertexCount; v++) {
    const list = vertexSlots[v];
    if (!list || list.length === 0) continue;
    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    let smoothCount = 0;
    let ok = true;
    for (let i = 0; i < list.length; i++) {
      const slot = list[i];
      if (!smoothArr[slot]) continue;
      const sx = nxArr[slot];
      const sy = nyArr[slot];
      const sz = nzArr[slot];
      for (let j = 0; j < i; j++) {
        const prev = list[j];
        if (!smoothArr[prev]) continue;
        if (nxArr[prev] * sx + nyArr[prev] * sy + nzArr[prev] * sz < CREASE_COS - 1e-9) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      sumX += sx;
      sumY += sy;
      sumZ += sz;
      smoothCount++;
    }
    if (!ok || smoothCount === 0) continue;
    const lenSq = sumX * sumX + sumY * sumY + sumZ * sumZ;
    if (lenSq < 1e-12) continue;
    const inv = 1 / Math.sqrt(lenSq);
    sharedArr[v] = 1;
    sharedNX[v] = sumX * inv;
    sharedNY[v] = sumY * inv;
    sharedNZ[v] = sumZ * inv;
  }
  let offset = 0;
  for (const t of index.tris) {
    if (faceIds && !faceIds.has(t.faceId)) continue;
    const slot = t.slot;
    if (!faceList[slot]) {
      out[offset++] = 0;
      out[offset++] = 0;
      out[offset++] = 1;
      out[offset++] = 0;
      out[offset++] = 0;
      out[offset++] = 1;
      out[offset++] = 0;
      out[offset++] = 0;
      out[offset++] = 1;
      continue;
    }
    if (smoothArr[slot]) {
      const smoothness = smoothnessArr[slot];
      writeSmoothNormal(slot, nxArr, nyArr, nzArr, smoothArr, vertexSlots, sharedArr, sharedNX, sharedNY, sharedNZ, t.va, smoothness, out, offset);
      writeSmoothNormal(slot, nxArr, nyArr, nzArr, smoothArr, vertexSlots, sharedArr, sharedNX, sharedNY, sharedNZ, t.vb, smoothness, out, offset + 3);
      writeSmoothNormal(slot, nxArr, nyArr, nzArr, smoothArr, vertexSlots, sharedArr, sharedNX, sharedNY, sharedNZ, t.vc, smoothness, out, offset + 6);
      offset += 9;
    } else {
      const nx = nxArr[slot];
      const ny = nyArr[slot];
      const nz = nzArr[slot];
      for (let i = 0; i < 3; i++) {
        out[offset++] = nx;
        out[offset++] = ny;
        out[offset++] = nz;
      }
    }
  }
  return out;
}
