import { Matrix4, Vector3 } from 'three';
import {
  CREASE_COS,
  ModelIndex,
  type FaceInfo,
  type Tri,
} from './indexing';
import { clampSmoothness, frameFromNormal } from './model';

/** SketchUp face-plane basis used for default texture projection. */
function skpUvBasis(normal: Vector3): { xr: Vector3; yr: Vector3 } {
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

function invert3(values: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = values;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(det) < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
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

function determinant3(values: number[]): number {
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
  if (!Array.isArray(uvTransform) || uvTransform.length < 9) return null;
  const values = uvTransform.slice(0, 9).map(Number);
  if (values.some((value) => !Number.isFinite(value))) return null;
  if (Math.abs(transform.determinant()) < 1e-12) return null;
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

/** Tiled UVs for one indexed triangle as six numbers (u, v for three corners). */
export function triCornerUVs(
  index: ModelIndex,
  tri: Tri,
  tileWidth: number,
  tileHeight: number,
): number[] {
  const fi = index.faces.get(tri.faceId);
  if (!fi) return [0, 0, 0, 0, 0, 0];
  const su = 1 / Math.max(tileWidth, 1e-6);
  const sv = 1 / Math.max(tileHeight, 1e-6);
  const face = fi.face;
  const out: number[] = [];
  if (face.uvTransform || face.uvProjected) {
    const basis = skpUvBasis(fi.normal);
    const inv = face.uvTransform ? invert3(face.uvTransform) : null;
    for (const p of [tri.a, tri.b, tri.c]) {
      const px = p.dot(basis.xr);
      const py = p.dot(basis.yr);
      if (!inv) {
        out.push(px * su, py * sv);
        continue;
      }
      const u = px * inv[0] + py * inv[3] + inv[6];
      const v = px * inv[1] + py * inv[4] + inv[7];
      let q = px * inv[2] + py * inv[5] + inv[8];
      if (Math.abs(q) < 1e-12) q = 1;
      out.push((u / q) * su, (v / q) * sv);
    }
    return out;
  }
  const frame = frameFromNormal(new Vector3(0, 0, 0), fi.normal);
  for (const p of [tri.a, tri.b, tri.c]) {
    out.push(p.dot(frame.u) * su, p.dot(frame.v) * sv);
  }
  return out;
}

/** Blended normal for each smooth face at each of its vertices. */
function smoothNormals(index: ModelIndex): Map<string, Vector3> {
  const incident = new Map<number, FaceInfo[]>();
  for (const fi of index.faces.values()) {
    if (!fi.face.smooth) continue;
    const seen = new Set<number>();
    for (const loop of fi.face.loops) {
      for (const id of loop) {
        if (seen.has(id)) continue;
        seen.add(id);
        const list = incident.get(id);
        if (list) list.push(fi);
        else incident.set(id, [fi]);
      }
    }
  }
  const out = new Map<string, Vector3>();
  for (const [vertexId, faces] of incident) {
    for (const fi of faces) {
      const blended = new Vector3();
      for (const other of faces) {
        if (other.normal.dot(fi.normal) >= CREASE_COS - 1e-9) blended.add(other.normal);
      }
      if (blended.lengthSq() < 1e-12) blended.copy(fi.normal);
      else blended.normalize();
      // Mix the blended normal with the face normal by the smoothness amount.
      const t = clampSmoothness(fi.face.smoothness);
      const n = blended.multiplyScalar(t).addScaledVector(fi.normal, 1 - t);
      if (n.lengthSq() < 1e-12) n.copy(fi.normal);
      else n.normalize();
      out.set(`${fi.face.id}|${vertexId}`, n);
    }
  }
  return out;
}

/**
 * Vertex normals for all face triangles. Flat faces use the face normal.
 * Smooth faces blend the normals of the smooth faces that share the vertex,
 * up to the crease angle, so sharp corners stay crisp.
 */
export function triNormals(index: ModelIndex, faceIds?: Set<number>): Float32Array {
  const smooth = smoothNormals(index);
  const arr: number[] = [];
  for (const t of index.tris) {
    if (faceIds && !faceIds.has(t.faceId)) continue;
    const fi = index.faces.get(t.faceId);
    const normal = fi ? fi.normal : new Vector3(0, 0, 1);
    if (fi && fi.face.smooth) {
      for (const id of [t.va, t.vb, t.vc]) {
        const n = smooth.get(`${t.faceId}|${id}`) ?? normal;
        arr.push(n.x, n.y, n.z);
      }
    } else {
      for (let i = 0; i < 3; i++) arr.push(normal.x, normal.y, normal.z);
    }
  }
  return new Float32Array(arr);
}
