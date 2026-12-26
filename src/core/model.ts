import { Vector2, Vector3 } from 'three';
import type { Pt } from './arrange2d';

/** Smallest distance at which two points are treated as the same vertex (inches). */
export const WELD_EPS = 1e-4;

export interface Vertex {
  id: number;
  x: number;
  y: number;
  z: number;
}

/**
 * A flat polygon. loops[0] is the outer loop (counter-clockwise seen from outside the solid).
 * loops[1..] are holes (clockwise).
 */
export interface Face {
  id: number;
  loops: number[][];
  /** True for smooth shading: normals blend across neighbouring smooth faces. */
  smooth: boolean;
  /** Smooth shading strength: 0 looks flat, 1 is a full blend. */
  smoothness: number;
  /** Texture palette entry painted on this face, or null for the default surface. */
  materialId: string | null;
  /** Imported SketchUp positioned texture matrix (row-major 3x3), when set. */
  uvTransform?: number[] | null;
  /** True when the imported texture was projected/draped in SketchUp. */
  uvProjected?: boolean;
  /** True when uvTransform was generated to wrap a painted curved patch. */
  uvAuto?: boolean;
  /** Paint-bucket texture angle in radians applied to auto-generated UVs. */
  uvAutoRotation?: number;
}

/** Keep a smoothness value in the 0..1 range. Missing or bad values become 1. */
export function clampSmoothness(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.max(0, Math.min(1, value));
}

export type LooseEdge = [number, number];

export interface PlaneFrame {
  origin: Vector3;
  normal: Vector3;
  u: Vector3;
  v: Vector3;
}

export interface SerializedModel {
  vertices: Vertex[];
  faces: Face[];
  looseEdges: LooseEdge[];
  nextVertexId: number;
  nextFaceId: number;
}

export function edgeKey(a: number, b: number): string {
  return a < b ? a + '-' + b : b + '-' + a;
}

/** True when one of the face's loops uses the edge between vertices a and b. */
export function faceUsesEdge(face: Face, a: number, b: number): boolean {
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      const x = loop[i];
      const y = loop[(i + 1) % loop.length];
      if ((x === a && y === b) || (x === b && y === a)) return true;
    }
  }
  return false;
}

/** Remove repeated neighbours from a loop (including wrap-around). */
export function collapseDuplicates(loop: number[]): number[] {
  const out: number[] = [];
  for (const v of loop) {
    if (out.length === 0 || out[out.length - 1] !== v) out.push(v);
  }
  while (out.length > 1 && out[0] === out[out.length - 1]) out.pop();
  return out;
}

/** Newell's method. The result is not normalized. */
export function newellNormal(points: Vector3[]): Vector3 {
  const n = new Vector3();
  for (let i = 0; i < points.length; i++) {
    const c = points[i];
    const d = points[(i + 1) % points.length];
    n.x += (c.y - d.y) * (c.z + d.z);
    n.y += (c.z - d.z) * (c.x + d.x);
    n.z += (c.x - d.x) * (c.y + d.y);
  }
  return n;
}

/** Build a plane frame from a point and a normal. u x v = normal. */
export function frameFromNormal(origin: Vector3, normal: Vector3): PlaneFrame {
  const n = normal.clone().normalize();
  let u: Vector3;
  if (Math.abs(n.z) > 0.9) {
    u = new Vector3(1, 0, 0).projectOnPlane(n);
  } else {
    u = new Vector3().crossVectors(new Vector3(0, 0, 1), n);
  }
  if (u.lengthSq() < 1e-12) u.set(1, 0, 0);
  u.normalize();
  const v = new Vector3().crossVectors(n, u);
  return { origin: origin.clone(), normal: n, u, v };
}

export function to2D(frame: PlaneFrame, p: Vector3): Vector2 {
  const d = p.clone().sub(frame.origin);
  return new Vector2(d.dot(frame.u), d.dot(frame.v));
}

export function to3D(frame: PlaneFrame, x: number, y: number): Vector3 {
  return frame.origin.clone().addScaledVector(frame.u, x).addScaledVector(frame.v, y);
}

export function distPointToSegment2D(p: Pt, a: Pt, b: Pt): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return Math.hypot(p.x - a.x, p.y - a.y);
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.hypot(p.x - (a.x + dx * t), p.y - (a.y + dy * t));
}

export class Model {
  vertices = new Map<number, Vertex>();
  faces = new Map<number, Face>();
  looseEdges: LooseEdge[] = [];
  nextVertexId = 1;
  nextFaceId = 1;

  static deserialize(json: string): Model {
    const data = JSON.parse(json) as SerializedModel;
    const m = new Model();
    for (const v of data.vertices) m.vertices.set(v.id, { ...v });
    for (const f of data.faces) {
      const face: Face = {
        id: f.id,
        loops: f.loops.map((l) => [...l]),
        smooth: f.smooth === true,
        smoothness: clampSmoothness(typeof f.smoothness === 'number' ? f.smoothness : 1),
        materialId: typeof f.materialId === 'string' ? f.materialId : null,
      };
      if (Array.isArray(f.uvTransform) && f.uvTransform.length >= 9) {
        const src = f.uvTransform;
        face.uvTransform = [
          Number(src[0]),
          Number(src[1]),
          Number(src[2]),
          Number(src[3]),
          Number(src[4]),
          Number(src[5]),
          Number(src[6]),
          Number(src[7]),
          Number(src[8]),
        ];
      }
      if (f.uvProjected === true) face.uvProjected = true;
      if (f.uvAuto === true) face.uvAuto = true;
      if (typeof f.uvAutoRotation === 'number' && Number.isFinite(f.uvAutoRotation)) {
        face.uvAutoRotation = f.uvAutoRotation;
      }
      m.faces.set(f.id, face);
    }
    m.looseEdges = data.looseEdges.map((e) => [e[0], e[1]] as LooseEdge);
    m.nextVertexId = data.nextVertexId;
    m.nextFaceId = data.nextFaceId;
    return m;
  }

  /** Plain object for saving, so a scene can stringify all meshes in one pass. */
  toData(): SerializedModel {
    return {
      vertices: [...this.vertices.values()],
      faces: [...this.faces.values()],
      looseEdges: this.looseEdges,
      nextVertexId: this.nextVertexId,
      nextFaceId: this.nextFaceId,
    };
  }

  serialize(): string {
    return JSON.stringify(this.toData());
  }

  clone(): Model {
    const copy = new Model();
    for (const v of this.vertices.values()) {
      copy.vertices.set(v.id, { id: v.id, x: v.x, y: v.y, z: v.z });
    }
    for (const f of this.faces.values()) {
      const loops = new Array<number[]>(f.loops.length);
      for (let i = 0; i < f.loops.length; i++) loops[i] = f.loops[i].slice();
      const face: Face = {
        id: f.id,
        loops,
        smooth: f.smooth === true,
        smoothness: clampSmoothness(typeof f.smoothness === 'number' ? f.smoothness : 1),
        materialId: typeof f.materialId === 'string' ? f.materialId : null,
      };
      if (Array.isArray(f.uvTransform) && f.uvTransform.length >= 9) {
        const src = f.uvTransform;
        face.uvTransform = [
          Number(src[0]),
          Number(src[1]),
          Number(src[2]),
          Number(src[3]),
          Number(src[4]),
          Number(src[5]),
          Number(src[6]),
          Number(src[7]),
          Number(src[8]),
        ];
      }
      if (f.uvProjected === true) face.uvProjected = true;
      if (f.uvAuto === true) face.uvAuto = true;
      if (typeof f.uvAutoRotation === 'number' && Number.isFinite(f.uvAutoRotation)) {
        face.uvAutoRotation = f.uvAutoRotation;
      }
      copy.faces.set(f.id, face);
    }
    copy.looseEdges = this.looseEdges.map(([a, b]) => [a, b] as LooseEdge);
    copy.nextVertexId = this.nextVertexId;
    copy.nextFaceId = this.nextFaceId;
    return copy;
  }

  /**
   * Light clone for a temporary preview edit. Face objects are new, but their loop
   * arrays, face fields and vertex objects are shared. Only replace `face.loops`
   * and add or remove faces and vertices; never change shared vertex or loop data
   * in place.
   */
  cloneShared(): Model {
    const copy = new Model();
    copy.vertices = new Map(this.vertices);
    const faces = new Map<number, Face>();
    for (const f of this.faces.values()) faces.set(f.id, { ...f });
    copy.faces = faces;
    copy.looseEdges = this.looseEdges.slice();
    copy.nextVertexId = this.nextVertexId;
    copy.nextFaceId = this.nextFaceId;
    return copy;
  }

  addVertex(p: { x: number; y: number; z: number }): number {
    const id = this.nextVertexId++;
    this.vertices.set(id, { id, x: p.x, y: p.y, z: p.z });
    return id;
  }

  position(id: number): Vector3 {
    const v = this.vertices.get(id);
    if (!v) return new Vector3();
    return new Vector3(v.x, v.y, v.z);
  }

  findVertexNear(p: Vector3, eps = WELD_EPS): number | null {
    for (const v of this.vertices.values()) {
      if (Math.abs(v.x - p.x) <= eps && Math.abs(v.y - p.y) <= eps && Math.abs(v.z - p.z) <= eps) {
        return v.id;
      }
    }
    return null;
  }

  addFace(
    loops: number[][],
    smooth = false,
    smoothness = 1,
    materialId: string | null = null,
    uvTransform: number[] | null = null,
    uvProjected = false,
    uvAuto = false,
  ): number {
    const id = this.nextFaceId++;
    const face: Face = {
      id,
      loops: loops.map((l) => [...l]),
      smooth,
      smoothness: clampSmoothness(smoothness),
      materialId,
    };
    if (Array.isArray(uvTransform) && uvTransform.length >= 9) {
      face.uvTransform = uvTransform.slice(0, 9).map(Number);
    }
    if (uvProjected) face.uvProjected = true;
    if (uvAuto) face.uvAuto = true;
    this.faces.set(id, face);
    return id;
  }

  removeFace(id: number): void {
    this.faces.delete(id);
  }

  faceNormal(face: Face): Vector3 {
    const outer = face.loops[0] ?? [];
    const n = outer.length;
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (let i = 0; i < n; i++) {
      const a = this.vertices.get(outer[i]);
      const b = this.vertices.get(outer[(i + 1) % n]);
      if (!a || !b) continue;
      nx += (a.y - b.y) * (a.z + b.z);
      ny += (a.z - b.z) * (a.x + b.x);
      nz += (a.x - b.x) * (a.y + b.y);
    }
    const len = Math.hypot(nx, ny, nz);
    return len > 1e-12 ? new Vector3(nx / len, ny / len, nz / len) : new Vector3(0, 0, 1);
  }

  faceFrame(face: Face, knownNormal?: Vector3): PlaneFrame {
    const outer = face.loops[0] ?? [];
    const first = this.vertices.get(outer[0] ?? -1);
    const origin = first ? new Vector3(first.x, first.y, first.z) : new Vector3();
    const n = knownNormal ?? this.faceNormal(face);
    // Use the longest edge for the u axis, so the frame is stable for any face shape.
    let bestX = 1;
    let bestY = 0;
    let bestZ = 0;
    let bestLen = -1;
    for (let i = 0; i < outer.length; i++) {
      const a = this.vertices.get(outer[i]);
      const b = this.vertices.get(outer[(i + 1) % outer.length]);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dz = b.z - a.z;
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq > bestLen) {
        bestLen = lenSq;
        bestX = dx;
        bestY = dy;
        bestZ = dz;
      }
    }
    const dot = bestX * n.x + bestY * n.y + bestZ * n.z;
    let ux = bestX - n.x * dot;
    let uy = bestY - n.y * dot;
    let uz = bestZ - n.z * dot;
    const uLen = Math.hypot(ux, uy, uz);
    if (uLen < 1e-9) {
      ux = 1;
      uy = 0;
      uz = 0;
    } else {
      ux /= uLen;
      uy /= uLen;
      uz /= uLen;
    }
    const u = new Vector3(ux, uy, uz);
    const v = new Vector3(n.y * uz - n.z * uy, n.z * ux - n.x * uz, n.x * uy - n.y * ux);
    return { origin, normal: n, u, v };
  }

  looseEdgeExists(a: number, b: number): boolean {
    return this.looseEdges.some(([x, y]) => (x === a && y === b) || (x === b && y === a));
  }

  addLooseEdge(a: number, b: number): boolean {
    if (a === b) return false;
    if (this.position(a).distanceTo(this.position(b)) < WELD_EPS) return false;
    if (this.looseEdgeExists(a, b)) return false;
    this.looseEdges.push(a < b ? [a, b] : [b, a]);
    return true;
  }

  /** Drop vertices that no face or loose edge uses, and clean degenerate faces. */
  prune(): void {
    let maxId = 0;
    for (const id of this.vertices.keys()) if (id > maxId) maxId = id;
    for (const f of this.faces.values()) {
      if ((f.loops[0]?.length ?? 0) < 3) continue;
      for (const loop of f.loops) for (const v of loop) if (v > maxId) maxId = v;
    }
    for (const [a, b] of this.looseEdges) {
      if (a > maxId) maxId = a;
      if (b > maxId) maxId = b;
    }
    const used = new Uint8Array(maxId + 1);
    for (const f of this.faces.values()) {
      if ((f.loops[0]?.length ?? 0) < 3) {
        this.faces.delete(f.id);
        continue;
      }
      for (const loop of f.loops) for (const v of loop) if (v >= 0 && v <= maxId) used[v] = 1;
    }
    for (const [a, b] of this.looseEdges) {
      if (a >= 0 && a <= maxId) used[a] = 1;
      if (b >= 0 && b <= maxId) used[b] = 1;
    }
    for (const id of this.vertices.keys()) {
      if (!used[id]) this.vertices.delete(id);
    }
    if (this.looseEdges.length === 0) return;
    const seen = new Set<string>();
    this.looseEdges = this.looseEdges.filter(([a, b]) => {
      if (a === b || !used[a] || !used[b]) return false;
      const k = edgeKey(a, b);
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  }
}

export function polygonCentroid2D(pts: readonly Pt[]): Vector2 {
  let a = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    const cross = p.x * q.y - q.x * p.y;
    a += cross;
    cx += (p.x + q.x) * cross;
    cy += (p.y + q.y) * cross;
  }
  if (Math.abs(a) < 1e-12) {
    if (pts.length === 0) return new Vector2();
    let sx = 0;
    let sy = 0;
    for (const p of pts) {
      sx += p.x;
      sy += p.y;
    }
    return new Vector2(sx / pts.length, sy / pts.length);
  }
  return new Vector2(cx / (3 * a), cy / (3 * a));
}
