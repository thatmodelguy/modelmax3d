import { Ray, ShapeUtils, Vector2, Vector3 } from 'three';
import {
  Face,
  Model,
  PlaneFrame,
  clampSmoothness,
  distPointToSegment2D,
  edgeKey,
  newellNormal,
  polygonCentroid2D,
  to2D,
  to3D,
} from './model';
import { clipSegmentToRegion, pointInPoly, signedArea } from './arrange2d';

export interface FaceInfo {
  face: Face;
  frame: PlaneFrame;
  normal: Vector3;
  centroid: Vector3;
  area: number;
  loops2D: Vector2[][];
}

export interface Tri {
  faceId: number;
  a: Vector3;
  b: Vector3;
  c: Vector3;
  /** Vertex ids of the three corners. */
  va: number;
  vb: number;
  vc: number;
}

export interface EdgeRec {
  key: string;
  a: number;
  b: number;
  /** Faces that use this edge. Empty for a loose edge. */
  faces: number[];
}

export interface FaceHit {
  faceId: number;
  t: number;
  point: Vector3;
}

/** Faces at or below this angle (degrees) blend normals and fade their shared edge. */
const CREASE_ANGLE_DEG = 60;

/** Cosine of the crease angle. */
export const CREASE_COS = Math.cos((CREASE_ANGLE_DEG * Math.PI) / 180);

/** A soft edge is hidden when its fade reaches this amount. */
const EDGE_HIDDEN_FADE = 0.95;

/**
 * How much (0..1) an edge fades. An edge between two smooth faces that meet
 * within the crease angle fades with their smoothness. Other edges stay solid.
 */
export function edgeFade(index: ModelIndex, e: EdgeRec): number {
  if (e.faces.length !== 2) return 0;
  const a = index.faces.get(e.faces[0]);
  const b = index.faces.get(e.faces[1]);
  if (!a || !b || !a.face.smooth || !b.face.smooth) return 0;
  if (a.normal.dot(b.normal) < CREASE_COS - 1e-9) return 0;
  return Math.min(clampSmoothness(a.face.smoothness), clampSmoothness(b.face.smoothness));
}

/** True when a soft edge is faded enough to count as hidden. */
export function edgeHidden(index: ModelIndex, e: EdgeRec): boolean {
  return edgeFade(index, e) >= EDGE_HIDDEN_FADE;
}

/** Derived data for one model state: triangulated faces, edges, centroids. */
export class ModelIndex {
  readonly model: Model;
  readonly faces = new Map<number, FaceInfo>();
  readonly tris: Tri[] = [];
  readonly edges = new Map<string, EdgeRec>();
  readonly edgeList: EdgeRec[] = [];

  constructor(model: Model) {
    this.model = model;
    for (const face of model.faces.values()) {
      this.addFace(model, face);
    }
    for (const [a, b] of model.looseEdges) this.addEdge(a, b, null);
  }

  private addEdge(a: number, b: number, faceId: number | null): void {
    if (a === b) return;
    const key = edgeKey(a, b);
    let rec = this.edges.get(key);
    if (!rec) {
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      rec = { key, a: lo, b: hi, faces: [] };
      this.edges.set(key, rec);
      this.edgeList.push(rec);
    }
    if (faceId !== null && !rec.faces.includes(faceId)) rec.faces.push(faceId);
  }

  private addFace(model: Model, face: Face): void {
    const outer = face.loops[0] ?? [];
    if (outer.length < 3) return;
    const frame = model.faceFrame(face);
    const loops2D = face.loops.map((loop) => loop.map((id) => to2D(frame, model.position(id))));
    const outerArea = Math.abs(signedArea(loops2D[0]));
    const holeArea = loops2D.slice(1).reduce((sum, h) => sum + Math.abs(signedArea(h)), 0);
    const area = outerArea - holeArea;

    // Face centre: area centroid of the outer loop when it lies on the face, else the average.
    let centroid2D = polygonCentroid2D(loops2D[0]);
    const avg = loops2D[0].reduce((acc, p) => acc.add(p), new Vector2()).multiplyScalar(1 / loops2D[0].length);
    const inside = (p: Vector2) =>
      pointInPoly(p, loops2D[0]) && !loops2D.slice(1).some((h) => pointInPoly(p, h));
    if (!inside(centroid2D)) centroid2D = inside(avg) ? avg : centroid2D;
    const centroid = to3D(frame, centroid2D.x, centroid2D.y);

    const normal = newellNormal(outer.map((id) => model.position(id)));
    if (normal.lengthSq() < 1e-18) return;
    normal.normalize();

    this.faces.set(face.id, { face, frame, normal, centroid, area, loops2D });

    // Triangulate (supports concave polygons and holes).
    const contour: Vector2[] = loops2D[0].map((p) => new Vector2(p.x, p.y));
    const holes: Vector2[][] = loops2D.slice(1).map((loop) => loop.map((p) => new Vector2(p.x, p.y)));
    const flat: Vector2[] = [...contour, ...holes.flat()];
    let indices: number[][];
    try {
      indices = ShapeUtils.triangulateShape(contour, holes);
    } catch {
      indices = [];
    }
    const flatIds = face.loops.flat();
    for (const [i0, i1, i2] of indices) {
      const A = flat[i0];
      const B = flat[i1];
      const C = flat[i2];
      if (!A || !B || !C) continue;
      this.tris.push({
        faceId: face.id,
        a: to3D(frame, A.x, A.y),
        b: to3D(frame, B.x, B.y),
        c: to3D(frame, C.x, C.y),
        va: flatIds[i0],
        vb: flatIds[i1],
        vc: flatIds[i2],
      });
    }

    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        this.addEdge(a, b, face.id);
      }
    }
  }
}

/** Distance along the ray to a triangle, or null. Two-sided. */
export function rayTriangle(ray: Ray, a: Vector3, b: Vector3, c: Vector3): number | null {
  const e1 = b.clone().sub(a);
  const e2 = c.clone().sub(a);
  const p = new Vector3().crossVectors(ray.direction, e2);
  const det = e1.dot(p);
  if (Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  const tv = ray.origin.clone().sub(a);
  const u = tv.dot(p) * inv;
  if (u < -1e-9 || u > 1 + 1e-9) return null;
  const q = new Vector3().crossVectors(tv, e1);
  const v = ray.direction.dot(q) * inv;
  if (v < -1e-9 || u + v > 1 + 1e-9) return null;
  const t = e2.dot(q) * inv;
  return t > 0 ? t : null;
}

/**
 * Nearest face hit along a ray. When two coplanar faces overlap at the same depth
 * (for example a copied face lying on a wall), the smaller face wins so the detail
 * face on top can be picked.
 */
export function raycastFaces(index: ModelIndex, ray: Ray): FaceHit | null {
  let bestT = Infinity;
  let bestFace = -1;
  let bestArea = Infinity;
  const areaOf = (faceId: number): number => index.faces.get(faceId)?.area ?? Infinity;
  for (const tri of index.tris) {
    const t = rayTriangle(ray, tri.a, tri.b, tri.c);
    if (t === null) continue;
    if (bestFace < 0) {
      bestT = t;
      bestFace = tri.faceId;
      bestArea = areaOf(tri.faceId);
      continue;
    }
    const tol = 1e-6 * Math.max(1, Math.abs(bestT));
    if (t < bestT - tol) {
      bestT = t;
      bestFace = tri.faceId;
      bestArea = areaOf(tri.faceId);
      continue;
    }
    if (t > bestT + tol) continue;
    const area = areaOf(tri.faceId);
    if (area < bestArea - 1e-9) {
      bestT = Math.min(bestT, t);
      bestFace = tri.faceId;
      bestArea = area;
    }
  }
  if (bestFace < 0) return null;
  return { faceId: bestFace, t: bestT, point: ray.origin.clone().addScaledVector(ray.direction, bestT) };
}

/** Intersection of a ray with a plane, or null (parallel or behind). */
export function rayPlane(ray: Ray, origin: Vector3, normal: Vector3): { t: number; point: Vector3 } | null {
  const denom = ray.direction.dot(normal);
  if (Math.abs(denom) < 1e-10) return null;
  const t = origin.clone().sub(ray.origin).dot(normal) / denom;
  if (t <= 0) return null;
  return { t, point: ray.origin.clone().addScaledVector(ray.direction, t) };
}

/** Intersection of a ray with the horizontal plane z = z0. */
export function rayHorizontalPlane(ray: Ray, z0: number): { t: number; point: Vector3 } | null {
  if (Math.abs(ray.direction.z) < 1e-10) return null;
  const t = (z0 - ray.origin.z) / ray.direction.z;
  if (t <= 0) return null;
  return { t, point: ray.origin.clone().addScaledVector(ray.direction, t) };
}

/**
 * Closest point on the infinite line (origin + s * dir) to the ray.
 * Returns the parameter s. Falls back to 0 when the line and ray are parallel.
 */
export function closestLineToRay(origin: Vector3, dir: Vector3, ray: Ray): number {
  const a = dir.dot(dir);
  const b = dir.dot(ray.direction);
  const denom = a - b * b;
  if (Math.abs(denom) < 1e-9) return 0;
  const w0 = origin.clone().sub(ray.origin);
  const d = dir.dot(w0);
  const e = ray.direction.dot(w0);
  return (b * e - d) / denom;
}

/** True when a 2D point is inside a loop or within tol of its boundary. */
function onOrInLoop(p: Vector2, loop: Vector2[], tol: number): boolean {
  if (pointInPoly(p, loop)) return true;
  for (let i = 0; i < loop.length; i++) {
    if (distPointToSegment2D(p, loop[i], loop[(i + 1) % loop.length]) <= tol) return true;
  }
  return false;
}

/**
 * End point of the segment from start to target clipped to the face region.
 * Stops at the outer boundary and at holes. A zero-length segment on the face
 * returns the point itself; one off the face returns null.
 */
export function clipSegmentToFace(fi: FaceInfo, start: Vector3, target: Vector3): Vector3 | null {
  const s2 = to2D(fi.frame, start);
  const e2 = to2D(fi.frame, target);
  if (s2.distanceToSquared(e2) < 1e-18) return pointOnFace(fi, target) ? target.clone() : null;
  const pieces = clipSegmentToRegion(s2, e2, fi.loops2D);
  if (pieces.length === 0) return null;
  const piece = pieces.find((p) => p.t0 < 1e-6) ?? pieces[0];
  return to3D(fi.frame, piece.seg.b.x, piece.seg.b.y);
}

export function pointOnFace(fi: FaceInfo, p: Vector3, tol = 0.01): boolean {
  const d = p.clone().sub(fi.frame.origin).dot(fi.frame.normal);
  if (Math.abs(d) > tol) return false;
  const p2 = to2D(fi.frame, p);
  if (!onOrInLoop(p2, fi.loops2D[0], tol)) return false;
  for (let i = 1; i < fi.loops2D.length; i++) {
    if (pointInPoly(p2, fi.loops2D[i]) && distToLoop(p2, fi.loops2D[i]) > tol) return false;
  }
  return true;
}

function distToLoop(p: Vector2, loop: Vector2[]): number {
  let best = Infinity;
  for (let i = 0; i < loop.length; i++) {
    best = Math.min(best, distPointToSegment2D(p, loop[i], loop[(i + 1) % loop.length]));
  }
  return best;
}

/**
 * Find the face that a point lies on. When two faces contain the point (an edge or
 * corner), the preferred face wins, then the smallest face.
 */
export function faceForPoint(index: ModelIndex, p: Vector3, preferredFaceId: number | null): number | null {
  if (preferredFaceId !== null) {
    const fi = index.faces.get(preferredFaceId);
    if (fi && pointOnFace(fi, p)) return preferredFaceId;
  }
  let best: number | null = null;
  let bestArea = Infinity;
  for (const fi of index.faces.values()) {
    if (fi.area < bestArea && pointOnFace(fi, p)) {
      best = fi.face.id;
      bestArea = fi.area;
    }
  }
  return best;
}
