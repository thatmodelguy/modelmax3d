import { Ray, ShapeUtils, Vector2, Vector3 } from 'three';
import {
  Face,
  Model,
  clampSmoothness,
  distPointToSegment2D,
  edgeKey,
  to2D,
  to3D,
  type PlaneFrame,
  type Vertex,
} from './model';
import { clipSegmentToRegion, pointInPoly, signedArea, type Pt } from './arrange2d';

export interface FaceInfo {
  /** Dense slot of this face in ModelIndex.faceList. */
  slot: number;
  face: Face;
  frame: PlaneFrame;
  normal: Vector3;
  centroid: Vector3;
  area: number;
  loops2D: Pt[][];
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  /** Cached centre, or undefined when the centre has not been built yet. */
  peekCentroid?(): Vector3 | undefined;
}

export interface Tri {
  faceId: number;
  /** Dense slot of the face in ModelIndex.faceList. */
  slot: number;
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
  /** Dense face slots of the first two faces, or -1. */
  slotA: number;
  slotB: number;
}

/** Edge record whose string key is built only when something reads it. */
class EdgeRecord implements EdgeRec {
  private _key: string | undefined;

  constructor(
    public a: number,
    public b: number,
    public faces: number[] = [],
    public slotA = -1,
    public slotB = -1,
  ) {}

  get key(): string {
    if (this._key === undefined) this._key = edgeKey(this.a, this.b);
    return this._key;
  }
}

export interface FaceHit {
  faceId: number;
  t: number;
  point: Vector3;
}

interface FacePrecomputed {
  frame: PlaneFrame;
  loops2D: Pt[][];
  centroid: Vector3;
  area: number;
}

function buildFaceFrame(model: Model, face: Face, normal: Vector3): PlaneFrame {
  const outer = face.loops[0] ?? [];
  const vertices = model.vertices;
  const first = vertices.get(outer[0]);
  const origin = first ? new Vector3(first.x, first.y, first.z) : new Vector3();
  let bestX = 1;
  let bestY = 0;
  let bestZ = 0;
  let bestLen = -1;
  for (let i = 0; i < outer.length; i++) {
    const a = vertices.get(outer[i]);
    const b = vertices.get(outer[(i + 1) % outer.length]);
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
  const dot = bestX * normal.x + bestY * normal.y + bestZ * normal.z;
  let ux = bestX - normal.x * dot;
  let uy = bestY - normal.y * dot;
  let uz = bestZ - normal.z * dot;
  const uLen = Math.sqrt(ux * ux + uy * uy + uz * uz);
  if (uLen < 1e-9) {
    ux = 1;
    uy = 0;
    uz = 0;
  } else {
    ux /= uLen;
    uy /= uLen;
    uz /= uLen;
  }
  return {
    origin,
    normal,
    u: new Vector3(ux, uy, uz),
    v: new Vector3(normal.y * uz - normal.z * uy, normal.z * ux - normal.x * uz, normal.x * uy - normal.y * ux),
  };
}

function projectLoops(face: Face, vertices: ReadonlyMap<number, Vertex>, frame: PlaneFrame): Pt[][] {
  const loops = face.loops;
  const out: Pt[][] = new Array(loops.length);
  const { origin, u, v } = frame;
  for (let li = 0; li < loops.length; li++) {
    const loop = loops[li];
    const pts: Pt[] = new Array(loop.length);
    for (let i = 0; i < loop.length; i++) {
      const vert = vertices.get(loop[i]);
      if (!vert) {
        pts[i] = { x: 0, y: 0 };
        continue;
      }
      const dx = vert.x - origin.x;
      const dy = vert.y - origin.y;
      const dz = vert.z - origin.z;
      pts[i] = {
        x: dx * u.x + dy * u.y + dz * u.z,
        y: dx * v.x + dy * v.y + dz * v.z,
      };
    }
    out[li] = pts;
  }
  return out;
}

function loopsArea(loops: Pt[][]): number {
  let value = Math.abs(signedArea(loops[0]));
  for (let li = 1; li < loops.length; li++) value -= Math.abs(signedArea(loops[li]));
  return value;
}

function loopsCentroid(loops: Pt[][], frame: PlaneFrame, convex: boolean): Vector3 {
  const outer = loops[0];
  let crossSum = 0;
  let cxSum = 0;
  let cySum = 0;
  for (let i = 0; i < outer.length; i++) {
    const p = outer[i];
    const q = outer[(i + 1) % outer.length];
    const cross = p.x * q.y - q.x * p.y;
    crossSum += cross;
    cxSum += (p.x + q.x) * cross;
    cySum += (p.y + q.y) * cross;
  }
  let cx2: number;
  let cy2: number;
  if (Math.abs(crossSum) < 1e-12) {
    let sx = 0;
    let sy = 0;
    for (let i = 0; i < outer.length; i++) {
      sx += outer[i].x;
      sy += outer[i].y;
    }
    cx2 = outer.length > 0 ? sx / outer.length : 0;
    cy2 = outer.length > 0 ? sy / outer.length : 0;
  } else {
    cx2 = cxSum / (3 * crossSum);
    cy2 = cySum / (3 * crossSum);
  }
  if (!convex) {
    const inside = (x: number, y: number): boolean => {
      if (!pointInPoly({ x, y }, outer)) return false;
      for (let li = 1; li < loops.length; li++) {
        if (pointInPoly({ x, y }, loops[li])) return false;
      }
      return true;
    };
    if (!inside(cx2, cy2)) {
      let sx = 0;
      let sy = 0;
      for (const p of outer) {
        sx += p.x;
        sy += p.y;
      }
      const ax = outer.length > 0 ? sx / outer.length : 0;
      const ay = outer.length > 0 ? sy / outer.length : 0;
      if (inside(ax, ay)) {
        cx2 = ax;
        cy2 = ay;
      }
    }
  }
  const { origin, u, v } = frame;
  return new Vector3(
    origin.x + u.x * cx2 + v.x * cy2,
    origin.y + u.y * cx2 + v.y * cy2,
    origin.z + u.z * cx2 + v.z * cy2,
  );
}

/** Face info whose 2D projection, frame, centroid and area are built on demand. */
class IndexedFace implements FaceInfo {
  readonly slot: number;
  readonly face: Face;
  readonly normal: Vector3;
  readonly minX: number;
  readonly minY: number;
  readonly minZ: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly maxZ: number;
  private readonly model: Model;
  private readonly convex: boolean;
  private cachedFrame: PlaneFrame | undefined;
  private cachedLoops2D: Pt[][] | undefined;
  private cachedCentroid: Vector3 | undefined;
  private cachedArea: number | undefined;

  constructor(
    model: Model,
    slot: number,
    face: Face,
    normal: Vector3,
    minX: number,
    minY: number,
    minZ: number,
    maxX: number,
    maxY: number,
    maxZ: number,
    convex: boolean,
    precomputed?: FacePrecomputed,
  ) {
    this.model = model;
    this.slot = slot;
    this.face = face;
    this.normal = normal;
    this.minX = minX;
    this.minY = minY;
    this.minZ = minZ;
    this.maxX = maxX;
    this.maxY = maxY;
    this.maxZ = maxZ;
    this.convex = convex;
    if (precomputed) {
      this.cachedFrame = precomputed.frame;
      this.cachedLoops2D = precomputed.loops2D;
      this.cachedCentroid = precomputed.centroid;
      this.cachedArea = precomputed.area;
    }
  }

  get frame(): PlaneFrame {
    if (!this.cachedFrame) this.cachedFrame = buildFaceFrame(this.model, this.face, this.normal);
    return this.cachedFrame;
  }

  get loops2D(): Pt[][] {
    if (!this.cachedLoops2D) this.cachedLoops2D = projectLoops(this.face, this.model.vertices, this.frame);
    return this.cachedLoops2D;
  }

  get area(): number {
    if (this.cachedArea === undefined) this.cachedArea = loopsArea(this.loops2D);
    return this.cachedArea;
  }

  get centroid(): Vector3 {
    if (!this.cachedCentroid) {
      this.cachedCentroid = loopsCentroid(this.loops2D, this.frame, this.convex);
    }
    return this.cachedCentroid;
  }

  peekCentroid(): Vector3 | undefined {
    return this.cachedCentroid;
  }
}

/** True when a 3D planar quad has four corners that all turn the same way around the normal. */
function isConvexQuad3(a: Vector3, b: Vector3, c: Vector3, d: Vector3, normal: Vector3): boolean {
  const nx = normal.x;
  const ny = normal.y;
  const nz = normal.z;
  const turn = (p: Vector3, q: Vector3, r: Vector3): number => {
    const ux = q.x - p.x;
    const uy = q.y - p.y;
    const uz = q.z - p.z;
    const vx = r.x - q.x;
    const vy = r.y - q.y;
    const vz = r.z - q.z;
    return nx * (uy * vz - uz * vy) + ny * (uz * vx - ux * vz) + nz * (ux * vy - uy * vx);
  };
  const c1 = turn(a, b, c);
  if (Math.abs(c1) < 1e-9) return false;
  const positive = c1 > 0;
  const c2 = turn(b, c, d);
  if (Math.abs(c2) < 1e-9 || c2 > 0 !== positive) return false;
  const c3 = turn(c, d, a);
  if (Math.abs(c3) < 1e-9 || c3 > 0 !== positive) return false;
  const c4 = turn(d, a, b);
  if (Math.abs(c4) < 1e-9 || c4 > 0 !== positive) return false;
  return true;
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
  /** Dense face info list, indexed by FaceInfo.slot. */
  readonly faceList: FaceInfo[] = [];
  /** Face slots that use each vertex, indexed by vertex id. */
  readonly vertexFaceSlots: (number[] | undefined)[];
  readonly tris: Tri[] = [];
  readonly edgeList: EdgeRec[] = [];
  private readonly edgeSlots = new Map<number, EdgeRec>();
  private readonly edgeBase: number;
  /** Shared render-position vectors for triangle corners, indexed by vertex id. */
  private readonly posCache: (Vector3 | undefined)[];
  private _edges: Map<string, EdgeRec> | undefined;

  constructor(model: Model) {
    this.model = model;
    let maxVertexId = 0;
    for (const id of model.vertices.keys()) if (id > maxVertexId) maxVertexId = id;
    this.edgeBase = Math.max(1, maxVertexId + 1);
    this.posCache = new Array(maxVertexId + 1);
    this.vertexFaceSlots = new Array(maxVertexId + 1);
    for (const [id, v] of model.vertices) this.posCache[id] = new Vector3(v.x, v.y, v.z);
    for (const face of model.faces.values()) {
      this.addFace(model, face);
    }
    for (const [a, b] of model.looseEdges) this.addEdge(a, b, null);
  }

  /** Edges by string key. Built on first use so render rebuilds skip the keys and map. */
  get edges(): Map<string, EdgeRec> {
    if (!this._edges) {
      const map = new Map<string, EdgeRec>();
      for (const rec of this.edgeList) map.set(rec.key, rec);
      this._edges = map;
    }
    return this._edges;
  }

  /** Edge record between two vertices, without building string keys or the edges map. */
  edge(a: number, b: number): EdgeRec | undefined {
    if (a === b) return undefined;
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    return this.edgeSlots.get(lo * this.edgeBase + hi);
  }

  private addEdge(a: number, b: number, faceId: number | null): void {
    if (a === b) return;
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const edgeSlot = lo * this.edgeBase + hi;
    let rec = this.edgeSlots.get(edgeSlot);
    if (!rec) {
      rec = new EdgeRecord(lo, hi);
      this.edgeSlots.set(edgeSlot, rec);
      this.edgeList.push(rec);
    }
    if (faceId !== null && !rec.faces.includes(faceId)) rec.faces.push(faceId);
  }

  private addFace(model: Model, face: Face): void {
    const outer = face.loops[0] ?? [];
    const outerLen = outer.length;
    if (outerLen < 3) return;
    let nx = 0;
    let ny = 0;
    let nz = 0;
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;
    const posCache = this.posCache;
    let a = posCache[outer[0]];
    for (let i = 0; i < outerLen; i++) {
      const b = posCache[outer[(i + 1) % outerLen]];
      if (a && b) {
        nx += (a.y - b.y) * (a.z + b.z);
        ny += (a.z - b.z) * (a.x + b.x);
        nz += (a.x - b.x) * (a.y + b.y);
        if (a.x < minX) minX = a.x;
        if (a.y < minY) minY = a.y;
        if (a.z < minZ) minZ = a.z;
        if (a.x > maxX) maxX = a.x;
        if (a.y > maxY) maxY = a.y;
        if (a.z > maxZ) maxZ = a.z;
      }
      a = b;
    }
    const normalLenSq = nx * nx + ny * ny + nz * nz;
    if (normalLenSq < 1e-18) return;
    const normalScale = 1 / Math.sqrt(normalLenSq);
    const normal = new Vector3(nx * normalScale, ny * normalScale, nz * normalScale);
    const origin = posCache[outer[0]] ?? new Vector3();
    const slot = this.faceList.length;
    const tris = this.tris;
    const faceId = face.id;

    let convexOuter = face.loops.length === 1 && outerLen === 3;
    if (!convexOuter && face.loops.length === 1 && outerLen === 4) {
      const p0 = posCache[outer[0]];
      const p1 = posCache[outer[1]];
      const p2 = posCache[outer[2]];
      const p3 = posCache[outer[3]];
      if (p0 && p1 && p2 && p3) convexOuter = isConvexQuad3(p0, p1, p2, p3, normal);
    }

    if (convexOuter) {
      const info = new IndexedFace(model, slot, face, normal, minX, minY, minZ, maxX, maxY, maxZ, true);
      this.faceList.push(info);
      this.faces.set(face.id, info);
      for (let i = 1; i < outerLen - 1; i++) {
        const va = outer[0];
        const vb = outer[i];
        const vc = outer[i + 1];
        tris.push({
          faceId,
          slot,
          a: posCache[va] ?? origin,
          b: posCache[vb] ?? origin,
          c: posCache[vc] ?? origin,
          va,
          vb,
          vc,
        });
      }
    } else {
      const frame = buildFaceFrame(model, face, normal);
      const loops2D = projectLoops(face, model.vertices, frame);
      const area = loopsArea(loops2D);
      const centroid = loopsCentroid(loops2D, frame, false);
      const info = new IndexedFace(model, slot, face, normal, minX, minY, minZ, maxX, maxY, maxZ, false, {
        frame,
        loops2D,
        centroid,
        area,
      });
      this.faceList.push(info);
      this.faces.set(face.id, info);
      const outer2D = loops2D[0];
      const { origin: frameOrigin, u: frameU, v: frameV } = frame;
      const ox = frameOrigin.x;
      const oy = frameOrigin.y;
      const oz = frameOrigin.z;
      const flatIds = face.loops.length === 1 ? outer : face.loops.flat();
      const contour = outer2D.map((p) => new Vector2(p.x, p.y));
      const holes = loops2D.slice(1).map((loop) => loop.map((p) => new Vector2(p.x, p.y)));
      const flat: Pt[] = [...contour, ...holes.flat()];
      try {
        const indices = ShapeUtils.triangulateShape(contour, holes);
        for (let k = 0; k < indices.length; k++) {
          const tri = indices[k];
          const A = flat[tri[0]];
          const B = flat[tri[1]];
          const C = flat[tri[2]];
          if (!A || !B || !C) continue;
          const va = flatIds[tri[0]];
          const vb = flatIds[tri[1]];
          const vc = flatIds[tri[2]];
          tris.push({
            faceId,
            slot,
            a: new Vector3(ox + frameU.x * A.x + frameV.x * A.y, oy + frameU.y * A.x + frameV.y * A.y, oz + frameU.z * A.x + frameV.z * A.y),
            b: new Vector3(ox + frameU.x * B.x + frameV.x * B.y, oy + frameU.y * B.x + frameV.y * B.y, oz + frameU.z * B.x + frameV.z * B.y),
            c: new Vector3(ox + frameU.x * C.x + frameV.x * C.y, oy + frameU.y * C.x + frameV.y * C.y, oz + frameU.z * C.x + frameV.z * C.y),
            va,
            vb,
            vc,
          });
        }
      } catch {
        // Keep faces that earcut cannot triangulate out of the render triangles.
      }
    }

    const edgeSlots = this.edgeSlots;
    const edgeList = this.edgeList;
    const edgeBase = this.edgeBase;
    const vertexFaces = this.vertexFaceSlots;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        if (a !== b) {
          const lo = a < b ? a : b;
          const hi = a < b ? b : a;
          const edgeSlot = lo * edgeBase + hi;
          let rec = edgeSlots.get(edgeSlot);
          if (!rec) {
            rec = new EdgeRecord(lo, hi);
            edgeSlots.set(edgeSlot, rec);
            edgeList.push(rec);
          }
          if (rec.faces.length === 0 || rec.faces[rec.faces.length - 1] !== faceId) {
            if (rec.faces.length === 0) rec.slotA = slot;
            else if (rec.faces.length === 1) rec.slotB = slot;
            rec.faces.push(faceId);
          }
        }
        let faces = vertexFaces[a];
        if (!faces) {
          faces = [slot];
          vertexFaces[a] = faces;
        } else if (faces[faces.length - 1] !== slot) {
          faces.push(slot);
        }
      }
    }
  }
}

/** Distance along the ray to a triangle, or null. Two-sided. */
export function rayTriangle(ray: Ray, a: Vector3, b: Vector3, c: Vector3): number | null {
  const e1x = b.x - a.x;
  const e1y = b.y - a.y;
  const e1z = b.z - a.z;
  const e2x = c.x - a.x;
  const e2y = c.y - a.y;
  const e2z = c.z - a.z;
  const dx = ray.direction.x;
  const dy = ray.direction.y;
  const dz = ray.direction.z;
  const px = dy * e2z - dz * e2y;
  const py = dz * e2x - dx * e2z;
  const pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  const tx = ray.origin.x - a.x;
  const ty = ray.origin.y - a.y;
  const tz = ray.origin.z - a.z;
  const u = (tx * px + ty * py + tz * pz) * inv;
  if (u < -1e-9 || u > 1 + 1e-9) return null;
  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * inv;
  if (v < -1e-9 || u + v > 1 + 1e-9) return null;
  const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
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
function onOrInLoop(p: Pt, loop: Pt[], tol: number): boolean {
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
  if (
    p.x < fi.minX - tol ||
    p.x > fi.maxX + tol ||
    p.y < fi.minY - tol ||
    p.y > fi.maxY + tol ||
    p.z < fi.minZ - tol ||
    p.z > fi.maxZ + tol
  ) {
    return false;
  }
  const d = p.clone().sub(fi.frame.origin).dot(fi.frame.normal);
  if (Math.abs(d) > tol) return false;
  const p2 = to2D(fi.frame, p);
  if (!onOrInLoop(p2, fi.loops2D[0], tol)) return false;
  for (let i = 1; i < fi.loops2D.length; i++) {
    if (pointInPoly(p2, fi.loops2D[i]) && distToLoop(p2, fi.loops2D[i]) > tol) return false;
  }
  return true;
}

function distToLoop(p: Pt, loop: Pt[]): number {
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
    if (!pointOnFace(fi, p)) continue;
    const area = fi.area;
    if (area < bestArea) {
      best = fi.face.id;
      bestArea = area;
    }
  }
  return best;
}
