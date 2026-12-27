import { PerspectiveCamera, Ray, Vector3 } from 'three';
import { Model } from './model';
import {
  EdgeRec,
  FaceHit,
  ModelIndex,
  faceForPoint,
  pointOnFace,
  raycastFaces,
  rayPlane,
  rayHorizontalPlane,
} from './indexing';

/** Grid spacing in inches for the default feet grid. */
export const GRID_STEP = 12;

/** Grid spacing choices: feet (12 inches) or inches (1 inch). */
export type GridUnit = 'feet' | 'inches';

/** Grid spacing in inches for the chosen unit. */
export function gridStep(unit: GridUnit): number {
  return unit === 'inches' ? 1 : GRID_STEP;
}

export type SnapKind =
  | 'origin'
  | 'endpoint'
  | 'midpoint'
  | 'center'
  | 'edge'
  | 'face'
  | 'ground'
  | 'grid'
  | 'axis'
  | 'intersection';

export const SNAP_LABELS: Record<SnapKind, string> = {
  origin: 'Origin',
  endpoint: 'Endpoint',
  midpoint: 'Midpoint',
  center: 'Center',
  edge: 'On Edge',
  face: 'On Face',
  ground: 'On Ground',
  grid: 'On Grid',
  axis: 'On Axis',
  intersection: 'Intersection',
};

export interface SnapGuideLine {
  from: Vector3;
  to: Vector3;
  color: string;
}

export interface SnapInference {
  kind: 'axis' | 'intersection';
  color: string;
  guides: SnapGuideLine[];
}

export function isKeyPointSnap(kind: SnapKind): boolean {
  return kind === 'origin' || kind === 'endpoint' || kind === 'midpoint' || kind === 'center' || kind === 'edge';
}

export interface SnapOptions {
  /** Snap points on the drawing plane to the grid instead of geometry. */
  gridSnap?: boolean;
  /** Grid spacing in inches. Wins over gridUnit when given. */
  gridStep?: number;
  /** Grid spacing unit. Defaults to feet. */
  gridUnit?: GridUnit;
}

/**
 * Snap a point on a plane to the grid. The two world axes with the smallest
 * normal parts are rounded to steps of `step`; the third coordinate is solved
 * so the point stays on the plane.
 */
export function snapToGrid(
  p: Vector3,
  planeOrigin: Vector3,
  planeNormal: Vector3,
  step = GRID_STEP,
): Vector3 {
  const axes = ['x', 'y', 'z'] as const;
  const abs = [Math.abs(planeNormal.x), Math.abs(planeNormal.y), Math.abs(planeNormal.z)];
  let k = 0;
  if (abs[1] > abs[k]) k = 1;
  if (abs[2] > abs[k]) k = 2;
  const nk = abs[k] > 0 ? planeNormal[axes[k]] : 0;
  if (Math.abs(nk) < 1e-9) return p.clone();
  const i = (k + 1) % 3;
  const j = (k + 2) % 3;
  const out = p.clone();
  out[axes[i]] = Math.round(out[axes[i]] / step) * step;
  out[axes[j]] = Math.round(out[axes[j]] / step) * step;
  const oi = planeOrigin[axes[i]];
  const oj = planeOrigin[axes[j]];
  const ok = planeOrigin[axes[k]];
  out[axes[k]] =
    ok -
    (planeNormal[axes[i]] * (out[axes[i]] - oi) + planeNormal[axes[j]] * (out[axes[j]] - oj)) / nk;
  return out;
}

/** Snap a signed length to the nearest grid step. */
export function snapLengthToGrid(length: number, step = GRID_STEP): number {
  const snapped = Math.sign(length) * Math.round(Math.abs(length) / step) * step;
  return snapped === 0 ? 0 : snapped;
}

export interface SnapResult {
  point: Vector3;
  kind: SnapKind;
  label: string;
  /** Face that drawing can use from this point. null = ground plane. */
  faceId: number | null;
  normal: Vector3 | null;
  screen: { x: number; y: number };
  /** Direction of the hovered edge, used for edge-extension inference. */
  edgeDirection?: Vector3 | null;
  /** Alignment guide lines and label metadata when an inference snap won. */
  inference?: SnapInference;
}

export interface Viewport {
  camera: PerspectiveCamera;
  left: number;
  top: number;
  width: number;
  height: number;
}

/** Build a world-space ray from a mouse position. */
export function rayFromClient(
  clientX: number,
  clientY: number,
  camera: PerspectiveCamera,
  vp: Viewport,
  out = new Ray(),
): Ray {
  const nx = ((clientX - vp.left) / vp.width) * 2 - 1;
  const ny = -(((clientY - vp.top) / vp.height) * 2 - 1);
  out.origin.setFromMatrixPosition(camera.matrixWorld);
  out.direction.set(nx, ny, 0.5).unproject(camera).sub(out.origin).normalize();
  return out;
}

export function projectToScreen(
  p: Vector3,
  camera: PerspectiveCamera,
  vp: Viewport,
): { x: number; y: number; z: number } {
  const v = p.clone().project(camera);
  return {
    x: vp.left + (v.x * 0.5 + 0.5) * vp.width,
    y: vp.top + (-v.y * 0.5 + 0.5) * vp.height,
    z: v.z,
  };
}

export interface PointCandidate {
  point: Vector3;
  kind: 'origin' | 'endpoint' | 'midpoint' | 'center';
  label: string;
  edgeDirection?: Vector3 | null;
}

/** Build a snap marker result for a key point or an edge point. */
export function snapResultAt(
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  point: Vector3,
  kind: SnapKind,
  label: string,
  preferredFaceId: number | null,
): SnapResult {
  const fid = faceForPoint(index, point, preferredFaceId);
  const screen = projectToScreen(point, camera, vp);
  return {
    point: point.clone(),
    kind,
    label,
    faceId: fid,
    normal: fid !== null ? index.faces.get(fid)!.normal.clone() : new Vector3(0, 0, 1),
    screen: { x: screen.x, y: screen.y },
  };
}

/** Snap marker for a grid point on a face or on the ground (when id is null). */
export function gridSnapAt(
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  point: Vector3,
  preferredFaceId: number | null,
): SnapResult {
  return snapResultAt(index, camera, vp, point, 'grid', SNAP_LABELS.grid, preferredFaceId);
}

/** Snap the cursor ray to the grid on a plane, or null when the ray misses it. */
export function gridPointOnPlane(
  ray: Ray,
  planeOrigin: Vector3,
  planeNormal: Vector3,
  step = GRID_STEP,
): Vector3 | null {
  const hit = rayPlane(ray, planeOrigin, planeNormal);
  return hit ? snapToGrid(hit.point, planeOrigin, planeNormal, step) : null;
}

/**
 * How far behind the surface under the cursor a key point may be and still snap.
 * It is small, but allows points on the silhouette edge of an object to snap
 * when the cursor is a pixel or two outside the face.
 */
function occlusionTolerance(hitT: number | null): number {
  return hitT === null ? 0 : Math.max(0.5, hitT * 0.01);
}

/** Precomputed camera and ray values for fast screen-space candidate scoring. */
function makeCandidateScorer(
  ray: Ray,
  camera: PerspectiveCamera,
  vp: Viewport,
  clientX: number,
  clientY: number,
  hitT: number | null,
) {
  const m = camera.matrixWorldInverse.elements;
  const p = camera.projectionMatrix.elements;
  const pxScale = p[0] !== 0 ? 2 / Math.abs(vp.width * p[0]) : Infinity;
  const pyScale = p[5] !== 0 ? 2 / Math.abs(vp.height * p[5]) : Infinity;
  const coneScale = Math.max(pxScale, pyScale) * 1.5;
  const rox = ray.origin.x;
  const roy = ray.origin.y;
  const roz = ray.origin.z;
  const rdx = ray.direction.x;
  const rdy = ray.direction.y;
  const rdz = ray.direction.z;
  const tolerance = hitT !== null ? occlusionTolerance(hitT) : 0;
  return (x: number, y: number, z: number, radius: number, bonus: number): number | null => {
    const wx = x - rox;
    const wy = y - roy;
    const wz = z - roz;
    const t = wx * rdx + wy * rdy + wz * rdz;
    if (t <= 0) return null;
    if (hitT !== null && t > hitT + tolerance) return null;
    // Reject points clearly outside the cursor's screen cone before projecting.
    const limit = t * coneScale * (radius + 2);
    const perpSq = wx * wx + wy * wy + wz * wz - t * t;
    if (perpSq > limit * limit) return null;
    const vx = m[0] * x + m[4] * y + m[8] * z + m[12];
    const vy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const vz = m[2] * x + m[6] * y + m[10] * z + m[14];
    const w = p[3] * vx + p[7] * vy + p[11] * vz + p[15];
    if (Math.abs(w) < 1e-12) return null;
    const nz = (p[2] * vx + p[6] * vy + p[10] * vz + p[14]) / w;
    if (nz < -1 || nz > 1) return null;
    const sx = vp.left + (((p[0] * vx + p[4] * vy + p[8] * vz + p[12]) / w) * 0.5 + 0.5) * vp.width;
    const ny = (p[1] * vx + p[5] * vy + p[9] * vz + p[13]) / w;
    const sy = vp.top + (-ny * 0.5 + 0.5) * vp.height;
    const dx = sx - clientX;
    const dy = sy - clientY;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist > radius) return null;
    return dist - bonus;
  };
}

/** Fast conservative test: could any point in a bounding sphere score within the cursor radius? */
function makeBoundsTester(
  ray: Ray,
  camera: PerspectiveCamera,
  vp: Viewport,
  hitT: number | null,
) {
  const p = camera.projectionMatrix.elements;
  const pxScale = p[0] !== 0 ? 2 / Math.abs(vp.width * p[0]) : Infinity;
  const pyScale = p[5] !== 0 ? 2 / Math.abs(vp.height * p[5]) : Infinity;
  const coneScale = Math.max(pxScale, pyScale) * 1.5;
  const rox = ray.origin.x;
  const roy = ray.origin.y;
  const roz = ray.origin.z;
  const rdx = ray.direction.x;
  const rdy = ray.direction.y;
  const rdz = ray.direction.z;
  const tolerance = hitT !== null ? occlusionTolerance(hitT) : 0;
  return (cx: number, cy: number, cz: number, radius: number, screenRadius: number): boolean => {
    const ox = cx - rox;
    const oy = cy - roy;
    const oz = cz - roz;
    const t = ox * rdx + oy * rdy + oz * rdz;
    if (t + radius <= 0) return false;
    if (hitT !== null && t - radius > hitT + tolerance) return false;
    const perpSq = ox * ox + oy * oy + oz * oz - t * t;
    if (perpSq <= 0) return true;
    const maxT = Math.max(0, t + radius);
    const limit = maxT * coneScale * (screenRadius + 2) + radius;
    return perpSq <= limit * limit;
  };
}

function closestLineToRayScalar(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  ray: Ray,
): number {
  const b = dx * ray.direction.x + dy * ray.direction.y + dz * ray.direction.z;
  const denom = 1 - b * b;
  if (Math.abs(denom) < 1e-9) return 0;
  const wx = ox - ray.origin.x;
  const wy = oy - ray.origin.y;
  const wz = oz - ray.origin.z;
  const d = dx * wx + dy * wy + dz * wz;
  const e = ray.direction.x * wx + ray.direction.y * wy + ray.direction.z * wz;
  return (b * e - d) / denom;
}

/**
 * Find the nearest key point to the cursor: an endpoint, an edge midpoint or a face
 * centre. Points hidden behind the face under the cursor are ignored.
 */
export function pointSnap(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  ray: Ray,
  clientX: number,
  clientY: number,
  hitT: number | null,
  filter?: (p: Vector3) => boolean,
  excludeFaces?: ReadonlySet<number>,
): PointCandidate | null {
  let excludeVertices: Set<number> | null = null;
  if (excludeFaces && excludeFaces.size > 0) {
    excludeVertices = new Set<number>();
    for (const fid of excludeFaces) {
      const f = model.faces.get(fid);
      if (!f) continue;
      for (const loop of f.loops) for (const v of loop) excludeVertices.add(v);
    }
  }
  const edgeExcluded = (e: EdgeRec): boolean =>
    excludeFaces !== undefined && e.faces.some((fid) => excludeFaces.has(fid));
  const scoreAt = makeCandidateScorer(ray, camera, vp, clientX, clientY, hitT);
  const mayScore = makeBoundsTester(ray, camera, vp, hitT);
  let bestScore = Infinity;
  let best: PointCandidate | null = null;
  const consider = (
    x: number,
    y: number,
    z: number,
    kind: PointCandidate['kind'],
    label: string,
    radius: number,
    bonus: number,
    edgeDirection: Vector3 | null = null,
  ) => {
    if (filter && !filter(new Vector3(x, y, z))) return;
    const maxRadius = Math.min(radius, bestScore + bonus);
    if (maxRadius <= 0) return;
    const score = scoreAt(x, y, z, maxRadius, bonus);
    if (score !== null && score < bestScore) {
      bestScore = score;
      best = { point: new Vector3(x, y, z), kind, label, edgeDirection };
    }
  };

  // The world origin (centre of the X, Y and Z axes) is always a snap target,
  // unless an excluded vertex sits there.
  let originExcluded = false;
  if (excludeVertices) {
    for (const id of excludeVertices) {
      const v = model.vertices.get(id);
      if (v && v.x * v.x + v.y * v.y + v.z * v.z < 1e-12) {
        originExcluded = true;
        break;
      }
    }
  }
  if (!originExcluded) consider(0, 0, 0, 'origin', SNAP_LABELS.origin, 14, 6);
  for (const v of model.vertices.values()) {
    if (excludeVertices?.has(v.id)) continue;
    consider(v.x, v.y, v.z, 'endpoint', SNAP_LABELS.endpoint, 13, 4);
  }
  for (const e of index.edgeList) {
    if (edgeExcluded(e)) continue;
    const a = model.vertices.get(e.a);
    const b = model.vertices.get(e.b);
    if (!a || !b) continue;
    const mx = (a.x + b.x) * 0.5;
    const my = (a.y + b.y) * 0.5;
    const mz = (a.z + b.z) * 0.5;
    if (filter && !filter(new Vector3(mx, my, mz))) continue;
    const maxRadius = Math.min(11, bestScore + 2);
    if (maxRadius <= 0) continue;
    const score = scoreAt(mx, my, mz, maxRadius, 2);
    if (score === null || score >= bestScore) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dz = b.z - a.z;
    const len = Math.hypot(dx, dy, dz);
    bestScore = score;
    best = {
      point: new Vector3(mx, my, mz),
      kind: 'midpoint',
      label: SNAP_LABELS.midpoint,
      edgeDirection: len > 1e-9 ? new Vector3(dx / len, dy / len, dz / len) : null,
    };
  }
  for (const fi of index.faces.values()) {
    if (excludeFaces?.has(fi.face.id)) continue;
    let center = fi.peekCentroid?.();
    if (!center) {
      const cx = (fi.minX + fi.maxX) * 0.5;
      const cy = (fi.minY + fi.maxY) * 0.5;
      const cz = (fi.minZ + fi.maxZ) * 0.5;
      const radius = Math.hypot(fi.maxX - fi.minX, fi.maxY - fi.minY, fi.maxZ - fi.minZ) * 0.5;
      if (!mayScore(cx, cy, cz, radius, 13)) continue;
      center = fi.centroid;
    }
    consider(center.x, center.y, center.z, 'center', SNAP_LABELS.center, 13, 2);
  }
  return best;
}

/** Nearest edge to the cursor (within a few pixels). */
export function edgeSnap(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  ray: Ray,
  clientX: number,
  clientY: number,
  hitT: number | null,
  filter?: (p: Vector3) => boolean,
  excludeFaces?: ReadonlySet<number>,
  plane?: { origin: Vector3; normal: Vector3 },
): { point: Vector3; edge: EdgeRec } | null {
  const scoreAt = makeCandidateScorer(ray, camera, vp, clientX, clientY, hitT);
  const mayScore = makeBoundsTester(ray, camera, vp, hitT);
  let bestDist = 8;
  let best: { point: Vector3; edge: EdgeRec } | null = null;
  for (const e of index.edgeList) {
    if (excludeFaces && e.faces.some((fid) => excludeFaces.has(fid))) continue;
    const av = model.vertices.get(e.a);
    const bv = model.vertices.get(e.b);
    if (!av || !bv) continue;
    const ax = av.x;
    const ay = av.y;
    const az = av.z;
    const dx = bv.x - ax;
    const dy = bv.y - ay;
    const dz = bv.z - az;
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-9) continue;
    if (!mayScore((ax + bv.x) * 0.5, (ay + bv.y) * 0.5, (az + bv.z) * 0.5, len * 0.5, 8)) continue;
    const dirx = dx / len;
    const diry = dy / len;
    const dirz = dz / len;
    let s: number;
    if (plane) {
      const denom = dirx * plane.normal.x + diry * plane.normal.y + dirz * plane.normal.z;
      if (Math.abs(denom) > 1e-9) {
        // The edge crosses the drawing plane at one point.
        const off = (ax - plane.origin.x) * plane.normal.x + (ay - plane.origin.y) * plane.normal.y + (az - plane.origin.z) * plane.normal.z;
        const t = -off / denom;
        if (t < -1e-6 || t > len + 1e-6) continue;
        s = Math.min(len, Math.max(0, t));
      } else {
        // Parallel edge: only an edge lying in the plane can snap.
        const off = (ax - plane.origin.x) * plane.normal.x + (ay - plane.origin.y) * plane.normal.y + (az - plane.origin.z) * plane.normal.z;
        if (Math.abs(off) > 0.01) continue;
        s = closestLineToRayScalar(ax, ay, az, dirx, diry, dirz, ray);
        s = Math.min(len, Math.max(0, s));
      }
    } else {
      s = closestLineToRayScalar(ax, ay, az, dirx, diry, dirz, ray);
      s = Math.min(len, Math.max(0, s));
    }
    const px = ax + dirx * s;
    const py = ay + diry * s;
    const pz = az + dirz * s;
    if (filter && !filter(new Vector3(px, py, pz))) continue;
    const d = scoreAt(px, py, pz, bestDist, 0);
    if (d !== null && d < bestDist) {
      bestDist = d;
      best = { point: new Vector3(px, py, pz), edge: e };
    }
  }
  return best;
}

/**
 * Snap the cursor to a key point or an edge accepted by the filter. Returns the
 * snapped point and its snap marker, or null when there is no candidate.
 */
export function snapOnPlane(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  ray: Ray,
  clientX: number,
  clientY: number,
  hitT: number | null,
  filter: (p: Vector3) => boolean,
  preferredFaceId: number | null,
  plane?: { origin: Vector3; normal: Vector3 },
): { point: Vector3; snap: SnapResult } | null {
  const key = pointSnap(model, index, camera, vp, ray, clientX, clientY, hitT, filter);
  if (key) {
    return {
      point: key.point.clone(),
      snap: snapResultAt(index, camera, vp, key.point, key.kind, key.label, preferredFaceId),
    };
  }
  const edge = edgeSnap(model, index, camera, vp, ray, clientX, clientY, hitT, filter, undefined, plane);
  if (!edge) return null;
  const result = snapResultAt(index, camera, vp, edge.point, 'edge', SNAP_LABELS.edge, preferredFaceId);
  const dir = model.position(edge.edge.b).sub(model.position(edge.edge.a));
  const len = dir.length();
  if (len > 1e-9) result.edgeDirection = dir.multiplyScalar(1 / len);
  return { point: edge.point.clone(), snap: result };
}

function gridSnapResult(
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  ray: Ray,
  hit: FaceHit | null,
  step: number,
): SnapResult | null {
  if (hit) {
    const fi = index.faces.get(hit.faceId);
    if (!fi) return null;
    const point = snapToGrid(hit.point, fi.frame.origin, fi.normal, step);
    if (!pointOnFace(fi, point)) return null;
    return gridSnapAt(index, camera, vp, point, hit.faceId);
  }
  const point = gridPointOnPlane(ray, new Vector3(0, 0, 0), new Vector3(0, 0, 1), step);
  return point ? gridSnapAt(index, camera, vp, point, null) : null;
}

/**
 * Full inference for the mouse position: key points first, then edges, faces and
 * finally the ground plane. With grid snapping on, points snap to the grid on
 * the face under the cursor (or on the ground plane).
 */
export function inferSnap(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  clientX: number,
  clientY: number,
  options: SnapOptions = {},
): SnapResult | null {
  const ray = rayFromClient(clientX, clientY, camera, vp);
  const hit: FaceHit | null = raycastFaces(index, ray);
  const hitT = hit ? hit.t : null;

  if (options.gridSnap) {
    const step = options.gridStep ?? gridStep(options.gridUnit ?? 'feet');
    const grid = gridSnapResult(index, camera, vp, ray, hit, step);
    if (grid) return grid;
  }

  const cand = pointSnap(model, index, camera, vp, ray, clientX, clientY, hitT);
  if (cand) {
    const result = snapResultAt(index, camera, vp, cand.point, cand.kind, cand.label, hit ? hit.faceId : null);
    if (cand.edgeDirection) result.edgeDirection = cand.edgeDirection.clone();
    return result;
  }

  const es = edgeSnap(model, index, camera, vp, ray, clientX, clientY, hitT);
  if (es) {
    const result = snapResultAt(index, camera, vp, es.point, 'edge', SNAP_LABELS.edge, hit ? hit.faceId : null);
    const dir = model.position(es.edge.b).sub(model.position(es.edge.a));
    const len = dir.length();
    if (len > 1e-9) result.edgeDirection = dir.multiplyScalar(1 / len);
    return result;
  }

  if (hit) {
    const fi = index.faces.get(hit.faceId)!;
    return {
      point: hit.point,
      kind: 'face',
      label: SNAP_LABELS.face,
      faceId: hit.faceId,
      normal: fi.normal.clone(),
      screen: { x: clientX, y: clientY },
    };
  }

  const g = rayHorizontalPlane(ray, 0);
  if (g) {
    return {
      point: g.point,
      kind: 'ground',
      label: SNAP_LABELS.ground,
      faceId: null,
      normal: new Vector3(0, 0, 1),
      screen: { x: clientX, y: clientY },
    };
  }
  return null;
}
