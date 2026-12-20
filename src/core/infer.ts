import { PerspectiveCamera, Ray, Vector3 } from 'three';
import { Model } from './model';
import {
  EdgeRec,
  FaceHit,
  ModelIndex,
  closestLineToRay,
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
  let bestScore = Infinity;
  let best: PointCandidate | null = null;
  const consider = (
    p: Vector3,
    kind: PointCandidate['kind'],
    label: string,
    radius: number,
    bonus: number,
    edgeDirection: Vector3 | null = null,
  ) => {
    if (filter && !filter(p)) return;
    const t = p.clone().sub(ray.origin).dot(ray.direction);
    if (t <= 0) return;
    if (hitT !== null && t > hitT + occlusionTolerance(hitT)) return;
    const s = projectToScreen(p, camera, vp);
    if (s.z < -1 || s.z > 1) return;
    const dist = Math.hypot(s.x - clientX, s.y - clientY);
    if (dist > radius) return;
    const score = dist - bonus;
    if (score < bestScore) {
      bestScore = score;
      best = { point: p.clone(), kind, label, edgeDirection: edgeDirection ? edgeDirection.clone() : null };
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
  if (!originExcluded) consider(new Vector3(0, 0, 0), 'origin', SNAP_LABELS.origin, 14, 6);
  for (const v of model.vertices.values()) {
    if (excludeVertices?.has(v.id)) continue;
    consider(new Vector3(v.x, v.y, v.z), 'endpoint', SNAP_LABELS.endpoint, 13, 4);
  }
  for (const e of index.edgeList) {
    if (edgeExcluded(e)) continue;
    const a = model.position(e.a);
    const b = model.position(e.b);
    const dir = b.clone().sub(a);
    const len = dir.length();
    consider(
      a.clone().add(b).multiplyScalar(0.5),
      'midpoint',
      SNAP_LABELS.midpoint,
      11,
      2,
      len > 1e-9 ? dir.multiplyScalar(1 / len) : null,
    );
  }
  for (const fi of index.faces.values()) {
    if (excludeFaces?.has(fi.face.id)) continue;
    consider(fi.centroid.clone(), 'center', SNAP_LABELS.center, 13, 2);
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
  let bestDist = 8;
  let best: { point: Vector3; edge: EdgeRec } | null = null;
  for (const e of index.edgeList) {
    if (excludeFaces && e.faces.some((fid) => excludeFaces.has(fid))) continue;
    const a = model.position(e.a);
    const b = model.position(e.b);
    const dir = b.clone().sub(a);
    const len = dir.length();
    if (len < 1e-9) continue;
    dir.multiplyScalar(1 / len);
    let s: number;
    const denom = plane ? dir.dot(plane.normal) : 0;
    if (plane && Math.abs(denom) > 1e-9) {
      // The edge crosses the drawing plane at one point.
      const t = -a.clone().sub(plane.origin).dot(plane.normal) / denom;
      if (t < -1e-6 || t > len + 1e-6) continue;
      s = Math.min(len, Math.max(0, t));
    } else {
      // Parallel edge: only an edge lying in the plane can snap.
      if (plane && Math.abs(a.clone().sub(plane.origin).dot(plane.normal)) > 0.01) continue;
      s = Math.min(len, Math.max(0, closestLineToRay(a, dir, ray)));
    }
    const p = a.clone().addScaledVector(dir, s);
    if (filter && !filter(p)) continue;
    const t = p.clone().sub(ray.origin).dot(ray.direction);
    if (t <= 0) continue;
    if (hitT !== null && t > hitT + occlusionTolerance(hitT)) continue;
    const sp = projectToScreen(p, camera, vp);
    if (sp.z < -1 || sp.z > 1) continue;
    const d = Math.hypot(sp.x - clientX, sp.y - clientY);
    if (d < bestDist) {
      bestDist = d;
      best = { point: p, edge: e };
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
