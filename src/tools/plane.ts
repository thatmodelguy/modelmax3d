import { Vector3 } from 'three';
import type { App } from '../app';
import {
  gridSnapAt,
  isKeyPointSnap,
  projectToScreen,
  snapOnPlane,
  snapToGrid,
  type SnapResult,
} from '../core/infer';
import { acceptsAlignmentSnap } from '../core/inference';
import { WELD_EPS } from '../core/model';
import {
  clipSegmentToFace,
  pointOnFace,
  raycastFaces,
  rayPlane,
  type FaceInfo,
  type ModelIndex,
} from '../core/indexing';

export interface PlaneAnchor {
  point: Vector3;
  u: Vector3;
  v: Vector3;
  n: Vector3;
  faceId: number | null;
}

export type PlaneAxis = 'x' | 'y' | 'z';

const AXIS_KEYS: Record<string, PlaneAxis> = {
  ArrowRight: 'x',
  ArrowLeft: 'y',
  ArrowUp: 'z',
  ArrowDown: 'z',
};

/** Axis locked by an arrow key: Right X, Left Y, Up/Down Z. */
export function axisForKey(key: string): PlaneAxis | null {
  return AXIS_KEYS[key] ?? null;
}

/** Anchor on the world axes plane through `point` with the given normal axis. */
export function axisAnchor(point: Vector3, axis: PlaneAxis): PlaneAnchor {
  if (axis === 'x') {
    return {
      point: point.clone(),
      u: new Vector3(0, 1, 0),
      v: new Vector3(0, 0, 1),
      n: new Vector3(1, 0, 0),
      faceId: null,
    };
  }
  if (axis === 'y') {
    return {
      point: point.clone(),
      u: new Vector3(0, 0, 1),
      v: new Vector3(1, 0, 0),
      n: new Vector3(0, 1, 0),
      faceId: null,
    };
  }
  return {
    point: point.clone(),
    u: new Vector3(1, 0, 0),
    v: new Vector3(0, 1, 0),
    n: new Vector3(0, 0, 1),
    faceId: null,
  };
}

/** Plane anchor on a face at the given point. */
export function faceAnchor(point: Vector3, fi: FaceInfo): PlaneAnchor {
  return {
    point: point.clone(),
    u: fi.frame.u.clone(),
    v: fi.frame.v.clone(),
    n: fi.frame.normal.clone(),
    faceId: fi.face.id,
  };
}

/** Use the hovered face frame, or the ground plane when over empty space. */
export function makePlaneAnchor(app: App, hover: SnapResult): PlaneAnchor {
  const fi = hover.faceId !== null ? app.snapIndex.faces.get(hover.faceId) : undefined;
  return fi ? faceAnchor(hover.point, fi) : axisAnchor(hover.point, 'z');
}

/** Up-facing face that contains the point, with the most upward normal. */
function topFaceAt(index: ModelIndex, p: Vector3): FaceInfo | null {
  let best: FaceInfo | null = null;
  for (const fi of index.faces.values()) {
    if (fi.normal.z <= 0.5 || !pointOnFace(fi, p)) continue;
    if (!best || fi.normal.z > best.normal.z || (fi.normal.z === best.normal.z && fi.area < best.area)) {
      best = fi;
    }
  }
  return best;
}

/**
 * Plane anchor for a snapped start point. On an edge or corner shared by a top
 * face, use the top face so drawing across two solids stays level.
 */
export function snapPlaneAnchor(app: App, hover: SnapResult): PlaneAnchor {
  if (isKeyPointSnap(hover.kind)) {
    const index = app.snapIndex;
    const hitFace = hover.faceId !== null ? index.faces.get(hover.faceId) : undefined;
    const top = hitFace && hitFace.normal.z > 0.5 ? hitFace : topFaceAt(index, hover.point);
    if (top) return faceAnchor(hover.point, top);
  }
  return makePlaneAnchor(app, hover);
}

/** Edge direction at a snapped point, picking the edge that fits the start plane best. */
function endpointEdgeDirection(app: App, point: Vector3, anchor: PlaneAnchor): Vector3 | null {
  const index = app.snapIndex;
  const vertex = index.model.findVertexNear(point, WELD_EPS);
  if (vertex === null) return null;
  const rel = point.clone().sub(anchor.point);
  let best: Vector3 | null = null;
  let bestScore = Infinity;
  for (const e of index.edgeList) {
    if (e.a !== vertex && e.b !== vertex) continue;
    const other = e.a === vertex ? e.b : e.a;
    const dir = index.model.position(other).sub(point);
    if (dir.length() < 1e-9) continue;
    dir.normalize();
    const score = Math.abs(new Vector3().crossVectors(dir, rel).dot(anchor.n));
    if (score < bestScore - 1e-9) {
      bestScore = score;
      best = dir;
    }
  }
  return best;
}

/** True for a snap on real geometry, not a face, ground or grid point. */
export function isGeometrySnap(snap: SnapResult | null): snap is SnapResult {
  return snap !== null && snap.kind !== 'face' && snap.kind !== 'ground' && snap.kind !== 'grid';
}

/**
 * Drawing plane through the start point that holds a snapped 3D end point.
 * It uses a face through the start when the end lies on it, else the plane
 * through the start and the hovered edge, else a plane through the chord.
 */
export function planeThroughSnap(app: App, base: PlaneAnchor, raw: SnapResult): PlaneAnchor | null {
  const rel = raw.point.clone().sub(base.point);
  if (rel.length() < 1e-6) return null;
  if (Math.abs(rel.dot(base.n)) <= 0.01) return base;
  for (const fi of app.snapIndex.faces.values()) {
    if (fi.face.id === base.faceId || !pointOnFace(fi, base.point)) continue;
    if (Math.abs(rel.dot(fi.normal)) <= 0.01) return faceAnchor(base.point, fi);
  }
  const edgeDir =
    raw.edgeDirection?.clone().normalize() ??
    (raw.kind === 'endpoint' ? endpointEdgeDirection(app, raw.point, base) : null);
  if (edgeDir) {
    const perp = rel.clone().addScaledVector(edgeDir, -rel.dot(edgeDir));
    if (perp.length() > 1e-4) {
      const u = edgeDir;
      const n = new Vector3().crossVectors(u, perp).normalize();
      const v = new Vector3().crossVectors(n, u).normalize();
      return { point: base.point.clone(), u, v, n, faceId: null };
    }
  }
  const chord = rel.clone().normalize();
  let n = base.n.clone().addScaledVector(chord, -base.n.dot(chord));
  if (n.lengthSq() <= 1e-8) {
    const view = app.localCamera.getWorldDirection(new Vector3());
    n = new Vector3().crossVectors(chord, view);
  }
  if (n.lengthSq() <= 1e-8) n = new Vector3().crossVectors(chord, base.u);
  if (n.lengthSq() <= 1e-8) return null;
  n.normalize();
  const v = new Vector3().crossVectors(n, chord).normalize();
  return { point: base.point.clone(), u: chord, v, n, faceId: null };
}

/**
 * Face under the cursor when the anchor point lies on it too, but not while the
 * cursor is still right at the anchor point (so a top-edge start does not flip
 * to a side face).
 */
export function faceUnderCursor(app: App, point: Vector3, fallbackFaceId: number | null): number | null {
  const hit = raycastFaces(app.snapIndex, app.ray);
  if (!hit || hit.faceId === fallbackFaceId) return fallbackFaceId;
  const fi = app.snapIndex.faces.get(hit.faceId);
  if (!fi || !pointOnFace(fi, point)) return fallbackFaceId;
  const a = projectToScreen(point, app.localCamera, app.vp);
  const b = projectToScreen(hit.point, app.localCamera, app.vp);
  if (Math.hypot(a.x - b.x, a.y - b.y) < 12) return fallbackFaceId;
  return hit.faceId;
}

/** Cursor point on a face plane, snapped to the grid when that grid point lies on the face. */
export function gridPointOnFace(
  app: App,
  fi: FaceInfo,
  origin: Vector3,
  normal: Vector3,
): { cursor: Vector3; point: Vector3; snap: SnapResult | null } | null {
  const q = rayPlane(app.ray, origin, normal);
  if (!q) return null;
  const grid = snapToGrid(q.point, origin, normal, app.gridStep);
  if (!pointOnFace(fi, grid)) return { cursor: q.point, point: q.point, snap: null };
  return {
    cursor: q.point,
    point: grid,
    snap: gridSnapAt(app.snapIndex, app.localCamera, app.vp, grid, fi.face.id),
  };
}

/**
 * Point on the anchor plane under the cursor, snapping to grid or key geometry first.
 * The anchor point itself is not a snap target.
 */
export function pointOnAnchor(
  app: App,
  anchor: PlaneAnchor,
): { point: Vector3; snap: SnapResult | null } | null {
  const ray = app.ray;
  const vp = app.vp;
  const cam = app.localCamera;
  const index = app.snapIndex;
  const faceInfo = anchor.faceId !== null ? (index.faces.get(anchor.faceId) ?? null) : null;
  const withAlignment = (point: Vector3, snap: SnapResult | null): { point: Vector3; snap: SnapResult | null } => {
    const align = app.inferAlignmentSnap?.(anchor.faceId, anchor.n) ?? null;
    if (
      acceptsAlignmentSnap(align, snap?.kind ?? null, app.gridSnap) &&
      Math.abs(align.point.clone().sub(anchor.point).dot(anchor.n)) < 0.01 &&
      (anchor.faceId === null || (faceInfo !== null && pointOnFace(faceInfo, align.point)))
    ) {
      return { point: align.point.clone(), snap: align };
    }
    return { point, snap };
  };
  if (app.gridSnap) {
    if (faceInfo) {
      const g = gridPointOnFace(app, faceInfo, anchor.point, anchor.n);
      if (!g) return null;
      if (g.snap) return withAlignment(g.point, g.snap);
      // No grid point inside the face: follow the cursor point on the face instead.
      const clipped = clipSegmentToFace(faceInfo, anchor.point, g.cursor);
      return clipped ? withAlignment(clipped, null) : null;
    }
    const q = rayPlane(ray, anchor.point, anchor.n);
    if (!q) return null;
    const point = snapToGrid(q.point, anchor.point, anchor.n, app.gridStep);
    return withAlignment(point, gridSnapAt(index, cam, vp, point, anchor.faceId));
  }
  const hit = raycastFaces(index, ray);
  const hitT = hit ? hit.t : null;
  const matches = (p: Vector3): boolean =>
    Math.abs(p.clone().sub(anchor.point).dot(anchor.n)) < 0.01 &&
    p.distanceTo(anchor.point) > 1e-6;
  const cand = snapOnPlane(
    index.model,
    index,
    cam,
    vp,
    ray,
    app.mouse.x,
    app.mouse.y,
    hitT,
    matches,
    anchor.faceId,
    { origin: anchor.point, normal: anchor.n },
  );
  if (cand) return withAlignment(cand.point, cand.snap);
  const q = rayPlane(ray, anchor.point, anchor.n);
  if (!q) return null;
  return withAlignment(q.point, null);
}
