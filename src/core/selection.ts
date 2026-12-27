import { Matrix4, PerspectiveCamera, Ray, Vector3 } from 'three';
import { projectToScreen, rayFromClient, type Viewport } from './infer';
import { ModelIndex, edgeHidden, raycastFaces, type EdgeRec, type FaceInfo } from './indexing';
import type { Model } from './model';
import { boxCorners, type GroupNode } from './scene';

export interface ScreenPoint {
  x: number;
  y: number;
}

interface SelectedGeometry {
  faces: number[];
  edges: [number, number][];
}

function closestOnSegment2(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): { dist: number; t: number } {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-9) return { dist: Math.hypot(px - ax, py - ay), t: 0 };
  let t = ((px - ax) * dx + (py - ay) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return { dist: Math.hypot(px - (ax + dx * t), py - (ay + dy * t)), t };
}

function inRect(p: ScreenPoint, x0: number, y0: number, x1: number, y1: number): boolean {
  return p.x >= x0 && p.y >= y0 && p.x <= x1 && p.y <= y1;
}

/** Part of the convex polygon that lies inside the rectangle (Sutherland-Hodgman). */
export function clipPolygonToRect(
  poly: ScreenPoint[],
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): ScreenPoint[] {
  type Plane = { inside: (p: ScreenPoint) => boolean; cut: (a: ScreenPoint, b: ScreenPoint) => ScreenPoint };
  const planes: Plane[] = [
    {
      inside: (p) => p.x >= x0,
      cut: (a, b) => {
        const t = (x0 - a.x) / (b.x - a.x);
        return { x: x0, y: a.y + (b.y - a.y) * t };
      },
    },
    {
      inside: (p) => p.x <= x1,
      cut: (a, b) => {
        const t = (x1 - a.x) / (b.x - a.x);
        return { x: x1, y: a.y + (b.y - a.y) * t };
      },
    },
    {
      inside: (p) => p.y >= y0,
      cut: (a, b) => {
        const t = (y0 - a.y) / (b.y - a.y);
        return { x: a.x + (b.x - a.x) * t, y: y0 };
      },
    },
    {
      inside: (p) => p.y <= y1,
      cut: (a, b) => {
        const t = (y1 - a.y) / (b.y - a.y);
        return { x: a.x + (b.x - a.x) * t, y: y1 };
      },
    },
  ];
  let out = poly;
  for (const plane of planes) {
    if (out.length === 0) return [];
    const next: ScreenPoint[] = [];
    for (let i = 0; i < out.length; i++) {
      const a = out[i];
      const b = out[(i + 1) % out.length];
      const ia = plane.inside(a);
      const ib = plane.inside(b);
      if (ia) next.push(a);
      if (ia !== ib) next.push(plane.cut(a, b));
    }
    out = next;
  }
  return out;
}

/** Parameter range [t0, t1] of the part of segment a-b inside the rectangle, or null. */
export function clipSegmentToRect(
  a: ScreenPoint,
  b: ScreenPoint,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): { t0: number; t1: number } | null {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const p = [-dx, dx, -dy, dy];
  const q = [a.x - x0, x1 - a.x, a.y - y0, y1 - a.y];
  let t0 = 0;
  let t1 = 1;
  for (let i = 0; i < 4; i++) {
    if (Math.abs(p[i]) < 1e-12) {
      if (q[i] < 0) return null;
      continue;
    }
    const r = q[i] / p[i];
    if (p[i] < 0) {
      if (r > t1) return null;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return null;
      if (r < t1) t1 = r;
    }
  }
  return t0 <= t1 ? { t0, t1 } : null;
}

/** A point is visible when no face is in front of it from the camera. */
export function makeVisibility(index: ModelIndex, camera: PerspectiveCamera): (p: Vector3) => boolean {
  const camPos = camera.getWorldPosition(new Vector3());
  const ray = new Ray();
  return (p: Vector3): boolean => {
    ray.origin.copy(camPos);
    ray.direction.copy(p).sub(camPos);
    const dist = ray.direction.length();
    if (dist < 1e-6) return true;
    ray.direction.multiplyScalar(1 / dist);
    const hit = raycastFaces(index, ray);
    return !hit || hit.t >= dist - Math.max(0.05, dist * 0.002);
  };
}

const boundaryAdjacencyCache = new WeakMap<ModelIndex, Map<number, EdgeRec[]>>();

/** Boundary and loose edges grouped by vertex; cached for each model index. */
function boundaryAdjacency(index: ModelIndex): Map<number, EdgeRec[]> {
  const cached = boundaryAdjacencyCache.get(index);
  if (cached) return cached;
  const adjacent = new Map<number, EdgeRec[]>();
  const add = (v: number, e: EdgeRec): void => {
    let list = adjacent.get(v);
    if (!list) {
      list = [];
      adjacent.set(v, list);
    }
    list.push(e);
  };
  for (const e of index.edgeList) {
    if (edgeHidden(index, e) || e.faces.length > 1) continue;
    add(e.a, e);
    add(e.b, e);
  }
  boundaryAdjacencyCache.set(index, adjacent);
  return adjacent;
}

/** Connected boundary edges through one edge; a branch or chain end stops the run. */
function boundaryEdgeRun(index: ModelIndex, start: EdgeRec): EdgeRec[] {
  const adjacent = boundaryAdjacency(index);
  const picked = new Map<string, EdgeRec>();
  picked.set(start.key, start);
  const visited = new Set<number>();
  const stack = [start.a, start.b];
  while (stack.length > 0) {
    const v = stack.pop()!;
    if (visited.has(v)) continue;
    visited.add(v);
    const incident = adjacent.get(v) ?? [];
    // Only a plain degree-2 vertex continues the run. Branch vertices stop it.
    if (incident.length !== 2) continue;
    for (const e of incident) {
      picked.set(e.key, e);
      const next = e.a === v ? e.b : e.a;
      if (!visited.has(next)) stack.push(next);
    }
  }
  return [...picked.values()];
}

/** Faces connected to start face that share its plane and normal direction. */
function coplanarFacePatch(index: ModelIndex, start: FaceInfo): Set<number> {
  const patch = new Set<number>([start.face.id]);
  const queue = [start.face.id];
  const normal = start.normal;
  const originId = start.face.loops[0]?.[0];
  const origin = originId !== undefined ? index.model.position(originId) : null;
  if (!origin) return patch;
  for (let qi = 0; qi < queue.length; qi++) {
    const info = index.faces.get(queue[qi]);
    if (!info) continue;
    for (const loop of info.face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const rec = index.edge(loop[i], loop[(i + 1) % loop.length]);
        if (!rec) continue;
        for (const nid of rec.faces) {
          if (patch.has(nid)) continue;
          const next = index.faces.get(nid);
          if (!next) continue;
          if (next.normal.dot(normal) < 1 - 1e-6) continue;
          const otherId = next.face.loops[0]?.[0];
          if (otherId === undefined) continue;
          if (Math.abs(index.model.position(otherId).clone().sub(origin).dot(normal)) > 1e-3) continue;
          patch.add(nid);
          queue.push(nid);
        }
      }
    }
  }
  return patch;
}

/** Outer and hole boundary edges of a coplanar face patch. */
function patchOutline(index: ModelIndex, patch: Set<number>): [number, number][] {
  const counts = new Map<string, { rec: EdgeRec; count: number }>();
  for (const fid of patch) {
    const info = index.faces.get(fid);
    if (!info) continue;
    for (const loop of info.face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const rec = index.edge(loop[i], loop[(i + 1) % loop.length]);
        if (!rec) continue;
        const entry = counts.get(rec.key);
        if (entry) entry.count++;
        else counts.set(rec.key, { rec, count: 1 });
      }
    }
  }
  const outline: [number, number][] = [];
  for (const { rec, count } of counts.values()) {
    if (count === 1 && !edgeHidden(index, rec)) outline.push([rec.a, rec.b]);
  }
  return outline;
}

/**
 * Full connected edge selection for Ctrl+click.
 * Open boundaries (edges with zero or one face) return the connected rim run or
 * loop, stopping at branches. An edge shared by two faces returns the outline of
 * the connected coplanar face section on the side that faces the camera.
 */
export function connectedEdgeSelection(
  index: ModelIndex,
  edge: [number, number],
  camera?: PerspectiveCamera,
): [number, number][] {
  const rec = index.edge(edge[0], edge[1]);
  if (!rec || edgeHidden(index, rec)) return [edge];
  const pair = (e: EdgeRec): [number, number] => [e.a, e.b];
  if (rec.faces.length <= 1) return boundaryEdgeRun(index, rec).map(pair);

  const incident = rec.faces
    .map((id) => index.faces.get(id))
    .filter((fi): fi is FaceInfo => !!fi);
  if (incident.length === 0) return [pair(rec)];
  let start = incident[0];
  if (camera && incident.length > 1) {
    const midpoint = index.model
      .position(rec.a)
      .clone()
      .add(index.model.position(rec.b))
      .multiplyScalar(0.5);
    const toCamera = camera.getWorldPosition(new Vector3()).sub(midpoint);
    for (const fi of incident) {
      if (fi.normal.dot(toCamera) > start.normal.dot(toCamera)) start = fi;
    }
  }

  const outline = patchOutline(index, coplanarFacePatch(index, start));
  return outline.length > 0 ? outline : [pair(rec)];
}

/** Nearest visible edge to the cursor: any face boundary edge or loose edge. */
export function pickEdge(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  clientX: number,
  clientY: number,
  maxPixels = 7,
): [number, number] | null {
  let bestDist = maxPixels;
  let best: [number, number] | null = null;
  const visible = makeVisibility(index, camera);
  for (const e of index.edgeList) {
    if (edgeHidden(index, e)) continue;
    const pa = model.position(e.a);
    const pb = model.position(e.b);
    const sa = projectToScreen(pa, camera, vp);
    const sb = projectToScreen(pb, camera, vp);
    const c = closestOnSegment2(clientX, clientY, sa.x, sa.y, sb.x, sb.y);
    if (c.dist >= bestDist) continue;
    const p3 = pa.clone().lerp(pb, c.t);
    if (!visible(p3)) continue;
    bestDist = c.dist;
    best = [e.a, e.b];
  }
  return best;
}

/** First visible group whose bounds lie fully inside the screen rectangle. */
export function childGroupInRect(
  groups: readonly GroupNode[],
  activeInverse: Matrix4,
  camera: PerspectiveCamera,
  vp: Viewport,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): GroupNode | null {
  const x0 = Math.min(ax, bx);
  const x1 = Math.max(ax, bx);
  const y0 = Math.min(ay, by);
  const y1 = Math.max(ay, by);
  for (const group of groups) {
    if (!group.visible) continue;
    const box = group.localBounds();
    if (!box) continue;
    const transform = activeInverse.clone().multiply(group.worldTransform());
    const inside = boxCorners(box).every((corner) =>
      inRect(projectToScreen(corner.applyMatrix4(transform), camera, vp), x0, y0, x1, y1),
    );
    if (inside) return group;
  }
  return null;
}

/**
 * Rectangle selection in screen space. Left to right is a window selection
 * (only what is fully inside). Right to left is a crossing selection (all of
 * what is fully inside, plus visible geometry that the box touches).
 */
export function selectInRect(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): SelectedGeometry {
  const x0 = Math.min(ax, bx);
  const x1 = Math.max(ax, bx);
  const y0 = Math.min(ay, by);
  const y1 = Math.max(ay, by);
  const crossing = bx < ax;
  const visible = makeVisibility(index, camera);
  const ray = new Ray();
  const screenCache = new Map<number, ScreenPoint>();
  const screenOf = (id: number): ScreenPoint => {
    let p = screenCache.get(id);
    if (!p) {
      const s = projectToScreen(model.position(id), camera, vp);
      p = { x: s.x, y: s.y };
      screenCache.set(id, p);
    }
    return p;
  };
  const screenOf3 = (v: Vector3): ScreenPoint => {
    const s = projectToScreen(v, camera, vp);
    return { x: s.x, y: s.y };
  };

  // Window takes faces with the outer loop fully inside. Crossing takes those
  // too, plus any face with a visible part inside the rectangle.
  const faceSet = new Set<number>();
  for (const fi of index.faces.values()) {
    const outer = fi.face.loops[0];
    if (outer && outer.every((id) => inRect(screenOf(id), x0, y0, x1, y1))) {
      faceSet.add(fi.face.id);
    }
  }
  if (crossing) {
    const seesFace = (s: ScreenPoint, faceId: number): boolean => {
      rayFromClient(s.x, s.y, camera, vp, ray);
      const hit = raycastFaces(index, ray);
      return !!hit && hit.faceId === faceId;
    };
    for (const tri of index.tris) {
      if (faceSet.has(tri.faceId)) continue;
      const pts2 = [tri.a, tri.b, tri.c].map(screenOf3);
      if (Math.max(pts2[0].x, pts2[1].x, pts2[2].x) < x0) continue;
      if (Math.min(pts2[0].x, pts2[1].x, pts2[2].x) > x1) continue;
      if (Math.max(pts2[0].y, pts2[1].y, pts2[2].y) < y0) continue;
      if (Math.min(pts2[0].y, pts2[1].y, pts2[2].y) > y1) continue;
      const clipped = clipPolygonToRect(pts2, x0, y0, x1, y1);
      if (clipped.length < 3) continue;
      // Sample interior points of the clipped polygon.
      const c = clipped.reduce(
        (acc, p) => ({ x: acc.x + p.x / clipped.length, y: acc.y + p.y / clipped.length }),
        { x: 0, y: 0 },
      );
      const samples: ScreenPoint[] = [c, ...clipped.map((p) => ({ x: (p.x + c.x) / 2, y: (p.y + c.y) / 2 }))];
      if (samples.some((s) => seesFace(s, tri.faceId))) faceSet.add(tri.faceId);
    }
  }
  const faces = [...faceSet].sort((a, b) => a - b);

  // Edges: fully inside ones are always selected; crossing also takes touched
  // edges with a visible part inside the box.
  const edges: [number, number][] = [];
  for (const e of index.edgeList) {
    if (edgeHidden(index, e)) continue;
    const sa = screenOf(e.a);
    const sb = screenOf(e.b);
    const inside = inRect(sa, x0, y0, x1, y1) && inRect(sb, x0, y0, x1, y1);
    if (inside) {
      edges.push([e.a, e.b]);
      continue;
    }
    if (!crossing) continue;
    const clip = clipSegmentToRect(sa, sb, x0, y0, x1, y1);
    if (!clip) continue;
    const pa = model.position(e.a);
    const pb = model.position(e.b);
    let shown = false;
    for (const f of [0.25, 0.5, 0.75]) {
      const t = clip.t0 + (clip.t1 - clip.t0) * f;
      if (visible(pa.clone().lerp(pb, t))) {
        shown = true;
        break;
      }
    }
    if (shown) edges.push([e.a, e.b]);
  }
  return { faces, edges };
}
