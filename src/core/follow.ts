import { Ray, Vector3 } from 'three';
import { pointInPoly, type Pt } from './arrange2d';
import { ModelIndex, pointOnFace, rayTriangle, type Tri } from './indexing';
import {
  Model,
  WELD_EPS,
  collapseDuplicates,
  edgeKey,
  frameFromNormal,
  newellNormal,
  to2D,
  to3D,
  type Face,
} from './model';
import { coplanarSameFacing, mergeCoplanarFaces } from './merge';


export type FollowResult = { ok: true } | { ok: false; error: string };

interface OrderedPath {
  ids: number[];
  points: Vector3[];
  closed: boolean;
}

interface FaceSpec {
  loop: number[];
  side: boolean;
}

function uniqueEdges(
  model: Model,
  edges: ReadonlyArray<readonly [number, number]>,
): [number, number][] {
  const seen = new Set<string>();
  const out: [number, number][] = [];
  for (const [a, b] of edges) {
    if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) continue;
    const key = edgeKey(a, b);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push([a, b]);
  }
  return out;
}

/** Order selected edges into one open chain or one closed loop. */
function orderPath(
  model: Model,
  edges: ReadonlyArray<readonly [number, number]>,
  anchor: Vector3,
): OrderedPath | { error: string } {
  const unique = uniqueEdges(model, edges);
  if (unique.length === 0) return { error: 'Select connected edges first.' };

  const adj = new Map<number, number[]>();
  const link = (a: number, b: number): void => {
    const list = adj.get(a);
    if (list) list.push(b);
    else adj.set(a, [b]);
  };
  for (const [a, b] of unique) {
    link(a, b);
    link(b, a);
  }
  const endpoints: number[] = [];
  for (const [v, list] of adj) {
    if (list.length > 2) return { error: 'Select one connected chain of edges without branches.' };
    if (list.length === 1) endpoints.push(v);
  }
  const closed = endpoints.length === 0;
  if (!closed && endpoints.length !== 2) {
    return { error: 'Select one connected chain of edges or loop.' };
  }
  if (closed && unique.length < 3) return { error: 'A closed path needs at least three edges.' };

  // Start at the end (or loop corner) closest to the profile, so the profile
  // lies at the start of the sweep.
  const candidates = closed ? [...adj.keys()] : endpoints;
  let start = candidates[0];
  let best = Infinity;
  for (const v of candidates) {
    const d = model.position(v).distanceToSquared(anchor);
    if (d < best - 1e-12 || (Math.abs(d - best) <= 1e-12 && v < start)) {
      best = d;
      start = v;
    }
  }

  const order: number[] = [start];
  let prev = -1;
  let cur = start;
  for (let guard = 0; guard <= unique.length; guard++) {
    const nbrs = adj.get(cur) ?? [];
    const next = prev === -1 ? nbrs[0] : nbrs.find((v) => v !== prev);
    if (next === undefined) break;
    if (next === start) {
      if (closed) break;
      return { error: 'Select one connected chain of edges or loop.' };
    }
    if (order.includes(next)) return { error: 'Select one connected chain of edges or loop.' };
    order.push(next);
    prev = cur;
    cur = next;
    if (!closed && (adj.get(cur)?.length ?? 0) === 1) break;
  }
  const expected = closed ? unique.length : unique.length + 1;
  if (order.length !== expected || new Set(order).size !== order.length) {
    return { error: 'Select one connected chain of edges or loop.' };
  }

  const points = order.map((id) => model.position(id));
  const segments = closed ? points.length : points.length - 1;
  for (let i = 0; i < segments; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    if (a.distanceTo(b) < 1e-5) return { error: 'The path has a zero-length edge.' };
  }
  return { ids: order, points, closed };
}

/**
 * When an open path is an arc of a simple edge loop, return the directions of
 * the missing loop edges at the start and end. This lets a profile that lies
 * on the start miter plane use radial end caps instead of perpendicular caps.
 */
function cycleEndDirs(
  model: Model,
  faceId: number,
  pathEdges: ReadonlyArray<readonly [number, number]>,
  startId: number,
  endId: number,
): { dPrev: Vector3; dNext: Vector3 } | null {
  const pathKeys = new Set(pathEdges.map(([a, b]) => edgeKey(a, b)));
  const pathVertices = new Set<number>();
  for (const [a, b] of pathEdges) {
    pathVertices.add(a);
    pathVertices.add(b);
  }
  const adj = new Map<number, number[]>();
  const link = (a: number, b: number): void => {
    const list = adj.get(a);
    if (list) list.push(b);
    else adj.set(a, [b]);
  };
  for (const e of new ModelIndex(model).edgeList) {
    if (pathKeys.has(e.key) || e.faces.includes(faceId)) continue;
    link(e.a, e.b);
    link(e.b, e.a);
  }
  const degree = (v: number): number => adj.get(v)?.length ?? 0;
  if (degree(startId) !== 1 || degree(endId) !== 1) return null;

  // Walk the rest of the loop from the start endpoint to the end endpoint.
  const chain = [startId];
  let prev = -1;
  let cur = startId;
  for (let guard = 0; guard <= adj.size; guard++) {
    const next = (adj.get(cur) ?? []).find((v) => v !== prev);
    if (next === undefined || chain.includes(next)) return null;
    if (next !== endId && (pathVertices.has(next) || degree(next) !== 2)) return null;
    chain.push(next);
    prev = cur;
    cur = next;
    if (cur === endId) break;
  }
  if (cur !== endId || chain.length < 2) return null;
  const dPrev = model.position(startId).sub(model.position(chain[1])).normalize();
  const dNext = model
    .position(chain[chain.length - 2])
    .sub(model.position(endId))
    .normalize();
  return { dPrev, dNext };
}

/** Bisector plane normal at a corner. Uses the incoming direction for hairpins. */
function miterNormal(dIn: Vector3, dOut: Vector3): Vector3 {
  const sum = dIn.clone().add(dOut);
  if (sum.length() < 1e-3) return dIn.clone().normalize();
  return sum.normalize();
}

/**
 * Project points along a direction onto a plane. This carries the cross-section
 * from one segment to the next and gives the same minimal rotation as parallel
 * transport, so a 3-D path does not twist like a Frenet frame.
 */
function projectAlong(
  points: Vector3[],
  target: Vector3,
  dir: Vector3,
  normal: Vector3,
): Vector3[] | null {
  let n = normal;
  let denom = dir.dot(n);
  if (Math.abs(denom) < 1e-3) {
    // Safeguard for a 180-degree hairpin or nearly parallel plane.
    n = dir;
    denom = 1;
  }
  const out: Vector3[] = [];
  for (const p of points) {
    const t = target.clone().sub(p).dot(n) / denom;
    if (!Number.isFinite(t)) return null;
    out.push(p.clone().addScaledVector(dir, t));
  }
  return out;
}

function projectOrthogonal(points: Vector3[], origin: Vector3, normal: Vector3): Vector3[] {
  return points.map((p) => {
    const d = p.clone().sub(origin).dot(normal);
    return p.clone().addScaledVector(normal, -d);
  });
}

function loopFromIds(model: Model, loop: number[]): Vector3[] {
  return loop.map((id) => model.position(id));
}

/** True when the triangles form a closed, consistently wound solid. */
function manifoldLoops(loops: number[][]): boolean {
  const counts = new Map<string, number>();
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      const key = edgeKey(loop[i], loop[(i + 1) % loop.length]);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  return counts.size > 0 && [...counts.values()].every((count) => count === 2);
}

function meshVolume(tris: Tri[]): number {
  let volume = 0;
  const cross = new Vector3();
  for (const tri of tris) {
    cross.crossVectors(tri.b, tri.c);
    volume += tri.a.dot(cross) / 6;
  }
  return volume;
}

function pointInsideMesh(tris: Tri[], p: Vector3): boolean {
  const ray = new Ray(p.clone(), new Vector3(0.3713, 0.5279, 0.7629).normalize());
  let hits = 0;
  for (const tri of tris) if (rayTriangle(ray, tri.a, tri.b, tri.c) !== null) hits++;
  return hits % 2 === 1;
}

function faceCentroid(model: Model, face: Face): Vector3 {
  const frame = model.faceFrame(face);
  const pts: Pt[] = (face.loops[0] ?? []).map((id) => {
    const p = to2D(frame, model.position(id));
    return { x: p.x, y: p.y };
  });
  if (pts.length === 0) return frame.origin.clone();
  let area = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const cross = a.x * b.y - b.x * a.y;
    area += cross;
    cx += (a.x + b.x) * cross;
    cy += (a.y + b.y) * cross;
  }
  if (Math.abs(area) > 1e-12) return to3D(frame, cx / (3 * area), cy / (3 * area));
  const avg = pts.reduce((acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }), { x: 0, y: 0 });
  return to3D(frame, avg.x / pts.length, avg.y / pts.length);
}

function capContainsPoint(
  capLoop: number[],
  model: Model,
  planeNormal: Vector3,
  planeOrigin: Vector3,
  point: Vector3,
): boolean {
  const frame = frameFromNormal(planeOrigin, planeNormal);
  const pts2: Pt[] = capLoop.map((id) => {
    const v = to2D(frame, model.position(id));
    return { x: v.x, y: v.y };
  });
  const p = to2D(frame, point);
  return pointInPoly({ x: p.x, y: p.y }, pts2);
}

function removeProfileFace(
  model: Model,
  faceId: number,
  profilePts: Vector3[],
  startCap: number[] | null,
  endCap: number[] | null,
  startPlane: { origin: Vector3; normal: Vector3 } | null,
  endPlane: { origin: Vector3; normal: Vector3 } | null,
  generated: Tri[],
): boolean {
  const face = model.faces.get(faceId);
  if (!face) return false;
  const centroid = faceCentroid(model, face);

  // A profile that sits on the start or end cap is consumed by the cap.
  if (startCap && startPlane) {
    const onPlane = profilePts.every((p) => Math.abs(p.clone().sub(startPlane.origin).dot(startPlane.normal)) <= 1e-3);
    if (onPlane && capContainsPoint(startCap, model, startPlane.normal, startPlane.origin, centroid)) {
      return true;
    }
  }
  if (endCap && endPlane) {
    const onPlane = profilePts.every((p) => Math.abs(p.clone().sub(endPlane.origin).dot(endPlane.normal)) <= 1e-3);
    if (onPlane && capContainsPoint(endCap, model, endPlane.normal, endPlane.origin, centroid)) {
      return true;
    }
  }

  // A profile inside a closed sweep is internal geometry.
  return pointInsideMesh(generated, centroid);
}

/** Sweep one planar profile face along selected connected edges. */
export function followMe(
  model: Model,
  faceId: number,
  edges: ReadonlyArray<readonly [number, number]>,
): FollowResult {
  const work = model.clone();
  const result = followMeInPlace(work, faceId, edges);
  if (!result.ok) return result;
  model.vertices.clear();
  for (const [id, v] of work.vertices) model.vertices.set(id, v);
  model.faces.clear();
  for (const [id, f] of work.faces) model.faces.set(id, f);
  model.looseEdges = work.looseEdges;
  model.nextVertexId = work.nextVertexId;
  model.nextFaceId = work.nextFaceId;
  return result;
}

function followMeInPlace(
  model: Model,
  faceId: number,
  edges: ReadonlyArray<readonly [number, number]>,
): FollowResult {
  const originalFaceIds = new Set(model.faces.keys());
  const face = model.faces.get(faceId);
  if (!face || face.loops.length === 0) return { ok: false, error: 'Click a profile face.' };
  if (face.loops.length > 1) {
    return { ok: false, error: 'The profile face must have one outline without holes.' };
  }
  const profileLoop = face.loops[0];
  if (profileLoop.length < 3) return { ok: false, error: 'Click a profile face.' };
  const profilePts = loopFromIds(model, profileLoop);
  for (let i = 0; i < profilePts.length; i++) {
    if (profilePts[i].distanceTo(profilePts[(i + 1) % profilePts.length]) < 1e-5) {
      return { ok: false, error: 'The profile face has a zero-length edge.' };
    }
  }
  const anchor = faceCentroid(model, face);
  const path = orderPath(model, edges, anchor);
  if ('error' in path) return { ok: false, error: path.error };

  const pts = path.points;
  const pathIds = path.ids;
  const closed = path.closed;
  const segmentCount = closed ? pts.length : pts.length - 1;
  const dirs: Vector3[] = [];
  for (let i = 0; i < segmentCount; i++) {
    const dir = pts[(i + 1) % pts.length].clone().sub(pts[i]);
    if (dir.length() < 1e-5) return { ok: false, error: 'The path has a zero-length edge.' };
    dirs.push(dir.normalize());
  }
  const d0 = dirs[0];
  const dLast = dirs[dirs.length - 1];

  // For an open arc of a simple loop, use the loop's miter planes at the ends
  // when the profile already lies on the start miter plane. This keeps a radial
  // profile on a circle valid for every arc length, including just past half.
  let startMiter: Vector3 | null = null;
  let endMiter: Vector3 | null = null;
  if (!closed) {
    const cycle = cycleEndDirs(model, faceId, edges, pathIds[0], pathIds[pathIds.length - 1]);
    if (cycle) {
      startMiter = miterNormal(cycle.dPrev, d0);
      endMiter = miterNormal(dLast, cycle.dNext);
    }
  }

  // Initial cross-section.
  let ring0: Vector3[];
  let miteredOpen = false;
  if (closed) {
    const nStart = miterNormal(dLast, d0);
    const onMiter = profilePts.every(
      (p) => Math.abs(p.clone().sub(pts[0]).dot(nStart)) <= 1e-3,
    );
    if (onMiter) {
      ring0 = profilePts.map((p) => p.clone());
    } else {
      const base = projectOrthogonal(profilePts, pts[0], d0);
      const projected = projectAlong(base, pts[0], d0, nStart);
      if (!projected) return { ok: false, error: 'Could not project the profile onto the path start.' };
      ring0 = projected;
    }
  } else {
    const onMiter =
      startMiter !== null &&
      profilePts.every((p) => Math.abs(p.clone().sub(pts[0]).dot(startMiter!)) <= 1e-3);
    if (onMiter) {
      ring0 = profilePts.map((p) => p.clone());
      miteredOpen = true;
    } else {
      ring0 = projectOrthogonal(profilePts, pts[0], d0);
    }
  }

  const ringNormal = newellNormal(ring0);
  if (ringNormal.length() < 1e-6) {
    return { ok: false, error: 'The profile collapses when projected onto the path.' };
  }
  if (ringNormal.dot(d0) < 0) ring0.reverse();
  for (let i = 0; i < ring0.length; i++) {
    if (ring0[i].distanceTo(ring0[(i + 1) % ring0.length]) < 1e-5) {
      return { ok: false, error: 'The profile collapses when projected onto the path.' };
    }
  }

  const rings: Vector3[][] = [ring0];
  if (closed) {
    for (let i = 1; i < pts.length; i++) {
      const next = projectAlong(rings[i - 1], pts[i], dirs[i - 1], miterNormal(dirs[i - 1], dirs[i]));
      if (!next) return { ok: false, error: 'The path corner is too sharp to miter.' };
      rings.push(next);
    }
  } else {
    for (let i = 1; i < pts.length - 1; i++) {
      const next = projectAlong(rings[i - 1], pts[i], dirs[i - 1], miterNormal(dirs[i - 1], dirs[i]));
      if (!next) return { ok: false, error: 'The path corner is too sharp to miter.' };
      rings.push(next);
    }
    const endNormal = miteredOpen && endMiter ? endMiter : dLast;
    const next = projectAlong(rings[rings.length - 1], pts[pts.length - 1], dLast, endNormal);
    if (!next) return { ok: false, error: 'Could not project the profile onto the path end.' };
    rings.push(next);
  }
  for (const ring of rings) {
    if (newellNormal(ring).length() < 1e-6) {
      return { ok: false, error: 'The sweep creates a flat cross-section.' };
    }
  }

  // Weld ring vertices to each other and to existing model vertices.
  const ringIds: number[][] = rings.map((ring) =>
    ring.map((p) => {
      const existing = model.findVertexNear(p, WELD_EPS);
      return existing !== null ? existing : model.addVertex(p);
    }),
  );
  for (const ring of ringIds) {
    if (new Set(ring).size !== ring.length) {
      return { ok: false, error: 'The sweep collapses to a degenerate shape.' };
    }
  }

  const specs: FaceSpec[] = [];
  const profileSize = profileLoop.length;
  for (let i = 0; i < segmentCount; i++) {
    const a = ringIds[i];
    const b = ringIds[(i + 1) % ringIds.length];
    for (let j = 0; j < profileSize; j++) {
      const j2 = (j + 1) % profileSize;
      const raw = [a[j], a[j2], b[j2], b[j]];
      const loop = collapseDuplicates(raw);
      // A profile edge on the sweep axis collapses to a line, not a face.
      if (loop.length === 2) continue;
      if ((loop.length !== 3 && loop.length !== 4) || new Set(loop).size !== loop.length) {
        return { ok: false, error: 'The sweep creates a degenerate side face.' };
      }
      if (newellNormal(loopFromIds(model, loop)).length() < 1e-7) {
        return { ok: false, error: 'The sweep creates a flat side face.' };
      }
      specs.push({ loop, side: true });
    }
  }

  let startCap: number[] | null = null;
  let endCap: number[] | null = null;
  if (!closed) {
    startCap = [...ringIds[0]].reverse();
    const startN = newellNormal(loopFromIds(model, startCap));
    if (startN.dot(d0) > 0) startCap.reverse();
    endCap = [...ringIds[ringIds.length - 1]];
    const endN = newellNormal(loopFromIds(model, endCap));
    if (endN.dot(dLast) < 0) endCap.reverse();
    if (new Set(startCap).size !== startCap.length || new Set(endCap).size !== endCap.length) {
      return { ok: false, error: 'The sweep creates a degenerate cap.' };
    }
    specs.push({ loop: startCap, side: false });
    specs.push({ loop: endCap, side: false });
  }

  if (specs.length < 4) return { ok: false, error: 'The sweep creates no solid.' };
  for (const spec of specs) {
    if (spec.loop.length < 3 || new Set(spec.loop).size !== spec.loop.length) {
      return { ok: false, error: 'The sweep creates a degenerate face.' };
    }
  }

  const loops = specs.map((s) => s.loop);
  if (!manifoldLoops(loops)) {
    return { ok: false, error: 'The sweep would not form a closed solid.' };
  }
  const generatedModel = new Model();
  const gmap = new Map<number, number>();
  for (const loop of loops) {
    for (const id of loop) {
      if (gmap.has(id)) continue;
      gmap.set(id, generatedModel.addVertex(model.position(id)));
    }
  }
  for (const loop of loops) generatedModel.addFace([loop.map((id) => gmap.get(id)!)]);
  const generatedTris = new ModelIndex(generatedModel).tris;
  const volume = meshVolume(generatedTris);
  if (!Number.isFinite(volume) || Math.abs(volume) < 1e-6) {
    return { ok: false, error: 'The sweep has no volume.' };
  }
  if (volume < 0) {
    for (const spec of specs) spec.loop.reverse();
  }

  const sideIds: number[] = [];
  for (const spec of specs) {
    const id = model.addFace([spec.loop]);
    if (spec.side) sideIds.push(id);
  }

  const startPlane = !closed
    ? { origin: pts[0].clone(), normal: miteredOpen && startMiter ? startMiter.clone() : d0.clone() }
    : null;
  const endPlane = !closed
    ? {
        origin: pts[pts.length - 1].clone(),
        normal: miteredOpen && endMiter ? endMiter.clone() : dLast.clone(),
      }
    : null;
  const removedOriginal = removeProfileFace(
    model,
    faceId,
    profilePts,
    startCap,
    endCap,
    startPlane,
    endPlane,
    generatedTris,
  );
  if (removedOriginal) model.removeFace(faceId);

  mergeSideFaces(model, sideIds);
  removeCoveredOriginalFaces(model, originalFaceIds);
  model.prune();
  return { ok: true };
}

/** Remove existing faces that duplicate a new face from the other side. */
function removeCoveredOriginalFaces(model: Model, originalIds: Set<number>): void {
  const generated = [...model.faces.values()].filter((f) => !originalIds.has(f.id));
  if (generated.length === 0) return;
  const info = new ModelIndex(model).faces;
  const remove: number[] = [];
  for (const id of originalIds) {
    const face = model.faces.get(id);
    if (!face) continue;
    const n = model.faceNormal(face);
    const frame = model.faceFrame(face);
    const covered = generated.some((g) => {
      if (model.faceNormal(g).dot(n) > -0.999) return false;
      if (!g.loops.every((loop) => loop.every((vid) =>
        Math.abs(model.position(vid).sub(frame.origin).dot(frame.normal)) <= 1e-3))) return false;
      const gi = info.get(g.id);
      if (!gi) return false;
      return face.loops.every((loop) => loop.every((vid) => pointOnFace(gi, model.position(vid))));
    });
    if (covered) remove.push(id);
  }
  for (const id of remove) model.removeFace(id);
}

/** True when two faces are coplanar to tight tolerance, not just within merge tolerance. */
function coplanarTight(model: Model, a: Face, b: Face): boolean {
  if (!coplanarSameFacing(model, a, b)) return false;
  const frame = model.faceFrame(a);
  for (const loop of b.loops) {
    for (const id of loop) {
      if (Math.abs(model.position(id).sub(frame.origin).dot(frame.normal)) > 1e-9) return false;
    }
  }
  return true;
}

/** Merge coplanar side faces that share an edge (straight runs and collinear profile edges). */
function mergeSideFaces(model: Model, sideIds: number[]): void {
  const byEdge = new Map<string, number[]>();
  for (const id of sideIds) {
    const face = model.faces.get(id);
    if (!face) continue;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const key = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        const list = byEdge.get(key);
        if (list) list.push(id);
        else byEdge.set(key, [id]);
      }
    }
  }
  const neighbors = new Map<number, Set<number>>();
  for (const ids of byEdge.values()) {
    for (const a of ids) {
      for (const b of ids) {
        if (a === b) continue;
        const fa = model.faces.get(a);
        const fb = model.faces.get(b);
        if (!fa || !fb || !coplanarTight(model, fa, fb)) continue;
        let list = neighbors.get(a);
        if (!list) neighbors.set(a, (list = new Set()));
        list.add(b);
      }
    }
  }
  const done = new Set<number>();
  for (const id of neighbors.keys()) {
    if (done.has(id)) continue;
    const group: number[] = [];
    const stack = [id];
    done.add(id);
    while (stack.length > 0) {
      const cur = stack.pop()!;
      group.push(cur);
      for (const nb of neighbors.get(cur) ?? []) {
        if (!done.has(nb)) {
          done.add(nb);
          stack.push(nb);
        }
      }
    }
    if (group.length >= 2) mergeCoplanarFaces(model, group);
  }
}
