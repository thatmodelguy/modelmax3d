import { Vector3, type PerspectiveCamera, type Ray } from 'three';
import {
  GRID_STEP,
  edgeSnap,
  pointSnap,
  snapResultAt,
  type SnapKind,
  type SnapResult,
  type Viewport,
} from './infer';
import { ModelIndex, raycastFaces } from './indexing';
import {
  loopsArea2D,
  loopsToSegs,
  makeVertexFor,
  mergeCoplanarWithSeed,
  pushLoopSegs,
  regionsInside,
  toPt,
} from './merge';
import {
  arrange,
  pointInLoops,
  type Pt,
  type Region,
  type Seg,
} from './arrange2d';
import {
  type Face,
  type Model,
  type PlaneFrame,
  WELD_EPS,
  collapseDuplicates,
  edgeKey,
  faceUsesEdge,
  newellNormal,
} from './model';

/**
 * Push/Pull for flat polygons.
 *
 * - A face on a solid is moved along its normal. Neighbouring faces stretch, or new
 *   side walls are added where the face borders a coplanar face or a free edge.
 * - Moving inward snaps to the first parallel, opposite-facing face that is in the way
 *   and cuts the pushed outline out of it (hollow opening through the solid).
 * - Side walls and pushed faces merge with coplanar same-facing neighbours, and cancel
 *   against coplanar faces that face the other way (zero-thickness leftovers vanish).
 */

const AREA_EPS = 1e-5;
const PLANE_EPS = 1e-3;
const PARALLEL_DOT = 0.999999;
const SAME_DOT = 1 - 1e-6;
/** A neighbour face can stretch only when it is parallel to the push direction. */
const STRETCH_DOT = 1e-6;

export interface PushPullOptions {
  /** Keep the original face (internal partition) when pulling outward. */
  copy?: boolean;
}

/* -------------------------------------------------------------------------- */
/* Small helpers                                                              */
/* -------------------------------------------------------------------------- */

function polygonArea3D(pts: Vector3[]): number {
  if (pts.length < 3) return 0;
  return newellNormal(pts).length() / 2;
}

/* -------------------------------------------------------------------------- */
/* Loop cleanup                                                               */
/* -------------------------------------------------------------------------- */

/**
 * Remove duplicate neighbours and spikes (out-and-back paths: prev == next, or a
 * collinear reversal) from a 3D vertex loop.
 */
function cleanupLoop(model: Model, loop: number[]): number[] {
  let cur = collapseDuplicates(loop);
  let guard = 0;
  while (guard++ < 500) {
    const n = cur.length;
    if (n < 3) break;
    let removed = false;
    for (let i = 0; i < n; i++) {
      const prevId = cur[(i - 1 + n) % n];
      const nextId = cur[(i + 1) % n];
      const p = model.position(cur[i]);
      const v1 = p.clone().sub(model.position(prevId));
      const v2 = model.position(nextId).sub(p);
      const l1 = v1.length();
      const l2 = v2.length();
      let spike = prevId === nextId || l1 < 1e-9 || l2 < 1e-9;
      if (!spike) {
        const cross = new Vector3().crossVectors(v1, v2).length();
        spike = cross <= 1e-5 * l1 * l2 && v1.dot(v2) < 0;
      }
      if (spike) {
        cur.splice(i, 1);
        cur = collapseDuplicates(cur);
        removed = true;
        break;
      }
    }
    if (!removed) break;
  }
  return cur;
}

/** Remove spikes from every face loop and drop faces that became degenerate. */
function cleanupFaces(model: Model): void {
  for (const f of [...model.faces.values()]) {
    const outer = cleanupLoop(model, f.loops[0] ?? []);
    if (outer.length < 3) {
      model.faces.delete(f.id);
      continue;
    }
    const loops: number[][] = [outer];
    for (let i = 1; i < f.loops.length; i++) {
      const h = cleanupLoop(model, f.loops[i]);
      if (h.length >= 3) loops.push(h);
    }
    f.loops = loops;
    let area = polygonArea3D(outer.map((id) => model.position(id)));
    for (let i = 1; i < loops.length; i++) {
      area -= polygonArea3D(loops[i].map((id) => model.position(id)));
    }
    if (area < 1e-4) model.faces.delete(f.id);
  }
}

/* -------------------------------------------------------------------------- */
/* T-junctions                                                                */
/* -------------------------------------------------------------------------- */

/**
 * Insert candidate vertices that lie strictly inside an edge of a face into that
 * face's loop. Keeps edges shared between faces (manifold welding by vertex id).
 */
function insertTJunctions(model: Model, candidates: number[]): void {
  const verts: Array<{ id: number; x: number; y: number; z: number }> = [];
  const seen = new Set<number>();
  let cMinX = Infinity;
  let cMinY = Infinity;
  let cMinZ = Infinity;
  let cMaxX = -Infinity;
  let cMaxY = -Infinity;
  let cMaxZ = -Infinity;
  for (const id of candidates) {
    if (seen.has(id)) continue;
    seen.add(id);
    const v = model.vertices.get(id);
    if (!v) continue;
    verts.push({ id: v.id, x: v.x, y: v.y, z: v.z });
    if (v.x < cMinX) cMinX = v.x;
    if (v.y < cMinY) cMinY = v.y;
    if (v.z < cMinZ) cMinZ = v.z;
    if (v.x > cMaxX) cMaxX = v.x;
    if (v.y > cMaxY) cMaxY = v.y;
    if (v.z > cMaxZ) cMaxZ = v.z;
  }
  if (verts.length === 0) return;
  const TOL = 1.1e-3;
  for (const f of model.faces.values()) {
    const faceVerts = verts;
    if (faceVerts.length === 0) continue;
    f.loops = f.loops.map((loop) => {
      const n = loop.length;
      if (n < 3) return loop;
      const inLoop = new Set(loop);
      const out: number[] = [];
      for (let i = 0; i < n; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % n];
        out.push(a);
        const pa = model.vertices.get(a);
        const pb = model.vertices.get(b);
        if (!pa || !pb) continue;
        const dx = pb.x - pa.x;
        const dy = pb.y - pa.y;
        const dz = pb.z - pa.z;
        const len2 = dx * dx + dy * dy + dz * dz;
        if (len2 < 1e-12) continue;
        // Skip edges whose bounding box holds no candidate vertex.
        const eMinX = Math.min(pa.x, pb.x) - TOL;
        const eMaxX = Math.max(pa.x, pb.x) + TOL;
        const eMinY = Math.min(pa.y, pb.y) - TOL;
        const eMaxY = Math.max(pa.y, pb.y) + TOL;
        const eMinZ = Math.min(pa.z, pb.z) - TOL;
        const eMaxZ = Math.max(pa.z, pb.z) + TOL;
        if (eMaxX < cMinX || eMinX > cMaxX || eMaxY < cMinY || eMinY > cMaxY || eMaxZ < cMinZ || eMinZ > cMaxZ) {
          continue;
        }
        const items: Array<{ t: number; id: number }> = [];
        for (const v of faceVerts) {
          if (inLoop.has(v.id)) continue;
          if (v.x < eMinX || v.x > eMaxX || v.y < eMinY || v.y > eMaxY || v.z < eMinZ || v.z > eMaxZ) continue;
          const rx = v.x - pa.x;
          const ry = v.y - pa.y;
          const rz = v.z - pa.z;
          const t = (rx * dx + ry * dy + rz * dz) / len2;
          if (t <= 1e-4 || t >= 1 - 1e-4) continue;
          const px = rx - dx * t;
          const py = ry - dy * t;
          const pz = rz - dz * t;
          if (px * px + py * py + pz * pz > 1e-6) continue;
          if (items.some((it) => Math.abs(it.t - t) < 1e-6)) continue;
          items.push({ t, id: v.id });
        }
        if (items.length === 0) continue;
        items.sort((x, y) => x.t - y.t);
        for (const it of items) out.push(it.id);
      }
      return out;
    });
  }
}

/* -------------------------------------------------------------------------- */
/* Healing pinched holes                                                      */
/* -------------------------------------------------------------------------- */

/** True when two 2D segments cross, touch or overlap. */
function segsMeet(a: Pt, b: Pt, c: Pt, d: Pt): boolean {
  const orient = (p: Pt, q: Pt, r: Pt) => (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
  const o1 = orient(a, b, c);
  const o2 = orient(a, b, d);
  const o3 = orient(c, d, a);
  const o4 = orient(c, d, b);
  if (
    ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
    ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))
  ) {
    return true;
  }
  const TOUCH_EPS = 1e-5;
  const onSeg = (p: Pt, q: Pt, r: Pt): boolean => {
    const dx = q.x - p.x;
    const dy = q.y - p.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-12) return Math.hypot(r.x - p.x, r.y - p.y) <= TOUCH_EPS;
    if (Math.abs(dx * (r.y - p.y) - dy * (r.x - p.x)) > TOUCH_EPS * len) return false;
    return (
      r.x >= Math.min(p.x, q.x) - TOUCH_EPS &&
      r.x <= Math.max(p.x, q.x) + TOUCH_EPS &&
      r.y >= Math.min(p.y, q.y) - TOUCH_EPS &&
      r.y <= Math.max(p.y, q.y) + TOUCH_EPS
    );
  };
  return onSeg(a, b, c) || onSeg(a, b, d) || onSeg(c, d, a) || onSeg(c, d, b);
}

/** True when loops cross, touch or overlap, or a loop touches itself. */
function faceTouchesItself(model: Model, face: Face): boolean {
  const frame = model.faceFrame(face);
  const loops = face.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
  const edges: Array<{ a: Pt; b: Pt; loop: number; i: number; n: number }> = [];
  loops.forEach((loop, li) => {
    const n = loop.length;
    for (let i = 0; i < n; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % n];
      if (Math.hypot(b.x - a.x, b.y - a.y) > 1e-7) edges.push({ a, b, loop: li, i, n });
    }
  });
  for (let x = 0; x < edges.length; x++) {
    const e = edges[x];
    for (let y = x + 1; y < edges.length; y++) {
      const g = edges[y];
      if (e.loop === g.loop) {
        const d = Math.abs(e.i - g.i);
        if (d === 1 || d === e.n - 1) continue;
      }
      if (segsMeet(e.a, e.b, g.a, g.b)) return true;
    }
  }
  return false;
}

/**
 * A hole loop that touches another loop or itself (shared vertex, overlapping edge or
 * crossing) is not a valid face outline. Rebuild the face from its loops so it becomes
 * clean regions (for example a notch in a ring face where a tunnel opens at the side,
 * or two separate faces when tunnels open at both sides).
 */
function healTouchingLoops(model: Model): void {
  for (const f of [...model.faces.values()]) {
    if (!faceTouchesItself(model, f)) continue;
    const frame = model.faceFrame(f);
    const loops2D = f.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
    const res = arrange(loops2D, []);
    const kept = regionsInside(res.regions, (s) => pointInLoops(s, loops2D));
    const built = buildRegionLoops(model, frame, kept, false);
    if (built.length === 0) {
      model.removeFace(f.id);
      continue;
    }
    // The first piece keeps the face id; split pieces become new faces.
    f.loops = built[0];
    for (let i = 1; i < built.length; i++) {
      model.addFace(
        built[i],
        f.smooth,
        f.smoothness,
        f.materialId,
        f.uvTransform ?? null,
        f.uvProjected === true,
        f.uvAuto === true,
      );
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Building faces from 2D regions                                             */
/* -------------------------------------------------------------------------- */

/** Convert 2D regions into face loops, reusing existing vertices where possible. */
function buildRegionLoops(
  model: Model,
  frame: PlaneFrame,
  regions: Region[],
  flip: boolean,
): number[][][] {
  const vertexFor = makeVertexFor(model, frame);
  const out: number[][][] = [];
  for (const region of regions) {
    let loops = [region.outer, ...region.holes].map((poly) => collapseDuplicates(poly.map(vertexFor)));
    if (flip) loops = loops.map((l) => [...l].reverse());
    if (loops[0].length < 3) continue;
    out.push([loops[0], ...loops.slice(1).filter((l) => l.length >= 3)]);
  }
  return out;
}

function addFacesFromRegions(
  model: Model,
  frame: PlaneFrame,
  regions: Region[],
  flip: boolean,
  smooth = false,
  smoothness = 1,
  materialId: string | null = null,
  uvTransform: number[] | null = null,
  uvProjected = false,
  uvAuto = false,
): number[] {
  const ids: number[] = [];
  for (const loops of buildRegionLoops(model, frame, regions, flip)) {
    ids.push(model.addFace(loops, smooth, smoothness, materialId, uvTransform, uvProjected, uvAuto));
  }
  return ids;
}

/**
 * Replace a face with the parts that lie outside the cutter region (positive loops in
 * `frame`). `flip` builds the new loops for a face whose normal is opposite to the frame.
 */
function cutFaceByRegion(
  model: Model,
  faceId: number,
  cutterPos: Pt[][],
  frame: PlaneFrame,
  flip: boolean,
): number[] {
  const face = model.faces.get(faceId);
  if (!face) return [];
  const cutterSegs = loopsToSegs(cutterPos);
  if (cutterSegs.length === 0) return [faceId];
  const loops2D = face.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
  const res = arrange(loops2D, cutterSegs);
  const kept = regionsInside(res.regions, (s) => pointInLoops(s, loops2D) && !pointInLoops(s, cutterPos));
  model.removeFace(faceId);
  model.prune();
  return addFacesFromRegions(
    model,
    frame,
    kept,
    flip,
    face.smooth,
    face.smoothness,
    face.materialId,
    face.uvTransform ?? null,
    face.uvProjected === true,
    face.uvAuto === true,
  );
}

interface TrimResult {
  aIds: number[];
  overlap: boolean;
}

/**
 * Two coplanar faces with opposite normals overlap: remove the overlap from both.
 * If both face completely into each other, both vanish (zero-thickness cancellation).
 */
function trimPair(model: Model, aId: number, bId: number): TrimResult {
  const a = model.faces.get(aId);
  const b = model.faces.get(bId);
  if (!a || !b || aId === bId) return { aIds: a ? [aId] : [], overlap: false };
  const none: TrimResult = { aIds: [aId], overlap: false };
  const nA = model.faceNormal(a);
  const nB = model.faceNormal(b);
  if (nA.dot(nB) > -PARALLEL_DOT) return none;
  const frame = model.faceFrame(a);
  for (const loop of b.loops) {
    for (const id of loop) {
      if (Math.abs(model.position(id).sub(frame.origin).dot(frame.normal)) > PLANE_EPS) return none;
    }
  }
  const loopsA = a.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
  const loopsB = b.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
  const bPos = loopsB.map((l) => [...l].reverse());
  // Positive overlapping area?
  const test = arrange(loopsA, loopsToSegs(bPos));
  const overlap = regionsInside(test.regions, (s) => pointInLoops(s, loopsA) && pointInLoops(s, bPos)).length > 0;
  if (!overlap) return none;
  const aIds = cutFaceByRegion(model, aId, bPos, frame, false);
  cutFaceByRegion(model, bId, loopsA, frame, true);
  return { aIds, overlap: true };
}

/* -------------------------------------------------------------------------- */
/* Inward movement: hitting a parallel back face                              */
/* -------------------------------------------------------------------------- */

interface Arrival {
  blockers: number[];
}

function analyzeInward(
  model: Model,
  face: Face,
  h: number,
): { h: number; arrival: Arrival | null } {
  const n = model.faceNormal(face);
  const frame = model.faceFrame(face);
  const F2 = face.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
  if (loopsArea2D(F2) < AREA_EPS) return { h, arrival: null };
  const origin = frame.origin;
  const cands: Array<{ id: number; t: number; loops2D: Pt[][] }> = [];
  for (const g of model.faces.values()) {
    if (g.id === face.id) continue;
    if (model.faceNormal(g).dot(n) > -PARALLEL_DOT) continue;
    const t = -model.position(g.loops[0][0]).sub(origin).dot(n);
    if (t < 1e-4 || t > -h + 1e-4) continue;
    const g2 = g.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
    cands.push({ id: g.id, t, loops2D: g2 });
  }
  if (cands.length === 0) return { h, arrival: null };
  cands.sort((a, b) => a.t - b.t);
  let i = 0;
  while (i < cands.length) {
    const t = cands[i].t;
    const group = cands.filter((c) => Math.abs(c.t - t) <= PLANE_EPS);
    while (i < cands.length && cands[i].t - t <= PLANE_EPS) i++;
    const segs: Seg[] = [];
    for (const g of group) for (const loop of g.loops2D) pushLoopSegs(loop, segs);
    const res = arrange(F2, segs);
    const overlap = regionsInside(res.regions, (s) => pointInLoops(s, F2) && group.some((g) => pointInLoops(s, g.loops2D))).length > 0;
    if (overlap) return { h: -t, arrival: { blockers: group.map((g) => g.id) } };
  }
  return { h, arrival: null };
}

/** True when another face shares an edge with this face. */
function hasAdjacentFace(model: Model, face: Face): boolean {
  for (const g of model.faces.values()) {
    if (g.id === face.id) continue;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        if (faceUsesEdge(g, loop[i], loop[(i + 1) % loop.length])) return true;
      }
    }
  }
  return false;
}

/** Snap a push/pull distance to the nearest grid step, with symmetric rounding. */
export function snapPushPullDistance(h: number, step = GRID_STEP): number {
  const snapped = Math.sign(h) * Math.round(Math.abs(h) / step) * step;
  return snapped === 0 ? 0 : snapped;
}

/**
 * Distance that a face can be pushed in before it reaches a parallel, opposite-facing
 * face of the same mesh. Larger inward distances are clamped to that plane.
 */
export function clampPushDistance(model: Model, faceId: number, h: number): number {
  if (h > -1e-6) return h;
  const face = model.faces.get(faceId);
  if (!face) return h;
  // A face that touches no other face only moves, so it cannot hit anything.
  if (!hasAdjacentFace(model, face)) return h;
  return analyzeInward(model, face, h).h;
}

/* -------------------------------------------------------------------------- */
/* Push / Pull                                                                */
/* -------------------------------------------------------------------------- */

export interface PushSnapResult {
  /** Distance along the face normal that aligns the face with the target. */
  distance: number;
  snap: SnapResult;
}

/**
 * Find other geometry under the cursor and return the push distance that aligns the
 * pushed face with it along the face normal. The pushed face and its edge neighbours
 * are ignored, so the tool does not snap to itself.
 */
export function pushPullSnap(
  model: Model,
  index: ModelIndex,
  camera: PerspectiveCamera,
  vp: Viewport,
  ray: Ray,
  clientX: number,
  clientY: number,
  faceId: number,
  base: Vector3,
  normal: Vector3,
  rawDistance: number,
): PushSnapResult | null {
  if (Math.abs(rawDistance) < 1e-6) return null;
  const face = model.faces.get(faceId);
  if (!face) return null;

  // Do not snap to the pushed face or to faces that share an edge with it.
  const excludeFaces = new Set<number>([faceId]);
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      const rec = index.edges.get(edgeKey(loop[i], loop[(i + 1) % loop.length]));
      if (!rec) continue;
      for (const fid of rec.faces) excludeFaces.add(fid);
    }
  }
  const hit = raycastFaces(index, ray);
  if (hit && excludeFaces.has(hit.faceId)) return null;
  const hitT = hit ? hit.t : null;

  let point: Vector3 | null = null;
  let kind: SnapKind = 'face';
  const key = pointSnap(model, index, camera, vp, ray, clientX, clientY, hitT, undefined, excludeFaces);
  if (key) {
    point = key.point;
    kind = key.kind;
  } else {
    const edge = edgeSnap(model, index, camera, vp, ray, clientX, clientY, hitT, undefined, excludeFaces);
    if (edge) {
      point = edge.point;
      kind = 'edge';
    } else if (hit) {
      point = hit.point;
      kind = 'face';
    }
  }
  if (!point) return null;

  const distance = point.clone().sub(base).dot(normal);
  if (Math.abs(distance) < 1e-6) return null;
  // Keep the snap on the same side as the drag.
  if (distance * rawDistance <= 0) return null;
  // Do not snap past an inward blocker.
  const eff = clampPushDistance(model, faceId, distance);
  if (Math.abs(eff - distance) > 1e-4) return null;

  const snap = snapResultAt(index, camera, vp, point, kind, 'Align', hit ? hit.faceId : null);
  return { distance, snap };
}

/**
 * Move a face along its normal by h inches (positive = out, negative = in).
 * Returns false when nothing changed.
 */
export function pushPull(
  model: Model,
  faceId: number,
  h: number,
  opts: PushPullOptions = {},
): boolean {
  const face = model.faces.get(faceId);
  if (!face || Math.abs(h) < 1e-6) return false;
  const n = model.faceNormal(face);
  const copy = !!opts.copy && h > 0;

  const boundaryEdges: Array<{ a: number; b: number }> = [];
  const vset = new Set<number>();
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      vset.add(loop[i]);
      boundaryEdges.push({ a: loop[i], b: loop[(i + 1) % loop.length] });
    }
  }
  const others = [...model.faces.values()].filter((f) => f.id !== faceId);
  const edgeAdj = boundaryEdges.map(({ a, b }) => others.filter((f) => faceUsesEdge(f, a, b)));

  // Case 1: the face is alone (no neighbouring faces).
  if (edgeAdj.every((list) => list.length === 0)) {
    const move = n.clone().multiplyScalar(h);
    const moved = new Map<number, number>();
    for (const v of vset) moved.set(v, model.addVertex(model.position(v).add(move)));
    if (h < 0) {
      // Free face pushed back: only move it.
      face.loops = face.loops.map((loop) => loop.map((v) => moved.get(v)!));
      model.prune();
      return true;
    }
    // Free face pushed out: it becomes a closed solid.
    const oldLoops = face.loops.map((l) => [...l]);
    face.loops = oldLoops.map((l) => [...l].reverse()); // original face becomes the bottom
    model.addFace(
      oldLoops.map((l) => l.map((v) => moved.get(v)!)),
      face.smooth,
      face.smoothness,
      face.materialId,
    ); // top
    for (const loop of oldLoops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        model.addFace([[a, b, moved.get(b)!, moved.get(a)!]], false, 1, null); // walls
      }
    }
    model.prune();
    return true;
  }

  // Case 2: the face belongs to a solid (or touches other faces).
  const analysis = h < 0 ? analyzeInward(model, face, h) : { h, arrival: null as Arrival | null };
  const eff = analysis.h;
  if (Math.abs(eff) < 1e-6) return false;
  const move = n.clone().multiplyScalar(eff);

  // Moved vertices: reuse an existing vertex when the moved point lands on one.
  const moved = new Map<number, number>();
  for (const v of vset) {
    const p = model.position(v).add(move);
    let id: number | null = null;
    for (const u of model.vertices.values()) {
      if (vset.has(u.id)) continue;
      if (
        Math.abs(u.x - p.x) <= WELD_EPS &&
        Math.abs(u.y - p.y) <= WELD_EPS &&
        Math.abs(u.z - p.z) <= WELD_EPS
      ) {
        id = u.id;
        break;
      }
    }
    if (id === null) id = model.addVertex(p);
    moved.set(v, id);
  }

  const movedLoops = face.loops.map((l) => l.map((v) => moved.get(v)!));

  const stretchEdits: Array<{ face: Face; a: number; b: number }> = [];
  const createdWalls: number[] = [];
  for (let ei = 0; ei < boundaryEdges.length; ei++) {
    const { a, b } = boundaryEdges[ei];
    const nonCoplanar = edgeAdj[ei].filter((f) => model.faceNormal(f).dot(n) <= SAME_DOT);
    const canStretch =
      !copy &&
      nonCoplanar.length === 1 &&
      Math.abs(model.faceNormal(nonCoplanar[0]).dot(n)) <= STRETCH_DOT;
    if (canStretch) {
      // One face continues from this edge along the push direction: it stretches.
      stretchEdits.push({ face: nonCoplanar[0], a, b });
    } else {
      const a2 = moved.get(a)!;
      const b2 = moved.get(b)!;
      if (a2 === b2) continue;
      createdWalls.push(model.addFace([[a, b, b2, a2]], false, 1, null));
    }
  }

  // Old boundary vertices that no other face uses can leave the stretched faces.
  // Keeping them would bend a stretched face when the pushed face is not parallel
  // to its old position (for example after scaling the face first).
  const stretchedFaces = new Set(stretchEdits.map((e) => e.face.id));
  const keptVertices = new Set<number>();
  for (const v of vset) {
    for (const g of model.faces.values()) {
      if (g.id === faceId || stretchedFaces.has(g.id)) continue;
      if (g.loops.some((loop) => loop.includes(v))) {
        keptVertices.add(v);
        break;
      }
    }
  }
  const stretchByFace = new Map<Face, Map<string, { a: number; b: number }>>();
  for (const { face: A, a, b } of stretchEdits) {
    let edges = stretchByFace.get(A);
    if (!edges) {
      edges = new Map();
      stretchByFace.set(A, edges);
    }
    edges.set(edgeKey(a, b), { a, b });
  }
  for (const [A, edges] of stretchByFace) {
    const stretchVerts = new Set<number>();
    for (const { a, b } of edges.values()) {
      stretchVerts.add(a);
      stretchVerts.add(b);
    }
    A.loops = A.loops.map((loop) => {
      const n = loop.length;
      if (n < 3) return loop;
      const out: number[] = [];
      for (let i = 0; i < n; i++) {
        const x = loop[i];
        const y = loop[(i + 1) % n];
        if (!stretchVerts.has(x) || keptVertices.has(x)) out.push(x);
        const edge = edges.get(edgeKey(x, y));
        if (!edge) continue;
        const a2 = moved.get(edge.a)!;
        const b2 = moved.get(edge.b)!;
        if (x === edge.a && y === edge.b) out.push(a2, b2);
        else out.push(b2, a2);
      }
      return out;
    });
  }

  let fPrimeId: number;
  if (copy) {
    // The original face stays as an internal partition; the moved copy is new.
    fPrimeId = model.addFace(movedLoops, face.smooth, face.smoothness, face.materialId);
  } else {
    face.loops = movedLoops;
    fPrimeId = faceId;
  }

  cleanupFaces(model);

  // Faces to check for coplanar merging (and seams to remove).
  const mergeSeeds: number[] = [];

  if (analysis.arrival) {
    // The pushed face sits on a parallel back face: cut the pushed outline out of it.
    let capIds: number[] = model.faces.has(fPrimeId) ? [fPrimeId] : [];
    for (const blockerId of analysis.arrival.blockers) {
      if (!model.faces.has(blockerId)) continue;
      const next: number[] = [];
      for (const capId of capIds) {
        if (!model.faces.has(capId)) continue;
        const res = trimPair(model, capId, blockerId);
        next.push(...res.aIds);
      }
      capIds = next;
    }
    mergeSeeds.push(...capIds);
  } else if (model.faces.has(fPrimeId)) {
    mergeSeeds.push(fPrimeId);
  }

  // Side walls that land on a coplanar face facing the other way cancel or trim it.
  const wallSeeds: number[] = [];
  for (const wid of createdWalls) {
    const queue: number[] = [wid];
    while (queue.length > 0) {
      let cur = queue.shift()!;
      if (!model.faces.has(cur)) continue;
      let changed = true;
      while (changed && cur >= 0 && model.faces.has(cur)) {
        changed = false;
        for (const g of [...model.faces.values()]) {
          if (g.id === cur) continue;
          const res = trimPair(model, cur, g.id);
          if (!res.overlap) continue;
          changed = true;
          if (res.aIds.length === 0) {
            cur = -1;
          } else {
            cur = res.aIds[0];
            for (let k = 1; k < res.aIds.length; k++) queue.push(res.aIds[k]);
          }
          break;
        }
      }
      if (cur >= 0 && model.faces.has(cur)) wallSeeds.push(cur);
    }
  }

  // Merge coplanar, same-facing neighbours into single faces.
  for (const sid of [...mergeSeeds, ...wallSeeds]) {
    if (model.faces.has(sid)) mergeCoplanarWithSeed(model, sid);
  }

  // Fuse self-touching loops (holes that opened onto the outer boundary) first, then
  // split edges at vertices that faces use and that now lie on them, so shared edges
  // stay shared (T-junction repair).
  model.prune();
  healTouchingLoops(model);
  const live = new Set<number>();
  for (const f of model.faces.values()) for (const loop of f.loops) for (const v of loop) live.add(v);
  insertTJunctions(model, [...live]);

  model.prune();
  return true;
}
