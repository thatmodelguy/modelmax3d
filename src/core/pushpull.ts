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
import { insertTJunctions } from './tjunction';
import {
  boxesOverlap,
  faceBox,
  faceNormalCached,
  loopsArea2D,
  loopsToSegs,
  makeVertexFor,
  mergeCoplanarWithSeed,
  pushLoopSegs,
  regionsInside,
  toPt,
  type FaceBox,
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
  /** Optional index of the unmodified model, used to avoid full-model scans. */
  index?: ModelIndex;
  /** Filled with the ids of faces that were created or changed. */
  changed?: Set<number>;
  /** Set false to skip the final unused-vertex prune (temporary previews). */
  prune?: boolean;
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

/** Live faces for the given ids, with duplicates removed. */
function facesFor(model: Model, ids: Iterable<number>): Face[] {
  const faces: Face[] = [];
  for (const id of new Set(ids)) {
    const f = model.faces.get(id);
    if (f) faces.push(f);
  }
  return faces;
}

/** Remove spikes from the given face loops and drop degenerate faces. */
function cleanupFaces(model: Model, ids: Iterable<number>): void {
  for (const f of facesFor(model, ids)) {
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
  // Project along the dominant normal axis. This is an invertible map on the
  // face plane, so crossings and overlaps stay the same and we skip building a
  // full plane frame for every face in the model.
  let nx = 0;
  let ny = 0;
  let nz = 0;
  const outer = face.loops[0] ?? [];
  for (let i = 0; i < outer.length; i++) {
    const a = model.vertices.get(outer[i]);
    const b = model.vertices.get(outer[(i + 1) % outer.length]);
    if (!a || !b) continue;
    nx += (a.y - b.y) * (a.z + b.z);
    ny += (a.z - b.z) * (a.x + b.x);
    nz += (a.x - b.x) * (a.y + b.y);
  }
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);
  const drop = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
  const loops = face.loops.map((loop) =>
    loop.map((id) => {
      const v = model.vertices.get(id);
      if (!v) return { x: 0, y: 0 };
      if (drop === 0) return { x: v.y, y: v.z };
      if (drop === 1) return { x: v.z, y: v.x };
      return { x: v.x, y: v.y };
    }),
  );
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
function healTouchingLoops(model: Model, ids: Set<number>): void {
  for (const f of facesFor(model, ids)) {
    // A clean triangle cannot touch itself.
    if (f.loops.length === 1 && f.loops[0].length <= 3) continue;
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
      const id = model.addFace(
        built[i],
        f.smooth,
        f.smoothness,
        f.materialId,
        f.uvTransform ?? null,
        f.uvProjected === true,
        f.uvAuto === true,
      );
      ids.add(id);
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
  bIds: number[];
  overlap: boolean;
}

/**
 * Two coplanar faces with opposite normals overlap: remove the overlap from both.
 * If both face completely into each other, both vanish (zero-thickness cancellation).
 */
function trimPair(
  model: Model,
  aId: number,
  bId: number,
  boxes?: Map<number, FaceBox>,
): TrimResult {
  const a = model.faces.get(aId);
  const b = model.faces.get(bId);
  if (!a || !b || aId === bId) return { aIds: a ? [aId] : [], bIds: b ? [bId] : [], overlap: false };
  const none: TrimResult = { aIds: [aId], bIds: [bId], overlap: false };
  if (boxes && !boxesOverlap(faceBox(model, boxes, a), faceBox(model, boxes, b), 1e-4)) return none;
  const nA = boxes ? faceNormalCached(model, boxes, a) : model.faceNormal(a);
  const nB = boxes ? faceNormalCached(model, boxes, b) : model.faceNormal(b);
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
  const bIds = cutFaceByRegion(model, bId, loopsA, frame, true);
  return { aIds, bIds, overlap: true };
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
  index?: ModelIndex,
): { h: number; arrival: Arrival | null } {
  const n = index?.faces.get(face.id)?.normal ?? model.faceNormal(face);
  const frame = model.faceFrame(face);
  const origin = frame.origin;
  const projectLoops = (loops: number[][]): Pt[][] =>
    loops.map((loop) =>
      loop.map((id) => {
        const v = model.vertices.get(id);
        if (!v) return { x: 0, y: 0 };
        const dx = v.x - origin.x;
        const dy = v.y - origin.y;
        const dz = v.z - origin.z;
        return {
          x: dx * frame.u.x + dy * frame.u.y + dz * frame.u.z,
          y: dx * frame.v.x + dy * frame.v.y + dz * frame.v.z,
        };
      }),
    );
  const F2 = projectLoops(face.loops);
  if (loopsArea2D(F2) < AREA_EPS) return { h, arrival: null };
  const cands: Array<{ id: number; t: number; loops2D: Pt[][] }> = [];
  for (const g of model.faces.values()) {
    if (g.id === face.id) continue;
    const normal = index?.faces.get(g.id)?.normal ?? model.faceNormal(g);
    if (normal.dot(n) > -PARALLEL_DOT) continue;
    const v0 = model.vertices.get(g.loops[0][0]);
    if (!v0) continue;
    const t = -((v0.x - origin.x) * n.x + (v0.y - origin.y) * n.y + (v0.z - origin.z) * n.z);
    if (t < 1e-4 || t > -h + 1e-4) continue;
    cands.push({ id: g.id, t, loops2D: projectLoops(g.loops) });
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
function hasAdjacentFace(model: Model, face: Face, index?: ModelIndex): boolean {
  if (index) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const rec = index.edge(loop[i], loop[(i + 1) % loop.length]);
        if (rec?.faces.some((id) => id !== face.id)) return true;
      }
    }
    return false;
  }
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
export function clampPushDistance(
  model: Model,
  faceId: number,
  h: number,
  index?: ModelIndex,
): number {
  if (h > -1e-6) return h;
  const face = model.faces.get(faceId);
  if (!face) return h;
  // A face that touches no other face only moves, so it cannot hit anything.
  if (!hasAdjacentFace(model, face, index)) return h;
  return analyzeInward(model, face, h, index).h;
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
      const rec = index.edge(loop[i], loop[(i + 1) % loop.length]);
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
  const eff = clampPushDistance(model, faceId, distance, index);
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
  const startVertexId = model.nextVertexId;
  const n = opts.index?.faces.get(faceId)?.normal ?? model.faceNormal(face);
  const copy = !!opts.copy && h > 0;
  const dirty = opts.changed ?? new Set<number>();
  const mark = (id: number): void => {
    dirty.add(id);
  };

  const boundaryEdges: Array<{ a: number; b: number }> = [];
  const vset = new Set<number>();
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      vset.add(loop[i]);
      boundaryEdges.push({ a: loop[i], b: loop[(i + 1) % loop.length] });
    }
  }
  let edgeAdj: Face[][];
  if (opts.index) {
    edgeAdj = boundaryEdges.map(({ a, b }) => {
      const rec = opts.index!.edge(a, b);
      if (!rec) return [];
      const out: Face[] = [];
      for (const id of rec.faces) {
        if (id === faceId) continue;
        const f = model.faces.get(id);
        if (f) out.push(f);
      }
      return out;
    });
  } else {
    const boundaryNeighbors = new Map<number, Set<number>>();
    const addNeighbor = (from: number, to: number): void => {
      let set = boundaryNeighbors.get(from);
      if (!set) {
        set = new Set();
        boundaryNeighbors.set(from, set);
      }
      set.add(to);
    };
    for (const { a, b } of boundaryEdges) {
      addNeighbor(a, b);
      addNeighbor(b, a);
    }
    const edgeFaces = new Map<string, Face[]>();
    for (const f of model.faces.values()) {
      if (f.id === faceId) continue;
      for (const loop of f.loops) {
        for (let i = 0; i < loop.length; i++) {
          const x = loop[i];
          const y = loop[(i + 1) % loop.length];
          if (!boundaryNeighbors.get(x)?.has(y)) continue;
          const key = edgeKey(x, y);
          const list = edgeFaces.get(key);
          if (!list) edgeFaces.set(key, [f]);
          else if (!list.includes(f)) list.push(f);
        }
      }
    }
    edgeAdj = boundaryEdges.map(({ a, b }) => edgeFaces.get(edgeKey(a, b)) ?? []);
  }

  // Case 1: the face is alone (no neighbouring faces).
  if (edgeAdj.every((list) => list.length === 0)) {
    const move = n.clone().multiplyScalar(h);
    const moved = new Map<number, number>();
    for (const v of vset) moved.set(v, model.addVertex(model.position(v).add(move)));
    if (h < 0) {
      // Free face pushed back: only move it.
      face.loops = face.loops.map((loop) => loop.map((v) => moved.get(v)!));
      mark(faceId);
      model.prune();
      return true;
    }
    // Free face pushed out: it becomes a closed solid.
    const oldLoops = face.loops.map((l) => [...l]);
    face.loops = oldLoops.map((l) => [...l].reverse()); // original face becomes the bottom
    mark(faceId);
    mark(
      model.addFace(
        oldLoops.map((l) => l.map((v) => moved.get(v)!)),
        face.smooth,
        face.smoothness,
        face.materialId,
      ),
    ); // top
    for (const loop of oldLoops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        mark(model.addFace([[a, b, moved.get(b)!, moved.get(a)!]], false, 1, null)); // walls
      }
    }
    model.prune();
    return true;
  }

  // Case 2: the face belongs to a solid (or touches other faces).
  const analysis = h < 0 ? analyzeInward(model, face, h, opts.index) : { h, arrival: null as Arrival | null };
  const eff = analysis.h;
  if (Math.abs(eff) < 1e-6) return false;
  const move = n.clone().multiplyScalar(eff);

  // Moved vertices: reuse an existing vertex when the moved point lands on one.
  const moved = new Map<number, number>();
  const targets = [...vset].map((id) => {
    const v = model.vertices.get(id)!;
    return { id, x: v.x + move.x, y: v.y + move.y, z: v.z + move.z, found: null as number | null };
  });
  if (targets.length <= 8) {
    // Small faces are common: check all vertices against the few destinations in one pass.
    for (const u of model.vertices.values()) {
      if (vset.has(u.id)) continue;
      for (const t of targets) {
        if (
          Math.abs(u.x - t.x) <= WELD_EPS &&
          Math.abs(u.y - t.y) <= WELD_EPS &&
          Math.abs(u.z - t.z) <= WELD_EPS &&
          (t.found === null || u.id < t.found)
        ) {
          t.found = u.id;
        }
      }
    }
    for (const t of targets) {
      const id = t.found ?? model.addVertex(t);
      moved.set(t.id, id);
    }
  } else {
    const cellSize = Math.max(WELD_EPS * 2, 1e-6);
    const existing = new Map<string, number[]>();
    for (const u of model.vertices.values()) {
      if (vset.has(u.id)) continue;
      const key = `${Math.floor(u.x / cellSize)},${Math.floor(u.y / cellSize)},${Math.floor(u.z / cellSize)}`;
      const list = existing.get(key);
      if (list) list.push(u.id);
      else existing.set(key, [u.id]);
    }
    for (const t of targets) {
      const ix = Math.floor(t.x / cellSize);
      const iy = Math.floor(t.y / cellSize);
      const iz = Math.floor(t.z / cellSize);
      let id: number | null = null;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            const list = existing.get(`${ix + dx},${iy + dy},${iz + dz}`);
            if (!list) continue;
            for (const uid of list) {
              const u = model.vertices.get(uid)!;
              if (
                Math.abs(u.x - t.x) <= WELD_EPS &&
                Math.abs(u.y - t.y) <= WELD_EPS &&
                Math.abs(u.z - t.z) <= WELD_EPS &&
                (id === null || uid < id)
              ) {
                id = uid;
              }
            }
          }
        }
      }
      if (id === null) id = model.addVertex(t);
      moved.set(t.id, id);
    }
  }

  const movedLoops = face.loops.map((l) => l.map((v) => moved.get(v)!));

  const stretchEdits: Array<{ face: Face; a: number; b: number }> = [];
  const createdWalls: number[] = [];
  for (let ei = 0; ei < boundaryEdges.length; ei++) {
    const { a, b } = boundaryEdges[ei];
    const adj = edgeAdj[ei];
    const nonCoplanar = adj.filter((f) => model.faceNormal(f).dot(n) <= SAME_DOT);
    // A coplanar same-facing neighbour on this edge must stay flat. Stretching the
    // other face would fold it up through the neighbour and leave a hollow shell
    // with back-facing walls (for example the hole of an outward-offset ring).
    const hasCoplanarSame = nonCoplanar.length < adj.length;
    const canStretch =
      !copy &&
      !hasCoplanarSame &&
      nonCoplanar.length === 1 &&
      Math.abs(model.faceNormal(nonCoplanar[0]).dot(n)) <= STRETCH_DOT;
    if (canStretch) {
      // One face continues from this edge along the push direction: it stretches.
      stretchEdits.push({ face: nonCoplanar[0], a, b });
      mark(nonCoplanar[0].id);
    } else {
      const a2 = moved.get(a)!;
      const b2 = moved.get(b)!;
      if (a2 === b2) continue;
      const wallId = model.addFace([[a, b, b2, a2]], false, 1, null);
      createdWalls.push(wallId);
      mark(wallId);
    }
  }

  // Old boundary vertices that no other face uses can leave the stretched faces.
  // Keeping them would bend a stretched face when the pushed face is not parallel
  // to its old position (for example after scaling the face first).
  const stretchedFaces = new Set(stretchEdits.map((e) => e.face.id));
  const usedByOthers = new Set<number>();
  if (stretchedFaces.size > 0) {
    if (opts.index) {
      for (const v of vset) {
        const faces = opts.index.vertexFaceSlots[v];
        if (
          faces?.some((slot) => {
            const otherId = opts.index!.faceList[slot].face.id;
            return otherId !== faceId && !stretchedFaces.has(otherId);
          })
        ) {
          usedByOthers.add(v);
        }
      }
      // Walls created in this push also keep the old boundary vertices.
      for (const wid of createdWalls) {
        const wall = model.faces.get(wid);
        if (!wall) continue;
        for (const loop of wall.loops) {
          for (const v of loop) if (vset.has(v)) usedByOthers.add(v);
        }
      }
    } else {
      const remaining = new Set(vset);
      scanLoop: for (const g of model.faces.values()) {
        if (g.id === faceId || stretchedFaces.has(g.id)) continue;
        for (const loop of g.loops) {
          for (const v of loop) {
            if (!remaining.has(v)) continue;
            remaining.delete(v);
            usedByOthers.add(v);
            if (remaining.size === 0) break scanLoop;
          }
        }
      }
    }
  }
  const keptVertices = new Set<number>();
  for (const v of vset) if (usedByOthers.has(v)) keptVertices.add(v);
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
    mark(fPrimeId);
  } else {
    face.loops = movedLoops;
    fPrimeId = faceId;
    mark(faceId);
  }

  const cleanupIds = new Set<number>([faceId, fPrimeId, ...stretchedFaces, ...createdWalls]);
  cleanupFaces(model, cleanupIds);
  for (const id of cleanupIds) mark(id);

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
        for (const id of res.aIds) {
          next.push(id);
          mark(id);
        }
        if (res.overlap) for (const id of res.bIds) mark(id);
      }
      capIds = next;
    }
    mergeSeeds.push(...capIds);
  } else if (model.faces.has(fPrimeId)) {
    mergeSeeds.push(fPrimeId);
  }

  // Side walls that land on a coplanar face facing the other way cancel or trim it.
  const boxes = new Map<number, FaceBox>();
  const wallSeeds: number[] = [];
  for (const wid of createdWalls) {
    const queue: number[] = [wid];
    while (queue.length > 0) {
      let cur = queue.shift()!;
      if (!model.faces.has(cur)) continue;
      let changed = true;
      while (changed && cur >= 0 && model.faces.has(cur)) {
        changed = false;
        for (const g of model.faces.values()) {
          if (g.id === cur) continue;
          const res = trimPair(model, cur, g.id, boxes);
          if (!res.overlap) continue;
          changed = true;
          mark(cur);
          mark(g.id);
          for (const id of res.aIds) mark(id);
          for (const id of res.bIds) mark(id);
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
    if (!model.faces.has(sid)) continue;
    let candidates: Set<number> | undefined;
    if (opts.index) {
      const seedBox = faceBox(model, boxes, model.faces.get(sid)!);
      candidates = new Set<number>();
      for (const id of dirty) if (model.faces.has(id)) candidates.add(id);
      for (const info of opts.index.faces.values()) {
        if (model.faces.has(info.face.id) && boxesOverlap(seedBox, info, 1e-4)) {
          candidates.add(info.face.id);
        }
      }
    }
    const created = mergeCoplanarWithSeed(model, sid, boxes, candidates);
    for (const id of created) mark(id);
  }

  // Fuse self-touching loops (holes that opened onto the outer boundary) first, then
  // split edges at vertices that faces use and that now lie on them, so shared edges
  // stay shared (T-junction repair).
  healTouchingLoops(model, dirty);
  // Only vertices near changed faces can create a new T-junction.
  let cMinX = Infinity;
  let cMinY = Infinity;
  let cMinZ = Infinity;
  let cMaxX = -Infinity;
  let cMaxY = -Infinity;
  let cMaxZ = -Infinity;
  for (const id of dirty) {
    const f = model.faces.get(id);
    if (!f) continue;
    for (const loop of f.loops) {
      for (const vid of loop) {
        const v = model.vertices.get(vid);
        if (!v) continue;
        if (v.x < cMinX) cMinX = v.x;
        if (v.y < cMinY) cMinY = v.y;
        if (v.z < cMinZ) cMinZ = v.z;
        if (v.x > cMaxX) cMaxX = v.x;
        if (v.y > cMaxY) cMaxY = v.y;
        if (v.z > cMaxZ) cMaxZ = v.z;
      }
    }
  }
  const candidates: number[] = [];
  if (Number.isFinite(cMinX)) {
    const margin = 1e-2;
    for (const v of model.vertices.values()) {
      if (
        v.x >= cMinX - margin &&
        v.x <= cMaxX + margin &&
        v.y >= cMinY - margin &&
        v.y <= cMaxY + margin &&
        v.z >= cMinZ - margin &&
        v.z <= cMaxZ + margin
      ) {
        candidates.push(v.id);
      }
    }
  }
  const newVertices = new Set<number>();
  if (opts.index) {
    for (const id of moved.values()) if (model.vertices.has(id)) newVertices.add(id);
    for (let id = startVertexId; id < model.nextVertexId; id++) {
      if (model.vertices.has(id)) newVertices.add(id);
    }
  }
  insertTJunctions(model, candidates, dirty, { index: opts.index, newVertices });

  if (opts.prune !== false) model.prune();
  if (opts.changed) {
    for (const id of [...opts.changed]) if (!model.faces.has(id)) opts.changed.delete(id);
  }
  return true;
}
