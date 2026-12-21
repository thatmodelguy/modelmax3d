import { Vector2, Vector3 } from 'three';
import {
  Face,
  LooseEdge,
  Model,
  WELD_EPS,
  collapseDuplicates,
  distPointToSegment2D,
  edgeKey,
  faceUsesEdge,
  frameFromNormal,
  newellNormal,
  to2D,
  to3D,
} from './model';
import { arrange, clipSegmentToRegion, pointInLoops, type Pt, type Seg } from './arrange2d';
import { loopsToSegs, regionsInside } from './merge';

function sameCycle(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let shift = 0; shift < a.length; shift++) {
    let ok = true;
    for (let i = 0; i < a.length; i++) {
      if (a[(i + shift) % a.length] !== b[i]) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
}

function sameLoops(a: number[][], b: number[][]): boolean {
  if (a.length !== b.length) return false;
  if (!sameCycle(a[0], b[0])) return false;
  for (let i = 1; i < a.length; i++) {
    if (!b.slice(1).some((loop) => sameCycle(a[i], loop))) return false;
  }
  return true;
}

/* -------------------------------------------------------------------------- */
/* Box                                                                        */
/* -------------------------------------------------------------------------- */

/**
 * Add a closed box. w, d, h are measured along u, v, n from origin and may be
 * negative (the box always fills the space between origin and origin + w*u + d*v + h*n).
 * Returns the new face ids.
 */
export function addBox(
  model: Model,
  origin: Vector3,
  u: Vector3,
  v: Vector3,
  n: Vector3,
  w: number,
  d: number,
  h: number,
): number[] {
  if (Math.abs(w) < 1e-6 || Math.abs(d) < 1e-6 || Math.abs(h) < 1e-6) return [];
  const a0 = Math.min(0, w);
  const a1 = Math.max(0, w);
  const b0 = Math.min(0, d);
  const b1 = Math.max(0, d);
  const c0 = Math.min(0, h);
  const c1 = Math.max(0, h);
  const idx = (i: number, j: number, k: number) => i * 4 + j * 2 + k;
  const pts: Vector3[] = new Array(8);
  const ids: number[] = new Array(8);
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < 2; j++) {
      for (let k = 0; k < 2; k++) {
        const p = origin
          .clone()
          .addScaledVector(u, i ? a1 : a0)
          .addScaledVector(v, j ? b1 : b0)
          .addScaledVector(n, k ? c1 : c0);
        pts[idx(i, j, k)] = p;
        ids[idx(i, j, k)] = model.addVertex(p);
      }
    }
  }
  const center = origin
    .clone()
    .addScaledVector(u, (a0 + a1) / 2)
    .addScaledVector(v, (b0 + b1) / 2)
    .addScaledVector(n, (c0 + c1) / 2);

  const quads: Array<[number, number, number, number]> = [
    [idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0), idx(1, 0, 0)],
    [idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1), idx(0, 1, 1)],
    [idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1), idx(0, 0, 1)],
    [idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1), idx(1, 1, 0)],
    [idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)],
    [idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)],
  ];
  const out: number[] = [];
  for (const q of quads) {
    let loop = q.map((i) => ids[i]);
    const fpts = q.map((i) => pts[i]);
    const nrm = newellNormal(fpts);
    const fc = fpts
      .reduce((acc, p) => acc.add(p), new Vector3())
      .multiplyScalar(1 / 4);
    // Make the loop wind so the normal points away from the box center.
    if (nrm.dot(fc.sub(center)) < 0) loop = loop.reverse();
    out.push(model.addFace([loop]));
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* Lines on a face                                                            */
/* -------------------------------------------------------------------------- */

export interface FaceLineResult {
  changed: boolean;
  faceIds: number[];
}

/**
 * Draw a line segment on a flat face. The segment is cut to the face outline.
 * It splits the face where it crosses from boundary to boundary (or closes a loop).
 * A line that does not divide the face is kept as a loose edge on the face.
 * New vertices on the face boundary are also inserted into the neighbouring faces,
 * so shared edges stay shared.
 */
/** Draw one or more line segments on a flat face, clipped to the face outline. */
export function drawSegmentsOnFace(
  model: Model,
  faceId: number,
  lines: Array<[Vector3, Vector3]>,
): FaceLineResult {
  const face = model.faces.get(faceId);
  if (!face) return { changed: false, faceIds: [] };
  const frame = model.faceFrame(face);
  const loops2D = face.loops.map((loop) => loop.map((id) => to2D(frame, model.position(id))));

  const extras: Seg[] = [];
  for (const [start, end] of lines) {
    const s = to2D(frame, start);
    const e = to2D(frame, end);
    if (Math.hypot(e.x - s.x, e.y - s.y) < 1e-6) continue;
    for (const piece of clipSegmentToRegion(s, e, loops2D)) extras.push(piece.seg);
  }
  if (extras.length === 0) return { changed: false, faceIds: [] };

  // Also include loose edges that lie on this face, so a loop closed by loose lines
  // becomes a new face.
  const looseIdx: number[] = [];
  const insideOrOn = (p: Pt): boolean => {
    if (pointInLoops(p, loops2D)) return true;
    for (const loop of loops2D) {
      for (let i = 0; i < loop.length; i++) {
        if (distPointToSegment2D(p, loop[i], loop[(i + 1) % loop.length]) < 2e-3) return true;
      }
    }
    return false;
  };
  const onPlane = (p: Vector3): boolean =>
    Math.abs(p.clone().sub(frame.origin).dot(frame.normal)) <= 2e-3;
  for (let li = 0; li < model.looseEdges.length; li++) {
    const [va, vb] = model.looseEdges[li];
    const pa = model.position(va);
    const pb = model.position(vb);
    if (!onPlane(pa) || !onPlane(pb)) continue;
    const a2 = to2D(frame, pa);
    const b2 = to2D(frame, pb);
    if (!insideOrOn(a2) || !insideOrOn(b2)) continue;
    if (!pointInLoops(new Vector2((a2.x + b2.x) / 2, (a2.y + b2.y) / 2), loops2D)) {
      // Not inside: accept only when the whole edge lies on the face boundary region.
      const cl = clipSegmentToRegion(a2, b2, loops2D);
      if (cl.length !== 1 || cl[0].t0 > 1e-6 || cl[0].t1 < 1 - 1e-6) continue;
    }
    looseIdx.push(li);
    const seg: Seg = { a: { x: a2.x, y: a2.y }, b: { x: b2.x, y: b2.y } };
    extras.push(seg);
  }

  const result = arrange(loops2D, extras);

  // Original boundary edges (with the original vertex ids).
  const origEdges: Array<{ a: number; b: number; pa: Vector3; pb: Vector3 }> = [];
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      const va = loop[i];
      const vb = loop[(i + 1) % loop.length];
      origEdges.push({ a: va, b: vb, pa: model.position(va), pb: model.position(vb) });
    }
  }

  // Map arrangement nodes to existing vertices, or to new vertices.
  const allVerts: Array<{ id: number; p: Vector3 }> = [];
  for (const v of model.vertices.values()) allVerts.push({ id: v.id, p: new Vector3(v.x, v.y, v.z) });
  const nodeVertex = new Map<Pt, number>();
  const created: number[] = [];
  const vertexFor = (pt: Pt): number => {
    const known = nodeVertex.get(pt);
    if (known !== undefined) return known;
    const p3 = to3D(frame, pt.x, pt.y);
    for (const v of allVerts) {
      if (v.p.distanceTo(p3) < WELD_EPS) {
        nodeVertex.set(pt, v.id);
        return v.id;
      }
    }
    const id = model.addVertex(p3);
    created.push(id);
    allVerts.push({ id, p: p3 });
    nodeVertex.set(pt, id);
    return id;
  };

  const newLoops: number[][][] = [];
  for (const region of result.regions) {
    const loops = [region.outer, ...region.holes].map((poly) => collapseDuplicates(poly.map(vertexFor)));
    if (loops[0].length < 3) continue;
    newLoops.push(loops);
  }
  const loosePairs: Array<[number, number]> = [];
  for (const seg of result.loose) {
    const a = vertexFor(seg.a);
    const b = vertexFor(seg.b);
    if (a !== b) loosePairs.push([a, b]);
  }

  if (newLoops.length === 1 && sameLoops(newLoops[0], face.loops)) {
    const existing = new Set(model.looseEdges.map(([a, b]) => edgeKey(a, b)));
    const keys = loosePairs.map(([a, b]) => edgeKey(a, b));
    if (
      loosePairs.length === looseIdx.length &&
      new Set(keys).size === keys.length &&
      keys.every((k) => existing.has(k))
    ) {
      return { changed: false, faceIds: [] };
    }
  }

  // New vertices that sit on an original boundary edge must also go into the
  // neighbouring faces that share that edge.
  const insertions: Array<{ face: Face; loop: number; edge: number; order: number[] }> = [];
  for (const oe of origEdges) {
    const dir = oe.pb.clone().sub(oe.pa);
    const len2 = dir.lengthSq();
    if (len2 < 1e-12) continue;
    const items: Array<{ t: number; v: number }> = [];
    for (const v of created) {
      const rel = model.position(v).sub(oe.pa);
      const t = rel.dot(dir) / len2;
      if (t <= 1e-4 || t >= 1 - 1e-4) continue;
      const perp = rel.addScaledVector(dir, -t).length();
      if (perp > 1e-3) continue;
      items.push({ t, v });
    }
    if (items.length === 0) continue;
    items.sort((x, y) => x.t - y.t);
    for (const g of model.faces.values()) {
      if (g.id === faceId) continue;
      g.loops.forEach((loop, li) => {
        for (let i = 0; i < loop.length; i++) {
          const x = loop[i];
          const y = loop[(i + 1) % loop.length];
          if (x === oe.a && y === oe.b) {
            insertions.push({ face: g, loop: li, edge: i, order: items.map((it) => it.v) });
          } else if (x === oe.b && y === oe.a) {
            insertions.push({ face: g, loop: li, edge: i, order: items.map((it) => it.v).reverse() });
          }
        }
      });
    }
  }
  // Insert from the highest edge index down, so earlier indices stay valid.
  insertions.sort((a, b) => b.edge - a.edge);
  for (const { face: g, loop: li, edge, order } of insertions) {
    g.loops[li]?.splice(edge + 1, 0, ...order);
  }

  // Replace the face with the new faces, and consume the loose edges lying on it.
  model.removeFace(faceId);
  if (looseIdx.length > 0) {
    const consumed = new Set(looseIdx);
    model.looseEdges = model.looseEdges.filter((_, i) => !consumed.has(i));
  }
  const faceIds: number[] = [];
  for (const loops of newLoops) {
    faceIds.push(
      model.addFace(
        loops,
        face.smooth,
        face.smoothness,
        face.materialId,
        face.uvTransform ?? null,
        face.uvProjected === true,
        face.uvAuto === true,
      ),
    );
  }

  // Segments that don't divide the face become loose edges on it.
  const boundaryKeys = new Set<string>();
  for (const f of model.faces.values()) {
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        boundaryKeys.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
      }
    }
  }
  for (const [a, b] of loosePairs) {
    if (a === b || boundaryKeys.has(edgeKey(a, b))) continue;
    model.addLooseEdge(a, b);
  }
  model.prune();
  return { changed: true, faceIds };
}

export function drawLineOnFace(model: Model, faceId: number, start: Vector3, end: Vector3): FaceLineResult {
  return drawSegmentsOnFace(model, faceId, [[start, end]]);
}

/** Draw an axis-aligned rectangle on a face. It splits the face into the rectangle and the rest. */
export function drawRectOnFace(
  model: Model,
  faceId: number,
  origin: Vector3,
  u: Vector3,
  v: Vector3,
  w: number,
  d: number,
): boolean {
  if (Math.abs(w) < 1e-4 || Math.abs(d) < 1e-4) return false;
  const p0 = origin.clone();
  const p1 = origin.clone().addScaledVector(u, w);
  const p2 = p1.clone().addScaledVector(v, d);
  const p3 = origin.clone().addScaledVector(v, d);
  return drawSegmentsOnFace(model, faceId, [
    [p0, p1],
    [p1, p2],
    [p2, p3],
    [p3, p0],
  ]).changed;
}

/** Draw a rectangular face in free space; the face looks away from viewDir. */
export function addRectFace(
  model: Model,
  origin: Vector3,
  u: Vector3,
  v: Vector3,
  w: number,
  d: number,
  viewDir: Vector3,
): boolean {
  if (Math.abs(w) < 1e-4 || Math.abs(d) < 1e-4) return false;
  const p0 = origin.clone();
  const p1 = origin.clone().addScaledVector(u, w);
  const p2 = p1.clone().addScaledVector(v, d);
  const p3 = origin.clone().addScaledVector(v, d);
  const ids = [p0, p1, p2, p3].map((p) => vertexNearOrAdd(model, p));
  if (new Set(ids).size < 4) return false;
  let changed = false;
  for (let i = 0; i < 4; i++) {
    if (addLooseEdge(model, ids[i], ids[(i + 1) % 4])) changed = true;
  }
  // Split existing face and loose edges where a rectangle corner sits on them
  // (for example the middle of a box edge), so the new face shares those edges cleanly.
  splitEdgesAtLooseVertices(model);
  // A side can already be a loose edge or the boundary of an existing face (a rectangle
  // drawn against an existing face or solid). When all four sides exist, make the face.
  const looseKeys = new Set(model.looseEdges.map(([a, b]) => edgeKey(a, b)));
  const hasSide = (a: number, b: number): boolean => {
    if (looseKeys.has(edgeKey(a, b))) return true;
    for (const f of model.faces.values()) if (faceUsesEdge(f, a, b)) return true;
    return false;
  };
  const closed = [0, 1, 2, 3].every((i) => hasSide(ids[i], ids[(i + 1) % 4]));
  if (closed) {
    const pts = ids.map((id) => model.position(id));
    const nrm = newellNormal(pts);
    if (nrm.length() < 1e-9) return changed;
    const loop = [...ids];
    if (nrm.dot(viewDir) > 0) loop.reverse();
    // Do not add a second face with the same outline.
    const loopSet = new Set(loop);
    for (const f of model.faces.values()) {
      if (f.loops.length === 1 && f.loops[0].length === loop.length && f.loops[0].every((id) => loopSet.has(id))) {
        return changed;
      }
    }
    const loopKeys = new Set<string>();
    for (let i = 0; i < loop.length; i++) loopKeys.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
    model.looseEdges = model.looseEdges.filter(([a, b]) => !loopKeys.has(edgeKey(a, b)));
    model.addFace([loop]);
    return true;
  }
  const faceId = tryCloseLooseFace(model, ids[0], ids[1], viewDir);
  return changed || faceId !== null;
}

/** Number of sides used for circles. */
export const CIRCLE_SEGMENTS = 48;
export const CIRCLE_MIN_SEGMENTS = 3;
export const CIRCLE_MAX_SEGMENTS = 128;

/** Keep a circle segment count in the range that makes a valid polygon. */
export function clampCircleSegments(segments: number): number {
  if (!Number.isFinite(segments)) return CIRCLE_SEGMENTS;
  return Math.max(CIRCLE_MIN_SEGMENTS, Math.min(CIRCLE_MAX_SEGMENTS, Math.round(segments)));
}

/** Perimeter points of a circle in the plane through `center` with axes u and v. */
export function circlePoints(
  center: Vector3,
  u: Vector3,
  v: Vector3,
  radius: number,
  segments = CIRCLE_SEGMENTS,
  startAngle = 0,
): Vector3[] {
  const pts: Vector3[] = [];
  for (let i = 0; i < segments; i++) {
    const angle = startAngle + (i * Math.PI * 2) / segments;
    pts.push(
      center
        .clone()
        .addScaledVector(u, Math.cos(angle) * radius)
        .addScaledVector(v, Math.sin(angle) * radius),
    );
  }
  return pts;
}

/** Draw a circle on a face. It splits the face into the circle and the rest. */
export function drawCircleOnFace(
  model: Model,
  faceId: number,
  center: Vector3,
  u: Vector3,
  v: Vector3,
  radius: number,
  segments = CIRCLE_SEGMENTS,
  startAngle = 0,
): boolean {
  if (!(radius > 1e-4) || segments < 3) return false;
  const pts = circlePoints(center, u, v, radius, segments, startAngle);
  const lines: Array<[Vector3, Vector3]> = pts.map((p, i) => [p, pts[(i + 1) % pts.length]]);
  return drawSegmentsOnFace(model, faceId, lines).changed;
}

/** Draw a circle in free space; the face looks away from viewDir. */
export function addCircleFace(
  model: Model,
  center: Vector3,
  u: Vector3,
  v: Vector3,
  radius: number,
  viewDir: Vector3,
  segments = CIRCLE_SEGMENTS,
  startAngle = 0,
): boolean {
  if (!(radius > 1e-4) || segments < 3) return false;
  const pts = circlePoints(center, u, v, radius, segments, startAngle);
  const nrm = newellNormal(pts);
  if (nrm.length() < 1e-9) return false;
  const ids = pts.map((p) => vertexNearOrAdd(model, p));
  if (new Set(ids).size < 3) return false;
  let loop = [...ids];
  if (nrm.dot(viewDir) > 0) loop.reverse();
  const loopSet = new Set(loop);
  for (const f of model.faces.values()) {
    if (f.loops.length === 1 && f.loops[0].length === loop.length && f.loops[0].every((id) => loopSet.has(id))) {
      return false;
    }
  }
  model.addFace([loop]);
  return true;
}

/* -------------------------------------------------------------------------- */
/* Loose edges and faces made from lines in free space                        */
/* -------------------------------------------------------------------------- */

/** Reuse a vertex at p when one exists, else add a new vertex. */
export function vertexNearOrAdd(model: Model, p: Vector3): number {
  const existing = model.findVertexNear(p, WELD_EPS);
  if (existing !== null) return existing;
  return model.addVertex(p);
}

/** Add a loose edge. Does nothing when the edge is already on a face boundary or exists. */
export function addLooseEdge(model: Model, a: number, b: number): boolean {
  if (a === b) return false;
  for (const f of model.faces.values()) if (faceUsesEdge(f, a, b)) return false;
  return model.addLooseEdge(a, b);
}

/**
 * Split face edges and loose edges where a loose-edge vertex lies on them.
 * This connects a new arc or line to the middle of an existing line.
 */
function splitEdgesAtLooseVertices(model: Model): void {
  const looseVerts = new Set<number>();
  for (const [a, b] of model.looseEdges) {
    looseVerts.add(a);
    looseVerts.add(b);
  }
  if (looseVerts.size === 0) return;
  const points = [...looseVerts].map((id) => [id, model.position(id)] as const);
  const faceEdges = new Set<string>();
  for (const face of model.faces.values()) {
    for (let li = 0; li < face.loops.length; li++) {
      const loop = face.loops[li];
      if (loop.length < 2) continue;
      const inLoop = new Set(loop);
      const out: number[] = [];
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        out.push(a);
        const pa = model.position(a);
        const dir = model.position(b).sub(pa);
        const len2 = dir.lengthSq();
        if (len2 < 1e-12) continue;
        const items: Array<{ t: number; id: number }> = [];
        for (const [id, p] of points) {
          if (inLoop.has(id)) continue;
          const rel = p.clone().sub(pa);
          const t = rel.dot(dir) / len2;
          if (t <= 1e-5 || t >= 1 - 1e-5) continue;
          if (rel.addScaledVector(dir, -t).length() > 1e-3) continue;
          items.push({ t, id });
        }
        items.sort((x, y) => x.t - y.t);
        for (const item of items) out.push(item.id);
      }
      face.loops[li] = out;
      for (let i = 0; i < out.length; i++) faceEdges.add(edgeKey(out[i], out[(i + 1) % out.length]));
    }
  }

  const splitLoose: LooseEdge[] = [];
  const seen = new Set<string>();
  const addPiece = (a: number, b: number): void => {
    if (a === b) return;
    const key = edgeKey(a, b);
    if (seen.has(key) || faceEdges.has(key)) return;
    seen.add(key);
    splitLoose.push(a < b ? [a, b] : [b, a]);
  };
  for (const [a, b] of model.looseEdges) {
    const pa = model.position(a);
    const dir = model.position(b).sub(pa);
    const len2 = dir.lengthSq();
    const items: Array<{ t: number; id: number }> = [];
    if (len2 >= 1e-12) {
      for (const [id, p] of points) {
        if (id === a || id === b) continue;
        const rel = p.clone().sub(pa);
        const t = rel.dot(dir) / len2;
        if (t <= 1e-5 || t >= 1 - 1e-5) continue;
        if (rel.addScaledVector(dir, -t).length() > 1e-3) continue;
        items.push({ t, id });
      }
    }
    items.sort((x, y) => x.t - y.t || x.id - y.id);
    let prev = a;
    for (const item of items) {
      if (item.id === prev) continue;
      addPiece(prev, item.id);
      prev = item.id;
    }
    addPiece(prev, b);
  }
  model.looseEdges = splitLoose;
}

/** Split loose lines at other loose-edge vertices that lie on them. */
export function splitLooseEdgesAtVertices(model: Model): void {
  splitEdgesAtLooseVertices(model);
}

/**
 * After loose edge (a, b) is added, check whether it now closes a flat loop, using
 * loose edges and existing face boundary edges. If so, make a face from the loop.
 * The face points toward the viewer (away from viewDir).
 * Returns the new face id, or null.
 */
export function tryCloseLooseFace(model: Model, a: number, b: number, viewDir: Vector3): number | null {
  splitEdgesAtLooseVertices(model);
  const newKey = edgeKey(a, b);
  const adj = new Map<number, number[]>();
  const link = (x: number, y: number) => {
    const list = adj.get(x);
    if (list) list.push(y);
    else adj.set(x, [y]);
  };
  const addEdge = (x: number, y: number): void => {
    if (x === y || edgeKey(x, y) === newKey) return;
    link(x, y);
    link(y, x);
  };
  for (const [x, y] of model.looseEdges) addEdge(x, y);
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) addEdge(loop[i], loop[(i + 1) % loop.length]);
    }
  }
  const prev = new Map<number, number | null>();
  prev.set(a, null);
  const queue: number[] = [a];
  for (let qi = 0; qi < queue.length; qi++) {
    const cur = queue[qi];
    if (cur === b) break;
    for (const nb of adj.get(cur) ?? []) {
      if (!prev.has(nb)) {
        prev.set(nb, cur);
        queue.push(nb);
      }
    }
  }
  if (!prev.has(b)) return null;

  const path: number[] = [];
  let cur: number | null = b;
  while (cur !== null) {
    path.push(cur);
    cur = prev.get(cur) ?? null;
  }
  path.reverse(); // a ... b
  if (path.length < 3) return null;

  const pts = path.map((id) => model.position(id));
  const nrm = newellNormal(pts);
  if (nrm.length() < 1e-9) return null;
  nrm.normalize();
  const origin = pts[0];
  for (const p of pts) {
    if (Math.abs(p.clone().sub(origin).dot(nrm)) > 1e-3) return null;
  }

  // Do not make a face over an existing coplanar face.
  const frame = frameFromNormal(origin, nrm);
  const loop2D = pts.map((p) => to2D(frame, p));
  for (const face of model.faces.values()) {
    if (Math.abs(model.faceNormal(face).dot(nrm)) < 1 - 1e-6) continue;
    if (Math.abs(model.position(face.loops[0][0]).sub(origin).dot(nrm)) > 1e-3) continue;
    const faceLoops = face.loops.map((l) =>
      l.map((id) => {
        const q = to2D(frame, model.position(id));
        return { x: q.x, y: q.y };
      }),
    );
    const res = arrange([loop2D], loopsToSegs(faceLoops));
    const overlap = regionsInside(
      res.regions,
      (s) => pointInLoops(s, [loop2D]) && pointInLoops(s, faceLoops),
    );
    if (overlap.length > 0) return null;
  }

  // Face must face the viewer: if the normal points away from the camera, flip the loop.
  const loop = [...path];
  if (nrm.dot(viewDir) > 0) loop.reverse();

  const loopKeys = new Set<string>();
  for (let i = 0; i < loop.length; i++) loopKeys.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
  // Only consume edges that belong to the loop (the BFS path is simple, so all do).
  model.looseEdges = model.looseEdges.filter(([x, y]) => !loopKeys.has(edgeKey(x, y)));
  return model.addFace([loop]);
}
