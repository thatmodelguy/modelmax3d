import { Vector3 } from 'three';
import { arrange, pointInPoly, pointInLoops, signedArea, type Pt } from './arrange2d';
import { ModelIndex } from './indexing';
import { loopsToSegs, regionsInside } from './merge';
import {
  edgeKey,
  frameFromNormal,
  newellNormal,
  to2D,
  type Face,
  type Model,
} from './model';

export type FillFailure = 'no-edges' | 'not-closed' | 'not-flat' | 'crossing' | 'overlap';

export const FILL_ERROR_MESSAGES: Record<FillFailure, string> = {
  'no-edges': 'Select edges around an empty gap first.',
  'not-closed': 'Fill needs closed edge loops with no branches.',
  'not-flat': 'Fill needs flat closed loops with area.',
  crossing: 'Fill needs simple loops that do not cross.',
  overlap: 'Fill would overlap an existing face. Select only empty gap edges.',
};

export interface FillResult {
  /** New face ids in the active model; empty when error is set. */
  faceIds: number[];
  error: FillFailure | null;
}

const FILL_PLANE_TOL = 1e-3;
const FILL_EPS = 1e-9;

function fail(error: FillFailure): FillResult {
  return { faceIds: [], error };
}

interface RawLoop {
  vertices: number[];
  points: Vector3[];
  normal: Vector3;
  origin: Vector3;
}

interface PlaneGroup {
  normal: Vector3;
  offset: number;
  origin: Vector3;
  loops: RawLoop[];
}

function canonicalNormal(normal: Vector3): Vector3 {
  const n = normal.clone();
  const flip =
    Math.abs(n.x) > FILL_EPS
      ? n.x < 0
      : Math.abs(n.y) > FILL_EPS
        ? n.y < 0
        : n.z < 0;
  if (flip) n.negate();
  return n;
}

/** Plane normal for a loop; fall back to a spoke cross product for zero-area bowties. */
function planeNormalOf(points: Vector3[]): Vector3 | null {
  const n = newellNormal(points);
  if (n.length() > 1e-8) return n.normalize();
  const p0 = points[0];
  for (let i = 1; i < points.length - 1; i++) {
    const u = points[i].clone().sub(p0);
    for (let j = i + 1; j < points.length; j++) {
      const cross = new Vector3().crossVectors(u, points[j].clone().sub(p0));
      if (cross.length() > 1e-8) return cross.normalize();
    }
  }
  return null;
}

function cross2(a: Pt, b: Pt, c: Pt): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function pointOnSegment2(p: Pt, a: Pt, b: Pt): boolean {
  return (
    Math.abs(cross2(a, b, p)) <= FILL_EPS &&
    p.x >= Math.min(a.x, b.x) - FILL_EPS &&
    p.x <= Math.max(a.x, b.x) + FILL_EPS &&
    p.y >= Math.min(a.y, b.y) - FILL_EPS &&
    p.y <= Math.max(a.y, b.y) + FILL_EPS
  );
}

function segmentsCross(a: Pt, b: Pt, c: Pt, d: Pt): boolean {
  const o1 = cross2(a, b, c);
  const o2 = cross2(a, b, d);
  const o3 = cross2(c, d, a);
  const o4 = cross2(c, d, b);
  if (
    ((o1 > FILL_EPS && o2 < -FILL_EPS) || (o1 < -FILL_EPS && o2 > FILL_EPS)) &&
    ((o3 > FILL_EPS && o4 < -FILL_EPS) || (o3 < -FILL_EPS && o4 > FILL_EPS))
  ) {
    return true;
  }
  if (Math.abs(o1) <= FILL_EPS && pointOnSegment2(c, a, b)) return true;
  if (Math.abs(o2) <= FILL_EPS && pointOnSegment2(d, a, b)) return true;
  if (Math.abs(o3) <= FILL_EPS && pointOnSegment2(a, c, d)) return true;
  if (Math.abs(o4) <= FILL_EPS && pointOnSegment2(b, c, d)) return true;
  return false;
}

/** True when a single closed loop does not touch or cross itself. */
function loopIsSimple(loop: Pt[]): boolean {
  const n = loop.length;
  for (let i = 0; i < n; i++) {
    const a = loop[i];
    const b = loop[(i + 1) % n];
    for (let j = i + 1; j < n; j++) {
      if (j === i + 1 || (i === 0 && j === n - 1)) continue;
      if (segmentsCross(a, b, loop[j], loop[(j + 1) % n])) return false;
    }
  }
  return true;
}

function loopsCross(a: Pt[], b: Pt[]): boolean {
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      if (segmentsCross(a0, a1, b[j], b[(j + 1) % b.length])) return true;
    }
  }
  return false;
}

function faceEdgeDirection(face: Face | undefined, a: number, b: number): number {
  if (!face) return 0;
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      const x = loop[i];
      const y = loop[(i + 1) % loop.length];
      if (x === a && y === b) return 1;
      if (x === b && y === a) return -1;
    }
  }
  return 0;
}

/** Match neighboring faces by reversing their shared edge direction; else face the camera. */
function groupFaceNormal(
  lookup: ModelIndex,
  model: Model,
  group: PlaneGroup,
  viewDir?: Vector3,
): Vector3 {
  const sum = new Vector3();
  for (const raw of group.loops) {
    let reverseVotes = 0;
    let keepVotes = 0;
    for (let i = 0; i < raw.vertices.length; i++) {
      const a = raw.vertices[i];
      const b = raw.vertices[(i + 1) % raw.vertices.length];
      const rec = lookup.edge(a, b);
      if (!rec) continue;
      for (const fid of rec.faces) {
        const face = model.faces.get(fid) ?? lookup.faces.get(fid)?.face;
        const dir = faceEdgeDirection(face, a, b);
        if (dir === 1) reverseVotes++;
        else if (dir === -1) keepVotes++;
      }
    }
    const weight = reverseVotes - keepVotes;
    if (weight !== 0) sum.addScaledVector(raw.normal, -weight);
  }
  if (sum.lengthSq() > 1e-18) return sum.normalize();

  const n = group.loops[0].normal.clone();
  if (viewDir) {
    if (n.dot(viewDir) > 0) n.negate();
  } else if (n.z < 0) {
    n.negate();
  }
  return n;
}

interface Bounds2D {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

function boundsOf(loops: Pt[][]): Bounds2D {
  const b = { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity };
  for (const loop of loops) {
    for (const p of loop) {
      if (p.x < b.minX) b.minX = p.x;
      if (p.x > b.maxX) b.maxX = p.x;
      if (p.y < b.minY) b.minY = p.y;
      if (p.y > b.maxY) b.maxY = p.y;
    }
  }
  return b;
}

function boundsOverlap(a: Bounds2D, b: Bounds2D): boolean {
  return (
    a.minX <= b.maxX + FILL_PLANE_TOL &&
    a.maxX >= b.minX - FILL_PLANE_TOL &&
    a.minY <= b.maxY + FILL_PLANE_TOL &&
    a.maxY >= b.minY - FILL_PLANE_TOL
  );
}

/** True when a candidate face region covers part of an existing coplanar face. */
function regionsOverlap(candidate: Pt[][], existing: Pt[][]): boolean {
  if (!boundsOverlap(boundsOf(candidate), boundsOf(existing))) return false;
  const res = arrange(candidate, loopsToSegs(existing));
  return (
    regionsInside(res.regions, (s) => pointInLoops(s, candidate) && pointInLoops(s, existing))
      .length > 0
  );
}

/**
 * Fill selected closed edge loops with flat faces. Separate loops become
 * separate faces; nested loops become holes. Open or branched selections,
 * non-flat loops, crossing loops, and loops over an existing coplanar face
 * are rejected.
 */
export function fillFromEdges(
  model: Model,
  edges: readonly [number, number][],
  viewDir?: Vector3,
): FillResult {
  const lookup = new ModelIndex(model);
  const unique = new Map<string, [number, number]>();
  for (const [a, b] of edges) {
    if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) continue;
    if (!lookup.edge(a, b)) continue;
    const key = edgeKey(a, b);
    if (!unique.has(key)) unique.set(key, [Math.min(a, b), Math.max(a, b)]);
  }
  if (unique.size === 0) return fail('no-edges');

  const adjacency = new Map<number, number[]>();
  const addNeighbor = (a: number, b: number): void => {
    let list = adjacency.get(a);
    if (!list) {
      list = [];
      adjacency.set(a, list);
    }
    list.push(b);
  };
  for (const [a, b] of unique.values()) {
    addNeighbor(a, b);
    addNeighbor(b, a);
  }
  for (const list of adjacency.values()) {
    if (list.length !== 2) return fail('not-closed');
  }

  const usedEdges = new Set<string>();
  const vertexLoops: number[][] = [];
  for (const start of adjacency.keys()) {
    if (adjacency.get(start)!.every((n) => usedEdges.has(edgeKey(start, n)))) continue;
    const loop = [start];
    let prev = -1;
    let cur = start;
    for (;;) {
      const neighbors = adjacency.get(cur)!;
      const next = neighbors[0] === prev ? neighbors[1] : neighbors[0];
      usedEdges.add(edgeKey(cur, next));
      if (next === start) break;
      loop.push(next);
      prev = cur;
      cur = next;
    }
    if (loop.length < 3) return fail('not-closed');
    vertexLoops.push(loop);
  }
  if (vertexLoops.length === 0 || usedEdges.size !== unique.size) return fail('not-closed');

  const rawLoops: RawLoop[] = [];
  for (const vertices of vertexLoops) {
    const points = vertices.map((id) => model.position(id));
    const normal = planeNormalOf(points);
    if (!normal) return fail('not-flat');
    const origin = points[0];
    for (const p of points) {
      if (Math.abs(p.clone().sub(origin).dot(normal)) > FILL_PLANE_TOL) return fail('not-flat');
    }
    const frame = frameFromNormal(origin, normal);
    const loop2D = points.map((p) => {
      const q = to2D(frame, p);
      return { x: q.x, y: q.y };
    });
    if (!loopIsSimple(loop2D)) return fail('crossing');
    if (Math.abs(signedArea(loop2D)) < 1e-6) return fail('not-flat');
    rawLoops.push({ vertices, points, normal, origin });
  }

  const groups: PlaneGroup[] = [];
  for (const raw of rawLoops) {
    const canonical = canonicalNormal(raw.normal);
    const offset = raw.origin.dot(canonical);
    let group = groups.find(
      (g) =>
        g.normal.dot(canonical) > 1 - 1e-6 &&
        Math.abs(g.offset - offset) <= FILL_PLANE_TOL,
    );
    if (!group) {
      group = { normal: canonical, offset, origin: raw.origin.clone(), loops: [] };
      groups.push(group);
    }
    group.loops.push(raw);
  }

  const allFaceLoops: number[][][] = [];
  for (const group of groups) {
    const normal = groupFaceNormal(lookup, model, group, viewDir);
    const frame = frameFromNormal(group.origin, normal);
    const loops2D = group.loops.map((raw) =>
      raw.points.map((p) => {
        const q = to2D(frame, p);
        return { x: q.x, y: q.y };
      }),
    );
    for (let i = 0; i < loops2D.length; i++) {
      for (let j = i + 1; j < loops2D.length; j++) {
        if (loopsCross(loops2D[i], loops2D[j])) return fail('crossing');
      }
    }

    const depths = loops2D.map((loop, i) => {
      let depth = 0;
      for (let j = 0; j < loops2D.length; j++) {
        if (i !== j && pointInPoly(loop[0], loops2D[j])) depth++;
      }
      return depth;
    });

    const candidateRegions: Pt[][][] = [];
    for (let i = 0; i < group.loops.length; i++) {
      if (depths[i] % 2 !== 0) continue;
      const holes: number[] = [];
      for (let j = 0; j < group.loops.length; j++) {
        if (depths[j] === depths[i] + 1 && pointInPoly(loops2D[j][0], loops2D[i])) {
          holes.push(j);
        }
      }
      const orient = (idx: number, wantCcw: boolean): number[] => {
        const area = signedArea(loops2D[idx]);
        const keep = wantCcw ? area > 0 : area < 0;
        const vertices = group.loops[idx].vertices;
        return keep ? [...vertices] : [...vertices].reverse();
      };
      allFaceLoops.push([orient(i, true), ...holes.map((j) => orient(j, false))]);
      candidateRegions.push([loops2D[i], ...holes.map((j) => loops2D[j])]);
    }

    for (const fi of lookup.faceList) {
      if (Math.abs(fi.normal.dot(normal)) < 1 - 1e-6) continue;
      const firstId = fi.face.loops[0]?.[0];
      if (firstId === undefined) continue;
      if (Math.abs(model.position(firstId).clone().sub(frame.origin).dot(frame.normal)) > FILL_PLANE_TOL) {
        continue;
      }
      const existing = fi.face.loops.map((loop) =>
        loop.map((id) => {
          const q = to2D(frame, model.position(id));
          return { x: q.x, y: q.y };
        }),
      );
      if (existing.length === 0 || existing[0].length < 3) continue;
      for (const candidate of candidateRegions) {
        if (regionsOverlap(candidate, existing)) return fail('overlap');
      }
    }
  }

  const faceIds = allFaceLoops.map((loops) => model.addFace(loops));
  const filledKeys = new Set(unique.keys());
  model.looseEdges = model.looseEdges.filter(([a, b]) => !filledKeys.has(edgeKey(a, b)));
  return { faceIds, error: null };
}
