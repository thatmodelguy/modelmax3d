import { Box3, Vector3 } from 'three';
import {
  clipSegmentToRegion,
  pointInLoops,
  type Pt,
} from './arrange2d';
import {
  WELD_EPS,
  distPointToSegment2D,
  frameFromNormal,
  newellNormal,
  to2D,
  to3D,
  type Model,
  type PlaneFrame,
} from './model';
import { drawSegmentsOnFace } from './ops';

const COPLANAR_EPS = 1e-3;
const PARALLEL_EPS = 1e-6;
const MIN_SEGMENT = WELD_EPS;
const LINE_EPS = 1e-6;

type Segment3 = [Vector3, Vector3];

interface FaceSnapshot {
  id: number;
  frame: PlaneFrame;
  normal: Vector3;
  loops2D: Pt[][];
  loops3D: Vector3[][];
  bounds: Box3;
}

function cross2(ax: number, ay: number, bx: number, by: number): number {
  return ax * by - ay * bx;
}

function snapshotFace(model: Model, id: number): FaceSnapshot | null {
  const face = model.faces.get(id);
  const outer = face?.loops[0];
  if (!face || !outer || outer.length < 3) return null;
  const outerPts = outer.map((vertexId) => model.position(vertexId));
  const rawNormal = newellNormal(outerPts);
  if (rawNormal.lengthSq() < 1e-18) return null;
  const normal = rawNormal.clone().normalize();
  const frame = frameFromNormal(outerPts[0], normal);
  const loops3D = face.loops.map((loop) =>
    loop.map((vertexId) => model.position(vertexId)),
  );
  const loops2D = loops3D.map((loop) =>
    loop.map((point) => {
      const local = to2D(frame, point);
      return { x: local.x, y: local.y };
    }),
  );
  const bounds = new Box3();
  for (const loop of loops3D) {
    for (const point of loop) bounds.expandByPoint(point);
  }
  bounds.expandByScalar(1e-6);
  return { id, frame, normal, loops2D, loops3D, bounds };
}

function nearBoundary(point: Pt, loops: Pt[][]): boolean {
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      if (distPointToSegment2D(point, loop[i], loop[(i + 1) % loop.length]) < 1e-5) {
        return true;
      }
    }
  }
  return false;
}

/** Parameter ranges of the infinite line p + t*dir that lie inside a face. */
function lineIntervals(
  snap: FaceSnapshot,
  linePoint: Vector3,
  dir: Vector3,
): Array<[number, number]> {
  const p2 = to2D(snap.frame, linePoint);
  const dx = dir.dot(snap.frame.u);
  const dy = dir.dot(snap.frame.v);
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return [];
  const ts: number[] = [];
  for (const loop of snap.loops2D) {
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % loop.length];
      const ex = b.x - a.x;
      const ey = b.y - a.y;
      const qx = a.x - p2.x;
      const qy = a.y - p2.y;
      const denom = cross2(dx, dy, ex, ey);
      if (Math.abs(denom) > 1e-10) {
        const t = cross2(qx, qy, ex, ey) / denom;
        const s = cross2(qx, qy, dx, dy) / denom;
        if (s >= -1e-7 && s <= 1 + 1e-7) ts.push(t);
      } else {
        const distance = Math.abs(cross2(qx, qy, dx, dy)) / Math.sqrt(len2);
        if (distance <= LINE_EPS) {
          ts.push(
            ((a.x - p2.x) * dx + (a.y - p2.y) * dy) / len2,
            ((b.x - p2.x) * dx + (b.y - p2.y) * dy) / len2,
          );
        }
      }
    }
  }
  ts.sort((a, b) => a - b);
  const uniq: number[] = [];
  for (const t of ts) {
    if (uniq.length === 0 || t - uniq[uniq.length - 1] > LINE_EPS) uniq.push(t);
  }
  const raw: Array<[number, number]> = [];
  for (let i = 0; i + 1 < uniq.length; i++) {
    const t0 = uniq[i];
    const t1 = uniq[i + 1];
    if (t1 - t0 <= LINE_EPS) continue;
    const mid = {
      x: p2.x + dx * ((t0 + t1) / 2),
      y: p2.y + dy * ((t0 + t1) / 2),
    };
    if (nearBoundary(mid, snap.loops2D)) continue;
    if (pointInLoops(mid, snap.loops2D)) raw.push([t0, t1]);
  }
  const merged: Array<[number, number]> = [];
  for (const interval of raw) {
    const last = merged[merged.length - 1];
    if (last && interval[0] <= last[1] + LINE_EPS) {
      last[1] = Math.max(last[1], interval[1]);
    } else {
      merged.push([interval[0], interval[1]]);
    }
  }
  return merged;
}

function overlapIntervals(
  a: Array<[number, number]>,
  b: Array<[number, number]>,
): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    const lo = Math.max(a[i][0], b[j][0]);
    const hi = Math.min(a[i][1], b[j][1]);
    if (hi - lo > MIN_SEGMENT) out.push([lo, hi]);
    if (a[i][1] < b[j][1]) i++;
    else j++;
  }
  return out;
}

function addCut(cuts: Segment3[], a: Vector3, b: Vector3): void {
  if (a.distanceTo(b) > MIN_SEGMENT) cuts.push([a.clone(), b.clone()]);
}

function addCoplanarBoundaryCuts(
  sourceLoops: Vector3[][],
  regionLoops: Pt[][],
  frame: PlaneFrame,
  cuts: Segment3[],
): void {
  for (const loop of sourceLoops) {
    for (let i = 0; i < loop.length; i++) {
      const a = to2D(frame, loop[i]);
      const b = to2D(frame, loop[(i + 1) % loop.length]);
      if (a.distanceTo(b) < LINE_EPS) continue;
      for (const piece of clipSegmentToRegion(a, b, regionLoops)) {
        addCut(
          cuts,
          to3D(frame, piece.seg.a.x, piece.seg.a.y),
          to3D(frame, piece.seg.b.x, piece.seg.b.y),
        );
      }
    }
  }
}

function facesCoplanar(a: FaceSnapshot, b: FaceSnapshot): boolean {
  for (const loop of b.loops3D) {
    for (const point of loop) {
      if (Math.abs(point.clone().sub(a.frame.origin).dot(a.normal)) > COPLANAR_EPS) {
        return false;
      }
    }
  }
  return true;
}

function dedupeCuts(segments: Segment3[]): Segment3[] {
  const out: Segment3[] = [];
  for (const [a, b] of segments) {
    if (a.distanceTo(b) <= MIN_SEGMENT) continue;
    const duplicate = out.some(
      ([c, d]) =>
        (a.distanceTo(c) <= MIN_SEGMENT && b.distanceTo(d) <= MIN_SEGMENT) ||
        (a.distanceTo(d) <= MIN_SEGMENT && b.distanceTo(c) <= MIN_SEGMENT),
    );
    if (!duplicate) out.push([a, b]);
  }
  return out;
}

/**
 * Split each face along its intersections with faces in the other sets.
 * Faces in one set are treated as one piece and do not cut each other.
 * New vertices are welded to existing geometry, so the pieces share edges.
 */
export function intersectFaceSets(
  model: Model,
  faceSets: readonly (readonly number[])[],
): boolean {
  const snaps = new Map<number, FaceSnapshot>();
  const seen = new Set<number>();
  const pieces: FaceSnapshot[][] = [];
  for (const ids of faceSets) {
    const piece: FaceSnapshot[] = [];
    for (const id of ids) {
      if (seen.has(id)) continue;
      seen.add(id);
      const snap = snapshotFace(model, id);
      if (!snap) continue;
      snaps.set(id, snap);
      piece.push(snap);
    }
    if (piece.length > 0) pieces.push(piece);
  }
  if (pieces.length < 2) return false;

  const cuts = new Map<number, Segment3[]>();
  const cutsFor = (id: number): Segment3[] => {
    let list = cuts.get(id);
    if (!list) {
      list = [];
      cuts.set(id, list);
    }
    return list;
  };

  for (let i = 0; i < pieces.length; i++) {
    for (let j = i + 1; j < pieces.length; j++) {
      for (const a of pieces[i]) {
        for (const b of pieces[j]) {
          if (a.id === b.id) continue;
          if (!a.bounds.intersectsBox(b.bounds)) continue;
          const cross = new Vector3().crossVectors(a.normal, b.normal);
          const sin = cross.length();
          if (sin < PARALLEL_EPS) {
            if (!facesCoplanar(a, b)) continue;
            addCoplanarBoundaryCuts(b.loops3D, a.loops2D, a.frame, cutsFor(a.id));
            addCoplanarBoundaryCuts(a.loops3D, b.loops2D, b.frame, cutsFor(b.id));
            continue;
          }
          const dir = cross.multiplyScalar(1 / sin);
          const c = a.normal.dot(b.normal);
          const det = 1 - c * c;
          const rel = b.frame.origin.clone().sub(a.frame.origin);
          const db = b.normal.dot(rel);
          const linePoint = a.frame.origin
            .clone()
            .addScaledVector(a.normal, (-c * db) / det)
            .addScaledVector(b.normal, db / det);
          const overlaps = overlapIntervals(
            lineIntervals(a, linePoint, dir),
            lineIntervals(b, linePoint, dir),
          );
          for (const [t0, t1] of overlaps) {
            const p0 = linePoint.clone().addScaledVector(dir, t0);
            const p1 = linePoint.clone().addScaledVector(dir, t1);
            addCut(cutsFor(a.id), p0, p1);
            addCut(cutsFor(b.id), p0, p1);
          }
        }
      }
    }
  }

  let changed = false;
  for (const snap of snaps.values()) {
    const faceCuts = dedupeCuts(cuts.get(snap.id) ?? []);
    const face = model.faces.get(snap.id);
    if (!face || faceCuts.length === 0) continue;
    const uvAutoRotation = face.uvAutoRotation;
    const result = drawSegmentsOnFace(model, snap.id, faceCuts);
    if (!result.changed) continue;
    changed = true;
    if (uvAutoRotation !== undefined) {
      for (const id of result.faceIds) {
        const nextFace = model.faces.get(id);
        if (nextFace) nextFace.uvAutoRotation = uvAutoRotation;
      }
    }
  }
  if (!changed) return false;
  model.prune();
  return true;
}

/** Intersect each selected face with every other selected face. */
export function intersectFaces(
  model: Model,
  faceIds: readonly number[],
): boolean {
  const unique: number[] = [];
  const seen = new Set<number>();
  for (const id of faceIds) {
    if (seen.has(id) || !model.faces.has(id)) continue;
    seen.add(id);
    unique.push(id);
  }
  return intersectFaceSets(
    model,
    unique.map((id) => [id]),
  );
}
