import { Vector3 } from 'three';
import { arrange, pointInLoops, pointInPoly, signedArea, type Pt, type Seg } from './arrange2d';
import { ModelIndex, pointOnFace } from './indexing';
import {
  coplanarSameFacing,
  loopsArea2D,
  loopsToSegs,
  makeVertexFor,
  regionsInside,
  sampleRegion2D,
  toPt,
} from './merge';
import {
  Face,
  Model,
  PlaneFrame,
  collapseDuplicates,
  distPointToSegment2D,
  edgeKey,
  faceUsesEdge,
  frameFromNormal,
  newellNormal,
  to2D,
  to3D,
} from './model';
import { addLooseEdge, drawSegmentsOnFace, vertexNearOrAdd } from './ops';
import { insertTJunctions } from './tjunction';

export interface OffsetSelection {
  faces: readonly number[];
  edges: readonly (readonly [number, number])[];
}

export interface OffsetTarget {
  readonly frame: PlaneFrame;
  /** Signed offset distance at a world point. Positive follows the tool's inward/left rule. */
  signedDistanceAt(point: Vector3): number;
  /** Apply the signed offset to a model. */
  apply(model: Model, distance: number): boolean;
}

export type OffsetPreparation = { target: OffsetTarget } | { error: string };

function finitePoint(p: Pt): boolean {
  return Number.isFinite(p.x) && Number.isFinite(p.y);
}

function cleanLoop(points: Pt[]): Pt[] {
  const out: Pt[] = [];
  for (const p of points) {
    const last = out[out.length - 1];
    if (!last || Math.hypot(p.x - last.x, p.y - last.y) > 1e-9) out.push({ x: p.x, y: p.y });
  }
  while (out.length > 1) {
    const first = out[0];
    const last = out[out.length - 1];
    if (Math.hypot(first.x - last.x, first.y - last.y) > 1e-9) break;
    out.pop();
  }
  return out;
}

function distToLoop(p: Pt, loop: Pt[]): number {
  let best = Infinity;
  for (let i = 0; i < loop.length; i++) {
    best = Math.min(best, distPointToSegment2D(p, loop[i], loop[(i + 1) % loop.length]));
  }
  return best;
}

function closestOnSegment(p: Pt, a: Pt, b: Pt): { point: Pt; dist: number } {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return { point: { x: a.x, y: a.y }, dist: Math.hypot(p.x - a.x, p.y - a.y) };
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  const point = { x: a.x + dx * t, y: a.y + dy * t };
  return { point, dist: Math.hypot(p.x - point.x, p.y - point.y) };
}

function cross(a: Pt, b: Pt, c: Pt): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function pointOnSegment(p: Pt, a: Pt, b: Pt): boolean {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return Math.hypot(p.x - a.x, p.y - a.y) < 1e-7;
  const t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  if (t < -1e-7 || t > 1 + 1e-7) return false;
  const px = a.x + dx * t;
  const py = a.y + dy * t;
  return Math.hypot(p.x - px, p.y - py) < 1e-7;
}

function segmentsIntersect(a: Pt, b: Pt, c: Pt, d: Pt): boolean {
  const o1 = cross(a, b, c);
  const o2 = cross(a, b, d);
  const o3 = cross(c, d, a);
  const o4 = cross(c, d, b);
  const tol = 1e-7;
  const straddle = (x: number, y: number): boolean =>
    (x > tol && y < -tol) || (x < -tol && y > tol);
  if (straddle(o1, o2) && straddle(o3, o4)) return true;
  if (Math.abs(o1) <= tol && pointOnSegment(c, a, b)) return true;
  if (Math.abs(o2) <= tol && pointOnSegment(d, a, b)) return true;
  if (Math.abs(o3) <= tol && pointOnSegment(a, c, d)) return true;
  if (Math.abs(o4) <= tol && pointOnSegment(b, c, d)) return true;
  return false;
}

function isSimpleLoop(loop: Pt[]): boolean {
  if (loop.length < 3) return false;
  for (const p of loop) if (!finitePoint(p)) return false;
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i];
    const b = loop[(i + 1) % loop.length];
    if (Math.hypot(b.x - a.x, b.y - a.y) < 1e-9) return false;
    for (let j = i + 1; j < loop.length; j++) {
      if (j === i || (j + 1) % loop.length === i || (i + 1) % loop.length === j) continue;
      const c = loop[j];
      const d = loop[(j + 1) % loop.length];
      if (segmentsIntersect(a, b, c, d)) return false;
    }
  }
  return true;
}

function loopsCross(a: Pt[], b: Pt[]): boolean {
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      const b0 = b[j];
      const b1 = b[(j + 1) % b.length];
      if (segmentsIntersect(a0, a1, b0, b1)) return true;
    }
  }
  return false;
}

/**
 * Offset a closed polygon. Positive distance moves toward the polygon interior
 * (shrinks it); negative distance moves outward. Returns null when the result
 * would be degenerate or self-intersecting.
 */
export function offsetClosedLoop2D(rawPoints: Pt[], distance: number): Pt[] | null {
  if (!Number.isFinite(distance) || Math.abs(distance) < 1e-9) return null;
  const points = cleanLoop(rawPoints);
  if (points.length < 3 || !isSimpleLoop(points)) return null;
  const origArea = signedArea(points);
  if (Math.abs(origArea) < 1e-8) return null;
  const orient = origArea > 0 ? 1 : -1;
  const n = points.length;

  const inward: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const a = points[i];
    const b = points[(i + 1) % n];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-9) return null;
    // Left normal for CCW is inward; flip it for CW loops.
    inward.push({ x: (orient * -dy) / len, y: (orient * dx) / len });
  }

  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const n1 = inward[(i - 1 + n) % n];
    const n2 = inward[i];
    const denom = 1 + n1.x * n2.x + n1.y * n2.y;
    if (denom < 1e-4) return null;
    const scale = distance / denom;
    const p = { x: points[i].x + (n1.x + n2.x) * scale, y: points[i].y + (n1.y + n2.y) * scale };
    if (!finitePoint(p)) return null;
    out.push(p);
  }

  if (!isSimpleLoop(out)) return null;
  const newArea = signedArea(out);
  if (newArea * origArea <= 0) return null;
  if (distance > 0) {
    if (Math.abs(newArea) >= Math.abs(origArea) - 1e-9) return null;
    for (const p of out) {
      if (!pointInPoly(p, points) && distToLoop(p, points) > 1e-6) return null;
    }
  } else {
    if (Math.abs(newArea) <= Math.abs(origArea) + 1e-9) return null;
    for (const p of points) {
      if (!pointInPoly(p, out) && distToLoop(p, out) > 1e-6) return null;
    }
  }
  return out;
}

/**
 * Offset an open polyline. Positive distance moves to the left of the chain
 * direction; negative distance moves to the right.
 */
export function offsetOpenChain2D(points: Pt[], distance: number): Pt[] | null {
  if (!Number.isFinite(distance) || Math.abs(distance) < 1e-9) return null;
  if (points.length < 2) return null;
  for (const p of points) if (!finitePoint(p)) return null;
  const n = points.length;
  const normals: Pt[] = [];
  for (let i = 0; i + 1 < n; i++) {
    const a = points[i];
    const b = points[i + 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-9) return null;
    normals.push({ x: -dy / len, y: dx / len });
  }

  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    let p: Pt;
    if (i === 0) {
      p = { x: points[i].x + normals[0].x * distance, y: points[i].y + normals[0].y * distance };
    } else if (i === n - 1) {
      const last = normals[n - 2];
      p = { x: points[i].x + last.x * distance, y: points[i].y + last.y * distance };
    } else {
      const n1 = normals[i - 1];
      const n2 = normals[i];
      const denom = 1 + n1.x * n2.x + n1.y * n2.y;
      if (denom < 1e-4) return null;
      const scale = distance / denom;
      p = { x: points[i].x + (n1.x + n2.x) * scale, y: points[i].y + (n1.y + n2.y) * scale };
    }
    if (!finitePoint(p)) return null;
    out.push(p);
  }

  for (let i = 0; i < out.length - 1; i++) {
    for (let j = i + 2; j < out.length - 1; j++) {
      if (segmentsIntersect(out[i], out[i + 1], out[j], out[j + 1])) return null;
    }
  }
  return out;
}

function projectToFrame(frame: PlaneFrame, p: Vector3): Pt {
  const d = p.clone().sub(frame.origin).dot(frame.normal);
  const q = p.clone().addScaledVector(frame.normal, -d);
  const v = to2D(frame, q);
  return { x: v.x, y: v.y };
}

interface FaceStyle {
  smooth: boolean;
  smoothness: number;
  materialId: string | null;
  uvTransform: number[] | null;
  uvProjected: boolean;
  uvAuto: boolean;
}

function styleOf(face: Face): FaceStyle {
  return {
    smooth: face.smooth,
    smoothness: face.smoothness,
    materialId: face.materialId,
    uvTransform: face.uvTransform ? [...face.uvTransform] : null,
    uvProjected: face.uvProjected === true,
    uvAuto: face.uvAuto === true,
  };
}

interface CoplanarSibling {
  face: Face;
  loops2D: Pt[][];
  bbox: [number, number, number, number];
}

function loopsBox(loops: Pt[][]): [number, number, number, number] {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const loop of loops) {
    for (const p of loop) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
  }
  return [minX, minY, maxX, maxY];
}

function boxesOverlap(a: [number, number, number, number], b: [number, number, number, number]): boolean {
  return a[0] <= b[2] + 1e-4 && a[2] >= b[0] - 1e-4 && a[1] <= b[3] + 1e-4 && a[3] >= b[1] - 1e-4;
}

/** True when a coplanar face has positive-area overlap with the ring outside `outer2`. */
function overlapsRing(loops2D: Pt[][], off2: Pt[], outer2: Pt[]): boolean {
  if (loopsArea2D(loops2D) < 1e-5) return false;
  const res = arrange(loops2D, loopsToSegs([off2, outer2]));
  return (
    regionsInside(
      res.regions,
      (s) => pointInLoops(s, loops2D) && pointInPoly(s, off2) && !pointInPoly(s, outer2),
    ).length > 0
  );
}

/**
 * Outward offset where the ring overlaps coplanar faces. Split the plane into
 * regions so the ring never lies on top of another face: ring cells take the
 * offset face's properties, and the overlapping faces are rebuilt from the rest
 * of their area (a piece outside the neighbour becomes its own face).
 */
function trimAroundOutwardRing(
  m: Model,
  frame: PlaneFrame,
  targetFace: Face,
  targetId: number,
  outer2: Pt[],
  holes2: Pt[][],
  off2: Pt[],
  siblings: CoplanarSibling[],
): boolean {
  let box = loopsBox([outer2, off2]);
  for (const s of siblings) {
    box = [
      Math.min(box[0], s.bbox[0]),
      Math.min(box[1], s.bbox[1]),
      Math.max(box[2], s.bbox[2]),
      Math.max(box[3], s.bbox[3]),
    ];
  }
  const margin = Math.max(1, 0.05 * Math.max(box[2] - box[0], box[3] - box[1]));
  const big: Pt[] = [
    { x: box[0] - margin, y: box[1] - margin },
    { x: box[2] + margin, y: box[1] - margin },
    { x: box[2] + margin, y: box[3] + margin },
    { x: box[0] - margin, y: box[3] + margin },
  ];
  const extras: Seg[] = loopsToSegs([big, outer2, ...holes2, off2]);
  for (const s of siblings) extras.push(...loopsToSegs(s.loops2D));
  const res = arrange([big], extras);

  const siblingData = siblings.map((s) => ({
    id: s.face.id,
    loops2D: s.loops2D,
    area: loopsArea2D(s.loops2D),
  }));
  const pieces: Array<{ loops: Pt[][]; owner: number }> = [];
  for (const region of res.regions) {
    const loops = [region.outer, ...region.holes];
    if (loopsArea2D(loops) < 1e-5) continue;
    const s = sampleRegion2D(region.outer, region.holes);
    if (!s) continue;
    const inHole = holes2.some((h) => pointInPoly(s, h));
    // The offset face itself stays as it is.
    if (pointInPoly(s, outer2) && !inHole) continue;
    // Ring cells take the offset face's properties. Holes stay open.
    if (!inHole && pointInPoly(s, off2)) {
      pieces.push({ loops, owner: targetId });
      continue;
    }
    let owner = -1;
    let bestArea = Infinity;
    for (const data of siblingData) {
      if (data.area < bestArea && pointInLoops(s, data.loops2D)) {
        owner = data.id;
        bestArea = data.area;
      }
    }
    if (owner >= 0) pieces.push({ loops, owner });
  }
  if (pieces.length === 0) return false;

  const styles = new Map<number, FaceStyle>();
  styles.set(targetId, styleOf(targetFace));
  for (const s of siblings) styles.set(s.face.id, styleOf(s.face));

  const before = new Set(m.vertices.keys());
  const vertexFor = makeVertexFor(m, frame);
  const built: Array<{ loops: number[][]; owner: number }> = [];
  for (const piece of pieces) {
    const loops = piece.loops.map((poly) => collapseDuplicates(poly.map(vertexFor)));
    if (loops[0].length < 3) continue;
    built.push({
      loops: [loops[0], ...loops.slice(1).filter((l) => l.length >= 3)],
      owner: piece.owner,
    });
  }
  if (built.length === 0) return false;

  for (const s of siblings) m.removeFace(s.face.id);
  let added = 0;
  for (const item of built) {
    const st = styles.get(item.owner);
    if (!st) continue;
    const id = m.addFace(
      item.loops,
      st.smooth,
      st.smoothness,
      st.materialId,
      st.uvTransform ? [...st.uvTransform] : null,
      st.uvProjected,
      st.uvAuto,
    );
    if (m.faces.has(id)) added++;
  }
  const created = [...m.vertices.keys()].filter((id) => !before.has(id));
  if (created.length > 0) insertTJunctions(m, created);
  m.prune();
  return added > 0;
}

function makeFaceTarget(model: Model, faceId: number): OffsetTarget | null {
  const face = model.faces.get(faceId);
  if (!face || face.loops.length === 0) return null;
  const frame = model.faceFrame(face);
  const outer2 = cleanLoop(
    face.loops[0].map((id) => {
      const v = to2D(frame, model.position(id));
      return { x: v.x, y: v.y };
    }),
  );
  if (outer2.length < 3 || !isSimpleLoop(outer2)) return null;
  const holes2 = face.loops.slice(1).map((loop) =>
    cleanLoop(
      loop.map((id) => {
        const v = to2D(frame, model.position(id));
        return { x: v.x, y: v.y };
      }),
    ),
  );

  return {
    frame,
    signedDistanceAt(point: Vector3): number {
      const p2 = projectToFrame(frame, point);
      const dist = distToLoop(p2, outer2);
      if (dist < 1e-5) return 0;
      return pointInPoly(p2, outer2) ? dist : -dist;
    },
    apply(m: Model, distance: number): boolean {
      if (!Number.isFinite(distance) || Math.abs(distance) < 1e-5) return false;
      const targetFace = m.faces.get(faceId);
      if (!targetFace) return false;
      const off2 = offsetClosedLoop2D(outer2, distance);
      if (!off2) return false;
      const off3 = off2.map((p) => to3D(frame, p.x, p.y));

      if (distance > 0) {
        if (!off2.every((p) => pointInLoops(p, [outer2, ...holes2]))) return false;
        for (const hole of holes2) if (loopsCross(off2, hole)) return false;
        const lines: Array<[Vector3, Vector3]> = off3.map((p, i) => [
          p,
          off3[(i + 1) % off3.length],
        ]);
        return drawSegmentsOnFace(m, faceId, lines).changed;
      }

      const loop = targetFace.loops[0];
      if (!loop || loop.length < 3) return false;

      // Coplanar, same-facing faces that overlap the new ring must be trimmed so
      // that no face lies on top of another face.
      const offBox = loopsBox([off2]);
      const siblings: CoplanarSibling[] = [];
      for (const g of m.faces.values()) {
        if (g.id === faceId) continue;
        if (!coplanarSameFacing(m, targetFace, g)) continue;
        const loops2D = g.loops.map((l) => cleanLoop(l.map((id) => toPt(frame, m.position(id)))));
        if (!loops2D.some((l) => l.length >= 3)) continue;
        const gBox = loopsBox(loops2D);
        if (!boxesOverlap(gBox, offBox)) continue;
        if (!overlapsRing(loops2D, off2, outer2)) continue;
        siblings.push({ face: g, loops2D, bbox: gBox });
      }
      if (siblings.length > 0) {
        return trimAroundOutwardRing(m, frame, targetFace, faceId, outer2, holes2, off2, siblings);
      }

      const outerIds = off3.map((p) => vertexNearOrAdd(m, p));
      if (new Set(outerIds).size < 3) return false;
      // Keep the original face and its edges fixed. Add a coplanar ring
      // outside it so neighbouring faces keep their corners.
      const ringId = m.addFace(
        [outerIds, [...loop].reverse()],
        targetFace.smooth,
        targetFace.smoothness,
        targetFace.materialId,
        targetFace.uvTransform ?? null,
        targetFace.uvProjected === true,
        targetFace.uvAuto === true,
      );
      return m.faces.has(ringId);
    },
  };
}

function prepareFaceTarget(model: Model, faceId: number): OffsetPreparation {
  const target = makeFaceTarget(model, faceId);
  if (!target) return { error: 'The selected face cannot be offset.' };
  return { target };
}

function prepareEdgeTarget(
  model: Model,
  index: ModelIndex,
  selection: OffsetSelection,
): OffsetPreparation {
  const unique: [number, number][] = [];
  const seen = new Set<string>();
  for (const [a, b] of selection.edges) {
    if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) continue;
    const key = edgeKey(a, b);
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push([a, b]);
  }
  if (unique.length < 2) return { error: 'Select two or more connected edges first.' };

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
  for (const list of adj.values()) {
    if (list.length > 2) return { error: 'Select connected edges that form one line or loop.' };
  }

  const first = unique[0][0];
  const visited = new Set<number>([first]);
  const stack = [first];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    for (const nb of adj.get(cur) ?? []) {
      if (!visited.has(nb)) {
        visited.add(nb);
        stack.push(nb);
      }
    }
  }
  if (visited.size !== adj.size) return { error: 'Select two or more connected edges first.' };

  const endpoints: number[] = [];
  for (const [v, list] of adj) {
    if (list.length === 1) endpoints.push(v);
    else if (list.length !== 2) return { error: 'Select connected edges that form one line or loop.' };
  }
  const closed = endpoints.length === 0;
  if (!closed && endpoints.length !== 2) {
    return { error: 'Select connected edges that form one line or loop.' };
  }

  const start = closed ? first : endpoints[0];
  const order: number[] = [start];
  let prev = -1;
  let cur = start;
  for (let guard = 0; guard <= unique.length; guard++) {
    const nbrs = adj.get(cur) ?? [];
    const next = nbrs.find((v) => v !== prev);
    if (next === undefined) break;
    if (next === start) {
      if (closed) break;
      return { error: 'Select connected edges that form one line or loop.' };
    }
    order.push(next);
    prev = cur;
    cur = next;
    if (!closed && (adj.get(cur)?.length ?? 0) === 1) break;
  }
  const expected = closed ? unique.length : unique.length + 1;
  if (order.length !== expected || new Set(order).size !== order.length) {
    return { error: 'Select connected edges that form one line or loop.' };
  }

  const pts3 = order.map((id) => model.position(id));
  const faceIds = new Set<number>();
  for (const [a, b] of unique) {
    const rec = index.edges.get(edgeKey(a, b));
    if (rec) for (const fid of rec.faces) faceIds.add(fid);
  }

  const candidates: Array<{ faceId: number; frame: PlaneFrame; area: number; usesAll: boolean; exact: boolean }> = [];
  for (const fid of faceIds) {
    const fi = index.faces.get(fid);
    if (!fi) continue;
    if (!pts3.every((p) => Math.abs(p.clone().sub(fi.frame.origin).dot(fi.frame.normal)) < 1e-3)) {
      continue;
    }
    const usesAll = unique.every(([a, b]) => faceUsesEdge(fi.face, a, b));
    let exact = false;
    if (closed) {
      const outer = fi.face.loops[0];
      if (outer && outer.length === unique.length) {
        const loopKeys = new Set<string>();
        for (let i = 0; i < outer.length; i++) {
          loopKeys.add(edgeKey(outer[i], outer[(i + 1) % outer.length]));
        }
        exact = loopKeys.size === seen.size && [...seen].every((k) => loopKeys.has(k));
      }
    }
    candidates.push({ faceId: fid, frame: fi.frame, area: fi.area, usesAll, exact });
  }

  const exact = candidates.find((c) => c.exact);
  if (exact) return prepareFaceTarget(model, exact.faceId);

  candidates.sort((a, b) => Number(b.usesAll) - Number(a.usesAll) || b.area - a.area);
  const chosen = candidates[0] ?? null;

  let frame: PlaneFrame;
  let drawFaceId: number | null = null;
  if (chosen) {
    frame = chosen.frame;
    drawFaceId = chosen.faceId;
  } else {
    let normal: Vector3 | null = null;
    if (closed) {
      const n = newellNormal(pts3);
      if (n.lengthSq() > 1e-12) {
        n.normalize();
        if (pts3.every((p) => Math.abs(p.clone().sub(pts3[0]).dot(n)) < 1e-3)) normal = n;
      }
    } else {
      const dir0 = pts3[1].clone().sub(pts3[0]);
      for (let i = 1; i + 1 < pts3.length; i++) {
        const dir = pts3[i + 1].clone().sub(pts3[i]);
        const n = new Vector3().crossVectors(dir0, dir);
        if (n.lengthSq() < 1e-10) continue;
        n.normalize();
        if (pts3.every((p) => Math.abs(p.clone().sub(pts3[0]).dot(n)) < 1e-3)) {
          normal = n;
          break;
        }
      }
    }
    if (!normal) {
      if (pts3.every((p) => Math.abs(p.z - pts3[0].z) < 1e-4)) normal = new Vector3(0, 0, 1);
      else return { error: 'Offset needs connected edges in one plane.' };
    }
    frame = frameFromNormal(pts3[0], normal);
  }

  const pts2: Pt[] = pts3.map((p) => {
    const v = to2D(frame, p);
    return { x: v.x, y: v.y };
  });
  const orderedIds = [...order];
  const isClosed = closed;
  const targetFrame = frame;
  const targetFaceId = drawFaceId;

  return {
    target: {
      frame: targetFrame,
      signedDistanceAt(point: Vector3): number {
        const p2 = projectToFrame(targetFrame, point);
        if (isClosed) {
          const dist = distToLoop(p2, pts2);
          if (dist < 1e-5) return 0;
          return pointInPoly(p2, pts2) ? dist : -dist;
        }
        let bestDist = Infinity;
        let bestIdx = 0;
        let closest: Pt = pts2[0];
        for (let i = 0; i + 1 < pts2.length; i++) {
          const c = closestOnSegment(p2, pts2[i], pts2[i + 1]);
          if (c.dist < bestDist) {
            bestDist = c.dist;
            bestIdx = i;
            closest = c.point;
          }
        }
        if (bestDist < 1e-5) return 0;
        const a = pts2[bestIdx];
        const b = pts2[bestIdx + 1];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const len = Math.hypot(dx, dy) || 1;
        const side = ((p2.x - closest.x) * -dy + (p2.y - closest.y) * dx) / len;
        return side >= 0 ? bestDist : -bestDist;
      },
      apply(m: Model, distance: number): boolean {
        if (!Number.isFinite(distance) || Math.abs(distance) < 1e-5) return false;
        const off2 = isClosed
          ? offsetClosedLoop2D(pts2, distance)
          : offsetOpenChain2D(pts2, distance);
        if (!off2 || off2.length !== pts2.length) return false;
        const off3 = off2.map((p) => to3D(targetFrame, p.x, p.y));

        if (targetFaceId !== null && m.faces.has(targetFaceId)) {
          const fi = new ModelIndex(m).faces.get(targetFaceId);
          if (fi && off3.every((p) => pointOnFace(fi, p, 1e-2))) {
            const lines: Array<[Vector3, Vector3]> = [];
            for (let i = 0; i + 1 < off3.length; i++) lines.push([off3[i], off3[i + 1]]);
            if (isClosed) {
              lines.push([off3[off3.length - 1], off3[0]]);
            } else {
              const origStart = m.position(orderedIds[0]);
              const origEnd = m.position(orderedIds[orderedIds.length - 1]);
              lines.push([origStart, off3[0]]);
              lines.push([off3[off3.length - 1], origEnd]);
            }
            return drawSegmentsOnFace(m, targetFaceId, lines).changed;
          }
        }

        const newIds = off3.map((p) => vertexNearOrAdd(m, p));
        let changed = false;
        const addEdge = (a: number, b: number): void => {
          if (a !== b && addLooseEdge(m, a, b)) changed = true;
        };
        for (let i = 0; i + 1 < newIds.length; i++) addEdge(newIds[i], newIds[i + 1]);
        if (isClosed) {
          addEdge(newIds[newIds.length - 1], newIds[0]);
        } else {
          addEdge(orderedIds[0], newIds[0]);
          addEdge(newIds[newIds.length - 1], orderedIds[orderedIds.length - 1]);
        }
        return changed;
      },
    },
  };
}

/** Prepare an offset target from the current selection. */
export function prepareOffset(
  model: Model,
  index: ModelIndex,
  selection: OffsetSelection,
): OffsetPreparation {
  if (selection.faces.length > 0) {
    if (selection.faces.length > 1) {
      return { error: 'Select one face or connected edges first.' };
    }
    return prepareFaceTarget(model, selection.faces[0]);
  }
  if (selection.edges.length > 0) return prepareEdgeTarget(model, index, selection);
  return { error: 'Select one face or two or more connected edges first.' };
}

