import { ShapeUtils, Vector2, Vector3 } from 'three';
import { remapFaceUvTransformToPlane } from './meshGeometry';
import { edgeKey, newellNormal, type Face, type Model } from './model';

const PLANAR_EPS = 1e-4;

interface PlaneMetrics {
  error: number;
  unit: Vector3;
  area: number;
}

function planeMetrics(pts: Vector3[]): PlaneMetrics {
  const n = newellNormal(pts);
  const len = n.length();
  if (len < 1e-9) return { error: Infinity, unit: new Vector3(0, 0, 1), area: 0 };
  const unit = n.clone().multiplyScalar(1 / len);
  const p0 = pts[0];
  let error = 0;
  for (let i = 1; i < pts.length; i++) {
    error = Math.max(error, Math.abs(pts[i].clone().sub(p0).dot(unit)));
  }
  return { error, unit, area: len / 2 };
}

function faceMetrics(model: Model, loops: readonly (readonly number[])[]): PlaneMetrics {
  const outer = loops[0] ?? [];
  if (outer.length === 0) return { error: Infinity, unit: new Vector3(0, 0, 1), area: 0 };
  const outerPts = outer.map((id) => model.position(id));
  const metrics = planeMetrics(outerPts);
  if (!Number.isFinite(metrics.error)) return metrics;
  const origin = outerPts[0];
  for (let k = 1; k < loops.length; k++) {
    for (const id of loops[k]) {
      const distance = Math.abs(model.position(id).clone().sub(origin).dot(metrics.unit));
      metrics.error = Math.max(metrics.error, distance);
    }
  }
  return metrics;
}

/** Largest distance from any face vertex to the average plane of its outer loop. */
export function facePlanarityError(model: Model, face: Pick<Face, 'loops'>): number {
  return faceMetrics(model, face.loops).error;
}

function sourceUvTransform(face: Face): number[] | null {
  const values = face.uvTransform;
  if (Array.isArray(values) && values.length >= 9) return values.slice(0, 9).map(Number);
  if (face.uvProjected === true) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  return null;
}

function pieceUvTransform(
  sourceUv: readonly number[] | null,
  parentNormal: Vector3,
  pieceNormal: Vector3,
  piecePoint: Vector3,
): number[] | null {
  if (!sourceUv) return null;
  return remapFaceUvTransformToPlane(sourceUv, parentNormal, pieceNormal, piecePoint) ?? [...sourceUv];
}

function addFaceLike(
  model: Model,
  face: Face,
  loops: number[][],
  uvTransform: number[] | null,
): number {
  return model.addFace(
    loops,
    face.smooth,
    face.smoothness,
    face.materialId,
    uvTransform,
    face.uvProjected === true,
    face.uvAuto === true,
  );
}

function collectEdgeCounts(model: Model): Map<string, number> {
  const counts = new Map<string, number>();
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const key = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }
  return counts;
}

/**
 * Split a bent face along an existing edge of another face (the hidden seam left by
 * copy-mode Push/Pull's internal partition). Only splits that keep both sides
 * positively wound and sum to the original area are used.
 */
function splitBentFace(
  model: Model,
  face: Face,
  loop: number[],
  edgeCounts: ReadonlyMap<string, number>,
  full: PlaneMetrics,
): number | null {
  const parentNormal = model.faceNormal(face);
  const sourceUv = sourceUvTransform(face);
  const n = loop.length;
  const pts = loop.map((id) => model.position(id));
  let best: { i: number; j: number; error: number; a: PlaneMetrics; b: PlaneMetrics } | null = null;
  const tol = 1e-6 * Math.max(1, full.area);
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue;
      if ((edgeCounts.get(edgeKey(loop[i], loop[j])) ?? 0) === 0) continue;
      const aPts = pts.slice(i, j + 1);
      const bPts = [...pts.slice(j), ...pts.slice(0, i + 1)];
      const a = planeMetrics(aPts);
      const b = planeMetrics(bPts);
      if (!Number.isFinite(a.error) || !Number.isFinite(b.error)) continue;
      const areaA = a.area * a.unit.dot(full.unit);
      const areaB = b.area * b.unit.dot(full.unit);
      if (areaA <= tol || areaB <= tol) continue;
      if (Math.abs(areaA + areaB - full.area) > tol) continue;
      const error = Math.max(a.error, b.error);
      if (!best || error < best.error) best = { i, j, error, a, b };
    }
  }
  if (!best) return null;
  const { i, j, a, b } = best;
  const loopA = loop.slice(i, j + 1);
  const loopB = [...loop.slice(j), ...loop.slice(0, i + 1)];
  const uvA = pieceUvTransform(sourceUv, parentNormal, a.unit, pts[i]);
  const uvB = pieceUvTransform(sourceUv, parentNormal, b.unit, pts[j]);
  face.loops = [loopA];
  if (uvA) face.uvTransform = uvA;
  return addFaceLike(model, face, [loopB], uvB);
}

/** Replace a still-bent face with flat triangles that keep its boundary and holes. */
function triangulateBentFace(
  model: Model,
  face: Face,
  loops: number[][],
  parentNormal: Vector3,
): void {
  const sourceUv = sourceUvTransform(face);
  const frame = model.faceFrame(face);
  const toContour = (ids: readonly number[]): Vector2[] =>
    ids.map((id) => {
      const p = model.position(id).sub(frame.origin);
      return new Vector2(p.dot(frame.u), p.dot(frame.v));
    });
  const contour = toContour(loops[0] ?? []);
  const holes = loops.slice(1).map(toContour);
  let indices: number[][];
  try {
    indices = ShapeUtils.triangulateShape(contour, holes);
  } catch {
    return;
  }
  const flatIds = loops.flat();
  const triangles: { ids: number[]; normal: Vector3 }[] = [];
  for (const [ia, ib, ic] of indices) {
    const a = flatIds[ia];
    const b = flatIds[ib];
    const c = flatIds[ic];
    if (a === undefined || b === undefined || c === undefined) continue;
    const pa = model.position(a);
    const pb = model.position(b);
    const pc = model.position(c);
    const n = newellNormal([pa, pb, pc]);
    const flip = n.dot(parentNormal) < 0;
    if (flip) n.negate();
    triangles.push({
      ids: flip ? [a, c, b] : [a, b, c],
      normal: n.normalize(),
    });
  }
  if (triangles.length < 2) return;
  const first = triangles[0];
  face.loops = [first.ids];
  const firstUv = pieceUvTransform(
    sourceUv,
    parentNormal,
    first.normal,
    model.position(first.ids[0]),
  );
  if (firstUv) face.uvTransform = firstUv;
  for (let i = 1; i < triangles.length; i++) {
    const tri = triangles[i];
    const uv = pieceUvTransform(sourceUv, parentNormal, tri.normal, model.position(tri.ids[0]));
    addFaceLike(model, face, [tri.ids], uv);
  }
}

/**
 * Keep faces flat after Move, Rotate or Scale changes shared vertices. Copy-mode
 * Push/Pull leaves a hidden seam inside merged walls, so split there first; any
 * remaining bent face (for example a twisted quad after rotating a ring) becomes
 * flat triangles. Faces with holes become flat triangles that keep the holes.
 */
export function repairBentFaces(model: Model, vertexIds: readonly number[]): void {
  const moved = new Set(vertexIds);
  if (moved.size === 0) return;
  const queue: number[] = [];
  for (const face of model.faces.values()) {
    // A face with no moved vertex cannot bend. If every vertex moved, all three
    // transforms are affine, so the face still lies on one plane.
    let touched = false;
    let untouched = false;
    for (const loop of face.loops) {
      for (const id of loop) {
        if (moved.has(id)) touched = true;
        else untouched = true;
      }
    }
    if (touched && untouched) queue.push(face.id);
  }
  let edgeCounts: Map<string, number> | null = null;
  while (queue.length > 0) {
    const id = queue.pop()!;
    const face = model.faces.get(id);
    if (!face || face.loops.length === 0) continue;
    const loops = face.loops;
    if (loops.length === 1 && loops[0].length < 4) continue;
    const full = faceMetrics(model, loops);
    if (!Number.isFinite(full.error) || full.error <= PLANAR_EPS) continue;
    if (edgeCounts === null) edgeCounts = collectEdgeCounts(model);
    if (loops.length === 1) {
      const added = splitBentFace(model, face, loops[0], edgeCounts, full);
      if (added !== null) {
        queue.push(face.id, added);
        continue;
      }
    }
    triangulateBentFace(model, face, loops, full.unit);
  }
}
