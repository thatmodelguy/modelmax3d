import { Matrix4, Quaternion, Vector3 } from 'three';
import { repairBentFaces } from './faceRepair';
import { remapFaceUvTransform } from './meshGeometry';
import { edgeKey, type Face, type Model } from './model';

/** Faces and edges selected for a transform. */
export interface TransformSelection {
  faces: readonly number[];
  edges: readonly (readonly [number, number])[];
}

export interface SelectionBounds {
  min: Vector3;
  max: Vector3;
  center: Vector3;
  size: Vector3;
}

export type AxisName = 'x' | 'y' | 'z';
export type RotateAxis = AxisName | 'auto';
export type ScaleAxes = Readonly<Record<AxisName, boolean>>;
export type ScaleFactors = Readonly<Record<AxisName, number>>;
export type PivotMode = 'selection' | 'origin' | 'point';

/** Vertex ids used by the selected faces and edges, without repeats. */
export function selectionVertexIds(model: Model, selection: TransformSelection): number[] {
  const ids = new Set<number>();
  for (const faceId of selection.faces) {
    const face = model.faces.get(faceId);
    if (!face) continue;
    for (const loop of face.loops) {
      for (const id of loop) if (model.vertices.has(id)) ids.add(id);
    }
  }
  for (const [a, b] of selection.edges) {
    if (model.vertices.has(a)) ids.add(a);
    if (model.vertices.has(b)) ids.add(b);
  }
  return [...ids];
}

/** Bounding box of the selected vertices, or null when nothing is selected. */
export function selectionBounds(model: Model, selection: TransformSelection): SelectionBounds | null {
  const ids = selectionVertexIds(model, selection);
  if (ids.length === 0) return null;
  const min = new Vector3(Infinity, Infinity, Infinity);
  const max = new Vector3(-Infinity, -Infinity, -Infinity);
  for (const id of ids) {
    const p = model.position(id);
    min.min(p);
    max.max(p);
  }
  const center = min.clone().add(max).multiplyScalar(0.5);
  return { min, max, center, size: max.clone().sub(min) };
}

/** World point to rotate or scale around, or null when it is not ready. */
export function resolvePivot(
  model: Model,
  selection: TransformSelection,
  mode: PivotMode,
  point: Vector3 | null,
): Vector3 | null {
  if (mode === 'origin') return new Vector3();
  if (mode === 'point') return point ? point.clone() : null;
  return selectionBounds(model, selection)?.center ?? null;
}

function finiteVector(v: Vector3): boolean {
  return Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
}

export function axisVector(axis: AxisName): Vector3 {
  if (axis === 'x') return new Vector3(1, 0, 0);
  if (axis === 'y') return new Vector3(0, 1, 0);
  return new Vector3(0, 0, 1);
}

/** Transform around a pivot in local space. */
export function aroundMatrix(pivot: Vector3, linear: Matrix4): Matrix4 {
  return new Matrix4()
    .makeTranslation(pivot.x, pivot.y, pivot.z)
    .multiply(linear)
    .multiply(new Matrix4().makeTranslation(-pivot.x, -pivot.y, -pivot.z));
}

/** Move every selected vertex by offset. Returns false when nothing moved. */
export function translateSelection(model: Model, selection: TransformSelection, offset: Vector3): boolean {
  const ids = selectionVertexIds(model, selection);
  if (ids.length === 0 || !finiteVector(offset) || offset.lengthSq() < 1e-12) return false;
  for (const id of ids) {
    const v = model.vertices.get(id)!;
    v.x += offset.x;
    v.y += offset.y;
    v.z += offset.z;
  }
  repairBentFaces(model, ids);
  return true;
}

export interface CopiedSelection {
  faces: number[];
  edges: [number, number][];
}

/**
 * Duplicate selected faces and edges, moved by offset, and leave the originals
 * in place. Returns the new face and edge ids, or null when nothing was copied.
 */
export function copySelectionTranslated(
  model: Model,
  selection: TransformSelection,
  offset: Vector3,
): CopiedSelection | null {
  if (!finiteVector(offset) || offset.lengthSq() < 1e-12) return null;
  const faces = selection.faces
    .map((id) => model.faces.get(id))
    .filter((face): face is Face => !!face);
  const selectedEdges = selection.edges.filter(
    ([a, b]) => model.vertices.has(a) && model.vertices.has(b),
  );
  if (faces.length === 0 && selectedEdges.length === 0) return null;

  const vertices = new Map<number, number>();
  const copyVertex = (oldId: number): number => {
    const existing = vertices.get(oldId);
    if (existing !== undefined) return existing;
    const v = model.vertices.get(oldId);
    const id = model.addVertex({
      x: (v ? v.x : 0) + offset.x,
      y: (v ? v.y : 0) + offset.y,
      z: (v ? v.z : 0) + offset.z,
    });
    vertices.set(oldId, id);
    return id;
  };

  const transform = new Matrix4().makeTranslation(offset.x, offset.y, offset.z);
  const newFaces: number[] = [];
  const copiedFaceEdges = new Set<string>();
  for (const face of faces) {
    const loops = face.loops.map((loop) => loop.map(copyVertex));
    const newId = model.addFace(loops, face.smooth, face.smoothness, face.materialId);
    const target = model.faces.get(newId)!;
    if (face.uvProjected) target.uvProjected = true;
    if (face.uvTransform) {
      const remapped = remapFaceUvTransform(
        face.uvTransform,
        model.faceNormal(face),
        transform,
        model.faceNormal(target),
      );
      if (remapped) {
        target.uvTransform = remapped;
        if (face.uvAuto === true) target.uvAuto = true;
      }
    }
    newFaces.push(newId);
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        copiedFaceEdges.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
      }
    }
  }

  const newEdges: [number, number][] = [];
  const seen = new Set<string>();
  for (const [a, b] of selectedEdges) {
    const key = edgeKey(a, b);
    if (seen.has(key)) continue;
    seen.add(key);
    const first = copyVertex(a);
    const second = copyVertex(b);
    if (!copiedFaceEdges.has(key)) model.addLooseEdge(first, second);
    newEdges.push(first < second ? [first, second] : [second, first]);
  }
  return { faces: newFaces, edges: newEdges };
}

/** Rotate every selected vertex around an axis through origin by angleRad (right-hand rule). */
export function rotateSelection(
  model: Model,
  selection: TransformSelection,
  origin: Vector3,
  axis: Vector3,
  angleRad: number,
): boolean {
  const ids = selectionVertexIds(model, selection);
  if (
    ids.length === 0 ||
    !finiteVector(origin) ||
    !finiteVector(axis) ||
    !Number.isFinite(angleRad) ||
    Math.abs(angleRad) < 1e-9
  ) {
    return false;
  }
  const len = axis.length();
  if (!Number.isFinite(len) || len < 1e-9) return false;
  const q = new Quaternion().setFromAxisAngle(axis.clone().multiplyScalar(1 / len), angleRad);
  for (const id of ids) {
    const v = model.vertices.get(id)!;
    const p = new Vector3(v.x, v.y, v.z).sub(origin).applyQuaternion(q).add(origin);
    v.x = p.x;
    v.y = p.y;
    v.z = p.z;
  }
  repairBentFaces(model, ids);
  return true;
}

/** Scale every selected vertex around origin by factor on the chosen axes. */
export function scaleSelection(
  model: Model,
  selection: TransformSelection,
  origin: Vector3,
  factor: number,
  axes: ScaleAxes = { x: true, y: true, z: true },
): boolean {
  if (!Number.isFinite(factor) || !(factor > 0) || Math.abs(factor - 1) < 1e-9) return false;
  return scaleSelectionByFactors(model, selection, origin, {
    x: axes.x ? factor : 1,
    y: axes.y ? factor : 1,
    z: axes.z ? factor : 1,
  });
}

/** Scale every selected vertex around origin by a separate factor on each axis. */
export function scaleSelectionByFactors(
  model: Model,
  selection: TransformSelection,
  origin: Vector3,
  factors: ScaleFactors,
): boolean {
  const ids = selectionVertexIds(model, selection);
  if (ids.length === 0 || !finiteVector(origin)) return false;
  if (!Number.isFinite(factors.x) || !Number.isFinite(factors.y) || !Number.isFinite(factors.z)) {
    return false;
  }
  if (!(factors.x > 0) || !(factors.y > 0) || !(factors.z > 0)) return false;
  const fx = Math.abs(factors.x - 1) < 1e-9 ? 1 : factors.x;
  const fy = Math.abs(factors.y - 1) < 1e-9 ? 1 : factors.y;
  const fz = Math.abs(factors.z - 1) < 1e-9 ? 1 : factors.z;
  if (fx === 1 && fy === 1 && fz === 1) return false;
  let changed = false;
  for (const id of ids) {
    const v = model.vertices.get(id)!;
    const x = v.x;
    const y = v.y;
    const z = v.z;
    if (fx !== 1) v.x = origin.x + (x - origin.x) * fx;
    if (fy !== 1) v.y = origin.y + (y - origin.y) * fy;
    if (fz !== 1) v.z = origin.z + (z - origin.z) * fz;
    if (v.x !== x || v.y !== y || v.z !== z) changed = true;
  }
  if (changed) repairBentFaces(model, ids);
  return changed;
}

/** Parse an angle in degrees, such as "45", "-30" or "45deg". Null when invalid. */
export function parseAngleDegrees(input: string): number | null {
  let s = input.trim().toLowerCase().replace(/\u00b0/g, '').replace(/deg(?:rees?)?/g, '').trim();
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(s)) return null;
  const value = Number(s);
  if (!Number.isFinite(value)) return null;
  return value;
}

/** Parse a signed scale factor, such as "2", "-1x" or "-100%". Zero is invalid. */
export function parseScaleFactor(input: string): number | null {
  let s = input.trim().toLowerCase();
  if (!s) return null;
  let percent = false;
  if (s.endsWith('%')) {
    percent = true;
    s = s.slice(0, -1);
  } else if (s.endsWith('x')) {
    s = s.slice(0, -1);
  }
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(s)) return null;
  let value = Number(s);
  if (!Number.isFinite(value)) return null;
  if (percent) value /= 100;
  return value !== 0 ? value : null;
}

/** Parse separate X, Y and Z scale factors, such as "2, 1, 0.5". */
export function parseScaleFactors(input: string): ScaleFactors | null {
  const tokens = input.trim().split(/[\s,;]+/).filter(Boolean);
  if (tokens.length !== 3) return null;
  const values = tokens.map(parseScaleFactor);
  if (values.some((v) => v === null)) return null;
  const [x, y, z] = values as number[];
  return { x, y, z };
}
