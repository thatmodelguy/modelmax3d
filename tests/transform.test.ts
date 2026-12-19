import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { Model } from '../src/core/model';
import { addBox, addLooseEdge } from '../src/core/ops';
import {
  axisVector,
  parseAngleDegrees,
  parseScaleFactor,
  parseScaleFactors,
  resolvePivot,
  rotateSelection,
  scaleSelection,
  scaleSelectionByFactors,
  selectionBounds,
  selectionVertexIds,
  translateSelection,
  type TransformSelection,
} from '../src/core/transform';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function faceIdByNormal(model: Model, normal: Vector3): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(normal) > 0.99) return f.id;
  }
  throw new Error('face not found');
}

function hasVertex(model: Model, x: number, y: number, z: number): boolean {
  return [...model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4);
}

const allFaces = (model: Model): TransformSelection => ({
  faces: [...model.faces.keys()],
  edges: [],
});

describe('selection transforms', () => {
  it('collects vertices from faces (with holes) and edges without repeats', () => {
    const m = new Model();
    const outer = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)].map((p) => m.addVertex(p));
    const hole = [V(8, 8, 0), V(8, 16, 0), V(16, 16, 0), V(16, 8, 0)].map((p) => m.addVertex(p));
    const face = m.addFace([outer, hole]);
    m.prune();

    const ids = selectionVertexIds(m, { faces: [face], edges: [[outer[0], outer[1]]] });
    expect(ids).toHaveLength(8);

    const bounds = selectionBounds(m, { faces: [face], edges: [] })!;
    expect(bounds.center.toArray()).toEqual([12, 12, 0]);
    expect(bounds.size.toArray()).toEqual([24, 24, 0]);
  });

  it('moves only the selected vertices and stretches shared faces', () => {
    const m = makeBox();
    const top = faceIdByNormal(m, V(0, 0, 1));
    expect(translateSelection(m, { faces: [top], edges: [] }, V(0, 0, 12))).toBe(true);
    expect(hasVertex(m, 0, 0, 60)).toBe(true);
    expect(hasVertex(m, 24, 36, 60)).toBe(true);
    expect(hasVertex(m, 0, 0, 0)).toBe(true);
    // Side faces still use the moved top vertices, so the box is 60 high.
    expect(selectionBounds(m, allFaces(m))!.size.toArray()).toEqual([24, 36, 60]);
  });

  it('moves a loose edge without moving faces', () => {
    const m = new Model();
    const square = [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)].map((p) => m.addVertex(p));
    m.addFace([square]);
    const a = m.addVertex(V(20, 0, 0));
    const b = m.addVertex(V(30, 0, 0));
    addLooseEdge(m, a, b);
    m.prune();

    expect(translateSelection(m, { faces: [], edges: [[a, b]] }, V(0, 5, 0))).toBe(true);
    expect(hasVertex(m, 20, 5, 0)).toBe(true);
    expect(hasVertex(m, 30, 5, 0)).toBe(true);
    expect(hasVertex(m, 0, 0, 0)).toBe(true);
    expect(hasVertex(m, 10, 10, 0)).toBe(true);
  });

  it('rotates a selected face around an axis through its center', () => {
    const m = new Model();
    const ids = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)].map((p) => m.addVertex(p));
    const face = m.addFace([ids]);
    m.prune();

    expect(rotateSelection(m, { faces: [face], edges: [] }, V(12, 12, 0), V(0, 0, 1), Math.PI / 2)).toBe(true);
    expect(hasVertex(m, 24, 0, 0)).toBe(true);
    expect(hasVertex(m, 24, 24, 0)).toBe(true);
    expect(hasVertex(m, 0, 24, 0)).toBe(true);
    expect(hasVertex(m, 0, 0, 0)).toBe(true);
    expect(m.faceNormal(m.faces.get(face)!).dot(V(0, 0, 1))).toBeCloseTo(1, 6);
  });

  it('scales a solid along chosen axes without changing the other axes', () => {
    const m = makeBox();
    expect(scaleSelection(m, allFaces(m), V(0, 0, 0), 2, { x: true, y: false, z: false })).toBe(true);
    expect(hasVertex(m, 48, 36, 48)).toBe(true);
    expect(hasVertex(m, 48, 0, 0)).toBe(true);
    expect(hasVertex(m, 0, 36, 48)).toBe(true);
    expect(hasVertex(m, 24, 36, 48)).toBe(false);
  });

  it('scales a selected face along two axes around its center', () => {
    const m = makeBox();
    const top = faceIdByNormal(m, V(0, 0, 1));
    const sel = { faces: [top], edges: [] };
    expect(scaleSelection(m, sel, selectionBounds(m, sel)!.center, 2, { x: true, y: true, z: false })).toBe(true);
    expect(hasVertex(m, -12, -18, 48)).toBe(true);
    expect(hasVertex(m, 36, 54, 48)).toBe(true);
    expect(hasVertex(m, 24, 36, 0)).toBe(true);
  });

  it('scales each axis by its own factor', () => {
    const m = makeBox();
    expect(scaleSelectionByFactors(m, allFaces(m), V(0, 0, 0), { x: 2, y: 0.5, z: 1 })).toBe(true);
    expect(hasVertex(m, 48, 18, 48)).toBe(true);
    expect(hasVertex(m, 0, 0, 0)).toBe(true);
    expect(hasVertex(m, 24, 36, 48)).toBe(false);
  });

  it('scales a whole solid uniformly around its center', () => {
    const m = makeBox();
    const bounds = selectionBounds(m, allFaces(m))!;
    expect(bounds.center.toArray()).toEqual([12, 18, 24]);
    expect(scaleSelection(m, allFaces(m), bounds.center, 2)).toBe(true);
    expect(hasVertex(m, -12, -18, -24)).toBe(true);
    expect(hasVertex(m, 36, 54, 72)).toBe(true);
    expect(selectionBounds(m, allFaces(m))!.size.toArray()).toEqual([48, 72, 96]);
  });

  it('resolves the selection center, world origin and picked pivot point', () => {
    const m = makeBox();
    const sel = allFaces(m);
    expect(resolvePivot(m, sel, 'selection', null)!.toArray()).toEqual([12, 18, 24]);
    expect(resolvePivot(m, sel, 'origin', V(5, 6, 7))!.toArray()).toEqual([0, 0, 0]);
    expect(resolvePivot(m, sel, 'point', V(3, 4, 5))!.toArray()).toEqual([3, 4, 5]);
    expect(resolvePivot(m, { faces: [], edges: [] }, 'selection', null)).toBeNull();
    expect(resolvePivot(m, sel, 'point', null)).toBeNull();
  });

  it('rotates a selected edge around its midpoint', () => {
    const m = makeBox();
    const find = (x: number, y: number, z: number): number => {
      for (const v of m.vertices.values()) if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
      throw new Error('vertex not found');
    };
    const a = find(0, 0, 48);
    const b = find(24, 0, 48);
    const sel = { faces: [], edges: [[a, b]] as [number, number][] };
    expect(selectionBounds(m, sel)!.center.toArray()).toEqual([12, 0, 48]);
    expect(rotateSelection(m, sel, V(12, 0, 48), V(0, 0, 1), Math.PI / 2)).toBe(true);
    expect(hasVertex(m, 12, -12, 48)).toBe(true);
    expect(hasVertex(m, 12, 12, 48)).toBe(true);
  });

  it('transforms a mixed face and edge selection and ignores stale ids', () => {
    const m = makeBox();
    const top = faceIdByNormal(m, V(0, 0, 1));
    const a = m.addVertex(V(100, 0, 0));
    const b = m.addVertex(V(124, 0, 0));
    addLooseEdge(m, a, b);
    m.prune();
    const sel = {
      faces: [top, 9999],
      edges: [[a, b], [9998, 9997]] as [number, number][],
    };
    expect(selectionVertexIds(m, sel)).toHaveLength(6);
    const bounds = selectionBounds(m, sel)!;
    expect(bounds.min.toArray()).toEqual([0, 0, 0]);
    expect(bounds.max.toArray()).toEqual([124, 36, 48]);
    expect(scaleSelection(m, sel, V(0, 0, 0), 2)).toBe(true);
    expect(hasVertex(m, 48, 72, 96)).toBe(true);
    expect(hasVertex(m, 200, 0, 0)).toBe(true);
    expect(hasVertex(m, 248, 0, 0)).toBe(true);
    expect(hasVertex(m, 24, 36, 0)).toBe(true);
  });

  it('scales an edge-only selection along one axis around its midpoint', () => {
    const m = makeBox();
    const find = (x: number, y: number, z: number): number => {
      for (const v of m.vertices.values()) if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
      throw new Error('vertex not found');
    };
    const a = find(0, 0, 48);
    const b = find(24, 0, 48);
    const sel = { faces: [], edges: [[a, b]] as [number, number][] };
    expect(selectionBounds(m, sel)!.center.toArray()).toEqual([12, 0, 48]);
    expect(scaleSelection(m, sel, V(12, 0, 48), 2, { x: true, y: false, z: false })).toBe(true);
    expect(hasVertex(m, -12, 0, 48)).toBe(true);
    expect(hasVertex(m, 36, 0, 48)).toBe(true);
    expect(hasVertex(m, 24, 0, 48)).toBe(false);
  });

  it('leaves coordinates on disabled scale axes exactly unchanged', () => {
    const m = new Model();
    const a = m.addVertex(V(0.1, 0.2, 0.3));
    const b = m.addVertex(V(0.7, 0.8, 0.9));
    addLooseEdge(m, a, b);
    m.prune();
    const sel = { faces: [], edges: [[a, b]] as [number, number][] };
    expect(scaleSelection(m, sel, V(0.3, 0.7, 0.11), 2, { x: true, y: false, z: false })).toBe(true);
    const va = m.vertices.get(a)!;
    const vb = m.vertices.get(b)!;
    expect(va.x).toBeCloseTo(0.3 + (0.1 - 0.3) * 2, 12);
    expect(va.y).toBe(0.2);
    expect(va.z).toBe(0.3);
    expect(vb.y).toBe(0.8);
    expect(vb.z).toBe(0.9);

    const m2 = new Model();
    const c = m2.addVertex(V(0.1, 0.2, 0.3));
    const d = m2.addVertex(V(0.7, 0.8, 0.9));
    addLooseEdge(m2, c, d);
    m2.prune();
    const sel2 = { faces: [], edges: [[c, d]] as [number, number][] };
    expect(scaleSelectionByFactors(m2, sel2, V(0.3, 0.7, 0.11), { x: 2, y: 1, z: 1 })).toBe(true);
    expect(m2.vertices.get(c)!.y).toBe(0.2);
    expect(m2.vertices.get(c)!.z).toBe(0.3);
  });

  it('returns false when the selection has no size along the chosen axes', () => {
    const m = makeBox();
    const top = faceIdByNormal(m, V(0, 0, 1));
    const sel = { faces: [top], edges: [] };
    const before = m.serialize();
    const center = selectionBounds(m, sel)!.center;
    expect(scaleSelection(m, sel, center, 2, { x: false, y: false, z: true })).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('does nothing when the selection is empty, invalid or the transform has no effect', () => {
    const m = makeBox();
    const before = m.serialize();
    const empty = { faces: [], edges: [] };
    expect(selectionBounds(m, empty)).toBeNull();
    expect(selectionBounds(m, { faces: [9999], edges: [[9998, 9997]] })).toBeNull();
    expect(translateSelection(m, empty, V(1, 0, 0))).toBe(false);
    expect(rotateSelection(m, empty, V(0, 0, 0), V(0, 0, 1), 1)).toBe(false);
    expect(scaleSelection(m, empty, V(0, 0, 0), 2)).toBe(false);
    expect(translateSelection(m, allFaces(m), V(0, 0, 0))).toBe(false);
    expect(translateSelection(m, allFaces(m), V(NaN, 0, 0))).toBe(false);
    expect(rotateSelection(m, allFaces(m), V(0, 0, 0), V(0, 0, 1), Infinity)).toBe(false);
    expect(rotateSelection(m, allFaces(m), V(0, 0, 0), V(NaN, 0, 1), 1)).toBe(false);
    expect(scaleSelection(m, allFaces(m), V(0, 0, 0), 1)).toBe(false);
    expect(scaleSelection(m, allFaces(m), V(0, 0, 0), Infinity)).toBe(false);
    expect(scaleSelection(m, allFaces(m), V(0, 0, 0), 2, { x: false, y: false, z: false })).toBe(false);
    expect(scaleSelectionByFactors(m, allFaces(m), V(0, 0, 0), { x: 1, y: 1, z: 1 })).toBe(false);
    expect(scaleSelectionByFactors(m, allFaces(m), V(0, 0, 0), { x: 0, y: 1, z: 1 })).toBe(false);
    expect(scaleSelectionByFactors(m, allFaces(m), V(0, 0, 0), { x: 2, y: NaN, z: 1 })).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('returns axis vectors and parses angle and scale text', () => {
    expect(axisVector('x').toArray()).toEqual([1, 0, 0]);
    expect(axisVector('y').toArray()).toEqual([0, 1, 0]);
    expect(axisVector('z').toArray()).toEqual([0, 0, 1]);

    expect(parseAngleDegrees('45')).toBe(45);
    expect(parseAngleDegrees('-30')).toBe(-30);
    expect(parseAngleDegrees('12.5°')).toBe(12.5);
    expect(parseAngleDegrees('45 deg')).toBe(45);
    expect(parseAngleDegrees('abc')).toBeNull();
    expect(parseAngleDegrees('')).toBeNull();

    expect(parseScaleFactor('2')).toBe(2);
    expect(parseScaleFactor(' 1.5x ')).toBe(1.5);
    expect(parseScaleFactor('150%')).toBe(1.5);
    expect(parseScaleFactor('0')).toBeNull();
    expect(parseScaleFactor('-2')).toBe(-2);
    expect(parseScaleFactor('-100%')).toBe(-1);
    expect(parseScaleFactor('2 1')).toBeNull();
    expect(parseScaleFactor('big')).toBeNull();

    expect(parseScaleFactors('2, 1, 0.5')).toEqual({ x: 2, y: 1, z: 0.5 });
    expect(parseScaleFactors(' 200%, 100% , 50% ')).toEqual({ x: 2, y: 1, z: 0.5 });
    expect(parseScaleFactors('2 1 0.5x')).toEqual({ x: 2, y: 1, z: 0.5 });
    expect(parseScaleFactors('2')).toBeNull();
    expect(parseScaleFactors('2, 1')).toBeNull();
    expect(parseScaleFactors('2, 0, 1')).toBeNull();
    expect(parseScaleFactors('2, -1, 1')).toEqual({ x: 2, y: -1, z: 1 });
    expect(parseScaleFactors('-1, -1, -1')).toEqual({ x: -1, y: -1, z: -1 });
    expect(parseScaleFactors('a, b, c')).toBeNull();
  });
});
