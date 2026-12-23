import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { addArcEdges } from '../src/core/arc';
import { eraseGeometry } from '../src/core/erase';
import { projectToScreen, rayFromClient, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model, edgeKey, type Face, type LooseEdge } from '../src/core/model';
import { intersectFaces } from '../src/core/intersect';
import { addBox, addLooseEdge, drawLineOnFace } from '../src/core/ops';
import { copySelectionTranslated } from '../src/core/transform';
import { EraserTool } from '../src/tools/eraser';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function makeAdjacentBoxes(): Model {
  const m = makeBox();
  copySelectionTranslated(m, { faces: [...m.faces.keys()], edges: [] }, V(24, 0, 0));
  m.prune();
  return m;
}

/** Two 24-unit boxes that touch at x=24 and share the four corner vertices there. */
function makeWeldedAdjacentBoxes(): Model {
  const m = new Model();
  const q0 = m.addVertex(V(0, 0, 0));
  const q1 = m.addVertex(V(0, 24, 0));
  const q2 = m.addVertex(V(0, 24, 24));
  const q3 = m.addVertex(V(0, 0, 24));
  const p0 = m.addVertex(V(24, 0, 0));
  const p1 = m.addVertex(V(24, 24, 0));
  const p2 = m.addVertex(V(24, 24, 24));
  const p3 = m.addVertex(V(24, 0, 24));
  const r0 = m.addVertex(V(48, 0, 0));
  const r1 = m.addVertex(V(48, 24, 0));
  const r2 = m.addVertex(V(48, 24, 24));
  const r3 = m.addVertex(V(48, 0, 24));
  for (const loop of [
    [q0, q3, q2, q1],
    [q0, q1, p1, p0],
    [q3, p3, p2, q2],
    [q0, p0, p3, q3],
    [q1, q2, p2, p1],
    [p0, p1, p2, p3],
    [p0, p3, p2, p1],
    [r0, r1, r2, r3],
    [p0, p1, r1, r0],
    [p3, r3, r2, p2],
    [p0, r0, r3, p3],
    [p1, p2, r2, r1],
  ]) {
    m.addFace([loop]);
  }
  m.prune();
  return m;
}

function makeOverlappingBoxes(heightB: number): Model {
  const m = new Model();
  const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
  const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, heightB);
  m.prune();
  expect(intersectFaces(m, [...a, ...b])).toBe(true);
  return m;
}

const nearCoord = (a: number, b: number) => Math.abs(a - b) < 1e-6;
type EdgeTest = (pa: Vector3, pb: Vector3) => boolean;

function flatSeam(z: number, test: (pa: Vector3, pb: Vector3) => boolean): EdgeTest {
  return (pa, pb) => nearCoord(pa.z, z) && nearCoord(pb.z, z) && test(pa, pb);
}

const bottomSeamTests: EdgeTest[] = [
  flatSeam(0, (pa, pb) => nearCoord(pa.x, 10) && nearCoord(pb.x, 10) &&
    nearCoord(Math.min(pa.y, pb.y), 5) && nearCoord(Math.max(pa.y, pb.y), 15)),
  flatSeam(0, (pa, pb) => nearCoord(pa.y, 5) && nearCoord(pb.y, 5) &&
    nearCoord(Math.min(pa.x, pb.x), 10) && nearCoord(Math.max(pa.x, pb.x), 20)),
  flatSeam(0, (pa, pb) => nearCoord(pa.y, 15) && nearCoord(pb.y, 15) &&
    nearCoord(Math.min(pa.x, pb.x), 10) && nearCoord(Math.max(pa.x, pb.x), 20)),
  flatSeam(0, (pa, pb) => nearCoord(pa.x, 20) && nearCoord(pb.x, 20) &&
    nearCoord(Math.min(pa.y, pb.y), 5) && nearCoord(Math.max(pa.y, pb.y), 15)),
];

const sameHeightTopSeams: EdgeTest[] = [
  flatSeam(10, (pa, pb) => nearCoord(pa.x, 10) && nearCoord(pb.x, 10) &&
    nearCoord(Math.min(pa.y, pb.y), 5) && nearCoord(Math.max(pa.y, pb.y), 15)),
  flatSeam(10, (pa, pb) => nearCoord(pa.x, 20) && nearCoord(pb.x, 20) &&
    nearCoord(Math.min(pa.y, pb.y), 5) && nearCoord(Math.max(pa.y, pb.y), 15)),
  flatSeam(10, (pa, pb) => nearCoord(pa.y, 5) && nearCoord(pb.y, 5) &&
    nearCoord(Math.min(pa.x, pb.x), 10) && nearCoord(Math.max(pa.x, pb.x), 20)),
  flatSeam(10, (pa, pb) => nearCoord(pa.y, 15) && nearCoord(pb.y, 15) &&
    nearCoord(Math.min(pa.x, pb.x), 10) && nearCoord(Math.max(pa.x, pb.x), 20)),
];

const differentHeightTopSeams: EdgeTest[] = [
  flatSeam(10, (pa, pb) => nearCoord(pa.x, 10) && nearCoord(pb.x, 10) &&
    nearCoord(Math.min(pa.y, pb.y), 5) && nearCoord(Math.max(pa.y, pb.y), 15)),
  flatSeam(10, (pa, pb) => nearCoord(pa.y, 5) && nearCoord(pb.y, 5) &&
    nearCoord(Math.min(pa.x, pb.x), 10) && nearCoord(Math.max(pa.x, pb.x), 20)),
  flatSeam(10, (pa, pb) => nearCoord(pa.y, 15) && nearCoord(pb.y, 15) &&
    nearCoord(Math.min(pa.x, pb.x), 10) && nearCoord(Math.max(pa.x, pb.x), 20)),
];

const sideSeamTests: EdgeTest[] = [
  (pa, pb) => nearCoord(pa.x, 20) && nearCoord(pb.x, 20) && nearCoord(pa.y, 5) && nearCoord(pb.y, 5) &&
    nearCoord(Math.min(pa.z, pb.z), 0) && nearCoord(Math.max(pa.z, pb.z), 10),
  (pa, pb) => nearCoord(pa.x, 20) && nearCoord(pb.x, 20) && nearCoord(pa.y, 15) && nearCoord(pb.y, 15) &&
    nearCoord(Math.min(pa.z, pb.z), 0) && nearCoord(Math.max(pa.z, pb.z), 10),
];

function eraseEdgesIfPresent(model: Model, tests: EdgeTest[]): void {
  for (const test of tests) {
    const edge = new ModelIndex(model).edgeList.find((e) => test(model.position(e.a), model.position(e.b)));
    if (edge) eraseGeometry(model, { edges: [[edge.a, edge.b]] });
  }
}

function addRect(m: Model, ids: number[]): number {
  return m.addFace([ids]);
}

function needsEdge(model: Model, a: number, b: number): boolean {
  const key = edgeKey(a, b);
  return model.looseEdges.some(([x, y]) => edgeKey(x, y) === key)
    || [...model.faces.values()].some((f) =>
      f.loops.some((loop) =>
        loop.some((x, i) => edgeKey(x, loop[(i + 1) % loop.length]) === key),
      ),
    );
}

function hasVertex(model: Model, x: number, y: number, z: number): boolean {
  return [...model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4);
}

function faceArea(model: Model, id: number): number {
  return new ModelIndex(model).faces.get(id)!.area;
}

function topFaceId(model: Model): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(V(0, 0, 1)) > 0.99) return f.id;
  }
  throw new Error('top face not found');
}

describe('erase geometry', () => {
  it('removes loose edges and prunes unused vertices', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(12, 0, 0));
    const c = m.addVertex(V(12, 12, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, b, c);
    m.prune();

    eraseGeometry(m, { edges: [[a, b]] });

    expect(m.looseEdges).toHaveLength(1);
    expect(needsEdge(m, b, c)).toBe(true);
    expect(hasVertex(m, 0, 0, 0)).toBe(false);
    expect(m.vertices.size).toBe(2);
  });

  it('removes a clicked face and its now-unused vertices', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    const d = m.addVertex(V(0, 24, 0));
    const id = addRect(m, [a, b, c, d]);
    m.prune();

    eraseGeometry(m, { faces: [id] });

    expect(m.faces.size).toBe(0);
    expect(m.looseEdges).toHaveLength(0);
    expect(m.vertices.size).toBe(0);
  });

  it('removes only the clicked face of a box', () => {
    const m = makeBox();
    const top = topFaceId(m);

    eraseGeometry(m, { faces: [top] });

    expect(m.faces.size).toBe(5);
    expect(m.faces.has(top)).toBe(false);
    expect(m.looseEdges).toHaveLength(0);
    expect(m.vertices.size).toBe(8);
  });

  it('keeps the faces when a hard corner edge is erased', () => {
    const m = makeBox();
    const before = m.serialize();
    const top = m.faces.get(topFaceId(m))!;
    const loop = top.loops[0];
    const a = loop[0];
    const b = loop[1];

    eraseGeometry(m, { edges: [[a, b]] });

    expect(m.serialize()).toBe(before);
    expect(m.faces.size).toBe(6);
    expect(m.looseEdges).toHaveLength(0);
    expect(m.vertices.size).toBe(8);
  });

  it('erases a line drawn down the middle of a box face and merges the face back', () => {
    const m = makeBox();
    const front = [...m.faces.values()].find((f) => m.faceNormal(f).y < -0.99)!;
    expect(drawLineOnFace(m, front.id, V(12, 0, 48), V(12, 0, 0)).changed).toBe(true);
    expect(m.faces.size).toBe(7);
    const line = [...m.faces.values()]
      .filter((f) => m.faceNormal(f).y < -0.99)
      .flatMap((f) => f.loops)
      .flatMap((loop) => loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]))
      .find(([a, b]) => {
        const pa = m.position(a);
        const pb = m.position(b);
        return nearCoord(pa.x, 12) && nearCoord(pb.x, 12) && !nearCoord(pa.z, pb.z);
      })!;
    expect(line).toBeDefined();

    eraseGeometry(m, { edges: [line] });

    expect(m.faces.size).toBe(6);
    expect(m.looseEdges).toHaveLength(0);
    const fronts = [...m.faces.values()].filter((f) => m.faceNormal(f).y < -0.99);
    expect(fronts).toHaveLength(1);
    expect(faceArea(m, fronts[0].id)).toBeCloseTo(24 * 48, 4);
    const seamLeft = new ModelIndex(m).edgeList.some((e) => {
      const pa = m.position(e.a);
      const pb = m.position(e.b);
      return nearCoord(pa.x, 12) && nearCoord(pb.x, 12) && nearCoord(pa.y, 0) && nearCoord(pb.y, 0) &&
        !nearCoord(pa.z, pb.z);
    });
    expect(seamLeft).toBe(false);
  });

  it('erases the seam between two touching copied boxes without erasing faces', () => {
    const seamEdgesOf = (m: Model) =>
      new ModelIndex(m).edgeList.filter((e) =>
        nearCoord(m.position(e.a).x, 24) && nearCoord(m.position(e.b).x, 24),
      );
    expect(seamEdgesOf(makeAdjacentBoxes())).toHaveLength(8);
    for (let i = 0; i < 8; i++) {
      const m = makeAdjacentBoxes();
      const seam = seamEdgesOf(m)[i];

      eraseGeometry(m, { edges: [[seam.a, seam.b]] });

      expect(m.faces.size).toBe(6);
      expect(m.looseEdges).toHaveLength(0);
      expect(m.vertices.size).toBe(8);
      const normals = [...m.faces.values()].map((f) => m.faceNormal(f));
      expect(normals.filter((n) => n.z > 0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.z < -0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.x > 0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.x < -0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.y > 0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.y < -0.99)).toHaveLength(1);
      const [top, bottom, front, back] = [
        normals.findIndex((n) => n.z > 0.99),
        normals.findIndex((n) => n.z < -0.99),
        normals.findIndex((n) => n.y < -0.99),
        normals.findIndex((n) => n.y > 0.99),
      ];
      const faces = [...m.faces.values()];
      expect(faceArea(m, faces[top].id)).toBeCloseTo(48 * 36, 4);
      expect(faceArea(m, faces[bottom].id)).toBeCloseTo(48 * 36, 4);
      expect(faceArea(m, faces[front].id)).toBeCloseTo(48 * 48, 4);
      expect(faceArea(m, faces[back].id)).toBeCloseTo(48 * 48, 4);
      expect(seamEdgesOf(m)).toHaveLength(0);
    }
  });

  it('erases the seam between two touching boxes that share vertices', () => {
    const seamEdgesOf = (m: Model) =>
      new ModelIndex(m).edgeList.filter((e) =>
        nearCoord(m.position(e.a).x, 24) && nearCoord(m.position(e.b).x, 24),
      );
    expect(seamEdgesOf(makeWeldedAdjacentBoxes())).toHaveLength(4);
    for (let i = 0; i < 4; i++) {
      const m = makeWeldedAdjacentBoxes();
      const seam = seamEdgesOf(m)[i];

      eraseGeometry(m, { edges: [[seam.a, seam.b]] });

      expect(m.faces.size).toBe(6);
      expect(m.looseEdges).toHaveLength(0);
      expect(m.vertices.size).toBe(12);
      expect(seamEdgesOf(m)).toHaveLength(0);
      const normals = [...m.faces.values()].map((f) => m.faceNormal(f));
      expect(normals.filter((n) => n.z > 0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.z < -0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.x > 0.99)).toHaveLength(1);
      expect(normals.filter((n) => n.x < -0.99)).toHaveLength(1);
      const top = [...m.faces.values()].find((f) => m.faceNormal(f).z > 0.99)!;
      expect(faceArea(m, top.id)).toBeCloseTo(48 * 24, 4);
    }
  });

  it('leaves a box intact when a drag picks all its top edges', () => {
    const m = makeBox();
    const before = m.serialize();
    const top = m.faces.get(topFaceId(m))!;
    const loop = top.loops[0];
    const edges: [number, number][] = loop.map((id, i) => [id, loop[(i + 1) % loop.length]]);

    eraseGeometry(m, { edges });

    expect(m.serialize()).toBe(before);
    expect(m.faces.size).toBe(6);
    expect(m.looseEdges).toHaveLength(0);
    expect(m.vertices.size).toBe(8);
  });

  it('merges two coplanar faces when their shared edge is erased', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    const d = m.addVertex(V(0, 24, 0));
    const e = m.addVertex(V(48, 0, 0));
    const f = m.addVertex(V(48, 24, 0));
    addRect(m, [a, b, c, d]);
    addRect(m, [b, e, f, c]);
    m.prune();

    eraseGeometry(m, { edges: [[b, c]] });

    expect(m.faces.size).toBe(1);
    expect(new ModelIndex(m).faces.get([...m.faces.keys()][0])!.area).toBeCloseTo(48 * 24, 4);
    expect(m.looseEdges).toHaveLength(0);
    expect(needsEdge(m, b, c)).toBe(false);
    expect(hasVertex(m, 24, 0, 0)).toBe(false);
    expect(hasVertex(m, 24, 24, 0)).toBe(false);
    expect(m.vertices.size).toBe(4);
  });

  it('merges coplanar face pairs when erasing an intersection edge', () => {
    const m = new Model();
    const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
    const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, 20);
    m.prune();
    expect(intersectFaces(m, [...a, ...b])).toBe(true);
    expect(m.faces.size).toBe(20);
    const facesAtY = (y: number, normalY: number) =>
      [...m.faces.values()].filter(
        (f) =>
          m.faceNormal(f).y * normalY > 0.99 &&
          f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).y - y) < 1e-6)),
      );

    const topEdge = new ModelIndex(m).edgeList.find((edge) => {
      if (edge.faces.length !== 4) return false;
      const pa = m.position(edge.a);
      const pb = m.position(edge.b);
      if (Math.abs(pa.z - 10) > 1e-6 || Math.abs(pb.z - 10) > 1e-6) return false;
      const normals = edge.faces.map((id) => m.faceNormal(m.faces.get(id)!));
      return normals.filter((n) => n.z > 0.99).length === 2;
    });
    expect(topEdge).toBeDefined();

    eraseGeometry(m, { edges: [[topEdge!.a, topEdge!.b]] });

    expect(m.faces.size).toBe(18);
    const tops = [...m.faces.values()].filter(
      (f) =>
        m.faceNormal(f).z > 0.99 &&
        f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).z - 10) < 1e-6)),
    );
    expect(tops).toHaveLength(1);
    expect(faceArea(m, tops[0].id)).toBeCloseTo(400, 4);
    const cutSide = facesAtY(5, -1);
    expect(cutSide).toHaveLength(1);
    expect(faceArea(m, cutSide[0].id)).toBeCloseTo(400, 4);

    for (const y of [5, 15]) {
      const edge = new ModelIndex(m).edgeList.find((candidate) => {
        const pa = m.position(candidate.a);
        const pb = m.position(candidate.b);
        return (
          Math.abs(pa.x - 20) < 1e-6 &&
          Math.abs(pb.x - 20) < 1e-6 &&
          Math.abs(pa.y - y) < 1e-6 &&
          Math.abs(pb.y - y) < 1e-6 &&
          Math.abs(Math.abs(pa.z - pb.z) - 10) < 1e-6
        );
      });
      expect(edge).toBeDefined();
      eraseGeometry(m, { edges: [[edge!.a, edge!.b]] });
    }
    const boxSide = [...m.faces.values()].filter(
      (f) =>
        m.faceNormal(f).x > 0.99 &&
        f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).x - 20) < 1e-6)),
    );
    expect(boxSide).toHaveLength(1);
    expect(faceArea(m, boxSide[0].id)).toBeCloseTo(200, 4);
    expect(facesAtY(5, -1)).toHaveLength(1);
    expect(facesAtY(15, 1)).toHaveLength(1);
  });

  it('keeps the merged front face when a side seam is erased before a top line', () => {
    const m = new Model();
    const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
    const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, 10);
    m.prune();
    expect(intersectFaces(m, [...a, ...b])).toBe(true);
    const near = (x: number, y: number) => Math.abs(x - y) < 1e-6;
    const findEdge = (test: (pa: Vector3, pb: Vector3) => boolean) => {
      const edge = new ModelIndex(m).edgeList.find((e) => test(m.position(e.a), m.position(e.b)));
      expect(edge).toBeDefined();
      return edge!;
    };
    const sideSeam = findEdge((pa, pb) =>
      near(pa.x, 20) && near(pb.x, 20) && near(pa.y, 5) && near(pb.y, 5) &&
      near(Math.min(pa.z, pb.z), 0) && near(Math.max(pa.z, pb.z), 10),
    );
    eraseGeometry(m, { edges: [[sideSeam.a, sideSeam.b]] });

    const topLine = findEdge((pa, pb) =>
      near(pa.y, 5) && near(pb.y, 5) && near(pa.z, 10) && near(pb.z, 10) &&
      near(Math.min(pa.x, pb.x), 10) && near(Math.max(pa.x, pb.x), 20),
    );
    eraseGeometry(m, { edges: [[topLine.a, topLine.b]] });

    const frontFaces = [...m.faces.values()].filter(
      (f) =>
        m.faceNormal(f).y < -0.99 &&
        f.loops.every((loop) => loop.every((id) => near(m.position(id).y, 5))),
    );
    expect(frontFaces).toHaveLength(1);
    expect(faceArea(m, frontFaces[0].id)).toBeCloseTo(200, 4);
    const frontXs = frontFaces[0].loops.flat().map((id) => m.position(id).x);
    expect(Math.min(...frontXs)).toBeCloseTo(10, 4);
    expect(Math.max(...frontXs)).toBeCloseTo(30, 4);

    const topAreas = [...m.faces.values()]
      .filter(
        (f) =>
          m.faceNormal(f).z > 0.99 &&
          f.loops.every((loop) => loop.every((id) => near(m.position(id).z, 10))),
      )
      .map((f) => faceArea(m, f.id))
      .sort((x, y) => x - y);
    expect(topAreas).toHaveLength(2);
    expect(topAreas[0]).toBeCloseTo(100, 4);
    expect(topAreas[1]).toBeCloseTo(400, 4);
  });

  it('erasing same-height top seams one at a time leaves no hidden loose edges', () => {
    const m = new Model();
    const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
    const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, 10);
    m.prune();
    expect(intersectFaces(m, [...a, ...b])).toBe(true);
    const near = (x: number, y: number) => Math.abs(x - y) < 1e-6;
    const eraseEdge = (test: (pa: Vector3, pb: Vector3) => boolean) => {
      const edge = new ModelIndex(m).edgeList.find((e) => test(m.position(e.a), m.position(e.b)));
      expect(edge).toBeDefined();
      eraseGeometry(m, { edges: [[edge!.a, edge!.b]] });
    };
    // Use the preview order: top x=10, top x=20, top y=5, top y=15.
    eraseEdge((pa, pb) =>
      near(pa.x, 10) && near(pb.x, 10) && near(pa.z, 10) && near(pb.z, 10) &&
      near(Math.min(pa.y, pb.y), 5) && near(Math.max(pa.y, pb.y), 15),
    );
    eraseEdge((pa, pb) =>
      near(pa.x, 20) && near(pb.x, 20) && near(pa.z, 10) && near(pb.z, 10) &&
      near(Math.min(pa.y, pb.y), 5) && near(Math.max(pa.y, pb.y), 15),
    );
    eraseEdge((pa, pb) =>
      near(pa.y, 5) && near(pb.y, 5) && near(pa.z, 10) && near(pb.z, 10) &&
      near(Math.min(pa.x, pb.x), 10) && near(Math.max(pa.x, pb.x), 20),
    );
    eraseEdge((pa, pb) =>
      near(pa.y, 15) && near(pb.y, 15) && near(pa.z, 10) && near(pb.z, 10) &&
      near(Math.min(pa.x, pb.x), 10) && near(Math.max(pa.x, pb.x), 20),
    );

    expect(m.looseEdges).toHaveLength(0);
    expect(m.faces.size).toBe(17);
    const facesInPlane = (
      normalTest: (n: Vector3) => boolean,
      axis: 0 | 1 | 2,
      value: number,
    ) =>
      [...m.faces.values()].filter((f) => {
        const n = m.faceNormal(f);
        return normalTest(n) && f.loops.every((loop) =>
          loop.every((id) => {
            const p = m.position(id);
            return near(axis === 0 ? p.x : axis === 1 ? p.y : p.z, value);
          }),
        );
      });
    const areaOf = (faces: Face[]) => faces.reduce((sum, f) => sum + faceArea(m, f.id), 0);

    const top = facesInPlane((n) => n.z > 0.99, 2, 10);
    expect(top).toHaveLength(1);
    expect(faceArea(m, top[0].id)).toBeCloseTo(500, 4);
    expect(areaOf(facesInPlane((n) => n.y < -0.99, 1, 5))).toBeCloseTo(200, 4);
    expect(areaOf(facesInPlane((n) => n.y > 0.99, 1, 15))).toBeCloseTo(200, 4);
    expect(areaOf(facesInPlane((n) => n.x > 0.99, 0, 20))).toBeCloseTo(200, 4);
  });

  it('erases bottom and side intersection lines without losing visible faces or leaving loose edges', () => {
    const near = nearCoord;
    for (const heightB of [20, 10]) {
      const sideSeams = heightB === 10 ? sideSeamTests : [...sideSeamTests, ...differentHeightTopSeams];
      for (const sideFirst of [false, true]) {
        const m = makeOverlappingBoxes(heightB);
        const seams = sideFirst ? [...sideSeams, ...bottomSeamTests] : [...bottomSeamTests, ...sideSeams];
        eraseEdgesIfPresent(m, seams);

        expect(m.looseEdges).toHaveLength(0);
        const planeArea = (axis: 0 | 1 | 2, sign: number, value: number) =>
          [...m.faces.values()]
            .filter((f) => {
              const n = m.faceNormal(f);
              const comp = axis === 0 ? n.x : axis === 1 ? n.y : n.z;
              if (comp * sign < 0.99) return false;
              return f.loops.every((loop) => loop.every((id) => {
                const p = m.position(id);
                return near(axis === 0 ? p.x : axis === 1 ? p.y : p.z, value);
              }));
            })
            .reduce((sum, f) => sum + faceArea(m, f.id), 0);
        const totalArea = [...m.faces.values()].reduce((sum, f) => sum + faceArea(m, f.id), 0);

        if (heightB === 10) {
          expect(m.faces.size).toBe(13);
          expect(totalArea).toBeCloseTo(2500, 4);
          expect(planeArea(2, 1, 10)).toBeCloseTo(600, 4);
          expect(planeArea(2, -1, 0)).toBeCloseTo(500, 4);
          expect(planeArea(0, 1, 20)).toBeCloseTo(200, 4);
          expect(planeArea(1, -1, 5)).toBeCloseTo(200, 4);
          expect(planeArea(1, 1, 15)).toBeCloseTo(200, 4);
          expect(planeArea(0, -1, 0)).toBeCloseTo(200, 4);
          expect(planeArea(1, -1, 0)).toBeCloseTo(200, 4);
          expect(planeArea(1, 1, 20)).toBeCloseTo(200, 4);
          expect(planeArea(0, 1, 30)).toBeCloseTo(100, 4);
        } else {
          expect(m.faces.size).toBe(11);
          expect(totalArea).toBeCloseTo(3100, 4);
          expect(planeArea(2, 1, 10)).toBeCloseTo(400, 4);
          expect(planeArea(2, 1, 20)).toBeCloseTo(200, 4);
          expect(planeArea(2, -1, 0)).toBeCloseTo(500, 4);
          expect(planeArea(0, 1, 20)).toBeCloseTo(200, 4);
          expect(planeArea(1, -1, 5)).toBeCloseTo(400, 4);
          expect(planeArea(1, 1, 15)).toBeCloseTo(400, 4);
          expect(planeArea(0, -1, 10)).toBeCloseTo(200, 4);
          expect(planeArea(0, -1, 0)).toBeCloseTo(200, 4);
          expect(planeArea(1, -1, 0)).toBeCloseTo(200, 4);
          expect(planeArea(1, 1, 20)).toBeCloseTo(200, 4);
          expect(planeArea(0, 1, 30)).toBeCloseTo(200, 4);
        }
      }
    }
  });

  it('erases bottom, top, and side seams in every group order without losing visible faces', () => {
    const permutations = <T,>(items: T[]): T[][] => {
      if (items.length <= 1) return [items];
      return items.flatMap((item, i) =>
        permutations([...items.slice(0, i), ...items.slice(i + 1)]).map((rest) => [item, ...rest]),
      );
    };
    const planeArea = (m: Model, axis: 0 | 1 | 2, sign: number, value: number) =>
      [...m.faces.values()]
        .filter((f) => {
          const n = m.faceNormal(f);
          const comp = axis === 0 ? n.x : axis === 1 ? n.y : n.z;
          if (comp * sign < 0.99) return false;
          return f.loops.every((loop) => loop.every((id) => {
            const p = m.position(id);
            return nearCoord(axis === 0 ? p.x : axis === 1 ? p.y : p.z, value);
          }));
        })
        .reduce((sum, f) => sum + faceArea(m, f.id), 0);

    for (const heightB of [20, 10]) {
      const groups: Record<string, EdgeTest[]> = {
        bottom: bottomSeamTests,
        top: heightB === 10 ? sameHeightTopSeams : differentHeightTopSeams,
        side: sideSeamTests,
      };
      for (const order of permutations(['bottom', 'top', 'side'])) {
        const m = makeOverlappingBoxes(heightB);
        for (const name of order) eraseEdgesIfPresent(m, groups[name]);

        expect(m.looseEdges).toHaveLength(0);
        const totalArea = [...m.faces.values()].reduce((sum, f) => sum + faceArea(m, f.id), 0);
        expect(planeArea(m, 2, -1, 0)).toBeCloseTo(500, 4);
        expect(planeArea(m, 0, 1, 20)).toBeCloseTo(200, 4);
        if (heightB === 10) {
          expect(m.faces.size).toBe(10);
          expect(totalArea).toBeCloseTo(2400, 4);
          expect(planeArea(m, 2, 1, 10)).toBeCloseTo(500, 4);
          expect(planeArea(m, 1, -1, 5)).toBeCloseTo(200, 4);
          expect(planeArea(m, 1, 1, 15)).toBeCloseTo(200, 4);
        } else {
          expect(m.faces.size).toBe(11);
          expect(totalArea).toBeCloseTo(3100, 4);
          expect(planeArea(m, 2, 1, 10)).toBeCloseTo(400, 4);
          expect(planeArea(m, 2, 1, 20)).toBeCloseTo(200, 4);
          expect(planeArea(m, 1, -1, 5)).toBeCloseTo(400, 4);
          expect(planeArea(m, 1, 1, 15)).toBeCloseTo(400, 4);
        }
      }
    }
  });

  it('merges every split surface when erasing a set of intersection lines together', () => {
    const m = new Model();
    const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
    const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, 20);
    m.prune();
    intersectFaces(m, [...a, ...b]);
    const topEdges = new ModelIndex(m).edgeList.filter((edge) => {
      if (edge.faces.length !== 4) return false;
      const pa = m.position(edge.a);
      const pb = m.position(edge.b);
      if (Math.abs(pa.z - 10) > 1e-6 || Math.abs(pb.z - 10) > 1e-6) return false;
      const normals = edge.faces.map((id) => m.faceNormal(m.faces.get(id)!));
      return normals.filter((n) => n.z > 0.99).length === 2;
    });
    expect(topEdges).toHaveLength(3);

    eraseGeometry(m, { edges: topEdges.map((edge) => [edge.a, edge.b]) });

    expect(m.faces.size).toBe(16);
    const facesInPlane = (test: (face: Face) => boolean) => [...m.faces.values()].filter(test);
    const tops = facesInPlane(
      (f) =>
        m.faceNormal(f).z > 0.99 &&
        f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).z - 10) < 1e-6)),
    );
    expect(tops).toHaveLength(1);
    expect(faceArea(m, tops[0].id)).toBeCloseTo(400, 4);
    for (const [y, ny] of [
      [5, -1],
      [15, 1],
    ] as const) {
      const sides = facesInPlane(
        (f) =>
          m.faceNormal(f).y * ny > 0.99 &&
          f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).y - y) < 1e-6)),
      );
      expect(sides).toHaveLength(1);
      expect(faceArea(m, sides[0].id)).toBeCloseTo(400, 4);
    }
    const leftSide = facesInPlane(
      (f) =>
        m.faceNormal(f).x < -0.99 &&
        f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).x - 10) < 1e-6)),
    );
    expect(leftSide).toHaveLength(1);
    expect(faceArea(m, leftSide[0].id)).toBeCloseTo(200, 4);
  });

  it('merges three side pieces when erasing both side intersection lines together', () => {
    const m = new Model();
    const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
    const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, 20);
    m.prune();
    intersectFaces(m, [...a, ...b]);
    const sideEdges = new ModelIndex(m).edgeList.filter((edge) => {
      const pa = m.position(edge.a);
      const pb = m.position(edge.b);
      if (Math.abs(pa.x - 20) > 1e-6 || Math.abs(pb.x - 20) > 1e-6) return false;
      if (Math.abs(pa.y - pb.y) > 1e-6) return false;
      if (Math.abs(pa.z - pb.z) < 9) return false;
      const lo = Math.min(pa.z, pb.z);
      const hi = Math.max(pa.z, pb.z);
      return Math.abs(lo) < 1e-6 && Math.abs(hi - 10) < 1e-6 && (Math.abs(pa.y - 5) < 1e-6 || Math.abs(pa.y - 15) < 1e-6);
    });
    expect(sideEdges).toHaveLength(2);

    eraseGeometry(m, { edges: sideEdges.map((edge) => [edge.a, edge.b]) });

    expect(m.faces.size).toBe(16);
    const boxSide = [...m.faces.values()].filter(
      (f) =>
        m.faceNormal(f).x > 0.99 &&
        f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).x - 20) < 1e-6)),
    );
    expect(boxSide).toHaveLength(1);
    expect(faceArea(m, boxSide[0].id)).toBeCloseTo(200, 4);
    for (const [y, ny] of [
      [5, -1],
      [15, 1],
    ] as const) {
      const sides = [...m.faces.values()].filter(
        (f) =>
          m.faceNormal(f).y * ny > 0.99 &&
          f.loops.every((loop) => loop.every((id) => Math.abs(m.position(id).y - y) < 1e-6)),
      );
      expect(sides).toHaveLength(1);
      expect(faceArea(m, sides[0].id)).toBeCloseTo(400, 4);
    }
  });

  it('removes only the listed faces when an edge is also in the same call', () => {
    const m = makeBox();
    const topId = topFaceId(m);
    const top = m.faces.get(topId)!;
    const [a, b] = [top.loops[0][0], top.loops[0][1]];

    eraseGeometry(m, { faces: [topId], edges: [[a, b]] });

    expect(m.faces.size).toBe(5);
    expect(m.faces.has(topId)).toBe(false);
    expect(m.looseEdges).toHaveLength(0);
    const normals = [...m.faces.values()].map((f) => m.faceNormal(f));
    expect(normals.some((n) => n.y < -0.99)).toBe(true);
  });

  it('erasing one line of an arc corner keeps the arc and the rest of the lines', () => {
    const m = new Model();
    const bottom = m.addVertex(V(0, 0, 0));
    const corner = m.addVertex(V(0, 0, 48));
    const right = m.addVertex(V(48, 0, 48));
    addLooseEdge(m, bottom, corner);
    addLooseEdge(m, corner, right);
    m.prune();
    expect(addArcEdges(m, V(0, 0, 24), V(24, 0, 48), -8, V(0, 1, 0), V(0, 0, -1), 8)).toBe(true);
    m.prune();
    expect(m.faces.size).toBe(1);
    expect(m.looseEdges).toHaveLength(2);

    const face = [...m.faces.values()][0];
    const loop = face.loops[0];
    const cornerVertex = [...m.vertices.values()].find(
      (v) => Math.hypot(v.x, v.y, v.z - 48) < 1e-4,
    )!;
    const incident = loop
      .map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number])
      .filter(([a, b]) => a === cornerVertex.id || b === cornerVertex.id);
    expect(incident).toHaveLength(2);

    const before = m.serialize();
    eraseGeometry(m, { edges: [incident[0]] });
    m.prune();

    // The face keeps its boundary lines; erasing them does not erase the face.
    expect(m.serialize()).toBe(before);
    expect(m.faces.size).toBe(1);
    expect(m.looseEdges).toHaveLength(2);
    expect(hasVertex(m, 0, 0, 48)).toBe(true);

    eraseGeometry(m, {
      edges: m.looseEdges.map(([a, b]) => [a, b] as [number, number]),
    });
    m.prune();
    expect(m.faces.size).toBe(1);
    expect(m.looseEdges).toHaveLength(0);

    const idx = new ModelIndex(m);
    const degree = new Map<number, number>();
    for (const e of idx.edgeList) {
      degree.set(e.a, (degree.get(e.a) ?? 0) + 1);
      degree.set(e.b, (degree.get(e.b) ?? 0) + 1);
    }
    expect([...degree.values()].every((d) => d === 2)).toBe(true);
  });
});

function makeMockApp(model: Model = makeBox(), width = 800, height = 600) {
  const camera = new PerspectiveCamera(45, width / height, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width, height };
  const ray = new Ray();
  const state = {
    model,
    index: new ModelIndex(model),
    selection: emptySelection() as SelectionView,
    viewSelection: emptySelection() as SelectionView,
    hoverFaceId: null as number | null,
    hoverEdge: null as LooseEdge | null,
    commits: [] as string[],
  };

  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    get selection() {
      return state.selection;
    },
    mouse: { x: 0, y: 0 },
    ray,
    localCamera: camera,
    get vp() {
      return vp;
    },
    view: {
      camera,
      setHoverFace(_index: ModelIndex, id: number | null) {
        state.hoverFaceId = id;
      },
      setHoverEdge(_index: ModelIndex, edge: LooseEdge | null) {
        state.hoverEdge = edge ? [edge[0], edge[1]] : null;
      },
      setSelection(_index: ModelIndex, selection: SelectionView) {
        state.viewSelection = {
          faces: [...selection.faces],
          edges: selection.edges.map(([a, b]) => [a, b]),
        };
      },
    },
    commit(label: string, fn: (m: Model) => void): boolean {
      state.commits.push(label);
      const before = state.model.serialize();
      const next = state.model.clone();
      fn(next);
      next.prune();
      if (next.serialize() === before) return false;
      state.model = next;
      state.index = new ModelIndex(next);
      state.selection = emptySelection();
      state.viewSelection = emptySelection();
      return true;
    },
  };

  const setCursor = (world: Vector3): void => {
    const p = projectToScreen(world, camera, vp);
    app.mouse.x = p.x;
    app.mouse.y = p.y;
    rayFromClient(p.x, p.y, camera, vp, ray);
  };

  return { app: app as unknown as App, state, setCursor, camera, vp, ray };
}

function click(
  tool: EraserTool,
  app: App,
  setCursor: (world: Vector3) => void,
  world: Vector3,
): void {
  setCursor(world);
  tool.onMove(app);
  tool.onPointerDown(app);
  tool.onPointerUp(app);
}

function drag(
  tool: EraserTool,
  app: App,
  setCursor: (world: Vector3) => void,
  from: Vector3,
  to: Vector3,
  steps = 12,
): void {
  setCursor(from);
  tool.onMove(app);
  tool.onPointerDown(app);
  for (let i = 1; i <= steps; i++) {
    setCursor(from.clone().lerp(to, i / steps));
    tool.onMove(app);
  }
  tool.onPointerUp(app);
}

describe('Eraser tool', () => {
  it('highlights a hovered edge only and clears the highlight', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new EraserTool();
    tool.activate(app);

    setCursor(V(12, 0, 48));
    tool.onMove(app);
    expect(state.hoverEdge).not.toBeNull();
    expect(state.hoverFaceId).toBeNull();

    setCursor(V(12, 18, 48));
    tool.onMove(app);
    expect(state.hoverEdge).toBeNull();
    expect(state.hoverFaceId).toBeNull();

    app.mouse.x = 5;
    app.mouse.y = 5;
    rayFromClient(5, 5, app.view.camera, app.vp, app.ray);
    tool.onMove(app);
    expect(state.hoverEdge).toBeNull();
    expect(state.hoverFaceId).toBeNull();

    setCursor(V(12, 0, 48));
    tool.onMove(app);
    tool.deactivate(app);
    expect(state.hoverEdge).toBeNull();
    expect(state.hoverFaceId).toBeNull();
  });

  it('does not erase faces when a hard box edge is clicked', () => {
    const { app, state, setCursor } = makeMockApp();
    const before = state.model.serialize();
    const tool = new EraserTool();
    tool.activate(app);

    click(tool, app, setCursor, V(12, 0, 48));

    expect(state.model.serialize()).toBe(before);
    expect(state.model.faces.size).toBe(6);
    expect(state.model.looseEdges).toHaveLength(0);
    expect(state.model.vertices.size).toBe(8);
  });

  it('erases a line drawn down the middle of a box face on click', () => {
    const m = makeBox();
    const front = [...m.faces.values()].find((f) => m.faceNormal(f).y < -0.99)!;
    expect(drawLineOnFace(m, front.id, V(12, 0, 48), V(12, 0, 0)).changed).toBe(true);
    const { app, state, setCursor } = makeMockApp(m);
    const tool = new EraserTool();
    tool.activate(app);

    click(tool, app, setCursor, V(12, 0, 24));

    expect(state.commits).toEqual(['Erase']);
    expect(state.model.faces.size).toBe(6);
    expect(state.model.looseEdges).toHaveLength(0);
    const fronts = [...state.model.faces.values()].filter(
      (f) => state.model.faceNormal(f).y < -0.99,
    );
    expect(fronts).toHaveLength(1);
    expect(faceArea(state.model, fronts[0].id)).toBeCloseTo(24 * 48, 4);
  });

  it('erases the seam between two touching copied boxes on click without erasing faces', () => {
    const { app, state, setCursor } = makeMockApp(makeAdjacentBoxes());
    const tool = new EraserTool();
    tool.activate(app);

    click(tool, app, setCursor, V(24, 18, 48));

    expect(state.commits).toEqual(['Erase']);
    expect(state.model.faces.size).toBe(6);
    expect(state.model.looseEdges).toHaveLength(0);
    const top = [...state.model.faces.values()].find(
      (f) => state.model.faceNormal(f).z > 0.99,
    )!;
    expect(top).toBeDefined();
    expect(faceArea(state.model, top.id)).toBeCloseTo(48 * 36, 4);
  });

  it('erases an intersection edge picked by the tool without deleting the whole face', () => {
    const m = new Model();
    const a = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 10);
    const b = addBox(m, V(10, 5, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 10, 20);
    m.prune();
    intersectFaces(m, [...a, ...b]);
    const { app, state, setCursor } = makeMockApp(m);
    const tool = new EraserTool();
    tool.activate(app);

    click(tool, app, setCursor, V(15, 5, 10));

    expect(state.commits).toEqual(['Erase']);
    expect(state.model.faces.size).toBe(18);
    const top = [...state.model.faces.values()].find(
      (f) =>
        state.model.faceNormal(f).z > 0.99 &&
        f.loops.every((loop) => loop.every((id) => Math.abs(state.model.position(id).z - 10) < 1e-6)),
    );
    expect(top).toBeDefined();
    expect(faceArea(state.model, top!.id)).toBeCloseTo(400, 4);
  });

  it('does not erase a face when it is clicked', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new EraserTool();
    tool.activate(app);
    const top = topFaceId(state.model);

    setCursor(V(12, 18, 48));
    tool.onMove(app);
    tool.onPointerDown(app);
    expect(state.viewSelection.faces).toEqual([]);
    expect(state.viewSelection.edges).toEqual([]);
    expect(state.model.faces.size).toBe(6);
    tool.onPointerUp(app);

    expect(state.commits).toHaveLength(0);
    expect(state.model.faces.size).toBe(6);
    expect(state.model.faces.has(top)).toBe(true);
    expect(state.model.looseEdges).toHaveLength(0);
  });

  it('does not erase a standalone face on click', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    const d = m.addVertex(V(0, 24, 0));
    addRect(m, [a, b, c, d]);
    m.prune();
    const { app, state, setCursor } = makeMockApp(m);
    const tool = new EraserTool();
    tool.activate(app);

    click(tool, app, setCursor, V(12, 12, 0));

    expect(state.commits).toHaveLength(0);
    expect(state.model.faces.size).toBe(1);
    expect(state.model.looseEdges).toHaveLength(0);
    expect(state.model.vertices.size).toBe(4);
  });

  it('erases several loose edges along a drag path in one commit', () => {
    const m = new Model();
    const edgeIds: number[][] = [];
    for (const y of [0, 12, 24, 48]) {
      const a = m.addVertex(V(0, y, 0));
      const b = m.addVertex(V(24, y, 0));
      addLooseEdge(m, a, b);
      edgeIds.push([a, b]);
    }
    m.prune();
    const { app, state, setCursor } = makeMockApp(m);
    const tool = new EraserTool();
    tool.activate(app);

    drag(tool, app, setCursor, V(12, -12, 0), V(12, 36, 0));

    expect(state.commits).toEqual(['Erase']);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(state.model.looseEdges[0]).toEqual(edgeIds[3]);
    expect(state.model.vertices.size).toBe(2);
    expect(state.model.vertices.has(edgeIds[0][0])).toBe(false);
    expect(state.model.vertices.has(edgeIds[1][0])).toBe(false);
    expect(state.model.vertices.has(edgeIds[2][0])).toBe(false);
  });

  it('does not erase faces crossed by a drag', () => {
    const { app, state, setCursor } = makeMockApp();
    const before = state.model.serialize();
    const tool = new EraserTool();
    tool.activate(app);

    drag(tool, app, setCursor, V(12, 18, 48), V(12, 0, 24));

    expect(state.model.serialize()).toBe(before);
    expect(state.model.faces.size).toBe(6);
    expect(state.model.looseEdges).toHaveLength(0);
  });

  it('cancels a drag on Escape and changes nothing', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new EraserTool();
    tool.activate(app);

    setCursor(V(12, 0, 48));
    tool.onMove(app);
    tool.onPointerDown(app);
    expect(state.viewSelection.edges).toHaveLength(1);

    tool.onCancel(app);
    expect(state.viewSelection.faces).toHaveLength(0);
    expect(state.viewSelection.edges).toHaveLength(0);
    expect(state.hoverFaceId).toBeNull();
    expect(state.hoverEdge).toBeNull();

    tool.onPointerUp(app);
    expect(state.commits).toHaveLength(0);
    expect(state.model.faces.size).toBe(6);
  });

  it('does nothing when clicking empty space', () => {
    const { app, state } = makeMockApp();
    const tool = new EraserTool();
    tool.activate(app);

    app.mouse.x = 5;
    app.mouse.y = 5;
    rayFromClient(5, 5, app.view.camera, app.vp, app.ray);
    tool.onMove(app);
    tool.onPointerDown(app);
    tool.onPointerUp(app);

    expect(state.commits).toHaveLength(0);
    expect(state.model.faces.size).toBe(6);
    expect(state.viewSelection.faces).toHaveLength(0);
    expect(state.viewSelection.edges).toHaveLength(0);
  });

  it('keeps every face when dragging from the top center to the front center', () => {
    const { app, state, setCursor } = makeMockApp(makeBox(24, 24, 48), 582, 1292);
    const before = state.model.serialize();
    const tool = new EraserTool();
    tool.activate(app);

    drag(tool, app, setCursor, V(12, 12, 48), V(12, 0, 24), 30);

    expect(state.model.serialize()).toBe(before);
    expect(state.model.faces.size).toBe(6);
    const normals = [...state.model.faces.values()].map((f) => state.model.faceNormal(f));
    expect(normals.some((n) => n.x < -0.99)).toBe(true);
  });
});
