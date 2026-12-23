import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { ModelIndex } from '../src/core/indexing';
import { Model, edgeKey, type Face } from '../src/core/model';
import { addBox, addLooseEdge } from '../src/core/ops';
import { bevelEdge, bevelEdges, canBevelEdge } from '../src/core/bevel';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function makeBoxWithReversedFaces(): Model {
  const src = makeBox(24, 36, 48);
  const m = new Model();
  for (const v of src.vertices.values()) m.vertices.set(v.id, { ...v });
  m.nextVertexId = src.nextVertexId;
  for (const f of [...src.faces.values()].reverse()) m.addFace(f.loops.map((l) => [...l]));
  m.prune();
  return m;
}

/** Right triangular prism with a non-90 degree edge at B/E. */
function makeTriangularPrism(): { m: Model; b: number; e: number } {
  const m = new Model();
  const A = m.addVertex(V(0, 0, 0));
  const B = m.addVertex(V(24, 0, 0));
  const C = m.addVertex(V(0, 36, 0));
  const D = m.addVertex(V(0, 0, 48));
  const E = m.addVertex(V(24, 0, 48));
  const F = m.addVertex(V(0, 36, 48));
  m.addFace([[A, C, B]]);
  m.addFace([[D, E, F]]);
  // Put the sloped face before the front face to test the reference rule.
  m.addFace([[B, C, F, E]]);
  m.addFace([[A, B, E, D]]);
  m.addFace([[A, D, F, C]]);
  m.prune();
  return { m, b: B, e: E };
}

function vertexId(model: Model, x: number, y: number, z: number): number {
  for (const v of model.vertices.values()) {
    if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
  }
  throw new Error(`vertex (${x}, ${y}, ${z}) not found`);
}

function volume(model: Model): number {
  const index = new ModelIndex(model);
  let v = 0;
  for (const t of index.tris) {
    v += t.a.dot(new Vector3().crossVectors(t.b, t.c)) / 6;
  }
  return v;
}

/** True when every edge of the mesh is shared by exactly two faces. */
function manifoldOK(model: Model): boolean {
  const index = new ModelIndex(model);
  if (model.looseEdges.length > 0) return false;
  for (const e of index.edgeList) {
    if (e.faces.length !== 2) return false;
  }
  return true;
}

/** U-channel prism with concave faces, like the architecture test shapes. */
function makeChannel(): Model {
  const m = new Model();
  const ids = new Map<string, number>();
  const v = (x: number, y: number, z: number): number => {
    const key = `${x},${y},${z}`;
    let id = ids.get(key);
    if (id === undefined) {
      id = m.addVertex(V(x, y, z));
      ids.set(key, id);
    }
    return id;
  };
  const loops = [
    [[0, 0, 0], [60, 0, 0], [60, 0, 30], [40, 0, 30], [40, 0, 10], [20, 0, 10], [20, 0, 30], [0, 0, 30]],
    [[60, 50, 0], [0, 50, 0], [0, 50, 30], [20, 50, 30], [20, 50, 10], [40, 50, 10], [40, 50, 30], [60, 50, 30]],
    [[0, 50, 0], [60, 50, 0], [60, 0, 0], [0, 0, 0]],
    [[60, 0, 0], [60, 50, 0], [60, 50, 30], [60, 0, 30]],
    [[0, 50, 0], [0, 0, 0], [0, 0, 30], [0, 50, 30]],
    [[0, 0, 30], [20, 0, 30], [20, 50, 30], [0, 50, 30]],
    [[40, 0, 30], [60, 0, 30], [60, 50, 30], [40, 50, 30]],
    [[20, 0, 10], [40, 0, 10], [40, 50, 10], [20, 50, 10]],
    [[40, 0, 30], [40, 50, 30], [40, 50, 10], [40, 0, 10]],
    [[20, 50, 30], [20, 0, 30], [20, 0, 10], [20, 50, 10]],
  ];
  for (const loop of loops) m.addFace([loop.map(([x, y, z]) => v(x, y, z))]);
  m.prune();
  return m;
}

function channelFaceEdges(
  model: Model,
  match: (normal: Vector3, points: Vector3[]) => boolean,
): [number, number][] {
  const face = [...model.faces.values()].find((f) => {
    const loop = f.loops[0];
    return match(
      model.faceNormal(f),
      loop.map((id) => model.position(id)),
    );
  })!;
  const loop = face.loops[0];
  return loop.map((id, i) => [id, loop[(i + 1) % loop.length]]);
}

function channelFrontEdges(model: Model): [number, number][] {
  return channelFaceEdges(model, (normal, points) => points.length === 8 && normal.y < -0.99);
}

function channelNotchFloorEdges(model: Model): [number, number][] {
  return channelFaceEdges(
    model,
    (normal, points) => normal.z > 0.99 && points.every((p) => Math.abs(p.z - 10) < 1e-6),
  );
}

function channelNotchWallEdges(model: Model, x: number): [number, number][] {
  return channelFaceEdges(
    model,
    (normal, points) => Math.abs(normal.x) > 0.99 && points.every((p) => Math.abs(p.x - x) < 1e-6),
  );
}

describe('bevelEdge', () => {
  it('bevels a horizontal top edge of a box into a chamfer face', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const d = 6;
    expect(bevelEdge(m, a, b, d)).toBe(true);

    // Original 8 corners, minus the 2 edge ends, plus 4 new points.
    expect(m.vertices.size).toBe(10);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);

    // Removed corner is a triangular prism: 1/2 * d * d * edge length.
    const expectedRemoved = 0.5 * d * d * 24;
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - expectedRemoved, 4);

    const idx = new ModelIndex(m);
    // The new face faces half way between the top (+z) and front (-y) faces.
    const chamfer = [...idx.faces.values()].find((fi) => {
      const expected = V(0, -1, 1).normalize();
      return fi.normal.dot(expected) > 0.999;
    });
    expect(chamfer).toBeDefined();
    expect(chamfer!.face.smooth).toBe(false);
    expect(chamfer!.area).toBeCloseTo(24 * Math.hypot(d, d), 5);
    expect(chamfer!.face.loops).toHaveLength(1);
    expect(chamfer!.face.loops[0]).toHaveLength(4);

    // Top and front faces lost a strip of width d; left and right faces lost a
    // corner triangle of legs d.
    const byNormal = (dir: Vector3) => [...idx.faces.values()].find((fi) => fi.normal.dot(dir) > 0.999)!;
    expect(byNormal(V(0, 0, 1)).area).toBeCloseTo(24 * 36 - 24 * d, 5);
    expect(byNormal(V(0, -1, 0)).area).toBeCloseTo(24 * 48 - 24 * d, 5);
    expect(byNormal(V(1, 0, 0)).area).toBeCloseTo(36 * 48 - 0.5 * d * d, 5);
    expect(byNormal(V(-1, 0, 0)).area).toBeCloseTo(36 * 48 - 0.5 * d * d, 5);
    expect(byNormal(V(0, 1, 0)).area).toBeCloseTo(24 * 48, 5);
    expect(byNormal(V(0, 0, -1)).area).toBeCloseTo(24 * 36, 5);

    // The old edge end points are gone and the new points sit at distance d from
    // the old edge line on the top and front faces.
    expect([...m.vertices.values()].some((v) => Math.hypot(v.x - 0, v.y - 0, v.z - 48) < 1e-6)).toBe(false);
    expect(vertexId(m, 0, 6, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 24, 6, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 0, 0, 42)).toBeGreaterThan(0);
    expect(vertexId(m, 24, 0, 42)).toBeGreaterThan(0);
  });

  it('bevels a vertical edge of a box', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 24, 0, 0);
    const b = vertexId(m, 24, 0, 48);
    const d = 4;
    expect(bevelEdge(m, a, b, d)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.vertices.size).toBe(10);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 0.5 * d * d * 48, 4);
    const idx = new ModelIndex(m);
    const chamfer = [...idx.faces.values()].find((fi) => fi.normal.dot(V(1, -1, 0).normalize()) > 0.999);
    expect(chamfer).toBeDefined();
    expect(chamfer!.area).toBeCloseTo(48 * Math.hypot(d, d), 5);
  });

  it('bevels a box edge with an unequal corner (top back edge)', () => {
    const m = makeBox(24, 36, 48);
    // Edge along x at y = 36, z = 48 (top and back faces meet here).
    const a = vertexId(m, 0, 36, 48);
    const b = vertexId(m, 24, 36, 48);
    const d = 5;
    expect(bevelEdge(m, a, b, d)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.vertices.size).toBe(10);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 0.5 * d * d * 24, 4);
  });

  it('rejects zero, negative and too large distances without changing the model', () => {
    for (const d of [0, -3, 40, 100]) {
      const m = makeBox(24, 36, 48);
      const before = m.serialize();
      const a = vertexId(m, 0, 0, 48);
      const b = vertexId(m, 24, 0, 48);
      expect(bevelEdge(m, a, b, d)).toBe(false);
      expect(m.serialize()).toBe(before);
    }
  });

  it('rejects missing edges, loose edges and edges with only one face', () => {
    const m = makeBox(24, 36, 48);
    const before = m.serialize();
    const a = vertexId(m, 0, 0, 48);
    expect(bevelEdge(m, a, 99999, 6)).toBe(false);

    // A loose edge alone.
    const loose = new Model();
    const p = loose.addVertex(V(0, 0, 0));
    const q = loose.addVertex(V(10, 0, 0));
    addLooseEdge(loose, p, q);
    expect(bevelEdge(loose, p, q, 2)).toBe(false);

    // An edge of a single face has only one adjacent face.
    const single = new Model();
    const ids = [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)].map((v) => single.addVertex(v));
    single.addFace([ids]);
    expect(bevelEdge(single, ids[0], ids[1], 2)).toBe(false);

    expect(m.serialize()).toBe(before);
  });
});

describe('bevelEdges', () => {
  it('bevels two edges that do not share end points', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const c = vertexId(m, 0, 36, 0);
    const d = vertexId(m, 24, 36, 0);
    const size = 3;
    expect(bevelEdges(m, [[a, b], [c, d]], size)).toBe(true);
    expect(m.faces.size).toBe(8);
    expect(m.vertices.size).toBe(12);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 2 * 0.5 * size * size * 24, 4);
  });

  it('skips edges that cannot be beveled and still bevels the valid ones', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const loose = m.addVertex(V(200, 0, 0));
    const loose2 = m.addVertex(V(220, 0, 0));
    addLooseEdge(m, loose, loose2);
    expect(bevelEdges(m, [[loose, loose2], [a, b]], 4)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(1);
    // Every face edge is still shared by exactly two faces; the loose edge stays.
    for (const e of new ModelIndex(m).edgeList) {
      if (e.faces.length > 0) expect(e.faces.length).toBe(2);
    }
    expect(bevelEdges(m, [[loose, loose2]], 4)).toBe(false);
  });

  it('miters two adjacent top edges that meet at a corner', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const c = vertexId(m, 24, 36, 48);
    const d = 6;
    expect(bevelEdges(m, [[a, b], [b, c]], d)).toBe(true);

    // 6 box faces plus 2 chamfer faces. 8 corners minus 3 beveled ends plus 6 new points.
    expect(m.faces.size).toBe(8);
    expect(m.vertices.size).toBe(11);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);

    // Per height slice the two wedges remove t*24 + t*36 - t*t for t from 0 to d.
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 30 * d * d + d * d * d / 3, 4);

    // Top corner between the two bevels and the point on the front-right edge.
    const t = vertexId(m, 18, 6, 48);
    const q = vertexId(m, 24, 0, 42);
    expect(t).toBeGreaterThan(0);
    expect(q).toBeGreaterThan(0);
    expect([...m.vertices.values()].some((v) => Math.hypot(v.x - 24, v.y, v.z - 48) < 1e-6)).toBe(false);

    const idx = new ModelIndex(m);
    const byNormal = (dir: Vector3) => [...idx.faces.values()].find((fi) => fi.normal.dot(dir) > 0.999)!;
    const topFront = byNormal(V(0, -1, 1).normalize());
    const topRight = byNormal(V(1, 0, 1).normalize());
    expect(topFront.area).toBeCloseTo((18 + 24) / 2 * Math.hypot(d, d), 5);
    expect(topRight.area).toBeCloseTo((30 + 36) / 2 * Math.hypot(d, d), 5);
    // Both chamfers share the miter edge between the top corner and the front-right edge.
    const edgeHasBoth = idx.edgeList.some(
      (e) =>
        ((e.a === t && e.b === q) || (e.a === q && e.b === t)) &&
        e.faces.includes(topFront.face.id) &&
        e.faces.includes(topRight.face.id),
    );
    expect(edgeHasBoth).toBe(true);
    expect(byNormal(V(0, 0, 1)).area).toBeCloseTo(18 * 30, 5);
    expect(byNormal(V(0, -1, 0)).area).toBeCloseTo(24 * 42, 5);
    expect(byNormal(V(1, 0, 0)).area).toBeCloseTo(36 * 42, 5);
  });

  it('miters three edges that meet at one corner', () => {
    const m = makeBox(24, 36, 48);
    const topFrontA = vertexId(m, 0, 0, 48);
    const corner = vertexId(m, 24, 0, 48);
    const topRightQ = vertexId(m, 24, 36, 48);
    const bottomCorner = vertexId(m, 24, 0, 0);
    const d = 6;
    expect(
      bevelEdges(
        m,
        [
          [topFrontA, corner],
          [corner, topRightQ],
          [bottomCorner, corner],
        ],
        d,
      ),
    ).toBe(true);

    expect(m.faces.size).toBe(9);
    expect(m.vertices.size).toBe(14);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(39690, 2);

    // The three chamfer faces meet at one point: (24, 0, 48) moved in by d/2 on each axis.
    const miter = vertexId(m, 21, 3, 45);
    expect(miter).toBeGreaterThan(0);
    expect(vertexId(m, 18, 6, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 18, 0, 42)).toBeGreaterThan(0);
    expect(vertexId(m, 24, 6, 42)).toBeGreaterThan(0);
    expect([...m.vertices.values()].some((v) => Math.hypot(v.x - 24, v.y, v.z - 48) < 1e-6)).toBe(false);

    const idx = new ModelIndex(m);
    const chamferNormals = [V(0, -1, 1), V(1, 0, 1), V(1, -1, 0)].map((n) => n.normalize());
    for (const n of chamferNormals) {
      const face = [...idx.faces.values()].find((fi) => fi.normal.dot(n) > 0.999);
      expect(face).toBeDefined();
      expect(face!.face.loops[0]).toContain(miter);
    }
  });

  it('bevels all four top edges of a box with miters', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const c = vertexId(m, 24, 36, 48);
    const e = vertexId(m, 0, 36, 48);
    const d = 6;
    expect(
      bevelEdges(
        m,
        [
          [a, b],
          [b, c],
          [c, e],
          [e, a],
        ],
        d,
      ),
    ).toBe(true);

    expect(m.faces.size).toBe(10);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    // At height H - d + t the remaining section is a rectangle (w - 2t) by (d - 2t),
    // so the removed area in the slice is 120t - 4t^2 for t from 0 to d.
    const removed = 60 * d * d - (4 / 3) * d * d * d;
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - removed, 4);

    for (const [x, y] of [
      [6, 6],
      [18, 6],
      [18, 30],
      [6, 30],
    ]) {
      expect(vertexId(m, x, y, 48)).toBeGreaterThan(0);
    }
    const idx = new ModelIndex(m);
    const top = [...idx.faces.values()].find((fi) => fi.normal.dot(V(0, 0, 1)) > 0.999)!;
    expect(top.area).toBeCloseTo(12 * 24, 5);
  });

  it('rejects a group of bevels that would remove a whole face, without changing the model', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const c = vertexId(m, 24, 36, 48);
    const e = vertexId(m, 0, 36, 48);
    const before = m.serialize();
    // Each top edge can be beveled by 13 alone, but all four together would
    // make the top face empty.
    expect(bevelEdges(m, [[a, b], [b, c], [c, e], [e, a]], 13)).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('treats a repeated edge in either direction as the same edge', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    expect(bevelEdges(m, [[a, b], [b, a]], 6)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.vertices.size).toBe(10);
    expect(manifoldOK(m)).toBe(true);
  });
});

describe('bevel on non-convex solids', () => {
  it('bevels concave edges with chamfer, angle and round', () => {
    for (const options of [{}, { angle: 30 }, { round: true, segments: 4 }]) {
      const m = makeChannel();
      const before = volume(m);
      const a = vertexId(m, 20, 0, 10);
      const b = vertexId(m, 40, 0, 10);
      expect(bevelEdges(m, [[a, b]], 0.5, options)).toBe(true);
      expect(manifoldOK(m)).toBe(true);
      expect(volume(m)).not.toBeCloseTo(before, 3);
    }
  });

  it('bevels all edges of a concave face at once', () => {
    for (const options of [{}, { angle: 30 }]) {
      const m = makeChannel();
      expect(bevelEdges(m, channelFrontEdges(m), 0.5, options)).toBe(true);
      expect(manifoldOK(m)).toBe(true);
    }
  });

  it('accepts small bevel distances on long edges', () => {
    const m = makeChannel();
    expect(bevelEdges(m, channelFrontEdges(m), 0.01)).toBe(true);
    expect(manifoldOK(m)).toBe(true);
  });

  it('rejects a non-convex bevel that is too large without changing the model', () => {
    const m = makeChannel();
    const before = m.serialize();
    const a = vertexId(m, 0, 0, 0);
    const b = vertexId(m, 60, 0, 0);
    expect(bevelEdges(m, [[a, b]], 80)).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('bevels a local edge when another part of the solid has an open extra face', () => {
    const m = makeBox(24, 36, 48);
    const e0 = vertexId(m, 0, 0, 48);
    const e1 = vertexId(m, 24, 0, 48);
    const tip = m.addVertex(V(12, -12, 60));
    m.addFace([[e0, e1, tip]]);
    const back0 = vertexId(m, 0, 36, 48);
    const back1 = vertexId(m, 24, 36, 48);
    expect(bevelEdges(m, [[back0, back1]], 2)).toBe(true);
    expect([...m.faces.values()].some((f) => f.loops.some((l) => l.includes(tip)))).toBe(true);
    const idx = new ModelIndex(m);
    const chamfer = [...idx.faces.values()].find((fi) => fi.normal.dot(V(0, 1, 1).normalize()) > 0.999);
    expect(chamfer).toBeDefined();
    expect(chamfer!.area).toBeCloseTo(24 * Math.hypot(2, 2), 4);
  });
});

describe('bevel angle and rounding', () => {
  it('chamfers at 30 degrees from the top face', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const d = 6;
    expect(bevelEdges(m, [[a, b]], d, { angle: 30 })).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.vertices.size).toBe(10);
    expect(manifoldOK(m)).toBe(true);

    const other = d * Math.tan(Math.PI / 6);
    expect(vertexId(m, 0, d, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 24, d, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 0, 0, 48 - other)).toBeGreaterThan(0);
    expect(vertexId(m, 24, 0, 48 - other)).toBeGreaterThan(0);

    const expected = V(0, -Math.sin(Math.PI / 6), Math.cos(Math.PI / 6));
    const idx = new ModelIndex(m);
    const chamfer = [...idx.faces.values()].find((fi) => fi.normal.dot(expected) > 0.999);
    expect(chamfer).toBeDefined();
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 0.5 * d * other * 24, 4);
  });

  it('uses the same angle reference when face order or edge direction changes', () => {
    const m = makeBoxWithReversedFaces();
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const d = 6;
    // The top face has the highest face id here, but it is still the reference
    // because its normal is closest to Z.
    expect(bevelEdges(m, [[b, a]], d, { angle: 30 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    const other = d * Math.tan(Math.PI / 6);
    expect(vertexId(m, 0, d, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 24, d, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 0, 0, 48 - other)).toBeGreaterThan(0);
    expect(vertexId(m, 24, 0, 48 - other)).toBeGreaterThan(0);
  });

  it('measures the angle from the reference face on a non-90 degree edge', () => {
    const { m, b, e } = makeTriangularPrism();
    const before = volume(m);
    expect(bevelEdges(m, [[e, b]], 4, { angle: 30 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeLessThan(before);
    // Reference is the front face (normal -Y), not the sloped face with the
    // lower id. The cut face normal is 30 degrees from the front normal.
    const expected = V(0.5, -Math.sqrt(3) / 2, 0);
    const idx = new ModelIndex(m);
    const chamfer = [...idx.faces.values()].find((fi) => fi.normal.dot(expected) > 0.999);
    expect(chamfer).toBeDefined();
    // Distance 4 is measured on the front face, from x = 24 to x = 20.
    expect(vertexId(m, 20, 0, 0)).toBeGreaterThan(0);
    expect(vertexId(m, 20, 0, 48)).toBeGreaterThan(0);
  });

  it('chamfers at 60 degrees from the top face and moves the wider cut to the front', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const d = 4;
    expect(bevelEdge(m, a, b, d, { angle: 60 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    const other = d * Math.tan(Math.PI / 3);
    expect(vertexId(m, 0, d, 48)).toBeGreaterThan(0);
    expect(vertexId(m, 0, 0, 48 - other)).toBeGreaterThan(0);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 0.5 * d * other * 24, 4);
  });

  it('rejects angles outside the edge range and distances that do not fit', () => {
    for (const angle of [0, 90, 120, 180]) {
      const m = makeBox(24, 36, 48);
      const before = m.serialize();
      const a = vertexId(m, 0, 0, 48);
      const b = vertexId(m, 24, 0, 48);
      expect(bevelEdges(m, [[a, b]], 4, { angle })).toBe(false);
      expect(m.serialize()).toBe(before);
    }
    const m = makeBox(24, 36, 48);
    const before = m.serialize();
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    expect(bevelEdges(m, [[a, b]], 40, { angle: 30 })).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('bevels each solid separately in a multi-solid model with angle and round', () => {
    const makePair = () => {
      const m = makeBox(24, 36, 48);
      addBox(m, V(100, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
      m.prune();
      return m;
    };
    const cases = [
      { options: { angle: 30 }, faces: 13 },
      { options: { angle: 45 }, faces: 13 },
      { options: { round: true, segments: 4 }, faces: 16 },
    ];
    for (const { options, faces } of cases) {
      const m = makePair();
      const a = vertexId(m, 0, 0, 48);
      const b = vertexId(m, 24, 0, 48);
      expect(bevelEdges(m, [[a, b]], 4, options)).toBe(true);
      expect(m.faces.size).toBe(faces);
      expect(manifoldOK(m)).toBe(true);
    }
  });

  it('rounds one box edge with a faceted arc', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const radius = 6;
    const segments = 6;
    const before = volume(m);
    expect(bevelEdges(m, [[a, b]], radius, { round: true, segments })).toBe(true);
    expect(m.faces.size).toBe(6 + segments);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);

    const removed = before - volume(m);
    expect(removed).toBeGreaterThan(0);
    expect(removed).toBeLessThan(0.5 * radius * radius * 24);

    const idx = new ModelIndex(m);
    const arcFaces = [...idx.faces.values()].filter(
      (fi) => fi.normal.y < -0.01 && fi.normal.z > 0.01 && Math.abs(fi.normal.x) < 1e-3,
    );
    expect(arcFaces).toHaveLength(segments);
    for (const fi of arcFaces) expect(fi.face.smooth).toBe(true);
    for (const fi of idx.faces.values()) {
      if (!arcFaces.includes(fi)) expect(fi.face.smooth).toBe(false);
    }

    // New points on the rounded edge stay close to the arc of radius R
    // around the centre (y = R, z = 48 - R).
    const center = { y: radius, z: 48 - radius };
    const near = [...m.vertices.values()].filter(
      (v) => Math.hypot(v.y - center.y, v.z - center.z) < radius + 1,
    );
    expect(near.length).toBeGreaterThanOrEqual(segments + 1);
    for (const v of near) {
      const r = Math.hypot(v.y - center.y, v.z - center.z);
      expect(r).toBeGreaterThanOrEqual(radius - 1e-3);
      expect(r).toBeLessThanOrEqual(radius / Math.cos(Math.PI / (4 * segments)) + 0.02);
    }
  });

  it('rounds all four top edges with miters', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const c = vertexId(m, 24, 36, 48);
    const e = vertexId(m, 0, 36, 48);
    const before = volume(m);
    expect(
      bevelEdges(
        m,
        [
          [a, b],
          [b, c],
          [c, e],
          [e, a],
        ],
        6,
        { round: true, segments: 4 },
      ),
    ).toBe(true);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeLessThan(before);
    expect([...m.vertices.values()].some((v) => Math.hypot(v.x - 24, v.y - 0, v.z - 48) < 1e-6)).toBe(false);
  });

  it('rounds every edge of a box with closed miters', () => {
    const m = makeBox(24, 36, 48);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    const before = volume(m);
    expect(bevelEdges(m, edges, 4, { round: true, segments: 3 })).toBe(true);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeLessThan(before);
  });

  it('rejects a rounded bevel that is too large without changing the model', () => {
    const m = makeBox(24, 36, 48);
    const a = vertexId(m, 0, 0, 48);
    const b = vertexId(m, 24, 0, 48);
    const c = vertexId(m, 24, 36, 48);
    const e = vertexId(m, 0, 36, 48);
    const before = m.serialize();
    expect(
      bevelEdges(
        m,
        [
          [a, b],
          [b, c],
          [c, e],
          [e, a],
        ],
        20,
        { round: true, segments: 4 },
      ),
    ).toBe(false);
    expect(m.serialize()).toBe(before);
  });
});

/** Count edges between smooth faces whose normals turn by more than a set angle. */
function smoothFoldEdges(model: Model, minDot = 0.5): number {
  const idx = new ModelIndex(model);
  const byId = new Map([...idx.faces.values()].map((fi) => [fi.face.id, fi]));
  let folds = 0;
  for (const e of idx.edgeList) {
    if (e.faces.length !== 2) continue;
    const f1 = byId.get(e.faces[0])!;
    const f2 = byId.get(e.faces[1])!;
    if (!f1.face.smooth || !f2.face.smooth) continue;
    if (f1.normal.dot(f2.normal) < minDot) folds++;
  }
  return folds;
}

/** True when each shared edge is used in opposite directions by its two faces. */
function windingConsistent(model: Model): boolean {
  const idx = new ModelIndex(model);
  const byId = new Map([...idx.faces.values()].map((fi) => [fi.face.id, fi]));
  const direction = (faceId: number, a: number, b: number): number => {
    const face = byId.get(faceId)!.face;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const x = loop[i];
        const y = loop[(i + 1) % loop.length];
        if (x === a && y === b) return 1;
        if (x === b && y === a) return -1;
      }
    }
    return 0;
  };
  for (const e of idx.edgeList) {
    if (e.faces.length !== 2) continue;
    if (direction(e.faces[0], e.a, e.b) === direction(e.faces[1], e.a, e.b)) return false;
  }
  return true;
}

/** True when every face loop lies in one plane. */
function allFacesPlanar(model: Model): boolean {
  const idx = new ModelIndex(model);
  for (const fi of idx.faces.values()) {
    for (const loop of fi.face.loops) {
      const pts = loop.map((id) => model.position(id));
      const d0 = fi.normal.dot(pts[0]);
      if (pts.some((p) => Math.abs(fi.normal.dot(p) - d0) > 1e-3)) return false;
    }
  }
  return true;
}

/** Regular tetrahedron with non-right face angles. */
function makeTetrahedron(): Model {
  const m = new Model();
  const a = m.addVertex(V(1, 1, 1));
  const b = m.addVertex(V(1, -1, -1));
  const c = m.addVertex(V(-1, 1, -1));
  const d = m.addVertex(V(-1, -1, 1));
  m.addFace([[a, c, b]]);
  m.addFace([[a, b, d]]);
  m.addFace([[a, d, c]]);
  m.addFace([[b, c, d]]);
  m.prune();
  return m;
}

/** Convex wedge with a very thin top ridge, like the sample project. */
function makeThinWedge(): Model {
  const m = new Model();
  const v = (x: number, y: number, z: number) => m.addVertex(V(x, y, z));
  const fl = v(-84.435, 0, 0);
  const fr = v(84.435, 0, 0);
  const br = v(84.435, 137.776, 0);
  const bl = v(-84.435, 137.776, 0);
  const rfl = v(-0.0535, 0, 105.906);
  const rfr = v(0.0535, 0, 105.906);
  const rbl = v(-0.0535, 137.776, 105.906);
  const rbr = v(0.0535, 137.776, 105.906);
  m.addFace([[bl, br, fr, fl]]);
  m.addFace([[rbl, rfl, rfr, rbr]]);
  m.addFace([[fl, fr, rfr, rfl]]);
  m.addFace([[fl, rfl, rbl, bl]]);
  m.addFace([[rfr, fr, br, rbr]]);
  m.addFace([[br, bl, rbl, rbr]]);
  m.prune();
  return m;
}

describe('bevel sample cases', () => {
  it('mitres all edges of a non-convex channel without corner caps', () => {
    const m = makeChannel();
    const before = volume(m);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 1, { angle: 45 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(m.faces.size).toBe(10 + 24);
    expect([...m.faces.values()].every((f) => f.loops[0].length >= 4)).toBe(true);
    expect(allFacesPlanar(m)).toBe(true);
    expect(volume(m)).toBeLessThan(before);
  });

  it('rounds all edges of a non-convex channel with planar corner patches', () => {
    const m = makeChannel();
    const before = volume(m);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 1, { round: true, segments: 4 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(allFacesPlanar(m)).toBe(true);
    expect(volume(m)).toBeLessThan(before);
  });

  it('bevels every edge of one convex solid in a multi-solid model', () => {
    const m = makeBox(24, 36, 48);
    addBox(m, V(100, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
    m.prune();
    const edges = new ModelIndex(m)
      .edgeList.filter((e) => m.position(e.a).x < 50 && m.position(e.b).x < 50)
      .map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 3, { angle: 45 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(m.faces.size).toBe(18 + 6);
    expect([...m.faces.values()].some((f) => f.loops[0].length === 3)).toBe(false);
  });

  it('bevels a convex wedge with a collapsed thin top face', () => {
    for (const options of [{ angle: 45 }, { round: true, segments: 4 }]) {
      const m = makeThinWedge();
      const before = volume(m);
      const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
      expect(bevelEdges(m, edges, 1, options)).toBe(true);
      expect(manifoldOK(m)).toBe(true);
      expect(allFacesPlanar(m)).toBe(true);
      expect(volume(m)).toBeLessThan(before);
    }
    const m = makeThinWedge();
    const face = [...m.faces.values()].find((f) => f.loops[0].length === 4 && m.faceNormal(f).y < -0.9)!;
    const loop = face.loops[0];
    const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
    expect(bevelEdges(m, edges, 1, { angle: 45 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
  });

  it('rounds all edges of a non-convex channel with smooth corners', () => {
    const m = makeChannel();
    const before = volume(m);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 4, { round: true, segments: 4 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(allFacesPlanar(m)).toBe(true);
    expect(windingConsistent(m)).toBe(true);
    expect(smoothFoldEdges(m)).toBe(0);
    expect(volume(m)).toBeLessThan(before);
  });

  it('rounds all edges of the channel front face with smooth lens corners', () => {
    for (const radius of [0.5, 2, 4]) {
      const m = makeChannel();
      expect(bevelEdges(m, channelFrontEdges(m), radius, { round: true, segments: 4 })).toBe(true);
      expect(manifoldOK(m)).toBe(true);
      expect(allFacesPlanar(m)).toBe(true);
      expect(windingConsistent(m)).toBe(true);
      expect(smoothFoldEdges(m, 0.6)).toBe(0);
    }
  });

  it('rounds all edges of the channel notch floor and walls smoothly', () => {
    const faces: Array<(model: Model) => [number, number][]> = [
      channelNotchFloorEdges,
      (model) => channelNotchWallEdges(model, 40),
      (model) => channelNotchWallEdges(model, 20),
    ];
    for (const edges of faces) {
      for (const segments of [2, 4, 8]) {
        for (const radius of [0.5, 2]) {
          const m = makeChannel();
          expect(bevelEdges(m, edges(m), radius, { round: true, segments })).toBe(true);
          expect(manifoldOK(m)).toBe(true);
          expect(allFacesPlanar(m)).toBe(true);
          expect(windingConsistent(m)).toBe(true);
          expect(smoothFoldEdges(m, 0.6)).toBe(0);
        }
      }
    }
  });

  it('rounds all edges of a thin-ridge wedge with a smooth top ridge', () => {
    const m = makeThinWedge();
    const before = volume(m);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 4, { round: true, segments: 4 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(allFacesPlanar(m)).toBe(true);
    expect(windingConsistent(m)).toBe(true);
    expect(smoothFoldEdges(m)).toBe(0);
    expect(volume(m)).toBeLessThan(before);
    const idx = new ModelIndex(m);
    const topRidge = [...idx.faces.values()].filter((fi) => fi.face.smooth && fi.normal.z > 0.9);
    expect(topRidge.length).toBeGreaterThanOrEqual(2);
  });

  it('rounds every edge of a box with smooth corners', () => {
    const m = makeBox(24, 36, 48);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 4, { round: true, segments: 4 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(allFacesPlanar(m)).toBe(true);
    expect(windingConsistent(m)).toBe(true);
    expect(smoothFoldEdges(m)).toBe(0);
  });

  it('rounds convex solids with non-right face angles smoothly', () => {
    const cases: Array<{ model: Model; radii: number[] }> = [
      { model: makeTetrahedron(), radii: [0.1, 0.5] },
      { model: makeTriangularPrism().m, radii: [1, 3] },
    ];
    for (const { model, radii } of cases) {
      for (const radius of radii) {
        const m = model.clone();
        const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
        expect(bevelEdges(m, edges, radius, { round: true, segments: 4 })).toBe(true);
        expect(manifoldOK(m)).toBe(true);
        expect(windingConsistent(m)).toBe(true);
        expect(smoothFoldEdges(m, 0.7)).toBe(0);
      }
    }
  });

  it('rejects a rounded box bevel that reaches half its width', () => {
    for (const radius of [12, 12.5, 14]) {
      const m = makeBox(24, 36, 48);
      const before = m.serialize();
      const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
      expect(bevelEdges(m, edges, radius, { round: true, segments: 4 })).toBe(false);
      expect(m.serialize()).toBe(before);
    }
    const m = makeBox(24, 36, 48);
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 11.99, { round: true, segments: 4 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(windingConsistent(m)).toBe(true);
    expect(smoothFoldEdges(m, 0.7)).toBe(0);
  });

  it('rounds a thin-ridge wedge cleanly at high segment counts', () => {
    for (const segments of [24, 32]) {
      const m = makeThinWedge();
      const before = volume(m);
      const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
      expect(bevelEdges(m, edges, 4, { round: true, segments })).toBe(true);
      expect(manifoldOK(m)).toBe(true);
      expect(windingConsistent(m)).toBe(true);
      expect(smoothFoldEdges(m)).toBe(0);
      expect(volume(m)).toBeLessThan(before);
    }
  });

  it('rounds a non-convex channel with one edge left sharp', () => {
    const m = makeChannel();
    const a = vertexId(m, 60, 0, 0);
    const b = vertexId(m, 60, 0, 30);
    const keep = new Set([edgeKey(a, b)]);
    const edges = new ModelIndex(m)
      .edgeList.filter((e) => !keep.has(e.key))
      .map((e) => [e.a, e.b] as [number, number]);
    expect(edges).toHaveLength(23);
    expect(bevelEdges(m, edges, 4, { round: true, segments: 4 })).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(windingConsistent(m)).toBe(true);
    expect(smoothFoldEdges(m)).toBe(0);
  });

  it('rejects an all-edge rounded bevel that is too large on a non-convex solid', () => {
    const m = makeChannel();
    const before = m.serialize();
    const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(m, edges, 9, { round: true, segments: 4 })).toBe(false);
    expect(m.serialize()).toBe(before);
  });
});

interface CupSpec {
  sides: number;
  outer: number;
  inner: number;
  height: number;
  floor: number;
  smooth?: boolean;
}

interface CupParts {
  bottom: Face;
  floor: Face;
  rim: Face;
  outerQuads: Face[];
  innerQuads: Face[];
}

const CUP_SPEC: CupSpec = {
  sides: 48,
  outer: 50.155,
  inner: 36.503,
  height: 119.287,
  floor: 27.485,
};

/** Hollow cup with a closed bottom, wall ring, inner floor and a rim face with a hole loop. */
function makeCup(spec: CupSpec): Model {
  const { sides: N, outer: Ro, inner: Ri, height: H, floor: F } = spec;
  const smooth = spec.smooth === true;
  const m = new Model();
  const ring = (r: number, z: number): number[] =>
    Array.from({ length: N }, (_, i) => {
      const t = (2 * Math.PI * i) / N;
      return m.addVertex(V(r * Math.cos(t), r * Math.sin(t), z));
    });
  const OB = ring(Ro, 0);
  const OT = ring(Ro, H);
  const IB = ring(Ri, F);
  const IT = ring(Ri, H);
  m.addFace([[OB[0], ...OB.slice(1).reverse()]], smooth);
  for (let i = 0; i < N; i++) {
    const j = (i + 1) % N;
    m.addFace([[OB[i], OB[j], OT[j], OT[i]]], smooth);
    m.addFace([[IT[i], IT[j], IB[j], IB[i]]], smooth);
  }
  m.addFace([[...IB]], smooth);
  m.addFace([[...OT], [IT[0], ...IT.slice(1).reverse()]], smooth);
  m.prune();
  return m;
}

function cupParts(m: Model, spec: CupSpec): CupParts {
  const faces = [...m.faces.values()];
  const radius = (f: Face): number => {
    const p = m.position(f.loops[0][0]);
    return Math.hypot(p.x, p.y);
  };
  const bottom = faces.find(
    (f) =>
      f.loops.length === 1 &&
      f.loops[0].length === spec.sides &&
      f.loops[0].every((v) => Math.abs(m.position(v).z) < 1e-6),
  )!;
  const floor = faces.find(
    (f) =>
      f.loops.length === 1 &&
      f.loops[0].length === spec.sides &&
      f.loops[0].every((v) => Math.abs(m.position(v).z - spec.floor) < 1e-6),
  )!;
  const rim = faces.find((f) => f.loops.length === 2)!;
  const quads = faces.filter((f) => f.loops.length === 1 && f.loops[0].length === 4);
  const mid = (spec.outer + spec.inner) / 2;
  return {
    bottom,
    floor,
    rim,
    outerQuads: quads.filter((f) => radius(f) > mid),
    innerQuads: quads.filter((f) => radius(f) < mid),
  };
}

function loopEdges(loops: number[][]): [number, number][] {
  const out: [number, number][] = [];
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) out.push([loop[i], loop[(i + 1) % loop.length]]);
  }
  return out;
}

function verticalEdge(m: Model, face: Face): [number, number] {
  const loop = face.loops[0];
  for (let i = 0; i < loop.length; i++) {
    const a = m.position(loop[i]);
    const b = m.position(loop[(i + 1) % loop.length]);
    if (Math.abs(a.x - b.x) < 1e-6 && Math.abs(a.y - b.y) < 1e-6) {
      return [loop[i], loop[(i + 1) % loop.length]];
    }
  }
  throw new Error('vertical edge not found');
}

function expectValidBevel(m: Model): void {
  expect(manifoldOK(m)).toBe(true);
  expect(windingConsistent(m)).toBe(true);
  expect(allFacesPlanar(m)).toBe(true);
  expect(smoothFoldEdges(m)).toBe(0);
  expect(volume(m)).toBeGreaterThan(0);
}

describe('bevel on hollow cups', () => {
  it('bevels the rim face of a cup with a hole loop', () => {
    const optionCases: Array<{ round?: boolean; segments?: number }> = [{}, { round: true, segments: 4 }];
    for (const sides of [12, 24, 48]) {
      for (const options of optionCases) {
        const spec = { ...CUP_SPEC, sides };
        const m = makeCup(spec);
        const before = volume(m);
        const rim = cupParts(m, spec).rim;
        expect(bevelEdges(m, loopEdges(rim.loops), 1, options)).toBe(true);
        expectValidBevel(m);
        expect(volume(m)).toBeLessThan(before);
        expect(volume(m)).toBeGreaterThan(before * 0.9);
      }
    }
    // Default rounded rim bevel at the real cup proportions.
    const base = makeCup(CUP_SPEC);
    const rim = cupParts(base, CUP_SPEC).rim;
    expect(bevelEdges(base, loopEdges(rim.loops), 1, { round: true, segments: 6 })).toBe(true);
    expectValidBevel(base);
    // Small cuts with many segments exercise the lens seam tolerance.
    for (const { sides, d } of [
      { sides: 48, d: 0.05 },
      { sides: 24, d: 0.015 },
    ]) {
      const spec: CupSpec = { sides, outer: 40, inner: 38, height: 80, floor: 10 };
      const m = makeCup(spec);
      const rimFace = cupParts(m, spec).rim;
      expect(bevelEdges(m, loopEdges(rimFace.loops), d, { round: true, segments: 8 })).toBe(true);
      expectValidBevel(m);
    }
  });

  it('closes single edge and wall-face cuts on a cup', () => {
    const spec = CUP_SPEC;
    const cases: Array<{
      edges: (m: Model, parts: CupParts) => [number, number][];
      d: number;
      options: { round?: boolean; segments?: number };
    }> = [
      { edges: (_m, p) => [loopEdges(p.outerQuads[0].loops)[0]], d: 1, options: {} },
      { edges: (_m, p) => [loopEdges(p.outerQuads[0].loops)[0]], d: 1, options: { round: true, segments: 6 } },
      { edges: (_m, p) => [loopEdges(p.outerQuads[0].loops)[2]], d: 1, options: { round: true, segments: 6 } },
      { edges: (_m, p) => [[p.rim.loops[1][0], p.rim.loops[1][1]]], d: 0.5, options: {} },
      { edges: (_m, p) => [[p.rim.loops[1][0], p.rim.loops[1][1]]], d: 0.5, options: { round: true, segments: 6 } },
      { edges: (m, p) => [verticalEdge(m, p.outerQuads[0])], d: 1, options: {} },
      { edges: (m, p) => [verticalEdge(m, p.outerQuads[0])], d: 1, options: { round: true, segments: 6 } },
      { edges: (m, p) => [verticalEdge(m, p.innerQuads[0])], d: 1, options: { round: true, segments: 6 } },
      { edges: (_m, p) => loopEdges(p.outerQuads[0].loops), d: 1, options: {} },
      { edges: (_m, p) => loopEdges(p.outerQuads[0].loops), d: 1, options: { round: true, segments: 4 } },
      { edges: (_m, p) => loopEdges(p.innerQuads[0].loops), d: 1, options: { round: true, segments: 6 } },
    ];
    for (const c of cases) {
      const m = makeCup(spec);
      const parts = cupParts(m, spec);
      expect(bevelEdges(m, c.edges(m, parts), c.d, c.options)).toBe(true);
      expectValidBevel(m);
    }
  });

  it('rounds every edge of a cup without smooth folds', () => {
    for (const { sides, segments } of [
      { sides: 12, segments: 6 },
      { sides: 16, segments: 4 },
      { sides: 48, segments: 4 },
    ]) {
      const m = makeCup({ ...CUP_SPEC, sides });
      const before = volume(m);
      const edges = new ModelIndex(m).edgeList.map((e) => [e.a, e.b] as [number, number]);
      expect(bevelEdges(m, edges, 0.5, { round: true, segments })).toBe(true);
      expectValidBevel(m);
      expect(volume(m)).toBeLessThan(before);
    }
  });

  it('leaves a cup unchanged when a multi-edge bevel fails as a group', () => {
    const spec = CUP_SPEC;
    const m = makeCup(spec);
    const parts = cupParts(m, spec);
    const edges = loopEdges(parts.outerQuads[0].loops);
    const before = m.serialize();
    expect(edges).toHaveLength(4);
    // Each edge works alone at this size, but the four together do not.
    for (const edge of edges) {
      expect(bevelEdges(makeCup(spec), [edge], 5)).toBe(true);
    }
    expect(bevelEdges(m, edges, 5)).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('keeps smooth shading and small distances on thin-walled cups', () => {
    const smoothSpec: CupSpec = { sides: 12, outer: 30, inner: 18, height: 70, floor: 15, smooth: true };
    const baselineFolds = smoothFoldEdges(makeCup(smoothSpec));
    const smooth = makeCup(smoothSpec);
    const smoothParts = cupParts(smooth, smoothSpec);
    expect(
      bevelEdges(smooth, loopEdges(smoothParts.innerQuads[0].loops), 1, { round: true, segments: 6 }),
    ).toBe(true);
    expect(manifoldOK(smooth)).toBe(true);
    expect(windingConsistent(smooth)).toBe(true);
    expect(allFacesPlanar(smooth)).toBe(true);
    expect(smoothFoldEdges(smooth)).toBeLessThanOrEqual(baselineFolds);

    const thinSpec: CupSpec = { sides: 24, outer: 40, inner: 38, height: 80, floor: 10 };
    for (const d of [0.005, 0.015, 0.5]) {
      const m = makeCup(thinSpec);
      const before = volume(m);
      const rim = cupParts(m, thinSpec).rim;
      expect(bevelEdges(m, loopEdges(rim.loops), d, { round: true, segments: 8 })).toBe(true);
      expectValidBevel(m);
      expect(volume(m)).toBeLessThan(before);
    }
  });
});

/** Closed box with a flat rim ring around its top, like the demo boxes. */
function makeBoxWithRim(): {
  m: Model;
  rimId: number;
  rimLoops: number[][];
  topId: number;
  topEdges: [number, number][];
  boxEdges: [number, number][];
} {
  const m = makeBox(24, 36, 48);
  const top = [...m.faces.values()].find((f) => m.faceNormal(f).z > 0.99)!;
  const hole = [...top.loops[0]].reverse();
  const outer = [
    m.addVertex(V(-4, -4, 48)),
    m.addVertex(V(28, -4, 48)),
    m.addVertex(V(28, 40, 48)),
    m.addVertex(V(-4, 40, 48)),
  ];
  const rimId = m.addFace([outer, hole]);
  m.prune();
  const rimLoops = m.faces.get(rimId)!.loops.map((l) => [...l]);
  const edgeSet = new Map<string, [number, number]>();
  for (const f of m.faces.values()) {
    if (f.id === rimId) continue;
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        edgeSet.set(edgeKey(a, b), [a, b]);
      }
    }
  }
  const topLoop = top.loops[0];
  const topEdges = topLoop.map((id, i) => [id, topLoop[(i + 1) % topLoop.length]] as [number, number]);
  return { m, rimId, rimLoops, topId: top.id, topEdges, boxEdges: [...edgeSet.values()] };
}

/** The box part of a box-with-rim model, closed again on its own. */
function boxWithoutRim(m: Model, rimId: number): Model {
  const sub = m.clone();
  sub.faces.delete(rimId);
  sub.prune();
  return sub;
}

/** True when two loops walk the same cycle, up to a starting point. */
function sameLoop(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  return a.some((_, shift) => a.every((id, i) => id === b[(i + shift) % b.length]));
}

describe('bevel on a box with a flat rim ring', () => {
  it('accepts every box edge that the rim shares and refuses rim-only edges', () => {
    const { m, rimId, boxEdges } = makeBoxWithRim();
    for (const [a, b] of boxEdges) expect(canBevelEdge(m, a, b)).toBe(true);
    const rim = m.faces.get(rimId)!;
    const outer = loopEdges([rim.loops[0]]);
    for (const [a, b] of outer) {
      expect(canBevelEdge(m, a, b)).toBe(false);
      const before = m.serialize();
      expect(bevelEdges(m, [[a, b]], 2)).toBe(false);
      expect(m.serialize()).toBe(before);
    }
  });

  it('bevels a top edge shared with the rim and leaves the rim ring unchanged', () => {
    const { m, rimId, rimLoops, topEdges } = makeBoxWithRim();
    const rimVerts = rimLoops.flat();
    expect(bevelEdges(m, [topEdges[0]], 4)).toBe(true);
    expect(m.faces.get(rimId)!.loops).toEqual(rimLoops);
    for (const id of rimVerts) expect(m.vertices.has(id)).toBe(true);
    const sub = boxWithoutRim(m, rimId);
    expectValidBevel(sub);
    expect(volume(sub)).toBeLessThan(24 * 36 * 48);
  });

  it('closes the gap under the rim when the top edges get a large round bevel', () => {
    const { m, rimId, rimLoops, topEdges, topId } = makeBoxWithRim();
    const wallsBefore = [...m.faces.values()]
      .filter((f) => f.id !== rimId && f.id !== topId && Math.abs(m.faceNormal(f).z) < 0.01)
      .map((f) => ({ id: f.id, loop: [...f.loops[0]] }));
    expect(wallsBefore).toHaveLength(4);
    expect(bevelEdges(m, topEdges, 10, { round: true, segments: 6 })).toBe(true);
    // The rim plate stays flat and unchanged.
    expect(m.faces.get(rimId)!.loops).toEqual(rimLoops);
    const idx = new ModelIndex(m);
    // Only the rim's outer loop is open; the hole edges are sealed.
    const open = idx.edgeList.filter((e) => e.faces.length === 1).map((e) => edgeKey(e.a, e.b));
    const outer = loopEdges([rimLoops[0]]).map(([a, b]) => edgeKey(a, b));
    expect(open.sort()).toEqual(outer.sort());
    const centre = new Vector3(12, 18, 0);
    // Each hole edge joins the rim, a full-height wall and a cove strip. The
    // walls still reach the rim plane, so no slot is left under the rim.
    for (const [a, b] of loopEdges([rimLoops[1]])) {
      const rec = idx.edges.get(edgeKey(a, b))!;
      expect(rec.faces).toContain(rimId);
      const others = rec.faces.filter((id) => id !== rimId).map((id) => m.faces.get(id)!);
      expect(others).toHaveLength(2);
      const wall = others.find((f) => !f.smooth)!;
      const cove = others.find((f) => f.smooth)!;
      expect(wall).toBeDefined();
      expect(cove).toBeDefined();
      expect(Math.abs(m.faceNormal(wall).z)).toBeLessThan(0.01);
      // The cove leaves the rim edge at a clear slope, not grazing the wall.
      expect(m.faceNormal(cove).z).toBeGreaterThan(0.3);
      const wallTop = wall.loops[0].filter((id) => Math.abs(m.position(id).z - 48) < 1e-3);
      expect(wallTop.sort()).toEqual([a, b].sort());
      // The strip at the hole edge dips below the rim plane.
      const low = Math.min(...cove.loops[0].map((id) => m.position(id).z));
      expect(low).toBeLessThan(48 - 0.2);
      expect(low).toBeGreaterThan(48 - 3);
    }
    // Every wall keeps its full height and its four original corners.
    for (const w of wallsBefore) {
      const face = m.faces.get(w.id)!;
      expect(face).toBeDefined();
      expect(sameLoop(face.loops[0], w.loop)).toBe(true);
      const zs = face.loops[0].map((id) => m.position(id).z).sort((p, q) => p - q);
      expect(zs).toEqual([0, 0, 48, 48]);
    }
    // The rounded bevel is still there, tucked under the rim as an inward,
    // upward cove so the faces point at a viewer above the rim.
    const strips = [...m.faces.values()].filter((f) => f.smooth);
    expect(strips).toHaveLength(4 * 6);
    for (const f of strips) {
      expect(f.loops[0]).toHaveLength(4);
      const c = new Vector3();
      for (const id of f.loops[0]) c.add(m.position(id));
      c.multiplyScalar(1 / f.loops[0].length);
      const n = m.faceNormal(f);
      expect(n.z).toBeGreaterThan(0.1);
      const inward = centre.clone().sub(c);
      inward.z = 0;
      expect(n.x * inward.x + n.y * inward.y).toBeGreaterThan(0);
      for (const id of f.loops[0]) {
        const p = m.position(id);
        expect(p.z).toBeGreaterThan(38.6);
        expect(p.z).toBeLessThan(48 + 1e-3);
      }
    }
    // The top face drops below the rim, well inside the rim hole.
    expect(m.faceNormal(m.faces.get(topId)!).z).toBeGreaterThan(0.99);
    for (const id of m.faces.get(topId)!.loops[0]) {
      const p = m.position(id);
      expect(p.z).toBeLessThan(48 - 5);
      expect(p.z).toBeGreaterThan(48 - 10.5);
      expect(p.x).toBeGreaterThan(5);
      expect(p.x).toBeLessThan(24 - 5);
      expect(p.y).toBeGreaterThan(5);
      expect(p.y).toBeLessThan(36 - 5);
    }
    // On its own the box is still a clean closed solid. (The strips of two
    // edges meet at a miter fold, so only the flat-fold check is left out.)
    const sub = boxWithoutRim(m, rimId);
    expect(sub.faces.size).toBe(30);
    expect(manifoldOK(sub)).toBe(true);
    expect(windingConsistent(sub)).toBe(true);
    expect(allFacesPlanar(sub)).toBe(true);
    expect(volume(sub)).toBeGreaterThan(0);
    expect(volume(sub)).toBeLessThan(24 * 36 * 48);
  });

  it('bevels every box edge, flat and round, and keeps the rim ring unchanged', () => {
    for (const options of [{}, { round: true, segments: 4 }]) {
      const { m, rimId, rimLoops, boxEdges } = makeBoxWithRim();
      expect(bevelEdges(m, boxEdges, 2, options)).toBe(true);
      expect(m.faces.get(rimId)!.loops).toEqual(rimLoops);
      const sub = boxWithoutRim(m, rimId);
      expectValidBevel(sub);
      expect(volume(sub)).toBeGreaterThan(0);
      expect(volume(sub)).toBeLessThan(24 * 36 * 48);
    }
  });

  it('bevels a side face and a top face selected by their loops', () => {
    const top = makeBoxWithRim();
    expect(bevelEdges(top.m, top.topEdges, 3)).toBe(true);
    expectValidBevel(boxWithoutRim(top.m, top.rimId));
    const side = makeBoxWithRim();
    const sideFace = [...side.m.faces.values()].find(
      (f) => f.id !== side.rimId && side.m.faceNormal(f).y < -0.99,
    )!;
    expect(bevelEdges(side.m, loopEdges(sideFace.loops), 2)).toBe(true);
    expect(side.m.faces.get(side.rimId)!.loops).toEqual(side.rimLoops);
    expectValidBevel(boxWithoutRim(side.m, side.rimId));
  });

  it('refuses an edge where a third face meets at an angle instead of lying flat', () => {
    const m = makeBox(24, 36, 48);
    const e0 = vertexId(m, 0, 0, 48);
    const e1 = vertexId(m, 24, 0, 48);
    const tip = m.addVertex(V(12, -12, 60));
    m.addFace([[e0, e1, tip]]);
    m.prune();
    expect(canBevelEdge(m, e0, e1)).toBe(false);
    const before = m.serialize();
    expect(bevelEdges(m, [[e0, e1]], 2)).toBe(false);
    expect(m.serialize()).toBe(before);
  });
});

/** Open shell with a top flange, a twisted seam and an open skirt bottom, like demo box 2. */
function makeRimShell() {
  const m = new Model();
  const v = (x: number, y: number, z: number): number => m.addVertex(V(x, y, z));
  const a = v(0, 0, 0), b = v(24, 0, 0), c = v(24, 36, 0), d = v(0, 36, 0);
  const e = v(0, 0, 30), f = v(24, 0, 30), g = v(24, 36, 30), h = v(0, 36, 30);
  const i = v(0, 0, 48), j = v(24, 0, 48), k = v(24, 36, 48), l = v(0, 36, 48);
  const m0 = v(-12, -12, 30), n = v(36, -12, 30), o = v(36, 48, 30), p = v(-12, 48, 30);
  const q = v(-12, -12, 48), r = v(36, -12, 48), s = v(36, 48, 48), t = v(-12, 48, 48);
  const floor = m.addFace([[a, d, c, b]]);
  const front = m.addFace([[a, b, f, j, i, e]]);
  const right = m.addFace([[b, c, g, k, j, f]]);
  const back = m.addFace([[c, d, h, l, k, g]]);
  const left = m.addFace([[d, a, e, i, l, h]]);
  const ring = m.addFace([[q, r, s, t], [l, k, j, i]]);
  const skirtFront = m.addFace([[m0, n, r, q]]);
  const skirtRight = m.addFace([[n, o, s, r]]);
  const skirtBack = m.addFace([[o, p, t, s]]);
  const skirtLeft = m.addFace([[p, m0, q, t]]);
  m.prune();
  return {
    m,
    ids: { a, b, c, d, e, f, g, h, i, j, k, l, m0, n, o, p, q, r, s, t },
    faces: { floor, front, right, back, left, ring, skirtFront, skirtRight, skirtBack, skirtLeft },
  };
}

/** True when no edge has more than two faces and every face is flat. */
function shellValid(model: Model): boolean {
  const idx = new ModelIndex(model);
  for (const e of idx.edgeList) {
    if (e.faces.length < 1 || e.faces.length > 2) return false;
  }
  return allFacesPlanar(model) && volume(model) > 0;
}

/** Vertex-point key of a face, to find the same face after a bevel. */
function faceKey(model: Model, face: Face): string {
  const pts = face.loops.flatMap((loop) =>
    loop.map((id) => {
      const p = model.position(id);
      return [p.x, p.y, p.z].map((x) => Math.round(x * 1000) / 1000).join(',');
    }),
  );
  return pts.sort().join('|');
}

function hasFaceWithNormal(model: Model, want: Vector3): boolean {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(want) > 0.999) return true;
  }
  return false;
}

describe('bevel on an open shell with a twisted rim flange', () => {
  it('accepts the rim, wall, floor and skirt edges and refuses the open skirt bottom', () => {
    const { m, ids } = makeRimShell();
    const usable: [number, number][] = [
      [ids.i, ids.j],
      [ids.j, ids.k],
      [ids.k, ids.l],
      [ids.l, ids.i],
      [ids.b, ids.f],
      [ids.f, ids.j],
      [ids.a, ids.b],
      [ids.q, ids.r],
      [ids.n, ids.r],
    ];
    for (const [a, b] of usable) expect(canBevelEdge(m, a, b)).toBe(true);
    expect(canBevelEdge(m, ids.m0, ids.n)).toBe(false);
    const before = m.serialize();
    expect(bevelEdges(m, [[ids.m0, ids.n]], 2)).toBe(false);
    expect(m.serialize()).toBe(before);
  });

  it('bevels a rim hole edge and shows the new face on the top side', () => {
    const { m, ids, faces } = makeRimShell();
    const ringBefore = m.faces.get(faces.ring)!.loops.map((l) => [...l]);
    const outerBefore = ringBefore[0].map((id) => m.position(id).toArray());
    const skirtKeys = [faces.skirtFront, faces.skirtRight, faces.skirtBack, faces.skirtLeft].map((id) =>
      faceKey(m, m.faces.get(id)!),
    );
    expect(bevelEdges(m, [[ids.j, ids.i]], 4)).toBe(true);
    expect(shellValid(m)).toBe(true);
    // The flange keeps its outer loop and faces up; the new chamfer faces up too.
    const ring = [...m.faces.values()].find((f) => {
      const outer = f.loops[0];
      return outer.length === outerBefore.length && outer.every((id, k) => m.position(id).distanceTo(new Vector3().fromArray(outerBefore[k])) < 1e-4);
    });
    expect(ring).toBeDefined();
    expect(m.faceNormal(ring!)).toEqual(expect.objectContaining({}));
    expect(m.faceNormal(ring!).z).toBeGreaterThan(0.99);
    const cove = [...m.faces.values()].find(
      (f) => m.faceNormal(f).z > 0.5 && m.faceNormal(f).z < 0.99 && m.faceNormal(f).y > 0.5,
    );
    expect(cove).toBeDefined();
    // Untouched skirt faces keep their outward normals and flat shading.
    for (const key of skirtKeys) {
      const skirt = [...m.faces.values()].find((f) => faceKey(m, f) === key);
      expect(skirt).toBeDefined();
      expect(m.faceNormal(skirt!).z).toBeCloseTo(0, 5);
    }
  });

  it('bevels the split vertical corner edges and floor edges', () => {
    const { m, ids, faces } = makeRimShell();
    const backKey = faceKey(m, m.faces.get(faces.back)!);
    const leftKey = faceKey(m, m.faces.get(faces.left)!);
    const backNormal = m.faceNormal(m.faces.get(faces.back)!).clone();
    const leftNormal = m.faceNormal(m.faces.get(faces.left)!).clone();
    expect(
      bevelEdges(
        m,
        [
          [ids.b, ids.f],
          [ids.f, ids.j],
        ],
        2,
      ),
    ).toBe(true);
    expect(shellValid(m)).toBe(true);
    const back = [...m.faces.values()].find((f) => faceKey(m, f) === backKey);
    const left = [...m.faces.values()].find((f) => faceKey(m, f) === leftKey);
    expect(back).toBeDefined();
    expect(left).toBeDefined();
    expect(m.faceNormal(back!).dot(backNormal)).toBeGreaterThan(0.999);
    expect(m.faceNormal(left!).dot(leftNormal)).toBeGreaterThan(0.999);
    // The new corner chamfer faces outward, between the front and right walls.
    const chamfer = [...m.faces.values()].find((f) => {
      const n = m.faceNormal(f);
      return n.x > 0.5 && n.y < -0.5 && Math.abs(n.z) < 1e-3;
    });
    expect(chamfer).toBeDefined();

    const floorCase = makeRimShell();
    expect(
      bevelEdges(
        floorCase.m,
        [
          [floorCase.ids.a, floorCase.ids.b],
          [floorCase.ids.b, floorCase.ids.c],
        ],
        2,
      ),
    ).toBe(true);
    expect(shellValid(floorCase.m)).toBe(true);
  });

  it('bevels every edge of a wall face, including the rim hole edge', () => {
    const { m, faces } = makeRimShell();
    const frontEdges = loopEdges(m.faces.get(faces.front)!.loops);
    expect(frontEdges).toHaveLength(6);
    expect(bevelEdges(m, frontEdges, 1.5)).toBe(true);
    expect(shellValid(m)).toBe(true);
    expect(hasFaceWithNormal(m, V(0, 0, 1))).toBe(true);
  });

  it('turns a beveled wall corner at the rim hole toward the hole', () => {
    // The wall faces run past the rim, so above the split corner the face is
    // the inside wall of the hole. A round or flat bevel there must face the
    // hole, not the outside of the wall below (that showed as a red fillet nub).
    for (const options of [{}, { round: true, segments: 4 }]) {
      for (const corner of [0, 24]) {
        const { m, faces } = makeRimShell();
        const frontEdges = loopEdges(m.faces.get(faces.front)!.loops);
        expect(bevelEdges(m, frontEdges, 4, options)).toBe(true);
        expect(shellValid(m)).toBe(true);
        const inX = corner === 0 ? 1 : -1;
        let checked = 0;
        for (const f of m.faces.values()) {
          const pts = f.loops.flat().map((id) => m.position(id));
          if (pts.some((p) => p.z < 29.999)) continue;
          if (pts.some((p) => Math.abs(p.x - corner) > 6 || p.y > 6)) continue;
          const n = m.faceNormal(f);
          expect(n.x * inX).toBeGreaterThan(-1e-6);
          expect(n.y).toBeGreaterThan(-1e-6);
          checked++;
        }
        expect(checked).toBeGreaterThan(1);
      }
    }
  });

  it('bevels the flange rim flat and round, and flange outer and skirt edges', () => {
    for (const options of [{}, { round: true, segments: 4 }]) {
      const { m, ids } = makeRimShell();
      const rim = [
        [ids.i, ids.j],
        [ids.j, ids.k],
        [ids.k, ids.l],
        [ids.l, ids.i],
      ] as [number, number][];
      expect(bevelEdges(m, rim, 1.5, options)).toBe(true);
      expect(shellValid(m)).toBe(true);
      expect(smoothFoldEdges(m)).toBe(0);
    }
    for (const options of [{}, { round: true, segments: 3 }]) {
      const { m, ids, faces } = makeRimShell();
      const ringKey = faceKey(m, m.faces.get(faces.ring)!);
      const edges: [number, number][] = [
        [ids.q, ids.r],
        [ids.n, ids.r],
        [ids.s, ids.t],
        [ids.p, ids.t],
      ];
      expect(bevelEdges(m, edges, 1.5, options)).toBe(true);
      expect(shellValid(m)).toBe(true);
      expect(smoothFoldEdges(m)).toBe(0);
      expect([...m.faces.values()].some((f) => faceKey(m, f) === ringKey)).toBe(false);
    }
  });

  it('keeps a flat face that touches the walls only at its corners', () => {
    // Like the demo membrane between the walls of box 2: no shared edges, but
    // it uses the wall corner points at mid height.
    const cases = [
      (s: ReturnType<typeof makeRimShell>) => [
        [s.ids.b, s.ids.f],
        [s.ids.f, s.ids.j],
      ] as [number, number][],
      (s: ReturnType<typeof makeRimShell>) => loopEdges(s.m.faces.get(s.faces.front)!.loops),
    ];
    for (const pick of cases) {
      const shell = makeRimShell();
      shell.m.addFace([[shell.ids.e, shell.ids.f, shell.ids.g, shell.ids.h]]);
      shell.m.prune();
      const membrane = [...shell.m.faces.values()].find((f) => f.loops[0].length === 4 && f.loops.length === 1 && f.loops[0].includes(shell.ids.f))!;
      expect(membrane).toBeDefined();
      const loops = membrane.loops.map((l) => [...l]);
      expect(bevelEdges(shell.m, pick(shell), 2)).toBe(true);
      expect(shell.m.faces.get(membrane.id)!.loops).toEqual(loops);
      for (const [id, x, y, z] of [
        [shell.ids.e, 0, 0, 30],
        [shell.ids.f, 24, 0, 30],
        [shell.ids.g, 24, 36, 30],
        [shell.ids.h, 0, 36, 30],
      ] as [number, number, number, number][]) {
        const v = shell.m.vertices.get(id);
        expect(v).toBeDefined();
        expect(v!.x).toBeCloseTo(x, 5);
        expect(v!.y).toBeCloseTo(y, 5);
        expect(v!.z).toBeCloseTo(z, 5);
      }
      expect(shellValid(shell.m)).toBe(true);
    }
  });

  it('refuses a lone flat face with no neighbours', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 24));
    const b = m.addVertex(V(24, 0, 24));
    const c = m.addVertex(V(24, 36, 24));
    const d = m.addVertex(V(0, 36, 24));
    m.addFace([[a, b, c, d]]);
    m.prune();
    for (const [x, y] of [[a, b], [b, c], [c, d], [d, a]] as [number, number][]) {
      expect(canBevelEdge(m, x, y)).toBe(false);
      expect(bevelEdges(m, [[x, y]], 2)).toBe(false);
    }
    expect(m.faces.size).toBe(1);
  });
});
