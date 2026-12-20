import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three';
import { arrange, pointInPoly, signedArea, type Pt } from '../src/core/arrange2d';
import { inferSnap, projectToScreen } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model, newellNormal } from '../src/core/model';
import {
  addBox,
  addLooseEdge,
  addRectFace,
  drawLineOnFace,
  drawRectOnFace,
  tryCloseLooseFace,
  vertexNearOrAdd,
} from '../src/core/ops';
import { clampPushDistance, pushPull } from '../src/core/pushpull';
import {
  rotateSelection,
  scaleSelection,
  selectionBounds,
  translateSelection,
} from '../src/core/transform';
import { formatLength, parseLength, parseLengthList } from '../src/core/units';
import {
  copyExtrudedCylinder,
  expectClosedShell,
  expectFlatFaces,
  expectWallNormalsOutward,
  ringArea,
  uvAtVertex,
} from './geometry-helpers';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function rect(x0: number, y0: number, x1: number, y1: number): Pt[] {
  return [
    { x: x0, y: y0 },
    { x: x1, y: y0 },
    { x: x1, y: y1 },
    { x: x0, y: y1 },
  ];
}

function volume(model: Model, excludeFaceId?: number): number {
  const index = new ModelIndex(model);
  let v = 0;
  for (const t of index.tris) {
    if (t.faceId === excludeFaceId) continue;
    v += t.a.dot(new Vector3().crossVectors(t.b, t.c)) / 6;
  }
  return v;
}

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  return m;
}

function faceByNormal(model: Model, dir: Vector3): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(dir) > 0.99) return f.id;
  }
  throw new Error('face not found');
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

/** Draw a square loop with four lines on the top face of a 24 x 36 x 48 box. */
function topWithInnerLoop(m: Model, x0 = 7, y0 = 13, x1 = 17, y1 = 23): { inner: number; ring: number } {
  const top = faceByNormal(m, V(0, 0, 1));
  const z = 48;
  const pts = [V(x0, y0, z), V(x1, y0, z), V(x1, y1, z), V(x0, y1, z)];
  let fid = top;
  let ids: number[] = [top];
  for (let i = 0; i < 4; i++) {
    const res = drawLineOnFace(m, fid, pts[i], pts[(i + 1) % 4]);
    expect(res.changed).toBe(true);
    ids = res.faceIds;
    if (i < 3) {
      expect(res.faceIds).toHaveLength(1);
      fid = res.faceIds[0];
    }
  }
  const idx = new ModelIndex(m);
  const inner = ids.find((id) => idx.faces.get(id)!.area < 150)!;
  const ring = ids.find((id) => idx.faces.get(id)!.area > 150)!;
  expect(inner).toBeDefined();
  expect(ring).toBeDefined();
  return { inner, ring };
}

describe('units', () => {
  it('parses inches and feet', () => {
    expect(parseLength('48"')).toBe(48);
    expect(parseLength("4'")).toBe(48);
    expect(parseLength("3' 6\"")).toBe(42);
    expect(parseLength("3'6")).toBe(42);
    expect(parseLength("3.5'")).toBe(42);
    expect(parseLength('48in')).toBe(48);
    expect(parseLength('4ft')).toBe(48);
    expect(parseLength('24')).toBe(24);
    expect(parseLength('-6"')).toBe(-6);
    expect(parseLength("-2' 6")).toBe(-30);
    expect(parseLength('')).toBeNull();
    expect(parseLength('abc')).toBeNull();
    expect(parseLength('12 inches')).toBe(12);
  });

  it('parses lists of lengths', () => {
    expect(parseLengthList('24, 36, 48')).toEqual([24, 36, 48]);
    expect(parseLengthList("2', 3', 4'")).toEqual([24, 36, 48]);
    expect(parseLengthList('24 36 48')).toEqual([24, 36, 48]);
    expect(parseLengthList('24,,36')).toBeNull();
    expect(parseLengthList('')).toBeNull();
  });

  it('formats lengths as feet and inches', () => {
    expect(formatLength(48)).toBe("4'");
    expect(formatLength(42)).toBe("3' 6\"");
    expect(formatLength(6)).toBe('6"');
    expect(formatLength(-18)).toBe("-1' 6\"");
    expect(formatLength(0)).toBe('0"');
  });
});

describe('arrange2d', () => {
  it('splits a square with one line', () => {
    const res = arrange([rect(0, 0, 10, 10)], [{ a: { x: 5, y: 0 }, b: { x: 5, y: 10 } }]);
    expect(res.regions).toHaveLength(2);
    expect(res.loose).toHaveLength(0);
    const areas = res.regions.map((r) => signedArea(r.outer)).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(50);
    expect(areas[1]).toBeCloseTo(50);
  });

  it('splits a square with two crossing lines into four faces', () => {
    const res = arrange(
      [rect(0, 0, 10, 10)],
      [
        { a: { x: 0, y: 0 }, b: { x: 10, y: 10 } },
        { a: { x: 10, y: 0 }, b: { x: 0, y: 10 } },
      ],
    );
    expect(res.regions).toHaveLength(4);
    for (const r of res.regions) expect(signedArea(r.outer)).toBeCloseTo(25);
    expect(res.loose).toHaveLength(0);
  });

  it('keeps a dangling line as a loose segment', () => {
    const res = arrange([rect(0, 0, 10, 10)], [{ a: { x: 5, y: 0 }, b: { x: 5, y: 5 } }]);
    expect(res.regions).toHaveLength(1);
    expect(signedArea(res.regions[0].outer)).toBeCloseTo(100);
    expect(res.loose).toHaveLength(1);
  });

  it('splits a face with a closed loop inside into a ring and an inner face', () => {
    const loop = rect(3, 3, 7, 7);
    const extras = loop.map((p, i) => ({ a: p, b: loop[(i + 1) % loop.length] }));
    const res = arrange([rect(0, 0, 10, 10)], extras);
    expect(res.regions).toHaveLength(2);
    const inner = res.regions.find((r) => r.holes.length === 0)!;
    const ring = res.regions.find((r) => r.holes.length === 1)!;
    expect(ring).toBeDefined();
    expect(inner).toBeDefined();
    expect(signedArea(inner.outer)).toBeCloseTo(16);
    expect(signedArea(ring.outer) + signedArea(ring.holes[0])).toBeCloseTo(84);
  });

  it('leaves the face unchanged when the line lies on the boundary', () => {
    const res = arrange([rect(0, 0, 10, 10)], [{ a: { x: 0, y: 0 }, b: { x: 10, y: 0 } }]);
    expect(res.regions).toHaveLength(1);
    expect(signedArea(res.regions[0].outer)).toBeCloseTo(100);
    expect(res.loose).toHaveLength(0);
  });

  it('pointInPoly works for inside and outside points', () => {
    expect(pointInPoly({ x: 5, y: 5 }, rect(0, 0, 10, 10))).toBe(true);
    expect(pointInPoly({ x: 15, y: 5 }, rect(0, 0, 10, 10))).toBe(false);
  });
});

describe('box', () => {
  it('creates a closed box with outward faces', () => {
    const m = makeBox(24, 36, 48);
    expect(m.faces.size).toBe(6);
    expect(m.vertices.size).toBe(8);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
    const center = V(12, 18, 24);
    for (const f of m.faces.values()) {
      const fi = new ModelIndex(m).faces.get(f.id)!;
      expect(fi.normal.dot(fi.centroid.clone().sub(center))).toBeGreaterThan(0);
    }
  });

  it('accepts negative sizes', () => {
    const m = new Model();
    addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), -24, -36, -48);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
  });
});

describe('pushPull', () => {
  it('pulls the top face of a box out and pushes it back in', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    expect(pushPull(m, top, 12)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(volume(m)).toBeCloseTo(24 * 36 * 60);
    expect(pushPull(m, top, -18)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(volume(m)).toBeCloseTo(24 * 36 * 42);
  });

  it('extrudes a scaled top face with straight walls and keeps the flare below', () => {
    const m = makeBox(72, 72, 60);
    const top = faceByNormal(m, V(0, 0, 1));
    const sel = { faces: [top], edges: [] };
    const center = selectionBounds(m, sel)!.center;
    expect(scaleSelection(m, sel, center, 1.23, { x: true, y: true, z: false })).toBe(true);
    expect(pushPull(m, top, 60)).toBe(true);
    expect(m.faces.size).toBe(10);
    expect(m.vertices.size).toBe(12);
    expect(manifoldOK(m)).toBe(true);
    // Every face must stay flat: all its vertices lie on its plane.
    for (const f of m.faces.values()) {
      const n = m.faceNormal(f);
      const p0 = m.position(f.loops[0][0]);
      for (const loop of f.loops) {
        for (const id of loop) {
          expect(Math.abs(m.position(id).sub(p0).dot(n))).toBeLessThan(1e-6);
        }
      }
    }
    // Four new vertical walls connect the old top ring (z=60) to the new top (z=120).
    const walls = [...m.faces.values()].filter((f) => Math.abs(m.faceNormal(f).z) < 1e-6);
    expect(walls).toHaveLength(4);
    for (const w of walls) {
      for (const loop of w.loops) {
        for (const id of loop) expect(m.position(id).z).toBeGreaterThanOrEqual(60 - 1e-6);
      }
    }
    // Volume: the lower frustum (z=0..60) plus the straight prism above it (z=60..120).
    const a0 = 72 * 72;
    const a1 = 72 * 1.23 * (72 * 1.23);
    expect(volume(m)).toBeCloseTo((60 / 3) * (a0 + a1 + Math.sqrt(a0 * a1)) + a1 * 60, 4);
  });

  it('keeps copy-extruded cylinder walls flat when the top is scaled outward', () => {
    const { m, firstTop, top } = copyExtrudedCylinder();
    expect(m.faces.size).toBe(51);
    const walls = [...m.faces.values()].filter((f) => Math.abs(m.faceNormal(f).z) < 1e-6);
    expect(walls).toHaveLength(48);
    const wall = walls[0];
    const wallLoop = [...wall.loops[0]];
    expect(wallLoop).toHaveLength(6);
    const wallVerts = new Set(wallLoop);
    const seamVerts = wallLoop.filter((id) => Math.abs(m.position(id).z - 48) < 1e-6);
    expect(seamVerts).toHaveLength(2);
    wall.materialId = 'paint';
    wall.smooth = true;
    wall.smoothness = 0.4;
    wall.uvTransform = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    wall.uvProjected = true;
    wall.uvAuto = true;

    const sel = { faces: [top], edges: [] };
    const center = selectionBounds(m, sel)!.center;
    expect(scaleSelection(m, sel, center, 1.5, { x: true, y: true, z: false })).toBe(true);

    // The 48 merged walls split along the hidden ring into 96 flat quads.
    expect(m.faces.size).toBe(99);
    expect(m.vertices.size).toBe(144);
    expectFlatFaces(m);
    const wallPieces = [...m.faces.values()].filter(
      (f) => f.loops[0].length === 4 && f.loops[0].every((id) => wallVerts.has(id)),
    );
    expect(wallPieces).toHaveLength(2);
    for (const piece of wallPieces) {
      expect(piece.materialId).toBe('paint');
      expect(piece.smooth).toBe(true);
      expect(piece.smoothness).toBeCloseTo(0.4, 6);
      expect(piece.uvTransform).toBeDefined();
      expect(piece.uvProjected).toBe(true);
      expect(piece.uvAuto).toBe(true);
    }
    const index = new ModelIndex(m);
    for (const id of seamVerts) {
      const uvA = uvAtVertex(index, wallPieces[0].id, id)!;
      const uvB = uvAtVertex(index, wallPieces[1].id, id)!;
      expect(uvA[0]).toBeCloseTo(uvB[0], 5);
      expect(uvA[1]).toBeCloseTo(uvB[1], 5);
    }
    // Lower walls stay straight; the top ring flares from radius 24 to 36.
    const lowerWalls = [...m.faces.values()].filter(
      (f) =>
        f.loops[0].length === 4 &&
        f.loops[0].every((id) => m.position(id).z <= 48 + 1e-6),
    );
    expect(lowerWalls).toHaveLength(48);
    for (const f of lowerWalls) {
      for (const id of f.loops[0]) {
        const p = m.position(id);
        expect(Math.hypot(p.x, p.y)).toBeCloseTo(24, 6);
      }
    }
    const topRing = m.faces.get(top)!.loops[0].map((id) => m.position(id));
    expect(topRing).toHaveLength(48);
    expect(m.faceNormal(m.faces.get(top)!).z).toBeGreaterThan(0.99);
    for (const p of topRing) {
      expect(p.z).toBeCloseTo(72, 6);
      expect(Math.hypot(p.x, p.y)).toBeCloseTo(36, 6);
    }
    expectWallNormalsOutward(m, center);
    expectClosedShell(m, [firstTop]);
    const frustum = (r0: number, r1: number, h: number) =>
      (h / 3) * (ringArea(r0) + ringArea(r1) + Math.sqrt(ringArea(r0) * ringArea(r1)));
    const expectedVolume = (topRadius: number) =>
      ringArea(24) * 48 + frustum(24, topRadius, 24);
    expect(volume(m, firstTop)).toBeCloseTo(expectedVolume(36), 3);

    // Scaling the same top face again keeps both wall bands flat.
    expect(scaleSelection(m, sel, selectionBounds(m, sel)!.center, 1.2)).toBe(true);
    expect(m.faces.size).toBe(99);
    expectFlatFaces(m);
    for (const id of m.faces.get(top)!.loops[0]) {
      const p = m.position(id);
      expect(Math.hypot(p.x, p.y)).toBeCloseTo(36 * 1.2, 6);
    }
    expect(volume(m, firstTop)).toBeCloseTo(expectedVolume(36 * 1.2), 3);
  });

  it('keeps copy-extruded cylinder walls flat when the top scales on one axis', () => {
    const { m, firstTop, top } = copyExtrudedCylinder();
    const sel = { faces: [top], edges: [] };
    const center = selectionBounds(m, sel)!.center;
    const before = m.faces.get(top)!.loops[0].map((id) => ({ id, p: m.position(id) }));

    // Skew upper quads split into flat triangles.
    expect(scaleSelection(m, sel, center, 1.5, { x: true, y: false, z: false })).toBe(true);
    expect(m.faces.size).toBe(147);
    expect(m.vertices.size).toBe(144);
    expectFlatFaces(m);
    expectClosedShell(m, [firstTop]);
    for (const { id, p } of before) {
      const q = m.position(id);
      expect(q.x).toBeCloseTo(p.x * 1.5, 6);
      expect(q.y).toBeCloseTo(p.y, 6);
      expect(q.z).toBeCloseTo(p.z, 6);
    }
    expect(volume(m, firstTop)).toBeGreaterThan(0);
  });

  it('keeps copy-extruded cylinder walls flat when the top face moves sideways', () => {
    const { m, firstTop, top } = copyExtrudedCylinder();
    const sel = { faces: [top], edges: [] };
    expect(translateSelection(m, sel, V(12, 0, 0))).toBe(true);

    // The 48 merged walls split along the hidden ring into 96 flat quads.
    expect(m.faces.size).toBe(99);
    expect(m.vertices.size).toBe(144);
    expectFlatFaces(m);
    expectClosedShell(m, [firstTop]);
    const topRing = m.faces.get(top)!.loops[0].map((id) => m.position(id));
    expect(topRing.every((p) => Math.abs(p.z - 72) < 1e-6)).toBe(true);
    expect(topRing.reduce((sum, p) => sum + p.x, 0) / topRing.length).toBeCloseTo(12, 6);
    expect(topRing.reduce((sum, p) => sum + p.y, 0) / topRing.length).toBeCloseTo(0, 6);
    const upperWalls = [...m.faces.values()].filter(
      (f) =>
        f.loops[0].length === 4 && f.loops[0].some((id) => m.position(id).z > 60),
    );
    expect(upperWalls).toHaveLength(48);
    expect(volume(m, firstTop)).toBeCloseTo(ringArea(24) * 72, 3);

    // Moving the top straight up keeps the walls flat and adds no faces.
    expect(translateSelection(m, sel, V(0, 0, 12))).toBe(true);
    expect(m.faces.size).toBe(99);
    expectFlatFaces(m);
  });

  it('keeps copy-extruded cylinder walls flat when the top face rotates', () => {
    for (const axis of [V(0, 0, 1), V(1, 0, 0)]) {
      const { m, firstTop, top } = copyExtrudedCylinder();
      const wall = [...m.faces.values()].find((f) => f.loops[0].length === 6)!;
      const wallVerts = new Set(wall.loops[0]);
      wall.materialId = 'glass';
      wall.smooth = true;
      wall.smoothness = 0.6;
      const sel = { faces: [top], edges: [] };
      const center = selectionBounds(m, sel)!.center;
      const angle = Math.PI / 12;
      const topBefore = m.faces.get(top)!.loops[0].map((id) => ({ id, p: m.position(id) }));
      expect(rotateSelection(m, sel, center, axis, angle)).toBe(true);

      // Lower walls stay flat quads; the 48 twisted upper quads become 96 triangles.
      expect(m.faces.size).toBe(147);
      expect(m.vertices.size).toBe(144);
      expectFlatFaces(m);
      const lowerWalls = [...m.faces.values()].filter(
        (f) =>
          f.loops[0].length === 4 && f.loops[0].every((id) => m.position(id).z <= 48 + 1e-6),
      );
      expect(lowerWalls).toHaveLength(48);
      const triangles = [...m.faces.values()].filter((f) => f.loops[0].length === 3);
      expect(triangles).toHaveLength(96);
      const topLoop = m.faces.get(top)!.loops[0];
      expect(topLoop).toHaveLength(48);
      for (const { id, p } of topBefore) {
        const expected = p.clone().sub(center).applyAxisAngle(axis, angle).add(center);
        const actual = m.position(id);
        expect(actual.x).toBeCloseTo(expected.x, 5);
        expect(actual.y).toBeCloseTo(expected.y, 5);
        expect(actual.z).toBeCloseTo(expected.z, 5);
      }
      const expectedNormal = V(0, 0, 1).applyAxisAngle(axis, angle);
      expect(m.faceNormal(m.faces.get(top)!).dot(expectedNormal)).toBeGreaterThan(1 - 1e-9);
      const wallPieces = [...m.faces.values()].filter(
        (f) => f.loops[0].length < 48 && f.loops[0].every((id) => wallVerts.has(id)),
      );
      expect(wallPieces).toHaveLength(3);
      for (const piece of wallPieces) {
        expect(piece.materialId).toBe('glass');
        expect(piece.smooth).toBe(true);
        expect(piece.smoothness).toBeCloseTo(0.6, 6);
      }
      expectWallNormalsOutward(m, center);
      expectClosedShell(m, [firstTop]);
      expect(volume(m, firstTop)).toBeGreaterThan(0);
    }
  });

  it('keeps a bent face with a hole flat without filling the hole', () => {
    const m = new Model();
    const outer = rect(0, 0, 48, 48).map((p) => m.addVertex(V(p.x, p.y, 0)));
    const hole = rect(12, 12, 36, 36)
      .reverse()
      .map((p) => m.addVertex(V(p.x, p.y, 0)));
    m.addFace([outer, hole]);

    expect(translateSelection(m, { faces: [], edges: [[outer[0], outer[1]]] }, V(0, 0, 12))).toBe(
      true,
    );
    expect(m.faces.size).toBeGreaterThan(1);
    expectFlatFaces(m);
    const area = [...m.faces.values()].reduce((sum, f) => {
      const pts = f.loops[0].map((id) => m.position(id));
      return sum + Math.abs(newellNormal(pts).z / 2);
    }, 0);
    expect(area).toBeCloseTo(48 * 48 - 24 * 24, 4);
  });

  it('keeps copy-extruded cylinder walls flat through move, rotate and scale', () => {
    const { m, firstTop, top } = copyExtrudedCylinder();
    const sel = { faces: [top], edges: [] };
    expect(translateSelection(m, sel, V(12, 0, 0))).toBe(true);
    expect(m.faces.size).toBe(99);
    let center = selectionBounds(m, sel)!.center;
    expect(rotateSelection(m, sel, center, V(0, 0, 1), Math.PI / 12)).toBe(true);
    expect(m.faces.size).toBe(147);
    center = selectionBounds(m, sel)!.center;
    expect(scaleSelection(m, sel, center, 1.5)).toBe(true);
    expect(m.faces.size).toBe(147);
    center = selectionBounds(m, sel)!.center;
    expect(rotateSelection(m, sel, center, V(0, 0, 1), Math.PI / 12)).toBe(true);
    expect(m.faces.size).toBe(147);
    expectFlatFaces(m);
    expectClosedShell(m, [firstTop]);
    expect(center.x).toBeCloseTo(12, 6);
    expect(center.y).toBeCloseTo(0, 6);
    const topRing = m.faces.get(top)!.loops[0].map((id) => m.position(id));
    for (const p of topRing) {
      expect(p.z).toBeCloseTo(72, 6);
      expect(Math.hypot(p.x - center.x, p.y - center.y)).toBeCloseTo(36, 6);
    }
  });

  it('turns a free face on the ground into a closed solid when pulled', () => {
    const m = new Model();
    const ids = rect(0, 0, 48, 48).map((p) => m.addVertex(V(p.x, p.y, 0)));
    const fid = m.addFace([ids]);
    expect(pushPull(m, fid, 48)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(volume(m)).toBeCloseTo(48 * 48 * 48);
  });

  it('only moves a free face when pushed back', () => {
    const m = new Model();
    const ids = rect(0, 0, 48, 48).map((p) => m.addVertex(V(p.x, p.y, 0)));
    const fid = m.addFace([ids]);
    expect(pushPull(m, fid, -12)).toBe(true);
    expect(m.faces.size).toBe(1);
    const fi = new ModelIndex(m).faces.get(fid)!;
    expect(fi.normal.z).toBeCloseTo(1);
    expect(fi.centroid.z).toBeCloseTo(-12);
  });

  it('extrudes a circle-like polygon with a hole', () => {
    const m = new Model();
    const outer = rect(0, 0, 40, 40).map((p) => m.addVertex(V(p.x, p.y, 0)));
    const hole = rect(10, 10, 30, 30)
      .reverse()
      .map((p) => m.addVertex(V(p.x, p.y, 0)));
    const fid = m.addFace([outer, hole]);
    expect(pushPull(m, fid, 20)).toBe(true);
    expect(m.faces.size).toBe(10);
    expect(volume(m)).toBeCloseTo((40 * 40 - 20 * 20) * 20);
  });

  it('does nothing for zero distance', () => {
    const m = makeBox();
    const top = faceByNormal(m, V(0, 0, 1));
    expect(pushPull(m, top, 0)).toBe(false);
  });


  it('pushes a triangle on the front face through to the back face (clean cut)', () => {
    const m = makeBox(24, 36, 48);
    const front = faceByNormal(m, V(0, -1, 0));
    const res = drawLineOnFace(m, front, V(0, 0, 24), V(24, 0, 48));
    expect(res.changed).toBe(true);
    expect(res.faceIds).toHaveLength(2);
    const index = new ModelIndex(m);
    const tri = res.faceIds.find((id) => index.faces.get(id)!.area < 400)!;
    expect(index.faces.get(tri)!.area).toBeCloseTo(288);
    // Pushing past the back face stops at its plane.
    expect(clampPushDistance(m, tri, -52)).toBeCloseTo(-36);
    expect(clampPushDistance(m, tri, -10)).toBeCloseTo(-10);
    expect(pushPull(m, tri, -52)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(m.vertices.size).toBe(8);
    expect(manifoldOK(m)).toBe(true);
    // The box is sliced into a prism of the remaining quad on the front face (area 864).
    expect(volume(m)).toBeCloseTo((24 * 48 - 288) * 36);
    for (const v of m.vertices.values()) expect(v.y).toBeLessThanOrEqual(36 + 1e-6);
  });

  it('pushes a triangle on the front face inward by a small distance (recess)', () => {
    const m = makeBox(24, 36, 48);
    const front = faceByNormal(m, V(0, -1, 0));
    const res = drawLineOnFace(m, front, V(0, 0, 24), V(24, 0, 48));
    const index = new ModelIndex(m);
    const tri = res.faceIds.find((id) => index.faces.get(id)!.area < 400)!;
    expect(pushPull(m, tri, -10)).toBe(true);
    expect(m.faces.size).toBe(8);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 288 * 10);
    const pushed = new ModelIndex(m).faces.get(tri)!;
    expect(pushed.centroid.y).toBeCloseTo(10);
    expect(pushed.normal.y).toBeCloseTo(-1);
    expect(pushed.area).toBeCloseTo(288);
  });

  it('raises half of the top, steps it down, and heals the top when pushed flush', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    const res = drawLineOnFace(m, top, V(12, 0, 48), V(12, 36, 48));
    const half = res.faceIds.find((id) => new ModelIndex(m).faces.get(id)!.centroid.x > 12)!;

    // Step up by 12, then down by 6 (step of 6).
    expect(pushPull(m, half, 12)).toBe(true);
    expect(m.faces.size).toBe(8);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 + 12 * 36 * 12);
    expect(pushPull(m, half, -6)).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 + 12 * 36 * 6);
    expect(m.faces.size).toBe(8);

    // Push below the other half: the step flips sides.
    expect(pushPull(m, half, -18)).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(12 * 36 * 48 + 12 * 36 * 36);
    expect(m.faces.size).toBe(8);

    // Push back up flush: the seam wall vanishes and the top is one face again.
    expect(pushPull(m, half, 12)).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
    const after = new ModelIndex(m);
    const tops = [...after.faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(tops).toHaveLength(1);
    expect(tops[0].area).toBeCloseTo(24 * 36);
    expect(tops[0].face.loops).toHaveLength(1);
  });

  it('closes four lines on the top face into an inner face and a ring with a hole', () => {
    const m = makeBox(24, 36, 48);
    const { inner, ring } = topWithInnerLoop(m);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    expect(m.vertices.size).toBe(12);
    const idx = new ModelIndex(m);
    expect(idx.faces.get(inner)!.area).toBeCloseTo(100);
    expect(idx.faces.get(ring)!.area).toBeCloseTo(24 * 36 - 100);
    expect(idx.faces.get(ring)!.face.loops).toHaveLength(2);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
  });

  it('pushes an inner loop face inward into a recessed pocket, then through the bottom', () => {
    const m = makeBox(24, 36, 48);
    const { inner, ring } = topWithInnerLoop(m);
    expect(pushPull(m, inner, -10)).toBe(true);
    expect(m.faces.size).toBe(11);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 - 100 * 10);
    const pocket = new ModelIndex(m).faces.get(inner)!;
    expect(pocket.centroid.z).toBeCloseTo(38);
    expect(pocket.normal.z).toBeCloseTo(1);
    expect(pocket.area).toBeCloseTo(100);

    // Keep pushing: it reaches the bottom face and opens a clean hole.
    expect(clampPushDistance(m, inner, -60)).toBeCloseTo(-38);
    expect(pushPull(m, inner, -60)).toBe(true);
    expect(pushPull(m, inner, -5)).toBe(false);
    expect(m.faces.size).toBe(10);
    expect(m.vertices.size).toBeLessThanOrEqual(20);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo((24 * 36 - 100) * 48);
    for (const v of m.vertices.values()) {
      expect(v.z).toBeGreaterThanOrEqual(-1e-6);
      expect(v.z).toBeLessThanOrEqual(48 + 1e-6);
    }
    const after = new ModelIndex(m);
    expect(after.faces.get(ring)!.area).toBeCloseTo(24 * 36 - 100);
    expect(after.faces.get(ring)!.face.loops).toHaveLength(2);
    const bottoms = [...after.faces.values()].filter((fi) => fi.normal.z < -0.99);
    expect(bottoms).toHaveLength(1);
    expect(bottoms[0].face.loops).toHaveLength(2);
    expect(bottoms[0].area).toBeCloseTo(24 * 36 - 100);
  });

  it('pushes an inner loop face through the whole box in one move', () => {
    const m = makeBox(24, 36, 48);
    const { inner } = topWithInnerLoop(m);
    expect(clampPushDistance(m, inner, -60)).toBeCloseTo(-48);
    expect(clampPushDistance(m, inner, -20)).toBeCloseTo(-20);
    expect(pushPull(m, inner, -60)).toBe(true);
    expect(m.faces.size).toBe(10);
    expect(m.vertices.size).toBe(16);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo((24 * 36 - 100) * 48);
    const after = new ModelIndex(m);
    const bottoms = [...after.faces.values()].filter((fi) => fi.normal.z < -0.99);
    expect(bottoms).toHaveLength(1);
    expect(bottoms[0].face.loops).toHaveLength(2);
    expect(bottoms[0].area).toBeCloseTo(24 * 36 - 100);
    const walls = [...after.faces.values()].filter((fi) => Math.abs(fi.normal.z) < 0.01 && fi.area < 1000);
    expect(walls).toHaveLength(4);
    for (const fi of walls) expect(fi.area).toBeCloseTo(10 * 48);
  });

  it('heals the top and bottom faces when a side face is pushed onto a tunnel wall', () => {
    const m = makeBox(24, 36, 48);
    const { inner } = topWithInnerLoop(m);
    expect(pushPull(m, inner, -60)).toBe(true);
    expect(m.faces.size).toBe(10);
    expect(manifoldOK(m)).toBe(true);

    // Push the front face onto the tunnel wall at y = 13.
    const front = faceByNormal(m, V(0, -1, 0));
    expect(clampPushDistance(m, front, -20)).toBeCloseTo(-13);
    expect(pushPull(m, front, -20)).toBe(true);
    expect(m.faces.size).toBe(10);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo((24 * 23 - 100) * 48);

    // The tunnel now opens at the front face: top and bottom are single notched faces.
    const after = new ModelIndex(m);
    const tops = [...after.faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(tops).toHaveLength(1);
    expect(tops[0].face.loops).toHaveLength(1);
    expect(tops[0].face.loops[0]).toHaveLength(8);
    expect(tops[0].area).toBeCloseTo(24 * 23 - 100);
    const bottoms = [...after.faces.values()].filter((fi) => fi.normal.z < -0.99);
    expect(bottoms).toHaveLength(1);
    expect(bottoms[0].face.loops).toHaveLength(1);
    expect(bottoms[0].face.loops[0]).toHaveLength(8);
    expect(bottoms[0].area).toBeCloseTo(24 * 23 - 100);
    expect(m.vertices.size).toBe(16);
    // Three tunnel walls remain: at x = 7, x = 17 and y = 23.
    const tunnelWalls = [...after.faces.values()].filter(
      (fi) => Math.abs(fi.normal.z) < 0.01 && Math.abs(fi.area - 480) < 1e-6,
    );
    expect(tunnelWalls).toHaveLength(3);
    for (const v of m.vertices.values()) {
      expect(v.y).toBeGreaterThanOrEqual(13 - 1e-6);
      expect(v.y).toBeLessThanOrEqual(36 + 1e-6);
    }
  });

  it('splits the top and bottom into two faces when both side faces sit on tunnel walls', () => {
    const m = makeBox(24, 36, 48);
    const { inner } = topWithInnerLoop(m);
    expect(pushPull(m, inner, -60)).toBe(true);

    // Push the front face onto the tunnel wall at y = 13.
    const front = faceByNormal(m, V(0, -1, 0));
    expect(pushPull(m, front, -20)).toBe(true);
    expect(manifoldOK(m)).toBe(true);

    // Push the back face onto the opposite tunnel wall at y = 23.
    const back = faceByNormal(m, V(0, 1, 0));
    expect(clampPushDistance(m, back, -20)).toBeCloseTo(-13);
    expect(pushPull(m, back, -20)).toBe(true);
    expect(m.faces.size).toBe(12);
    expect(m.vertices.size).toBe(16);
    expect(manifoldOK(m)).toBe(true);
    // Two separate 7 x 10 x 48 blocks remain.
    expect(volume(m)).toBeCloseTo(2 * 7 * 10 * 48);
    const after = new ModelIndex(m);
    for (const sign of [1, -1]) {
      const caps = [...after.faces.values()].filter((fi) => fi.normal.z * sign > 0.99);
      expect(caps).toHaveLength(2);
      for (const cap of caps) {
        expect(cap.face.loops).toHaveLength(1);
        expect(cap.face.loops[0]).toHaveLength(4);
        expect(cap.area).toBeCloseTo(7 * 10);
      }
    }
  });

  it('pulls an inner loop face outward into a protrusion, then heals when pushed back', () => {
    const m = makeBox(24, 36, 48);
    const { inner, ring } = topWithInnerLoop(m);
    expect(pushPull(m, inner, 12)).toBe(true);
    expect(m.faces.size).toBe(11);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 + 100 * 12);
    const after = new ModelIndex(m);
    expect(after.faces.get(inner)!.centroid.z).toBeCloseTo(60);
    expect(after.faces.get(inner)!.area).toBeCloseTo(100);
    expect(after.faces.get(inner)!.face.loops).toHaveLength(1);
    expect(after.faces.get(ring)!.area).toBeCloseTo(24 * 36 - 100);
    expect(after.faces.get(ring)!.face.loops).toHaveLength(2);
    expect(Math.max(...[...m.vertices.values()].map((v) => v.z))).toBeCloseTo(60);

    // Push the protrusion back down flush: walls vanish, top heals into one face.
    expect(pushPull(m, inner, -12)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(m.vertices.size).toBe(8);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
    const tops = [...new ModelIndex(m).faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(tops).toHaveLength(1);
    expect(tops[0].area).toBeCloseTo(24 * 36);
    expect(tops[0].face.loops).toHaveLength(1);
  });

  it('pushes the whole top face of a box down to the bottom and removes it', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    expect(clampPushDistance(m, top, -60)).toBeCloseTo(-48);
    expect(pushPull(m, top, -60)).toBe(true);
    expect(m.faces.size).toBe(0);
    expect(m.vertices.size).toBe(0);
  });

  it('keeps the original face in copy mode when pulling out', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    expect(pushPull(m, top, 12, { copy: true })).toBe(true);
    // The new side walls fold into the box sides; the old top stays as a partition.
    expect(m.faces.size).toBe(7);
    const idx = new ModelIndex(m);
    const ups = [...idx.faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(ups).toHaveLength(2);
    const old = ups.find((fi) => Math.abs(fi.centroid.z - 48) < 1e-6)!;
    const raised = ups.find((fi) => Math.abs(fi.centroid.z - 60) < 1e-6)!;
    expect(old.face.id).toBe(top);
    expect(old.area).toBeCloseTo(24 * 36);
    expect(old.face.loops).toHaveLength(1);
    expect(raised.area).toBeCloseTo(24 * 36);
    const sides = [...idx.faces.values()].filter((fi) => Math.abs(fi.normal.z) < 0.01);
    expect(sides).toHaveLength(4);
    for (const side of sides) expect(Math.abs(side.normal.x) > 0.99 ? side.area : 0).toBeCloseTo(Math.abs(side.normal.x) > 0.99 ? 36 * 60 : 0);
    for (const side of sides) if (Math.abs(side.normal.y) > 0.99) expect(side.area).toBeCloseTo(24 * 60);
    expect(Math.max(...[...m.vertices.values()].map((v) => v.z))).toBeCloseTo(60);
    expect(Math.min(...[...m.vertices.values()].map((v) => v.z))).toBeCloseTo(0);

    // Copy mode has no effect when pushing inward.
    const m2 = makeBox(24, 36, 48);
    const top2 = faceByNormal(m2, V(0, 0, 1));
    expect(pushPull(m2, top2, -12, { copy: true })).toBe(true);
    expect(m2.faces.size).toBe(6);
    expect(volume(m2)).toBeCloseTo(24 * 36 * 36);
  });
});

describe('lines on faces', () => {
  it('splits the top face of a box with a diagonal line', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    const res = drawLineOnFace(m, top, V(0, 0, 48), V(24, 36, 48));
    expect(res.changed).toBe(true);
    expect(res.faceIds).toHaveLength(2);
    expect(m.faces.size).toBe(7);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
  });

  it('keeps a dangling line as a loose edge and keeps the face', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    const res = drawLineOnFace(m, top, V(0, 0, 48), V(12, 18, 48));
    expect(res.changed).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(m.looseEdges).toHaveLength(1);
  });

  it('does nothing for a line along an existing edge', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    const res = drawLineOnFace(m, top, V(0, 0, 48), V(24, 0, 48));
    expect(res.changed).toBe(false);
    expect(m.faces.size).toBe(6);
    expect(m.looseEdges).toHaveLength(0);
  });

  it('clips a line that runs past the face outline', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    const res = drawLineOnFace(m, top, V(12, 0, 48), V(12, 100, 48));
    expect(res.changed).toBe(true);
    expect(res.faceIds).toHaveLength(2);
    expect(m.faces.size).toBe(7);
  });

  it('adds boundary split points to the neighbouring faces, so a half can be pulled', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    const res = drawLineOnFace(m, top, V(12, 0, 48), V(12, 36, 48));
    expect(res.changed).toBe(true);
    expect(res.faceIds).toHaveLength(2);
    expect(m.faces.size).toBe(7);

    // Front (y = 0) and back (y = 36) faces now carry the split points.
    const front = [...m.faces.values()].find((f) => m.faceNormal(f).y < -0.99)!;
    expect(front.loops[0]).toHaveLength(5);
    const back = [...m.faces.values()].find((f) => m.faceNormal(f).y > 0.99)!;
    expect(back.loops[0]).toHaveLength(5);

    // Pull the right half (x from 12 to 24) up by 12.
    const index = new ModelIndex(m);
    const half = res.faceIds.find((id) => index.faces.get(id)!.centroid.x > 12)!;
    expect(pushPull(m, half, 12)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 + 12 * 36 * 12);
    // 6 original faces + 1 for the split top + 1 wall along the split line.
    expect(m.faces.size).toBe(8);
    // The front face is one flat polygon again (it now has the step shape).
    const frontAfter = [...m.faces.values()].find((f) => m.faceNormal(f).y < -0.99)!;
    const frontInfo = new ModelIndex(m).faces.get(frontAfter.id)!;
    expect(frontInfo.area).toBeCloseTo(24 * 48 + 12 * 12);
  });

  it('splits a free ground face into two and extrudes one half', () => {
    const m = new Model();
    const ids = rect(0, 0, 40, 20).map((p) => m.addVertex(V(p.x, p.y, 0)));
    const fid = m.addFace([ids]);
    const res = drawLineOnFace(m, fid, V(20, 0, 0), V(20, 20, 0));
    expect(res.changed).toBe(true);
    expect(res.faceIds).toHaveLength(2);
    const half = res.faceIds[0];
    expect(pushPull(m, half, 10)).toBe(true);
    // Two ground faces + 4 walls, and the pulled face is now the top at z = 10.
    expect(m.faces.size).toBe(6);
    const after = new ModelIndex(m);
    const tops = [...after.faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(tops).toHaveLength(2);
    expect(Math.max(...tops.map((fi) => fi.centroid.z))).toBeCloseTo(10);
    expect(Math.min(...tops.map((fi) => fi.centroid.z))).toBeCloseTo(0);
  });
});

describe('snap', () => {
  it('snaps the cursor to the world origin near the centre of the axes', () => {
    const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
    camera.position.set(130, -170, 130);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    const vp = { camera, left: 0, top: 0, width: 800, height: 600 };
    const sp = projectToScreen(V(0, 0, 0), camera, vp);
    const m = new Model();
    const index = new ModelIndex(m);

    const near = inferSnap(m, index, camera, vp, sp.x + 3, sp.y - 2);
    expect(near?.kind).toBe('origin');
    expect(near?.label).toBe('Origin');
    expect(near?.point.toArray()).toEqual([0, 0, 0]);
    expect(near?.screen.x).toBeCloseTo(sp.x, 6);
    expect(near?.screen.y).toBeCloseTo(sp.y, 6);

    const far = inferSnap(m, index, camera, vp, sp.x + 80, sp.y + 60);
    expect(far?.kind).toBe('ground');
  });
});

describe('rectangle faces', () => {
  it('draws a rectangle inside the top face and extrudes it with push/pull', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    expect(drawRectOnFace(m, top, V(7, 13, 48), V(1, 0, 0), V(0, 1, 0), 10, 10)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48);
    const idx = new ModelIndex(m);
    const inner = [...idx.faces.values()].find((fi) => fi.normal.z > 0.99 && Math.abs(fi.area - 100) < 1e-6)!;
    const ring = [...idx.faces.values()].find((fi) => fi.normal.z > 0.99 && fi.area > 100)!;
    expect(ring.area).toBeCloseTo(24 * 36 - 100);
    expect(ring.face.loops).toHaveLength(2);
    expect(pushPull(m, inner.face.id, 12)).toBe(true);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(24 * 36 * 48 + 100 * 12);
  });

  it('draws a rectangle at a corner of a face and shares the boundary edges', () => {
    const m = makeBox(24, 36, 48);
    const top = faceByNormal(m, V(0, 0, 1));
    expect(drawRectOnFace(m, top, V(0, 0, 48), V(1, 0, 0), V(0, 1, 0), 12, 12)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    const idx = new ModelIndex(m);
    const areas = [...idx.faces.values()]
      .filter((fi) => fi.normal.z > 0.99)
      .map((fi) => fi.area)
      .sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(144);
    expect(areas[1]).toBeCloseTo(24 * 36 - 144);
  });

  it('adds a free rectangle face and extrudes it into a closed solid', () => {
    const m = new Model();
    expect(addRectFace(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 12, 18, V(0, 0, -1))).toBe(true);
    expect(m.faces.size).toBe(1);
    expect(m.looseEdges).toHaveLength(0);
    const fid = [...m.faces.values()][0].id;
    const fi = new ModelIndex(m).faces.get(fid)!;
    expect(fi.normal.z).toBeCloseTo(1);
    expect(fi.area).toBeCloseTo(216);
    expect(pushPull(m, fid, 24)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(manifoldOK(m)).toBe(true);
    expect(volume(m)).toBeCloseTo(216 * 24);
  });

  it('adds a rectangle face that shares an edge with an existing face', () => {
    const m = new Model();
    const ids = rect(0, 0, 24, 24).map((p) => m.addVertex(V(p.x, p.y, 0)));
    m.addFace([ids]);
    expect(addRectFace(m, V(24, 0, 0), V(1, 0, 0), V(0, 1, 0), 24, 24, V(0, 0, -1))).toBe(true);
    expect(m.faces.size).toBe(2);
    expect(m.looseEdges).toHaveLength(0);
    const idx = new ModelIndex(m);
    const areas = [...idx.faces.values()].map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(576);
    expect(areas[1]).toBeCloseTo(576);
    const shared = idx.edgeList.find((e) => e.faces.length === 2);
    expect(shared).toBeDefined();
  });
});

describe('loose edges make faces', () => {
  it('closes a square drawn with loose lines and extrudes it', () => {
    const m = new Model();
    const viewDir = V(0, 0, -1);
    const pts = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)];
    let ids = pts.map((p) => vertexNearOrAdd(m, p));
    for (let i = 0; i < 4; i++) {
      const a = ids[i];
      const b = ids[(i + 1) % 4];
      expect(addLooseEdge(m, a, b)).toBe(true);
      tryCloseLooseFace(m, a, b, viewDir);
    }
    expect(m.looseEdges).toHaveLength(0);
    expect(m.faces.size).toBe(1);
    const face = [...m.faces.values()][0];
    const fi = new ModelIndex(m).faces.get(face.id)!;
    expect(fi.normal.z).toBeCloseTo(1);
    expect(pushPull(m, face.id, 24)).toBe(true);
    expect(m.faces.size).toBe(6);
    expect(volume(m)).toBeCloseTo(24 * 24 * 24);
  });

  it('closes a loose arc chain against an existing face edge and splits that edge', () => {
    const m = makeBox(24, 24, 24);
    const top = faceByNormal(m, V(0, 0, 1));
    const right = faceByNormal(m, V(1, 0, 0));
    const viewDir = V(-1, 0, 0);
    const pts = [V(24, 0, 24), V(24, 1, 26), V(24, 4, 26.5), V(24, 6, 24)];
    const ids = pts.map((p) => vertexNearOrAdd(m, p));
    for (let i = 0; i < ids.length - 1; i++) {
      expect(addLooseEdge(m, ids[i], ids[i + 1])).toBe(true);
      tryCloseLooseFace(m, ids[i], ids[i + 1], viewDir);
    }
    expect(m.looseEdges).toHaveLength(0);
    expect(m.faces.size).toBe(7);
    const idx = new ModelIndex(m);
    const newFace = [...idx.faces.values()].find((fi) => fi.normal.x > 0.99 && fi.area < 100)!;
    expect(newFace).toBeDefined();
    expect(newFace.area).toBeGreaterThan(10);
    const endId = ids[ids.length - 1];
    expect(m.faces.get(top)!.loops.some((loop) => loop.includes(endId))).toBe(true);
    expect(m.faces.get(right)!.loops.some((loop) => loop.includes(endId))).toBe(true);
  });

  it('does not make a face over an existing coplanar face', () => {
    const m = makeBox(24, 24, 24);
    const a = vertexNearOrAdd(m, V(0, 0, 24));
    const b = vertexNearOrAdd(m, V(24, 24, 24));
    expect(addLooseEdge(m, a, b)).toBe(true);
    expect(tryCloseLooseFace(m, a, b, V(0, 0, -1))).toBeNull();
    expect(m.faces.size).toBe(6);
    expect(m.looseEdges).toHaveLength(1);
  });

  it('does not close a loop that is not flat', () => {
    const m = new Model();
    const viewDir = V(0, 0, -1);
    const pts = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 5), V(0, 24, 0)];
    const ids = pts.map((p) => vertexNearOrAdd(m, p));
    for (let i = 0; i < 4; i++) {
      const a = ids[i];
      const b = ids[(i + 1) % 4];
      addLooseEdge(m, a, b);
      tryCloseLooseFace(m, a, b, viewDir);
    }
    expect(m.faces.size).toBe(0);
    expect(m.looseEdges).toHaveLength(4);
  });
});
