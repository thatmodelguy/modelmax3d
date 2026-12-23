import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { bevelEdges } from '../src/core/bevel';
import { followMe } from '../src/core/follow';
import { frameFromNormal, Model } from '../src/core/model';
import { ModelIndex } from '../src/core/indexing';
import {
  faceUvCenter,
  rotateUvTransform,
  skpUvBasis,
  unmapPlanePoint,
} from '../src/core/meshGeometry';
import { addBox, addCircleFace } from '../src/core/ops';
import { pushPull } from '../src/core/pushpull';
import { assignAutoPaintedUvs, type AutoUvOptions } from '../src/core/uvUnwrap';
import pillarWallFixture from './fixtures/notched-pillar-wall.json?raw';

function autoOptions(): AutoUvOptions {
  return {
    materialOf: (face) => face.materialId,
    textureMaterialIds: new Set(['tex']),
  };
}

function buildOctagonPrism(): Model {
  const model = new Model();
  addCircleFace(
    model,
    new Vector3(0, 0, 0),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    30,
    new Vector3(0, 0, -1),
    8,
  );
  model.prune();
  const faceId = [...model.faces.keys()][0];
  pushPull(model, faceId, 60);
  model.prune();
  return model;
}

function buildRoundedCylinder(): Model {
  const model = new Model();
  const segments = 48;
  const half = Math.PI / segments;
  // Offset the circle by half a facet so some side facets face the world axes,
  // like the rounded cylinders made in the viewport.
  const u = new Vector3(Math.cos(half), Math.sin(half), 0);
  const v = new Vector3(-Math.sin(half), Math.cos(half), 0);
  addCircleFace(
    model,
    new Vector3(0, 0, 0),
    u,
    v,
    50,
    new Vector3(0, 0, -1),
    segments,
  );
  model.prune();
  const faceId = [...model.faces.keys()][0];
  pushPull(model, faceId, 84);
  model.prune();
  const edges = new ModelIndex(model).edgeList.map(
    (edge) => [edge.a, edge.b] as [number, number],
  );
  expect(bevelEdges(model, edges, 20, { round: true, segments: 4 })).toBe(true);
  model.prune();
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

function addProfileFace(model: Model, points: Vector3[]): number {
  const ids = points.map((p) => {
    const near = model.findVertexNear(p, 1e-4);
    return near !== null ? near : model.addVertex(p);
  });
  return model.addFace([ids]);
}

function buildCone(): Model {
  const model = new Model();
  const radius = 30;
  const height = 60;
  addCircleFace(
    model,
    new Vector3(0, 0, 0),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    radius,
    new Vector3(0, 0, -1),
    48,
  );
  model.prune();
  const circle = [...model.faces.values()][0];
  const loop = circle.loops[0];
  const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
  const profileId = addProfileFace(model, [
    new Vector3(0, 0, 0),
    new Vector3(radius, 0, 0),
    new Vector3(0, 0, height),
  ]);
  model.prune();
  expect(followMe(model, profileId, edges)).toEqual({ ok: true });
  model.prune();
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

function buildSphere(): Model {
  const model = new Model();
  const radius = 28;
  const rings = 14;
  addCircleFace(
    model,
    new Vector3(0, 0, radius),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    radius,
    new Vector3(0, 0, -1),
    48,
  );
  model.prune();
  const circle = [...model.faces.values()][0];
  const loop = circle.loops[0];
  const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
  const profile: Vector3[] = [];
  for (let i = 0; i <= rings; i++) {
    const angle = -Math.PI / 2 + (Math.PI * i) / rings;
    profile.push(
      new Vector3(radius * Math.cos(angle), 0, radius + radius * Math.sin(angle)),
    );
  }
  const profileId = addProfileFace(model, profile);
  model.prune();
  expect(followMe(model, profileId, edges)).toEqual({ ok: true });
  model.prune();
  // The original equator circle is an internal disk, not part of the skin.
  model.removeFace(circle.id);
  model.prune();
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

function buildHorizontalCylinder(): Model {
  const model = new Model();
  const radius = 26;
  const length = 76;
  addCircleFace(
    model,
    new Vector3(-length / 2, 0, radius),
    new Vector3(0, 1, 0),
    new Vector3(0, 0, 1),
    radius,
    new Vector3(-1, 0, 0),
    48,
  );
  model.prune();
  const faceId = [...model.faces.keys()][0];
  pushPull(model, faceId, length);
  model.prune();
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

function buildHexagonalPrism(): Model {
  const model = new Model();
  addCircleFace(
    model,
    new Vector3(0, 0, 0),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    26,
    new Vector3(0, 0, -1),
    6,
  );
  model.prune();
  const faceId = [...model.faces.keys()][0];
  pushPull(model, faceId, 46);
  model.prune();
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

function buildTaperedVase(): Model {
  const model = new Model();
  const baseRadius = 14;
  addCircleFace(
    model,
    new Vector3(0, 0, 0),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    baseRadius,
    new Vector3(0, 0, -1),
    48,
  );
  model.prune();
  const circle = [...model.faces.values()][0];
  const loop = circle.loops[0];
  const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
  const profile = [
    [0, 0],
    [14, 0],
    [17, 5],
    [23, 15],
    [24, 24],
    [22, 32],
    [16, 41],
    [11, 47],
    [11, 52],
    [0, 52],
  ].map(([r, z]) => new Vector3(r, 0, z));
  const profileId = addProfileFace(model, profile);
  model.prune();
  expect(followMe(model, profileId, edges)).toEqual({ ok: true });
  model.prune();
  expect(model.faces.has(circle.id)).toBe(false);
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

function buildTaperedBarrel(): Model {
  const model = new Model();
  const bottomRadius = 28;
  addCircleFace(
    model,
    new Vector3(0, 0, 0),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    bottomRadius,
    new Vector3(0, 0, -1),
    48,
  );
  model.prune();
  const circle = [...model.faces.values()][0];
  const loop = circle.loops[0];
  const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
  const profileId = addProfileFace(model, [
    new Vector3(0, 0, 0),
    new Vector3(bottomRadius, 0, 0),
    new Vector3(16, 0, 50),
    new Vector3(0, 0, 50),
  ]);
  model.prune();
  expect(followMe(model, profileId, edges)).toEqual({ ok: true });
  model.prune();
  for (const face of model.faces.values()) face.materialId = 'tex';
  return model;
}

/** Local cell aspect (1 = square) and UV density from one affine face transform. */
function uvMetric(
  model: Model,
  faceId: number,
): { aspect: number; areaScale: number } {
  const t = model.faces.get(faceId)!.uvTransform!;
  const det = t[0] * t[4] - t[1] * t[3];
  const fro = t[0] * t[0] + t[1] * t[1] + t[3] * t[3] + t[4] * t[4];
  const spread = Math.sqrt(Math.max(0, fro * fro - 4 * det * det));
  const sMax = Math.sqrt((fro + spread) / 2);
  const sMin = Math.sqrt(Math.max(0, (fro - spread) / 2));
  return {
    aspect: sMin > 1e-12 ? sMax / sMin : Infinity,
    areaScale: Math.abs(det) > 1e-12 ? 1 / Math.abs(det) : Infinity,
  };
}

function uvArea(
  model: Model,
  index: ModelIndex,
  faceId: number,
): number {
  const loop = model.faces.get(faceId)!.loops[0];
  const points = loop.map((vid) => texturePointAt(model, index, faceId, vid));
  let area2 = 0;
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    area2 += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area2) / 2;
}

function textureAxes(
  model: Model,
  index: ModelIndex,
  faceId: number,
): { u: Vector3; v: Vector3 } {
  const face = model.faces.get(faceId)!;
  const info = index.faces.get(faceId)!;
  const t = face.uvTransform!;
  const basis = skpUvBasis(info.normal);
  return {
    u: basis.xr.clone().multiplyScalar(t[0]).addScaledVector(basis.yr, t[1]).normalize(),
    v: basis.xr.clone().multiplyScalar(t[3]).addScaledVector(basis.yr, t[4]).normalize(),
  };
}

function texturePointAt(
  model: Model,
  index: ModelIndex,
  faceId: number,
  vertexId: number,
): { x: number; y: number } {
  const face = model.faces.get(faceId)!;
  const info = index.faces.get(faceId)!;
  const basis = skpUvBasis(info.normal);
  const p = model.position(vertexId);
  return unmapPlanePoint(face.uvTransform!, p.dot(basis.xr), p.dot(basis.yr));
}

function buildCylinderPatch(segments: number, rows: number): Model {
  const model = new Model();
  const radius = 10;
  const step = (Math.PI * 2) / segments;
  const ring: number[][] = [];
  for (let r = 0; r <= rows; r++) {
    const ids: number[] = [];
    for (let c = 0; c < segments; c++) {
      const a = c * step;
      ids.push(
        model.addVertex({
          x: radius * Math.cos(a),
          y: radius * Math.sin(a),
          z: r * 12,
        }),
      );
    }
    ring.push(ids);
  }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < segments; c++) {
      const n = (c + 1) % segments;
      model.addFace(
        [[ring[r][c], ring[r][n], ring[r + 1][n], ring[r + 1][c]]],
        true,
        1,
        'tex',
      );
    }
  }
  return model;
}

function loadNotchedPillarWall(): Model {
  const data = JSON.parse(pillarWallFixture) as {
    vertices: [number, number, number][];
    faces: Array<{ loops: number[][] }>;
  };
  const model = new Model();
  const ids = data.vertices.map(([x, y, z]) => model.addVertex({ x, y, z }));
  for (const face of data.faces) {
    model.addFace(
      face.loops.map((loop) => loop.map((i) => ids[i])),
      true,
      1,
      'tex',
    );
  }
  return model;
}

describe('automatic painted UVs', () => {
  it('keeps the notched pillar wall free of stretched, flipped, or split UVs', () => {
    const model = loadNotchedPillarWall();
    const index = new ModelIndex(model);
    const changed = assignAutoPaintedUvs(model, index, {
      ...autoOptions(),
      onlyFaces: new Set([1]),
    });
    expect(changed).toHaveLength(96);
    for (const id of changed) {
      const face = model.faces.get(id)!;
      expect(face.uvAuto).toBe(true);
      expect(face.uvTransform).toHaveLength(9);
      const t = face.uvTransform!;
      expect(t.every(Number.isFinite)).toBe(true);
      const a = t[0];
      const b = t[1];
      const c = t[3];
      const d = t[4];
      const det = a * d - b * c;
      const trace = a * a + b * b + c * c + d * d;
      const spread = Math.sqrt(Math.max(0, trace * trace - 4 * det * det));
      const sMax = Math.sqrt((trace + spread) / 2);
      const sMin = Math.sqrt(Math.max(0, (trace - spread) / 2));
      expect(det).toBeGreaterThan(0);
      expect(sMax).toBeLessThan(1.3);
      expect(sMin).toBeGreaterThan(0.95);
    }
    // Shared edges agree except the two cut-seam edges. Small fit differences
    // from the per-face affine transforms are fine; large jumps are not.
    let sharedEdges = 0;
    let largeJumps = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      sharedEdges++;
      let maxJump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, edge.faces[0], vid);
        const b = texturePointAt(model, index, edge.faces[1], vid);
        maxJump = Math.max(maxJump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (maxJump > 5) largeJumps++;
    }
    expect(sharedEdges).toBe(144);
    expect(largeJumps).toBeLessThanOrEqual(2);
  });

  it('unwraps a curved open cylinder patch continuously', () => {
    const model = buildCylinderPatch(8, 2);
    const index = new ModelIndex(model);
    const changed = assignAutoPaintedUvs(model, index, autoOptions());
    expect(changed).toHaveLength(16);
    for (const face of model.faces.values()) {
      expect(face.uvAuto).toBe(true);
      expect(face.uvTransform).toHaveLength(9);
      const m = face.uvTransform!;
      const det = m[0] * m[4] - m[3] * m[1];
      expect(det).toBeGreaterThan(0);
    }
    // Texture coordinates agree across every shared edge except the cut seam.
    const segments = 8;
    const column = (faceId: number) => (faceId - 1) % segments;
    const row = (faceId: number) => Math.floor((faceId - 1) / segments);
    let checked = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      const cutSeam =
        row(fa) === row(fb) && Math.abs(column(fa) - column(fb)) === segments - 1;
      if (cutSeam) continue;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        expect(a.x).toBeCloseTo(b.x, 5);
        expect(a.y).toBeCloseTo(b.y, 5);
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(20);
  });

  it('keeps the default projection on planar patches', () => {
    const model = new Model();
    const ids = [
      model.addVertex({ x: 0, y: 0, z: 0 }),
      model.addVertex({ x: 10, y: 0, z: 0 }),
      model.addVertex({ x: 20, y: 0, z: 0 }),
      model.addVertex({ x: 20, y: 10, z: 0 }),
      model.addVertex({ x: 10, y: 10, z: 0 }),
      model.addVertex({ x: 0, y: 10, z: 0 }),
    ];
    model.addFace([[ids[0], ids[1], ids[3], ids[5]]], true, 1, 'tex');
    model.addFace([[ids[1], ids[2], ids[3]]], true, 1, 'tex');
    const index = new ModelIndex(model);
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toHaveLength(0);
    for (const face of model.faces.values()) {
      expect(face.uvAuto).toBeUndefined();
      expect(face.uvTransform).toBeUndefined();
    }
  });

  it('pre-rotates a painted face texture around its center and restores it at zero angle', () => {
    const model = new Model();
    const ids = [
      model.addVertex({ x: 0, y: 0, z: 0 }),
      model.addVertex({ x: 40, y: 0, z: 0 }),
      model.addVertex({ x: 40, y: 30, z: 0 }),
      model.addVertex({ x: 0, y: 30, z: 0 }),
    ];
    const faceId = model.addFace([[ids[0], ids[1], ids[2], ids[3]]], false, 1, 'tex');
    const face = model.faces.get(faceId)!;
    const index = new ModelIndex(model);
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toHaveLength(0);
    face.uvAutoRotation = Math.PI / 2;
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toEqual([faceId]);
    expect(face.uvAuto).toBe(true);
    const center = faceUvCenter(model, face, new Vector3(0, 0, 1));
    const expected = rotateUvTransform(
      [1, 0, 0, 0, 1, 0, 0, 0, 1],
      Math.PI / 2,
      center.x,
      center.y,
    );
    expect(face.uvTransform).toHaveLength(9);
    face.uvTransform!.forEach((value, i) => expect(value).toBeCloseTo(expected[i], 6));
    delete face.uvAutoRotation;
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toEqual([faceId]);
    expect(face.uvAuto).toBeUndefined();
    expect(face.uvTransform).toBeUndefined();
  });

  it('rotates an auto-wrapped texture without opening seams', () => {
    const base = buildHorizontalCylinder();
    const baseIndex = new ModelIndex(base);
    expect(assignAutoPaintedUvs(base, baseIndex, autoOptions())).toHaveLength(base.faces.size);
    const turned = base.clone();
    const angle = Math.PI / 6;
    for (const face of turned.faces.values()) face.uvAutoRotation = angle;
    const turnedIndex = new ModelIndex(turned);
    expect(assignAutoPaintedUvs(turned, turnedIndex, autoOptions())).toHaveLength(turned.faces.size);

    const isCap = (id: number) => Math.abs(turnedIndex.faces.get(id)!.normal.x) > 0.999;
    let checkedEdges = 0;
    let seamEdges = 0;
    for (const edge of turnedIndex.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (isCap(fa) || isCap(fb)) continue;
      let baseJump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(base, baseIndex, fa, vid);
        const b = texturePointAt(base, baseIndex, fb, vid);
        baseJump = Math.max(baseJump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (baseJump > 1) {
        seamEdges++;
        continue;
      }
      checkedEdges++;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(turned, turnedIndex, fa, vid);
        const b = texturePointAt(turned, turnedIndex, fb, vid);
        expect(a.x).toBeCloseTo(b.x, 4);
        expect(a.y).toBeCloseTo(b.y, 4);
      }
    }
    expect(checkedEdges).toBeGreaterThan(10);
    expect(seamEdges).toBeLessThanOrEqual(2);

    let checkedFaces = 0;
    for (const face of turned.faces.values()) {
      if (isCap(face.id)) continue;
      const before = textureAxes(base, baseIndex, face.id);
      const after = textureAxes(turned, turnedIndex, face.id);
      const turnedAngle = Math.atan2(
        after.u.dot(before.v),
        after.u.dot(before.u),
      );
      expect(turnedAngle).toBeCloseTo(angle, 2);
      checkedFaces++;
    }
    expect(checkedFaces).toBeGreaterThan(10);
  });

  it('falls back to a box-style world projection on closed patches', () => {
    const model = buildCylinderPatch(8, 4);
    // Close both ends of the tube by merging the first and last rings.
    const map = new Map<number, number>();
    for (const face of model.faces.values()) {
      for (const loop of face.loops) {
        for (const id of loop) {
          if (map.has(id)) continue;
          const v = model.vertices.get(id)!;
          const match = [...model.vertices.values()].find(
            (other) =>
              other.id <= id &&
              Math.abs(other.x - v.x) < 1e-6 &&
              Math.abs(other.y - v.y) < 1e-6 &&
              Math.abs(other.z - (v.z % 48)) < 1e-6,
          );
          map.set(id, match?.id ?? id);
        }
      }
    }
    for (const face of model.faces.values()) {
      face.loops = face.loops.map((loop) => loop.map((id) => map.get(id)!));
    }
    model.prune();
    const index = new ModelIndex(model);
    const changed = assignAutoPaintedUvs(model, index, autoOptions());
    expect(changed.length).toBeGreaterThan(0);
    for (const face of model.faces.values()) {
      expect(face.uvAuto).toBe(true);
      expect(face.uvTransform).toHaveLength(9);
    }
  });

  it('projects a closed rounded bevel box with upright box-face grids', () => {
    const model = new Model();
    addBox(
      model,
      new Vector3(0, 0, 0),
      new Vector3(1, 0, 0),
      new Vector3(0, 1, 0),
      new Vector3(0, 0, 1),
      24,
      36,
      48,
    );
    model.prune();
    const edges = new ModelIndex(model).edgeList.map((e) => [e.a, e.b] as [number, number]);
    expect(bevelEdges(model, edges, 4, { round: true, segments: 4 })).toBe(true);
    model.prune();
    for (const face of model.faces.values()) face.materialId = 'tex';
    const index = new ModelIndex(model);
    const changed = assignAutoPaintedUvs(model, index, autoOptions());
    expect(changed).toHaveLength(model.faces.size);
    expect(model.faces.size).toBeGreaterThan(100);

    const dominantKey = (n: Vector3): string => {
      const ax = Math.abs(n.x);
      const ay = Math.abs(n.y);
      const az = Math.abs(n.z);
      if (ax >= ay && ax >= az) return n.x >= 0 ? '+x' : '-x';
      if (ay >= ax && ay >= az) return n.y >= 0 ? '+y' : '-y';
      return n.z >= 0 ? '+z' : '-z';
    };
    const directionOf = (key: string): Vector3 => {
      if (key === '+x') return new Vector3(1, 0, 0);
      if (key === '-x') return new Vector3(-1, 0, 0);
      if (key === '+y') return new Vector3(0, 1, 0);
      if (key === '-y') return new Vector3(0, -1, 0);
      if (key === '+z') return new Vector3(0, 0, 1);
      return new Vector3(0, 0, -1);
    };
    const keyByFace = new Map<number, string>();
    let flatSides = 0;
    let flatCaps = 0;
    let bevelFaces = 0;
    for (const face of model.faces.values()) {
      const info = index.faces.get(face.id)!;
      const transform = face.uvTransform!;
      expect(face.uvAuto).toBe(true);
      expect(transform).toHaveLength(9);
      expect(transform.every(Number.isFinite)).toBe(true);
      // One box-axis projection per face, not a skewed perspective view.
      expect(transform[2]).toBeCloseTo(0, 12);
      expect(transform[5]).toBeCloseTo(0, 12);
      expect(transform[8]).toBeCloseTo(1, 12);
      const key = dominantKey(info.normal);
      keyByFace.set(face.id, key);
      const frame = frameFromNormal(new Vector3(), directionOf(key));
      const loop = face.loops[0];
      const uv = loop.map((vid) => texturePointAt(model, index, face.id, vid));
      for (let i = 0; i < loop.length; i++) {
        const p = model.position(loop[i]);
        expect(uv[i].x).toBeCloseTo(p.dot(frame.u), 4);
        expect(uv[i].y).toBeCloseTo(p.dot(frame.v), 4);
      }
      let area2 = 0;
      for (let i = 0; i < loop.length; i++) {
        const a = uv[i];
        const b = uv[(i + 1) % loop.length];
        area2 += a.x * b.y - b.x * a.y;
      }
      expect(area2).toBeGreaterThan(1e-6);
      const flatAxis =
        Math.abs(info.normal.x) > 0.9999
          ? 'x'
          : Math.abs(info.normal.y) > 0.9999
            ? 'y'
            : Math.abs(info.normal.z) > 0.9999
              ? 'z'
              : null;
      if (flatAxis && info.area > 100) {
        const axes = textureAxes(model, index, face.id);
        expect(Math.abs(uvArea(model, index, face.id) / info.area - 1)).toBeLessThan(1e-4);
        if (flatAxis === 'z') {
          flatCaps++;
          expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
          expect(Math.abs(axes.v.z)).toBeLessThan(1e-6);
        } else {
          flatSides++;
          expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
          expect(axes.v.z).toBeGreaterThan(0.999);
        }
      } else {
        bevelFaces++;
      }
    }
    expect(flatSides).toBe(4);
    expect(flatCaps).toBe(2);
    expect(bevelFaces).toBeGreaterThan(0);

    // Faces in the same axis region share one projection without a seam.
    // Seams appear only where the nearest box axis changes on the bevels.
    let sameAxisEdges = 0;
    let seamEdges = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      const ka = keyByFace.get(fa);
      const kb = keyByFace.get(fb);
      if (!ka || !kb) continue;
      if (ka === kb) {
        sameAxisEdges++;
        for (const vid of [edge.a, edge.b]) {
          const a = texturePointAt(model, index, fa, vid);
          const b = texturePointAt(model, index, fb, vid);
          expect(a.x).toBeCloseTo(b.x, 4);
          expect(a.y).toBeCloseTo(b.y, 4);
        }
      } else {
        seamEdges++;
      }
    }
    expect(sameAxisEdges).toBeGreaterThan(0);
    expect(seamEdges).toBeGreaterThan(0);
  });

  it('wraps a closed rounded cylinder around its axis with level texture rows', () => {
    const model = buildRoundedCylinder();
    const index = new ModelIndex(model);
    const changed = assignAutoPaintedUvs(model, index, autoOptions());
    expect(changed).toHaveLength(model.faces.size);
    expect(model.faces.size).toBeGreaterThan(100);
    for (const face of model.faces.values()) {
      expect(face.uvAuto).toBe(true);
      const t = face.uvTransform!;
      expect(t).toHaveLength(9);
      expect(t.every(Number.isFinite)).toBe(true);
      expect(t[2]).toBeCloseTo(0, 9);
      expect(t[5]).toBeCloseTo(0, 9);
      expect(t[8]).toBeCloseTo(1, 9);
    }
    const isCap = (id: number): boolean =>
      Math.abs(index.faces.get(id)!.normal.z) > 0.999;
    let bodyFaces = 0;
    let sideFaces = 0;
    let capFaces = 0;
    for (const face of model.faces.values()) {
      const axes = textureAxes(model, index, face.id);
      if (isCap(face.id)) {
        capFaces++;
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
        expect(Math.abs(axes.v.z)).toBeLessThan(1e-6);
        continue;
      }
      bodyFaces++;
      const info = index.faces.get(face.id)!;
      // U runs level around the axis and V runs up the profile on every side face.
      // Shoulder fits may tilt U by a small amount where the radius changes.
      expect(Math.abs(axes.u.z)).toBeLessThan(0.05);
      expect(axes.v.z).toBeGreaterThan(0);
      if (Math.abs(info.normal.z) < 0.01) {
        sideFaces++;
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
        expect(axes.v.z).toBeGreaterThan(0.999);
      }
    }
    expect(capFaces).toBe(2);
    expect(bodyFaces).toBeGreaterThan(100);
    expect(sideFaces).toBeGreaterThanOrEqual(40);
    // Body faces line up across shared edges except for the wrap seam and
    // small fit jumps at the curved shoulders.
    let sharedEdges = 0;
    let seamEdges = 0;
    let maxJump = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (isCap(fa) || isCap(fb)) continue;
      sharedEdges++;
      let jump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        jump = Math.max(jump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (jump > 2) seamEdges++;
      else maxJump = Math.max(maxJump, jump);
    }
    expect(sharedEdges).toBeGreaterThan(100);
    expect(seamEdges).toBeGreaterThan(0);
    expect(seamEdges).toBeLessThanOrEqual(120);
    expect(maxJump).toBeLessThan(1.5);
  }, 15000);

  it('wraps a strongly beveled octagon continuously in any rotation', () => {
    for (const startAngle of [0, Math.PI / 8]) {
      const model = new Model();
      addCircleFace(
        model,
        new Vector3(0, 0, 0),
        new Vector3(1, 0, 0),
        new Vector3(0, 1, 0),
        36,
        new Vector3(0, 0, -1),
        8,
        startAngle,
      );
      model.prune();
      const faceId = [...model.faces.keys()][0];
      pushPull(model, faceId, 60);
      model.prune();
      const edges = new ModelIndex(model).edgeList.map(
        (edge) => [edge.a, edge.b] as [number, number],
      );
      expect(bevelEdges(model, edges, 10, { round: true, segments: 6 })).toBe(true);
      model.prune();
      for (const face of model.faces.values()) face.materialId = 'tex';
      const index = new ModelIndex(model);
      const changed = assignAutoPaintedUvs(model, index, autoOptions());
      expect(model.faces.size).toBe(458);
      expect(changed).toHaveLength(model.faces.size);

      let flatSides = 0;
      for (const face of model.faces.values()) {
        const info = index.faces.get(face.id)!;
        const transform = face.uvTransform!;
        expect(face.uvAuto).toBe(true);
        expect(transform).toHaveLength(9);
        // A single axis wrap, not the rounded-box box-axis projection.
        expect(transform[2]).toBeCloseTo(0, 12);
        expect(transform[5]).toBeCloseTo(0, 12);
        expect(transform[8]).toBeCloseTo(1, 12);
        if (Math.abs(info.normal.z) > 0.999) continue;
        const axes = textureAxes(model, index, face.id);
        if (Math.abs(info.normal.z) < 0.01) {
          expect(axes.v.z).toBeGreaterThan(0.999);
          if (info.area > 500) {
            // The eight flat sides keep U exactly level.
            expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
            flatSides++;
          } else {
            expect(Math.abs(axes.u.z)).toBeLessThan(0.01);
          }
        } else {
          expect(Math.abs(axes.u.z)).toBeLessThan(0.15);
          expect(axes.v.z).toBeGreaterThan(0);
        }
      }
      expect(flatSides).toBe(8);

      // Shared edges agree across flat sides, corners, and shoulders except
      // for the wrap seam and small fit jumps at rounded corners.
      let sharedEdges = 0;
      let seamEdges = 0;
      let maxJump = 0;
      for (const edge of index.edgeList) {
        if (edge.faces.length !== 2) continue;
        const [fa, fb] = edge.faces;
        if (
          Math.abs(index.faces.get(fa)!.normal.z) > 0.999 ||
          Math.abs(index.faces.get(fb)!.normal.z) > 0.999
        ) {
          continue;
        }
        sharedEdges++;
        let jump = 0;
        for (const vid of [edge.a, edge.b]) {
          const a = texturePointAt(model, index, fa, vid);
          const b = texturePointAt(model, index, fb, vid);
          jump = Math.max(jump, Math.hypot(a.x - b.x, a.y - b.y));
        }
        if (jump > 2) seamEdges++;
        else maxJump = Math.max(maxJump, jump);
      }
      expect(sharedEdges).toBe(1336);
      expect(seamEdges).toBeGreaterThan(0);
      expect(seamEdges).toBeLessThanOrEqual(60);
      expect(maxJump).toBeLessThan(1.5);
    }
  });

  it('keeps the texture up on every face of a beveled octagon prism', () => {
    const modes = [
      { angle: 45, round: false, segments: 6 },
      { round: true, segments: 4 },
    ];
    for (const options of modes) {
      const model = buildOctagonPrism();
      const edges = new ModelIndex(model).edgeList.map(
        (edge) => [edge.a, edge.b] as [number, number],
      );
      expect(bevelEdges(model, edges, 4, options)).toBe(true);
      model.prune();
      for (const face of model.faces.values()) face.materialId = 'tex';
      const index = new ModelIndex(model);
      const changed = assignAutoPaintedUvs(model, index, autoOptions());
      expect(changed).toHaveLength(model.faces.size);

      let sideFaces = 0;
      let bevelFaces = 0;
      for (const face of model.faces.values()) {
        const info = index.faces.get(face.id)!;
        const transform = face.uvTransform!;
        expect(face.uvAuto).toBe(true);
        expect(transform).toHaveLength(9);
        expect(transform[2]).toBeCloseTo(0, 12);
        expect(transform[5]).toBeCloseTo(0, 12);
        expect(transform[8]).toBeCloseTo(1, 12);
        if (Math.abs(info.normal.z) >= 0.999) continue;
        const axes = textureAxes(model, index, face.id);
        if (Math.abs(info.normal.z) < 0.01) {
          sideFaces++;
          // Flat sides keep U level and V upright across the whole prism.
          expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
          expect(axes.v.z).toBeGreaterThan(0.999);
        } else {
          bevelFaces++;
          // Shoulder fits may tilt slightly where the wrap angle meets the bevel.
          expect(Math.abs(axes.u.z)).toBeLessThan(0.15);
          expect(axes.v.z).toBeGreaterThan(0);
        }
      }
      expect(sideFaces).toBeGreaterThanOrEqual(8);
      expect(bevelFaces).toBeGreaterThan(0);
    }
  });

  it('unwraps a closed cone as a square sector without stretch', () => {
    const model = buildCone();
    const index = new ModelIndex(model);
    expect(model.faces.size).toBe(49);
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toHaveLength(49);

    let bodyFaces = 0;
    let capFaces = 0;
    let frontFaces = 0;
    for (const face of model.faces.values()) {
      const info = index.faces.get(face.id)!;
      const transform = face.uvTransform!;
      expect(face.uvAuto).toBe(true);
      expect(transform).toHaveLength(9);
      expect(transform.every(Number.isFinite)).toBe(true);
      expect(transform[2]).toBeCloseTo(0, 12);
      expect(transform[5]).toBeCloseTo(0, 12);
      expect(transform[8]).toBeCloseTo(1, 12);
      const axes = textureAxes(model, index, face.id);
      expect(axes.u.clone().cross(axes.v).dot(info.normal)).toBeGreaterThan(0.99);
      if (Math.abs(info.normal.z) > 0.999) {
        capFaces++;
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
        expect(Math.abs(axes.v.z)).toBeLessThan(1e-6);
        continue;
      }
      bodyFaces++;
      // The sector unwrap is isometric: texture area equals face area.
      const ratio = uvArea(model, index, face.id) / info.area;
      expect(ratio).toBeGreaterThan(0.98);
      expect(ratio).toBeLessThan(1.02);
      if (info.normal.y < -0.85) {
        // The faces around the front of the cone stay upright.
        frontFaces++;
        expect(Math.abs(axes.u.z)).toBeLessThan(0.15);
        expect(axes.v.z).toBeGreaterThan(0.85);
      }
    }
    expect(bodyFaces).toBe(48);
    expect(capFaces).toBe(1);
    expect(frontFaces).toBeGreaterThanOrEqual(2);

    let sharedEdges = 0;
    let seamEdges = 0;
    let maxJump = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (Math.abs(index.faces.get(fa)!.normal.z) > 0.999) continue;
      if (Math.abs(index.faces.get(fb)!.normal.z) > 0.999) continue;
      sharedEdges++;
      let jump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        jump = Math.max(jump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (jump > 2) seamEdges++;
      else maxJump = Math.max(maxJump, jump);
    }
    expect(sharedEdges).toBe(48);
    expect(seamEdges).toBe(1);
    expect(maxJump).toBeLessThan(0.05);
  });

  it('wraps a closed sphere upright with flat pole caps', () => {
    const model = buildSphere();
    const index = new ModelIndex(model);
    expect(model.faces.size).toBe(672);
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toHaveLength(672);
    const capLimit = 28 * Math.SQRT1_2 + 1e-3;
    const isPoleCap = (faceId: number): boolean => {
      const face = model.faces.get(faceId)!;
      for (const vid of face.loops[0]) {
        const p = model.position(vid);
        if (Math.hypot(p.x, p.y) > capLimit) return false;
      }
      return true;
    };

    let bodyFaces = 0;
    let capFaces = 0;
    for (const face of model.faces.values()) {
      const info = index.faces.get(face.id)!;
      const transform = face.uvTransform!;
      expect(face.uvAuto).toBe(true);
      expect(transform).toHaveLength(9);
      expect(transform.every(Number.isFinite)).toBe(true);
      const axes = textureAxes(model, index, face.id);
      // Fits on the curved quads may tilt slightly, but never mirror.
      expect(axes.u.clone().cross(axes.v).dot(info.normal)).toBeGreaterThan(0.95);
      const ratio = uvArea(model, index, face.id) / info.area;
      if (isPoleCap(face.id)) {
        capFaces++;
        // Cap texture lies on the tilted dome; it stays flat in projection.
        expect(Math.abs(axes.u.z)).toBeLessThan(0.65);
        expect(Math.abs(axes.v.z)).toBeLessThan(0.65);
        expect(ratio).toBeGreaterThan(0.7);
        expect(ratio).toBeLessThan(1.05);
      } else {
        bodyFaces++;
        // Longitude columns stay level and run up the globe.
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-4);
        expect(axes.v.z).toBeGreaterThan(0.5);
        expect(ratio).toBeGreaterThan(0.95);
        expect(ratio).toBeLessThan(1.8);
      }
    }
    expect(capFaces).toBe(288);
    expect(bodyFaces).toBe(384);

    let sharedEdges = 0;
    let seamEdges = 0;
    let maxJump = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (isPoleCap(fa) || isPoleCap(fb)) continue;
      sharedEdges++;
      let jump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        jump = Math.max(jump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (jump > 2) seamEdges++;
      else maxJump = Math.max(maxJump, jump);
    }
    expect(sharedEdges).toBeGreaterThan(700);
    expect(seamEdges).toBeGreaterThan(0);
    expect(seamEdges).toBeLessThanOrEqual(16);
    expect(maxJump).toBeLessThan(1.5);
  });

  it('wraps a horizontal cylinder upright on the front and top', () => {
    const model = buildHorizontalCylinder();
    const index = new ModelIndex(model);
    expect(model.faces.size).toBe(50);
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toHaveLength(50);

    let bodyFaces = 0;
    let capFaces = 0;
    for (const face of model.faces.values()) {
      const info = index.faces.get(face.id)!;
      const transform = face.uvTransform!;
      expect(face.uvAuto).toBe(true);
      expect(transform).toHaveLength(9);
      expect(transform.every(Number.isFinite)).toBe(true);
      expect(transform[2]).toBeCloseTo(0, 12);
      expect(transform[5]).toBeCloseTo(0, 12);
      expect(transform[8]).toBeCloseTo(1, 12);
      const axes = textureAxes(model, index, face.id);
      if (Math.abs(info.normal.x) > 0.999) {
        capFaces++;
        // End caps stay flat and upright.
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
        expect(Math.abs(axes.v.z)).toBeGreaterThan(0.999);
        continue;
      }
      bodyFaces++;
      expect(axes.u.clone().cross(axes.v).dot(info.normal)).toBeGreaterThan(0.99);
      // U runs along the cylinder length; V runs around the tube.
      expect(axes.u.x).toBeGreaterThan(0.999);
      expect(Math.abs(axes.u.y)).toBeLessThan(1e-6);
      expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
      expect(Math.abs(axes.v.x)).toBeLessThan(1e-6);
      const ratio = uvArea(model, index, face.id) / info.area;
      expect(ratio).toBeGreaterThan(0.98);
      expect(ratio).toBeLessThan(1.02);
      if (info.normal.y < -0.95) expect(axes.v.z).toBeGreaterThan(0.9);
      if (info.normal.z > 0.95) expect(axes.v.y).toBeGreaterThan(0.9);
    }
    expect(bodyFaces).toBe(48);
    expect(capFaces).toBe(2);

    let sharedEdges = 0;
    let seamEdges = 0;
    let maxJump = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (Math.abs(index.faces.get(fa)!.normal.x) > 0.999) continue;
      if (Math.abs(index.faces.get(fb)!.normal.x) > 0.999) continue;
      sharedEdges++;
      let jump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        jump = Math.max(jump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (jump > 2) {
        seamEdges++;
        // The wrap seam stays along the hidden bottom line.
        expect(model.position(edge.a).z).toBeLessThan(1e-3);
        expect(model.position(edge.b).z).toBeLessThan(1e-3);
      } else {
        maxJump = Math.max(maxJump, jump);
      }
    }
    expect(sharedEdges).toBe(48);
    expect(seamEdges).toBe(1);
    expect(maxJump).toBeLessThan(0.05);
  });

  it('wraps a hexagonal prism upright with continuous sides', () => {
    const model = buildHexagonalPrism();
    const index = new ModelIndex(model);
    expect(model.faces.size).toBe(8);
    expect(assignAutoPaintedUvs(model, index, autoOptions())).toHaveLength(8);
    let sideFaces = 0;
    let capFaces = 0;
    for (const face of model.faces.values()) {
      const info = index.faces.get(face.id)!;
      const transform = face.uvTransform!;
      expect(face.uvAuto).toBe(true);
      expect(transform).toHaveLength(9);
      expect(transform.every(Number.isFinite)).toBe(true);
      expect(transform[2]).toBeCloseTo(0, 12);
      expect(transform[5]).toBeCloseTo(0, 12);
      expect(transform[8]).toBeCloseTo(1, 12);
      const axes = textureAxes(model, index, face.id);
      expect(axes.u.clone().cross(axes.v).dot(info.normal)).toBeGreaterThan(0.99);
      const ratio = uvArea(model, index, face.id) / info.area;
      if (Math.abs(info.normal.z) > 0.999) {
        capFaces++;
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
        expect(Math.abs(axes.v.z)).toBeLessThan(1e-6);
        expect(Math.abs(ratio - 1)).toBeLessThan(1e-4);
      } else {
        sideFaces++;
        expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
        expect(axes.v.z).toBeGreaterThan(0.999);
        // Six flats wrap with one small, even correction around the corners.
        expect(ratio).toBeGreaterThan(1);
        expect(ratio).toBeLessThan(1.06);
      }
    }
    expect(sideFaces).toBe(6);
    expect(capFaces).toBe(2);
    let seamEdges = 0;
    let maxJump = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (Math.abs(index.faces.get(fa)!.normal.z) > 0.999) continue;
      if (Math.abs(index.faces.get(fb)!.normal.z) > 0.999) continue;
      let jump = 0;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        jump = Math.max(jump, Math.hypot(a.x - b.x, a.y - b.y));
      }
      if (jump > 2) seamEdges++;
      else maxJump = Math.max(maxJump, jump);
    }
    expect(seamEdges).toBe(1);
    expect(maxJump).toBeLessThan(0.05);
  });

  it('keeps even cell proportions on a tapered vase and barrel', () => {
    for (const [name, build, minDensity] of [
      ['vase', buildTaperedVase, 3],
      ['barrel', buildTaperedBarrel, 1.35],
    ] as const) {
      const model = build();
      const index = new ModelIndex(model);
      expect(assignAutoPaintedUvs(model, index, autoOptions()), name).toHaveLength(model.faces.size);
      let bodyFaces = 0;
      let capFaces = 0;
      let maxAspect = 0;
      let maxScale = 0;
      for (const face of model.faces.values()) {
        const info = index.faces.get(face.id)!;
        const transform = face.uvTransform!;
        expect(face.uvAuto).toBe(true);
        expect(transform).toHaveLength(9);
        expect(transform.every(Number.isFinite)).toBe(true);
        const axes = textureAxes(model, index, face.id);
        expect(axes.u.clone().cross(axes.v).dot(info.normal)).toBeGreaterThan(0.9);
        if (Math.abs(info.normal.z) > 0.999) {
          capFaces++;
          expect(Math.abs(axes.u.z)).toBeLessThan(1e-6);
          expect(Math.abs(axes.v.z)).toBeLessThan(1e-6);
          expect(Math.abs(uvArea(model, index, face.id) / info.area - 1)).toBeLessThan(1e-4);
          continue;
        }
        bodyFaces++;
        // Rows stay level and columns stay upright; only the cell size
        // shrinks around narrow parts so digits keep their proportions.
        expect(Math.abs(axes.u.z), name).toBeLessThan(0.05);
        expect(axes.v.z, name).toBeGreaterThan(0.2);
        const metric = uvMetric(model, face.id);
        maxAspect = Math.max(maxAspect, metric.aspect);
        maxScale = Math.max(maxScale, metric.areaScale);
      }
      expect(capFaces).toBe(2);
      expect(bodyFaces).toBeGreaterThan(40);
      expect(maxAspect, name).toBeLessThan(1.2);
      // Narrow sections hold smaller square cells, so their UV density grows.
      expect(maxScale, name).toBeGreaterThan(minDensity);
    }
  });

  it('stores the auto UV flag through model save and load', () => {
    const model = new Model();
    const ids = [
      model.addVertex({ x: 0, y: 0, z: 0 }),
      model.addVertex({ x: 10, y: 0, z: 0 }),
      model.addVertex({ x: 10, y: 10, z: 0 }),
    ];
    const transform = [1, 0, 0, 0, 1, 0, 2, 3, 1];
    const id = model.addFace([ids], true, 1, 'tex', transform, false, true);
    const loaded = Model.deserialize(model.serialize());
    const face = loaded.faces.get(id)!;
    expect(face.uvAuto).toBe(true);
    expect(face.uvTransform).toEqual(transform);
  });
});
