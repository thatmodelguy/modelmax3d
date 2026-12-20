import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { bevelEdges } from '../src/core/bevel';
import { Model } from '../src/core/model';
import { ModelIndex } from '../src/core/indexing';
import { skpUvBasis, unmapPlanePoint } from '../src/core/meshGeometry';
import { addBox } from '../src/core/ops';
import { assignAutoPaintedUvs, type AutoUvOptions } from '../src/core/uvUnwrap';
import pillarWallFixture from './fixtures/notched-pillar-wall.json?raw';

function autoOptions(): AutoUvOptions {
  return {
    materialOf: (face) => face.materialId,
    textureMaterialIds: new Set(['tex']),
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

  it('uses one continuous projection with seamless corners on a closed rounded bevel box', () => {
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
    for (const face of model.faces.values()) {
      expect(face.uvAuto).toBe(true);
      expect(face.uvTransform).toHaveLength(9);
      expect(face.uvTransform!.every(Number.isFinite)).toBe(true);
      const loop = face.loops[0];
      const uv = loop.map((vid) => texturePointAt(model, index, face.id, vid));
      expect(uv.every((point) => Number.isFinite(point.x) && Number.isFinite(point.y))).toBe(true);
      let area2 = 0;
      for (let i = 0; i < loop.length; i++) {
        const a = uv[i];
        const b = uv[(i + 1) % loop.length];
        area2 += a.x * b.y - b.x * a.y;
      }
      expect(Math.abs(area2)).toBeGreaterThan(1e-6);
    }
    // Every shared edge uses the same texture point on both faces, including
    // where rounded corner patches meet edge strips.
    const isCornerFace = (id: number): boolean => {
      const n = index.faces.get(id)!.normal;
      return Math.abs(n.x) > 1e-4 && Math.abs(n.y) > 1e-4 && Math.abs(n.z) > 1e-4;
    };
    let cornerSeamEdges = 0;
    for (const edge of index.edgeList) {
      if (edge.faces.length !== 2) continue;
      const [fa, fb] = edge.faces;
      if (isCornerFace(fa) !== isCornerFace(fb)) cornerSeamEdges++;
      for (const vid of [edge.a, edge.b]) {
        const a = texturePointAt(model, index, fa, vid);
        const b = texturePointAt(model, index, fb, vid);
        expect(a.x).toBeCloseTo(b.x, 4);
        expect(a.y).toBeCloseTo(b.y, 4);
      }
    }
    expect(cornerSeamEdges).toBeGreaterThan(0);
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
