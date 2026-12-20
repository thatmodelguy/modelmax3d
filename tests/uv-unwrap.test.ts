import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { bevelEdges } from '../src/core/bevel';
import { Model, type Face } from '../src/core/model';
import { ModelIndex } from '../src/core/indexing';
import { skpUvBasis, unmapPlanePoint } from '../src/core/meshGeometry';
import { addBox } from '../src/core/ops';
import { assignAutoPaintedUvs, type AutoUvOptions } from '../src/core/uvUnwrap';

function autoOptions(): AutoUvOptions {
  return {
    materialOf: (face) => face.materialId,
    textureMaterialIds: new Set(['tex']),
  };
}

function boxProjectionAxes(normal: Vector3): { u: Vector3; v: Vector3 } {
  const ax = Math.abs(normal.x);
  const ay = Math.abs(normal.y);
  const az = Math.abs(normal.z);
  if (ax >= ay && ax >= az) {
    return { u: new Vector3(0, normal.x >= 0 ? 1 : -1, 0), v: new Vector3(0, 0, 1) };
  }
  if (ay >= ax && ay >= az) {
    return { u: new Vector3(0, 0, normal.y >= 0 ? 1 : -1), v: new Vector3(1, 0, 0) };
  }
  return { u: new Vector3(normal.z >= 0 ? 1 : -1, 0, 0), v: new Vector3(0, 1, 0) };
}

function expectPlaneProjection(
  model: Model,
  face: Face,
  info: { normal: Vector3 },
  u: Vector3,
  v: Vector3,
): void {
  const basis = skpUvBasis(info.normal);
  for (const id of face.loops[0]) {
    const p = model.position(id);
    const uv = unmapPlanePoint(face.uvTransform!, p.dot(basis.xr), p.dot(basis.yr));
    expect(uv.x).toBeCloseTo(p.dot(u), 5);
    expect(uv.y).toBeCloseTo(p.dot(v), 5);
  }
}

function expectBoxProjection(model: Model, face: Face, info: { normal: Vector3 }): void {
  const axes = boxProjectionAxes(info.normal);
  expectPlaneProjection(model, face, info, axes.u, axes.v);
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

describe('automatic painted UVs', () => {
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
    // Across a normal vertical seam (not the cut seam), texture coordinates agree.
    const sharedBottom = model.faces.get(1)!.loops[0][1];
    const sharedTop = model.faces.get(1)!.loops[0][2];
    for (const vertexId of [sharedBottom, sharedTop]) {
      const a = texturePointAt(model, index, 1, vertexId);
      const b = texturePointAt(model, index, 2, vertexId);
      expect(a.x).toBeCloseTo(b.x, 4);
      expect(a.y).toBeCloseTo(b.y, 4);
    }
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

  it('uses a continuous world projection as fallback for closed patches', () => {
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

  it('uses a consistent box projection fallback on a closed rounded bevel box', () => {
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
      const m = face.uvTransform!;
      expect(m.every(Number.isFinite)).toBe(true);
      expect(m[0] * m[4] - m[3] * m[1]).toBeGreaterThan(0);
      const info = index.faces.get(face.id)!;
      const n = info.normal;
      if (Math.abs(n.x) > 1e-4 && Math.abs(n.y) > 1e-4 && Math.abs(n.z) > 1e-4) {
        // Rounded corner patch: one continuous projection along the corner diagonal.
        const key = `${n.x > 0 ? '+' : '-'}${n.y > 0 ? '+' : '-'}${n.z > 0 ? '+' : '-'}`;
        const sign = new Vector3(n.x > 0 ? 1 : -1, n.y > 0 ? 1 : -1, n.z > 0 ? 1 : -1);
        const basis = skpUvBasis(sign.normalize());
        expectPlaneProjection(model, face, info, basis.xr, basis.yr);
        expect(key).toHaveLength(3);
      } else {
        expectBoxProjection(model, face, info);
      }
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
