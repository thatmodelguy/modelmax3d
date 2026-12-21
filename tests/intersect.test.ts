import { describe, expect, it } from 'vitest';
import { Matrix4, Vector3 } from 'three';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { ModelIndex } from '../src/core/indexing';
import { Scene } from '../src/core/scene';
import { intersectFaces, intersectFaceSets } from '../src/core/intersect';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function faceArea(model: Model, faceId: number): number {
  return new ModelIndex(model).faces.get(faceId)!.area;
}

function totalArea(model: Model, faceIds: readonly number[]): number {
  return faceIds.reduce((sum, id) => sum + faceArea(model, id), 0);
}

function uniqueVertexIdsAt(model: Model, point: Vector3): number[] {
  return [...model.vertices.values()]
    .filter((v) => new Vector3(v.x, v.y, v.z).distanceTo(point) < 1e-4)
    .map((v) => v.id);
}

describe('Intersect Faces', () => {
  it('splits a column through a box top and keeps the inner face and hole', () => {
    const model = new Model();
    const base = addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 20);
    const column = addBox(
      model,
      V(5, 5, 10),
      V(1, 0, 0),
      V(0, 1, 0),
      V(0, 0, 1),
      10,
      10,
      20,
    );
    model.prune();
    const top = base.find((id) => {
      const face = model.faces.get(id)!;
      return model.faceNormal(face).z > 0.99 && model.position(face.loops[0][0]).z > 19.9;
    })!;
    const topFace = model.faces.get(top)!;
    topFace.materialId = 'paint';
    topFace.uvTransform = [2, 0, 0, 0, 2, 0, 5, 6, 1];
    const beforeArea = totalArea(model, [...base, ...column]);

    const result = intersectFaceSets(model, [base, column]);

    expect(result).toBe(true);
    expect(model.faces.size).toBe(17);
    expect(totalArea(model, [...model.faces.keys()])).toBeCloseTo(beforeArea, 6);

    const topPieces = [...model.faces.values()].filter(
      (face) =>
        model.faceNormal(face).z > 0.99 &&
        Math.abs(model.position(face.loops[0][0]).z - 20) < 1e-6,
    );
    expect(topPieces).toHaveLength(2);
    expect(topPieces.some((face) => face.loops.length === 2)).toBe(true);
    for (const face of topPieces) {
      expect(face.materialId).toBe('paint');
      expect(face.uvTransform).toEqual([2, 0, 0, 0, 2, 0, 5, 6, 1]);
    }
    expect(topPieces.map((face) => faceArea(model, face.id)).sort((a, b) => a - b)).toEqual([
      100, 300,
    ]);

    const corner = uniqueVertexIdsAt(model, V(5, 5, 20));
    expect(corner).toHaveLength(1);
    const vertexUses = [...model.faces.values()].filter((face) =>
      face.loops.some((loop) => loop.includes(corner[0])),
    );
    expect(vertexUses.length).toBeGreaterThanOrEqual(4);

    const index = new ModelIndex(model);
    expect(index.edgeList.every((edge) => edge.faces.length >= 2)).toBe(true);
    expect(index.edgeList.some((edge) => edge.faces.length === 4)).toBe(true);
  });

  it('splits overlapping boxes along all shared intersection edges', () => {
    const model = new Model();
    const a = addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 20);
    const b = addBox(model, V(10, 10, 10), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 20);
    model.prune();
    const beforeArea = totalArea(model, [...a, ...b]);

    const result = intersectFaceSets(model, [a, b]);

    expect(result).toBe(true);
    expect(model.faces.size).toBe(18);
    expect(model.vertices.size).toBe(22);
    expect(totalArea(model, [...model.faces.keys()])).toBeCloseTo(beforeArea, 6);
    for (const point of [
      V(20, 10, 10),
      V(20, 20, 10),
      V(20, 10, 20),
      V(10, 20, 10),
      V(10, 20, 20),
      V(10, 10, 20),
    ]) {
      expect(uniqueVertexIdsAt(model, point)).toHaveLength(1);
    }
    const index = new ModelIndex(model);
    expect(index.edgeList.every((edge) => edge.faces.length >= 2)).toBe(true);
    expect(index.edgeList.some((edge) => edge.faces.length === 4)).toBe(true);
  });

  it('splits two crossing open faces and shares their cut endpoints', () => {
    const model = new Model();
    const v = (x: number, y: number, z: number) => model.addVertex(V(x, y, z));
    const vertical = model.addFace([
      [v(0, -10, -10), v(0, 10, -10), v(0, 10, 10), v(0, -10, 10)],
    ]);
    const horizontal = model.addFace([
      [v(-10, -10, 0), v(10, -10, 0), v(10, 10, 0), v(-10, 10, 0)],
    ]);
    model.prune();

    const result = intersectFaces(model, [vertical, horizontal]);

    expect(result).toBe(true);
    expect(model.faces.size).toBe(4);
    expect(model.vertices.size).toBe(10);
    expect(totalArea(model, [...model.faces.keys()])).toBeCloseTo(800, 6);
    expect([...model.faces.keys()].map((id) => faceArea(model, id))).toEqual([200, 200, 200, 200]);
    const lower = uniqueVertexIdsAt(model, V(0, -10, 0));
    const upper = uniqueVertexIdsAt(model, V(0, 10, 0));
    expect(lower).toHaveLength(1);
    expect(upper).toHaveLength(1);
    const index = new ModelIndex(model);
    const cut = index.edgeList.find(
      (edge) =>
        (edge.a === lower[0] && edge.b === upper[0]) ||
        (edge.a === upper[0] && edge.b === lower[0]),
    );
    expect(cut?.faces).toHaveLength(4);
  });

  it('splits coplanar overlapping faces along each other outline', () => {
    const model = new Model();
    const v = (x: number, y: number) => model.addVertex(V(x, y, 0));
    const a = model.addFace([[v(0, 0), v(10, 0), v(10, 10), v(0, 10)]]);
    const b = model.addFace([[v(5, 0), v(15, 0), v(15, 10), v(5, 10)]]);
    model.prune();

    const result = intersectFaces(model, [a, b]);

    expect(result).toBe(true);
    expect(model.faces.size).toBe(4);
    expect(model.vertices.size).toBe(8);
    expect([...model.faces.keys()].map((id) => faceArea(model, id))).toEqual([50, 50, 50, 50]);
    for (const point of [V(5, 0, 0), V(5, 10, 0), V(10, 0, 0), V(10, 10, 0)]) {
      expect(uniqueVertexIdsAt(model, point)).toHaveLength(1);
    }
  });

  it('intersects a rotated group in parent space and keeps the face areas', () => {
    const scene = new Scene();
    const a = scene.addGroup(scene.root, 'A');
    addBox(a.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 20, 20);
    a.mesh.prune();
    const b = scene.addGroup(scene.root, 'B');
    addBox(b.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 12, 12, 20);
    b.mesh.prune();
    b.localTransform = new Matrix4()
      .makeTranslation(10, 10, 0)
      .multiply(new Matrix4().makeRotationZ(Math.PI / 6));
    const pieces: number[][] = [];
    for (const group of [a, b]) {
      const existing = new Set(scene.root.mesh.faces.keys());
      scene.explodeGroup(group, { autoMerge: false });
      pieces.push([...scene.root.mesh.faces.keys()].filter((id) => !existing.has(id)));
    }
    const model = scene.root.mesh;
    const beforeArea = totalArea(model, [...model.faces.keys()]);

    const result = intersectFaceSets(model, pieces);

    expect(result).toBe(true);
    expect(model.faces.size).toBe(28);
    expect(model.vertices.size).toBe(24);
    expect(totalArea(model, [...model.faces.keys()])).toBeCloseTo(beforeArea, 6);
    expect(new ModelIndex(model).edgeList.every((edge) => edge.faces.length >= 2)).toBe(true);
  });

  it('leaves separated faces unchanged', () => {
    const model = new Model();
    const a = addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 10);
    const b = addBox(model, V(30, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 10);
    model.prune();
    const before = model.serialize();

    const result = intersectFaceSets(model, [a, b]);

    expect(result).toBe(false);
    expect(model.serialize()).toBe(before);
  });
});
