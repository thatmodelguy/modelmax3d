import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { flipRawGeometry } from '../src/core/flip';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { edgeKey } from '../src/core/model';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

describe('raw geometry flip cleanup', () => {
  it('welds mirrored boundary vertices onto existing vertices and keeps shared edges', () => {
    const model = new Model();
    // Face A on x = 0..2 and face B on x = 2..4. Flipping A around x = 1
    // swaps its vertices across x = 2 into the existing B vertices.
    const a0 = model.addVertex(V(0, 0, 0));
    const a1 = model.addVertex(V(0, 2, 0));
    const a2 = model.addVertex(V(2, 2, 0));
    const a3 = model.addVertex(V(2, 0, 0));
    const faceA = model.addFace([[a0, a3, a2, a1]]);
    const b0 = model.addVertex(V(2, 0, 0));
    const b1 = model.addVertex(V(2, 2, 0));
    const b2 = model.addVertex(V(4, 2, 0));
    const b3 = model.addVertex(V(4, 0, 0));
    const faceB = model.addFace([[b0, b3, b2, b1]]);
    model.prune();
    const beforeVertices = model.vertices.size;

    expect(flipRawGeometry(model, { faces: [faceA], edges: [] }, 'x')).toBe(true);
    expect(model.vertices.size).toBe(beforeVertices - 2);
    const index = new ModelIndex(model);
    const seam = index.edges.get(edgeKey(b0, b1));
    expect(seam).toBeDefined();
    expect(seam!.faces.sort()).toEqual([faceA, faceB].sort());
    // Both faces keep their outward normals after reversing face A's loop.
    const face = model.faces.get(faceA)!;
    expect(model.faceNormal(face).z).toBeCloseTo(1, 6);
    expect(model.faceNormal(model.faces.get(faceB)!).z).toBeCloseTo(1, 6);
  });
});
