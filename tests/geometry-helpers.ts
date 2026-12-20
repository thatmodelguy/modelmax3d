import { expect } from 'vitest';
import { Vector3 } from 'three';
import { facePlanarityError } from '../src/core/faceRepair';
import { ModelIndex } from '../src/core/indexing';
import { triCornerUVs } from '../src/core/meshGeometry';
import { Model, edgeKey } from '../src/core/model';
import { addCircleFace } from '../src/core/ops';
import { pushPull } from '../src/core/pushpull';

/** A 48-sided cylinder with a copy-mode extrusion: 48 merged six-sided walls. */
export function copyExtrudedCylinder(): { m: Model; firstTop: number; top: number } {
  const m = new Model();
  addCircleFace(
    m,
    new Vector3(0, 0, 0),
    new Vector3(1, 0, 0),
    new Vector3(0, 1, 0),
    24,
    new Vector3(0, 0, -1),
    48,
    0,
  );
  pushPull(m, 1, 48);
  const firstTop = [...m.faces.values()].find((f) => m.faceNormal(f).z > 0.99)!.id;
  pushPull(m, firstTop, 24, { copy: true });
  const top = [...m.faces.values()].find(
    (f) => m.faceNormal(f).z > 0.99 && m.position(f.loops[0][0]).z > 60,
  )!.id;
  return { m, firstTop, top };
}

export function expectFlatFaces(model: Model): void {
  for (const f of model.faces.values()) {
    expect(facePlanarityError(model, f)).toBeLessThan(1e-6);
  }
}

/** Check that every edge of the shell is shared by exactly two faces. */
export function expectClosedShell(model: Model, excludeFaceIds: readonly number[] = []): void {
  const excluded = new Set(excludeFaceIds);
  const counts = new Map<string, number>();
  for (const f of model.faces.values()) {
    if (excluded.has(f.id)) continue;
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        const key = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }
  for (const count of counts.values()) expect(count).toBe(2);
}

/** Check that wall faces (not the 48-gon caps) face away from center on XY. */
export function expectWallNormalsOutward(model: Model, center: Vector3): void {
  for (const f of model.faces.values()) {
    if ((f.loops[0]?.length ?? 0) === 48) continue;
    const n = model.faceNormal(f);
    const loop = f.loops[0];
    const c = loop
      .map((id) => model.position(id))
      .reduce((sum, p) => sum.add(p), new Vector3())
      .multiplyScalar(1 / loop.length);
    expect(n.dot(new Vector3(c.x - center.x, c.y - center.y, 0))).toBeGreaterThan(0);
  }
}

export function ringArea(radius: number, sides = 48): number {
  return 0.5 * sides * radius * radius * Math.sin((2 * Math.PI) / sides);
}

/** UV coordinates of one face vertex, or null when the vertex is not on the face. */
export function uvAtVertex(
  index: ModelIndex,
  faceId: number,
  vertexId: number,
): [number, number] | null {
  for (const tri of index.tris) {
    if (tri.faceId !== faceId) continue;
    const corner = [tri.va, tri.vb, tri.vc].indexOf(vertexId);
    if (corner < 0) continue;
    const uvs = triCornerUVs(index, tri, 1, 1);
    return [uvs[corner * 2], uvs[corner * 2 + 1]];
  }
  return null;
}
