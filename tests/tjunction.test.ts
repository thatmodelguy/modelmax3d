import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { insertTJunctions } from '../src/core/tjunction';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** Two local faces plus a small holder face for each candidate vertex, on a big model. */
function makeLargeTModel() {
  const m = new Model();
  const vertex = (x: number, y: number, z: number) => m.addVertex(V(x, y, z));

  const changedId = m.addFace([
    [
      vertex(0, 0, 0),
      vertex(24, 0, 0),
      vertex(24, 12, 0),
      vertex(0, 12, 0),
    ],
  ]);
  const unchangedId = m.addFace([
    [
      vertex(0, 24, 0),
      vertex(24, 24, 0),
      vertex(24, 36, 0),
      vertex(0, 36, 0),
    ],
  ]);

  // Attach each candidate to a tiny face so it is a real model vertex.
  const holder = (x: number, y: number, z: number): number => {
    const id = vertex(x, y, z);
    m.addFace([[id, vertex(x + 1, y, z), vertex(x, y + 1, z)]]);
    return id;
  };
  const oldOnChanged = holder(12, 0, 0);
  const oldOnUnchanged = holder(12, 24, 0);
  const newA = holder(8, 24, 0);
  const newB = holder(16, 24, 0);

  for (let i = 0; i < 250; i++) {
    addBox(
      m,
      V(1000 + i * 60, 0, 0),
      V(1, 0, 0),
      V(0, 1, 0),
      V(0, 0, 1),
      24,
      36,
      48,
    );
  }
  m.prune();
  expect(m.faces.size).toBeGreaterThanOrEqual(1500);
  return { m, changedId, unchangedId, oldOnChanged, oldOnUnchanged, newA, newB };
}

describe('indexed T-junction repair on large models', () => {
  it('splits a changed face at an existing vertex and matches the full scan', () => {
    const { m, changedId, unchangedId, oldOnChanged } = makeLargeTModel();
    const changedBefore = [...m.faces.get(changedId)!.loops[0]];
    const indexed = m.clone();
    const fallback = m.clone();
    const index = new ModelIndex(m);

    insertTJunctions(indexed, [oldOnChanged], new Set([changedId]), {
      index,
      newVertices: [],
    });
    insertTJunctions(fallback, [oldOnChanged], new Set([changedId]));

    expect(indexed.faces.get(changedId)!.loops[0]).toEqual([
      changedBefore[0],
      oldOnChanged,
      changedBefore[1],
      changedBefore[2],
      changedBefore[3],
    ]);
    expect(indexed.faces.get(unchangedId)!.loops[0]).toHaveLength(4);
    expect(indexed.serialize()).toBe(fallback.serialize());
  });

  it('splits unchanged faces only at new vertices, in edge order', () => {
    const { m, changedId, unchangedId, oldOnUnchanged, newA, newB } = makeLargeTModel();
    const unchangedBefore = [...m.faces.get(unchangedId)!.loops[0]];
    const indexed = m.clone();
    const index = new ModelIndex(m);

    insertTJunctions(indexed, [oldOnUnchanged, newA, newB], new Set([changedId]), {
      index,
      newVertices: [newA, newB],
    });

    const changedLoop = indexed.faces.get(changedId)!.loops[0];
    expect(changedLoop).toHaveLength(4);
    expect(changedLoop).not.toContain(oldOnUnchanged);
    expect(changedLoop).not.toContain(newA);
    expect(changedLoop).not.toContain(newB);

    const unchangedLoop = indexed.faces.get(unchangedId)!.loops[0];
    expect(unchangedLoop).toEqual([
      unchangedBefore[0],
      newA,
      newB,
      unchangedBefore[1],
      unchangedBefore[2],
      unchangedBefore[3],
    ]);
    expect(unchangedLoop).not.toContain(oldOnUnchanged);
  });
});
