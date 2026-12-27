import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { signedArea } from '../src/core/arrange2d';
import { fillFromEdges } from '../src/core/fill';
import { frameFromNormal, Model, to2D, type Face } from '../src/core/model';
import { addBox } from '../src/core/ops';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function cube(size = 10): Model {
  const model = new Model();
  addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), size, size, size);
  model.prune();
  return model;
}

function faceFacing(model: Model, direction: Vector3): Face {
  const face = [...model.faces.values()].find(
    (candidate) => model.faceNormal(candidate).dot(direction) > 0.99,
  );
  if (!face) throw new Error('Face not found');
  return face;
}

function faceEdges(face: Face): [number, number][] {
  const loop = face.loops[0];
  return loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
}

function addLoosePolygon(
  model: Model,
  points: Vector3[],
): { ids: number[]; edges: [number, number][] } {
  const ids = points.map((point) => model.addVertex(point));
  const edges = ids.map(
    (id, i) => [id, ids[(i + 1) % ids.length]] as [number, number],
  );
  for (const [a, b] of edges) model.looseEdges.push([a, b]);
  return { ids, edges };
}

function loopSignedArea(model: Model, loop: number[], normal: Vector3): number {
  const frame = frameFromNormal(model.position(loop[0]), normal);
  return signedArea(
    loop.map((id) => {
      const q = to2D(frame, model.position(id));
      return { x: q.x, y: q.y };
    }),
  );
}

describe('fillFromEdges', () => {
  it('closes a box side gap and orients the new face outward from its neighbors', () => {
    const model = cube();
    const removed = faceFacing(model, V(1, 0, 0));
    const edges = faceEdges(removed);
    model.removeFace(removed.id);

    const result = fillFromEdges(model, edges, V(1, 0, 0));

    expect(result.error).toBeNull();
    expect(result.faceIds).toHaveLength(1);
    expect(model.faces.size).toBe(6);
    const filled = model.faces.get(result.faceIds[0])!;
    expect(model.faceNormal(filled).dot(V(1, 0, 0))).toBeCloseTo(1, 6);
  });

  it('makes separate faces from separate loops', () => {
    const model = new Model();
    const a = addLoosePolygon(model, [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)]);
    const b = addLoosePolygon(model, [V(20, 0, 0), V(30, 0, 0), V(30, 10, 0), V(20, 10, 0)]);

    const result = fillFromEdges(model, [...a.edges, ...b.edges], V(0, 0, -1));

    expect(result.error).toBeNull();
    expect(result.faceIds).toHaveLength(2);
    expect(model.faces.size).toBe(2);
    for (const id of result.faceIds) {
      expect(model.faceNormal(model.faces.get(id)!).dot(V(0, 0, 1))).toBeCloseTo(1, 6);
    }
  });

  it('makes one face with a hole from nested loops', () => {
    const model = new Model();
    const outer = addLoosePolygon(model, [
      V(0, 0, 0),
      V(20, 0, 0),
      V(20, 20, 0),
      V(0, 20, 0),
    ]);
    const inner = addLoosePolygon(model, [
      V(5, 5, 0),
      V(15, 5, 0),
      V(15, 15, 0),
      V(5, 15, 0),
    ]);

    const result = fillFromEdges(model, [...outer.edges, ...inner.edges], V(0, 0, -1));

    expect(result.error).toBeNull();
    expect(result.faceIds).toHaveLength(1);
    const face = model.faces.get(result.faceIds[0])!;
    expect(face.loops).toHaveLength(2);
    const normal = model.faceNormal(face);
    expect(normal.dot(V(0, 0, 1))).toBeCloseTo(1, 6);
    expect(loopSignedArea(model, face.loops[0], normal)).toBeCloseTo(400, 6);
    expect(loopSignedArea(model, face.loops[1], normal)).toBeCloseTo(-100, 6);
  });

  it('orients a loose loop toward the camera when no face is next to it', () => {
    const a = new Model();
    const aLoop = addLoosePolygon(a, [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)]);
    const front = fillFromEdges(a, aLoop.edges, V(0, 0, -1));
    expect(front.error).toBeNull();
    expect(a.faceNormal(a.faces.get(front.faceIds[0])!).dot(V(0, 0, 1))).toBeCloseTo(1, 6);

    const b = new Model();
    const bLoop = addLoosePolygon(b, [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)]);
    const back = fillFromEdges(b, bLoop.edges, V(0, 0, 1));
    expect(back.error).toBeNull();
    expect(b.faceNormal(b.faces.get(back.faceIds[0])!).dot(V(0, 0, -1))).toBeCloseTo(1, 6);
  });

  it('consumes selected loose edges into the new face', () => {
    const model = new Model();
    const loop = addLoosePolygon(model, [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)]);
    expect(model.looseEdges).toHaveLength(4);

    const result = fillFromEdges(model, loop.edges, V(0, 0, -1));

    expect(result.error).toBeNull();
    expect(model.looseEdges).toEqual([]);
    expect(model.faces.size).toBe(1);
  });

  it('allows filling beside an existing coplanar face without covering it', () => {
    const model = cube();
    const side = addLoosePolygon(model, [
      V(10, 2, 10),
      V(20, 2, 10),
      V(20, 8, 10),
      V(10, 8, 10),
    ]);

    const result = fillFromEdges(model, side.edges, V(0, 0, -1));

    expect(result.error).toBeNull();
    expect(result.faceIds).toHaveLength(1);
    expect(model.faces.size).toBe(7);
  });

  it('fills a missing coplanar patch that shares an edge with an existing face', () => {
    const model = new Model();
    const a0 = model.addVertex(V(0, 0, 0));
    const b0 = model.addVertex(V(10, 0, 0));
    const b1 = model.addVertex(V(10, 10, 0));
    const a1 = model.addVertex(V(0, 10, 0));
    const c0 = model.addVertex(V(20, 0, 0));
    const c1 = model.addVertex(V(20, 10, 0));
    model.addFace([[a0, b0, b1, a1]]);
    const patchEdges: [number, number][] = [
      [b0, c0],
      [c0, c1],
      [c1, b1],
      [b1, b0],
    ];
    for (const [a, b] of patchEdges.slice(0, 3)) model.looseEdges.push([a, b]);

    // The camera faces -Z, but the shared neighbor edge makes the patch face +Z.
    const result = fillFromEdges(model, patchEdges, V(0, 0, 1));

    expect(result.error).toBeNull();
    expect(result.faceIds).toHaveLength(1);
    expect(model.faces.size).toBe(2);
    expect(model.looseEdges).toEqual([]);
    expect(model.faceNormal(model.faces.get(result.faceIds[0])!).dot(V(0, 0, 1))).toBeCloseTo(
      1,
      6,
    );
  });

  it('rejects an empty selection or missing edges', () => {
    const model = cube();
    expect(fillFromEdges(model, [], V(0, 0, -1)).error).toBe('no-edges');
    expect(fillFromEdges(model, [[999, 998]], V(0, 0, -1)).error).toBe('no-edges');
  });

  it('rejects open loops and branches', () => {
    const openModel = new Model();
    const open = addLoosePolygon(openModel, [
      V(0, 0, 0),
      V(10, 0, 0),
      V(10, 10, 0),
      V(0, 10, 0),
    ]);
    expect(fillFromEdges(openModel, open.edges.slice(0, 3), V(0, 0, -1)).error).toBe(
      'not-closed',
    );
    expect(openModel.faces.size).toBe(0);

    const branchModel = new Model();
    const branch = addLoosePolygon(branchModel, [
      V(0, 0, 0),
      V(10, 0, 0),
      V(10, 10, 0),
      V(0, 10, 0),
    ]);
    const tail = branchModel.addVertex(V(5, -5, 0));
    branchModel.looseEdges.push([branch.ids[0], tail]);
    expect(fillFromEdges(branchModel, [...branch.edges, [branch.ids[0], tail]], V(0, 0, -1)).error).toBe(
      'not-closed',
    );
    expect(branchModel.faces.size).toBe(0);
  });

  it('rejects non-flat loops and loops with no area', () => {
    const folded = new Model();
    const foldedLoop = addLoosePolygon(folded, [
      V(0, 0, 0),
      V(10, 0, 0),
      V(10, 10, 0),
      V(0, 10, 5),
    ]);
    expect(fillFromEdges(folded, foldedLoop.edges, V(0, 0, -1)).error).toBe('not-flat');
    expect(folded.faces.size).toBe(0);

    const collinear = new Model();
    const line = addLoosePolygon(collinear, [V(0, 0, 0), V(5, 0, 0), V(10, 0, 0)]);
    expect(fillFromEdges(collinear, line.edges, V(0, 0, -1)).error).toBe('not-flat');
    expect(collinear.faces.size).toBe(0);
  });

  it('rejects self-crossing and crossing loops', () => {
    const bowtie = new Model();
    const crossed = addLoosePolygon(bowtie, [
      V(0, 0, 0),
      V(10, 10, 0),
      V(10, 0, 0),
      V(0, 10, 0),
    ]);
    expect(fillFromEdges(bowtie, crossed.edges, V(0, 0, -1)).error).toBe('crossing');
    expect(bowtie.faces.size).toBe(0);

    const overlap = new Model();
    const a = addLoosePolygon(overlap, [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)]);
    const b = addLoosePolygon(overlap, [V(5, 0, 0), V(15, 0, 0), V(15, 10, 0), V(5, 10, 0)]);
    expect(fillFromEdges(overlap, [...a.edges, ...b.edges], V(0, 0, -1)).error).toBe('crossing');
    expect(overlap.faces.size).toBe(0);
  });

  it('rejects a loop that overlaps an existing coplanar face and leaves the model unchanged', () => {
    const model = cube();
    const before = model.serialize();
    const side = addLoosePolygon(model, [
      V(5, 2, 10),
      V(15, 2, 10),
      V(15, 8, 10),
      V(5, 8, 10),
    ]);
    const withEdges = model.serialize();

    const result = fillFromEdges(model, side.edges, V(0, 0, -1));

    expect(result.error).toBe('overlap');
    expect(result.faceIds).toEqual([]);
    expect(model.faces.size).toBe(6);
    expect(model.looseEdges).toHaveLength(4);
    expect(withEdges).not.toBe(before);
    expect(model.serialize()).toBe(withEdges);
  });
});
