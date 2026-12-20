import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three';
import { GRID_STEP, gridStep, inferSnap, projectToScreen, snapToGrid, type Viewport } from '../src/core/infer';
import { clipSegmentToFace, ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function setup(model: Model) {
  const index = new ModelIndex(model);
  const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  return { index, camera, vp };
}

function clickAt(p: Vector3, camera: PerspectiveCamera, vp: Viewport): { x: number; y: number } {
  const s = projectToScreen(p, camera, vp);
  return { x: s.x, y: s.y };
}

const isMultipleOfStep = (v: number): boolean => Math.abs(v / GRID_STEP - Math.round(v / GRID_STEP)) < 1e-6;

describe('snapToGrid', () => {
  it('rounds the two ground axes to grid steps and keeps the plane height', () => {
    const ground = snapToGrid(V(13, 11, 0), V(0, 0, 0), V(0, 0, 1));
    expect(ground.toArray()).toEqual([12, 12, 0]);

    const negative = snapToGrid(V(-7, 5, 0), V(0, 0, 0), V(0, 0, 1));
    expect(negative.toArray()).toEqual([-12, 0, 0]);

    const top = snapToGrid(V(8, 20, 48), V(0, 0, 48), V(0, 0, 1));
    expect(top.toArray()).toEqual([12, 24, 48]);
  });

  it('snaps an axis-aligned vertical face and stays on that plane', () => {
    const front = snapToGrid(V(13, 0, 47), V(0, 0, 0), V(0, -1, 0));
    expect(front.toArray()).toEqual([12, 0, 48]);
    const left = snapToGrid(V(0, 14, 5), V(0, 0, 0), V(-1, 0, 0));
    expect(left.toArray()).toEqual([0, 12, 0]);
  });

  it('keeps a point on a slanted plane and snaps the two main axes', () => {
    const origin = V(0, 0, 0);
    const normal = V(1, 1, 3).normalize();
    const p = V(5, 7, 9);
    const onPlane = p.clone().addScaledVector(normal, -normal.dot(p));
    const grid = snapToGrid(onPlane, origin, normal);
    expect(normal.dot(grid.clone().sub(origin))).toBeCloseTo(0, 8);
    expect(isMultipleOfStep(grid.x)).toBe(true);
    expect(isMultipleOfStep(grid.y)).toBe(true);
  });

  it('keeps the plane height for a downward facing normal', () => {
    const ceiling = snapToGrid(V(13, 11, 48), V(0, 0, 48), V(0, 0, -1));
    expect(ceiling.toArray()).toEqual([12, 12, 48]);
  });

  it('keeps the grid step at 12 inches for feet and 1 inch for inches', () => {
    expect(GRID_STEP).toBe(12);
    expect(gridStep('feet')).toBe(12);
    expect(gridStep('inches')).toBe(1);
  });

  it('snaps to 1-inch steps when the grid unit is inches', () => {
    const ground = snapToGrid(V(13.4, 11.6, 0), V(0, 0, 0), V(0, 0, 1), gridStep('inches'));
    expect(ground.toArray()).toEqual([13, 12, 0]);
  });
});

describe('clipSegmentToFace', () => {
  function faceWithHole() {
    const m = new Model();
    const outer = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)].map((p) => m.addVertex(p));
    const hole = [V(8, 8, 0), V(8, 16, 0), V(16, 16, 0), V(16, 8, 0)].map((p) => m.addVertex(p));
    m.addFace([outer, hole]);
    m.prune();
    return [...new ModelIndex(m).faces.values()][0];
  }

  it('stops at a hole edge and handles a zero-length segment on the face', () => {
    const fi = faceWithHole();
    const fromLeft = clipSegmentToFace(fi, V(4, 12, 0), V(20, 12, 0))!;
    expect(fromLeft.x).toBeCloseTo(8, 5);
    expect(fromLeft.y).toBeCloseTo(12, 5);
    const fromRight = clipSegmentToFace(fi, V(20, 12, 0), V(4, 12, 0))!;
    expect(fromRight.x).toBeCloseTo(16, 5);
    expect(fromRight.y).toBeCloseTo(12, 5);

    const still = clipSegmentToFace(fi, V(5, 5, 0), V(5, 5, 0))!;
    expect(still.x).toBeCloseTo(5, 5);
    expect(still.y).toBeCloseTo(5, 5);
    expect(clipSegmentToFace(fi, V(12, 12, 0), V(12, 12, 0))).toBeNull();
  });

  it('keeps a segment that starts on the outer boundary', () => {
    const fi = faceWithHole();
    const inside = clipSegmentToFace(fi, V(0, 12, 0), V(4, 12, 0))!;
    expect(inside.x).toBeCloseTo(4, 5);
    expect(inside.y).toBeCloseTo(12, 5);
    const alongEdge = clipSegmentToFace(fi, V(0, 4, 0), V(0, 20, 0))!;
    expect(alongEdge.x).toBeCloseTo(0, 5);
    expect(alongEdge.y).toBeCloseTo(20, 5);
  });
});

describe('inferSnap with grid snapping', () => {
  it('snaps to the ground grid when the option is on', () => {
    const model = new Model();
    const { index, camera, vp } = setup(model);
    const cursor = clickAt(V(13, 11, 0), camera, vp);

    const snapped = inferSnap(model, index, camera, vp, cursor.x, cursor.y, { gridSnap: true });
    expect(snapped?.kind).toBe('grid');
    expect(snapped?.label).toBe('On Grid');
    expect(snapped?.point.x).toBeCloseTo(12, 6);
    expect(snapped?.point.y).toBeCloseTo(12, 6);
    expect(snapped?.point.z).toBeCloseTo(0, 6);
    expect(snapped?.faceId).toBeNull();

    const normal = inferSnap(model, index, camera, vp, cursor.x, cursor.y);
    expect(normal?.kind).toBe('ground');
    expect(normal?.point.x).toBeCloseTo(13, 4);
    expect(normal?.point.y).toBeCloseTo(11, 4);
  });

  it('snaps to 1-inch grid points when the grid unit is inches', () => {
    const model = new Model();
    const { index, camera, vp } = setup(model);
    const cursor = clickAt(V(13.4, 11.6, 0), camera, vp);

    const snapped = inferSnap(model, index, camera, vp, cursor.x, cursor.y, {
      gridSnap: true,
      gridUnit: 'inches',
    });
    expect(snapped?.kind).toBe('grid');
    expect(snapped?.point.x).toBeCloseTo(13, 6);
    expect(snapped?.point.y).toBeCloseTo(12, 6);
    expect(snapped?.point.z).toBeCloseTo(0, 6);
  });

  it('snaps to a custom grid step in inches', () => {
    const model = new Model();
    const { index, camera, vp } = setup(model);
    const cursor = clickAt(V(14.2, 8.8, 0), camera, vp);

    const snapped = inferSnap(model, index, camera, vp, cursor.x, cursor.y, {
      gridSnap: true,
      gridStep: 6,
    });
    expect(snapped?.kind).toBe('grid');
    expect(snapped?.point.x).toBeCloseTo(12, 6);
    expect(snapped?.point.y).toBeCloseTo(6, 6);
  });

  it('snaps to the grid on the face under the cursor', () => {
    const model = new Model();
    addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
    model.prune();
    const { index, camera, vp } = setup(model);
    const cursor = clickAt(V(8, 8, 48), camera, vp);

    const snapped = inferSnap(model, index, camera, vp, cursor.x, cursor.y, { gridSnap: true });
    expect(snapped?.kind).toBe('grid');
    expect(snapped?.point.x).toBeCloseTo(12, 6);
    expect(snapped?.point.y).toBeCloseTo(12, 6);
    expect(snapped?.point.z).toBeCloseTo(48, 6);
    expect(snapped?.faceId).not.toBeNull();
    expect(isMultipleOfStep(snapped!.point.x)).toBe(true);
    expect(isMultipleOfStep(snapped!.point.y)).toBe(true);
    const top = [...index.faces.values()].find((fi) => fi.normal.z > 0.99)!;
    expect(snapped?.faceId).toBe(top.face.id);
  });

  it('snaps to the grid on a vertical face and keeps the face plane', () => {
    const model = new Model();
    addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
    model.prune();
    const { index, camera, vp } = setup(model);
    const cursor = clickAt(V(24, 17, 7), camera, vp);

    const snapped = inferSnap(model, index, camera, vp, cursor.x, cursor.y, { gridSnap: true });
    expect(snapped?.kind).toBe('grid');
    expect(snapped?.point.x).toBeCloseTo(24, 6);
    expect(snapped?.point.y).toBeCloseTo(12, 6);
    expect(snapped?.point.z).toBeCloseTo(12, 6);
    expect(isMultipleOfStep(snapped!.point.y)).toBe(true);
    expect(isMultipleOfStep(snapped!.point.z)).toBe(true);
    const right = [...index.faces.values()].find((fi) => fi.normal.x > 0.99)!;
    expect(snapped?.faceId).toBe(right.face.id);
  });

  it('does not snap a grid point that would fall outside the face', () => {
    // A small top face away from the grid points.
    const small = new Model();
    addBox(small, V(3, 3, 30), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 4, 4, 4);
    small.prune();
    const s = setup(small);
    const cursor = clickAt(V(5, 5, 34), s.camera, s.vp);
    const snapped = inferSnap(small, s.index, s.camera, s.vp, cursor.x, cursor.y, { gridSnap: true });
    // The nearest grid point (0, 0, z) is outside the small top face, so grid snapping is skipped.
    expect(snapped?.kind).not.toBe('grid');
    expect(snapped?.faceId).not.toBeNull();
  });
});
