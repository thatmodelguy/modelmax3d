import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import { projectToScreen, rayFromClient, type SnapResult, type Viewport } from '../src/core/infer';
import {
  AXIS_COLORS,
  HOVER_ANCHOR_MS,
  InferenceState,
  MAX_INFERENCE_ANCHORS,
  acceptsAlignmentSnap,
  buildAlignmentLines,
  findAlignmentSnap,
  type AlignmentLineInput,
  type AxisDirections,
} from '../src/core/inference';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

const WORLD_AXES: AxisDirections = {
  x: V(1, 0, 0),
  y: V(0, 1, 0),
  z: V(0, 0, 1),
};

function makeView(target = V(8, 4, 8)) {
  const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(90, -120, 85);
  camera.lookAt(target);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  return { camera, vp };
}

function anchorInput(
  point: Vector3,
  options: { localAxes?: AxisDirections | null; edgeDirection?: Vector3 | null } = {},
): AlignmentLineInput {
  return {
    point,
    worldAxes: WORLD_AXES,
    localAxes: options.localAxes ?? null,
    edgeDirection: options.edgeDirection ?? null,
  };
}

function cursorAt(point: Vector3, camera: PerspectiveCamera, vp: Viewport) {
  const screen = projectToScreen(point, camera, vp);
  const ray = new Ray();
  rayFromClient(screen.x, screen.y, camera, vp, ray);
  return { x: screen.x, y: screen.y, ray };
}

describe('Hover inference anchors', () => {
  it('locks a point after the hover delay and keeps the newest anchors FIFO', () => {
    const state = new InferenceState();
    expect(state.observe({ point: V(0, 0, 0), kind: 'endpoint' }, 1000)).toBe('started');
    expect(state.observe({ point: V(0, 0, 0), kind: 'endpoint' }, 1200)).toBe('same');
    expect(state.poll(1000 + HOVER_ANCHOR_MS - 1)).toBeNull();
    const first = state.poll(1000 + HOVER_ANCHOR_MS);
    expect(first).not.toBeNull();
    expect(first!.point.toArray()).toEqual([0, 0, 0]);
    expect(state.anchors).toHaveLength(1);

    const points = [V(10, 0, 0), V(20, 0, 0), V(30, 0, 0)];
    for (let i = 0; i < points.length; i++) {
      const start = 2000 + i * 1000;
      expect(state.observe({ point: points[i], kind: 'midpoint' }, start)).toBe('started');
      expect(state.poll(start + HOVER_ANCHOR_MS)?.point.toArray()).toEqual(points[i].toArray());
    }
    expect(state.anchors).toHaveLength(MAX_INFERENCE_ANCHORS);
    expect(state.anchors.map((a) => a.point.x)).toEqual([10, 20, 30]);
    expect(state.anchors.some((a) => a.point.x === 0)).toBe(false);

    // Hovering an already locked point does not create a duplicate.
    expect(state.observe({ point: V(30, 0, 0), kind: 'endpoint' }, 6000)).toBe('same');
    expect(state.poll(7000)).toBeNull();

    state.clear();
    expect(state.anchors).toHaveLength(0);
    expect(state.hover).toBeNull();
  });

  it('stores local axes and edge directions in world space on a woken anchor', () => {
    const state = new InferenceState();
    const localAxes: AxisDirections = {
      x: V(1, 1, 0).normalize(),
      y: V(-1, 1, 0).normalize(),
      z: V(0, 0, 1),
    };
    state.observe(
      {
        point: V(5, 5, 5),
        kind: 'midpoint',
        localAxes,
        edgeDirection: V(2, 2, 0),
      },
      100,
    );
    const anchor = state.poll(100 + HOVER_ANCHOR_MS)!;
    expect(anchor.localAxes!.x.x).toBeCloseTo(1 / Math.SQRT2);
    expect(anchor.localAxes!.x.y).toBeCloseTo(1 / Math.SQRT2);
    expect(anchor.edgeDirection!.x).toBeCloseTo(1 / Math.SQRT2);
    expect(anchor.edgeDirection!.y).toBeCloseTo(1 / Math.SQRT2);
    expect(anchor.edgeDirection!.length()).toBeCloseTo(1);
  });

  it('drops local axes that duplicate world axes and adds a unique edge extension', () => {
    const parallelLocal = buildAlignmentLines(anchorInput(V(0, 0, 0), { localAxes: WORLD_AXES }));
    expect(parallelLocal.map((line) => line.axis)).toEqual(['x', 'y', 'z']);

    const rotatedLocal: AxisDirections = {
      x: V(1, 1, 0).normalize(),
      y: V(-1, 1, 0).normalize(),
      z: V(0, 0, 1),
    };
    const withLocal = buildAlignmentLines(
      anchorInput(V(0, 0, 0), { localAxes: rotatedLocal, edgeDirection: V(1, 0, 1) }),
    );
    expect(withLocal.map((line) => line.axis)).toEqual([
      'x',
      'y',
      'z',
      'local-x',
      'local-y',
      'edge',
    ]);
    const edge = withLocal.find((line) => line.axis === 'edge')!;
    expect(edge.color).toBe(AXIS_COLORS.edge);
    expect(edge.label).toBe('On Edge Extension');
    expect(edge.direction.x).toBeCloseTo(1 / Math.SQRT2);
    expect(edge.direction.z).toBeCloseTo(1 / Math.SQRT2);
  });
});

describe('Alignment snap acceptance', () => {
  const axis = { kind: 'axis' } as SnapResult;
  const intersection = { kind: 'intersection' } as SnapResult;

  it('lets intersections win, key points beat axis lines, and grid snap win over both', () => {
    expect(acceptsAlignmentSnap(axis, null)).toBe(true);
    expect(acceptsAlignmentSnap(axis, 'face')).toBe(true);
    expect(acceptsAlignmentSnap(axis, 'ground')).toBe(true);
    expect(acceptsAlignmentSnap(axis, 'endpoint')).toBe(false);
    expect(acceptsAlignmentSnap(axis, 'midpoint')).toBe(false);
    expect(acceptsAlignmentSnap(axis, 'edge')).toBe(false);
    expect(acceptsAlignmentSnap(intersection, 'endpoint')).toBe(true);
    expect(acceptsAlignmentSnap(axis, 'face', true)).toBe(false);
    expect(acceptsAlignmentSnap(intersection, 'endpoint', true)).toBe(false);
    expect(acceptsAlignmentSnap(null, 'face')).toBe(false);
  });
});

describe('Alignment line and intersection snapping', () => {
  it('snaps to the X axis line and returns a guide from the anchor', () => {
    const { camera, vp } = makeView();
    const anchor = V(10, 10, 20);
    const target = V(40, 10, 20);
    const cursor = cursorAt(target, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(anchor)],
      camera,
      vp,
      cursor.ray,
      cursor.x,
      cursor.y,
    );
    expect(result).not.toBeNull();
    expect(result!.kind).toBe('axis');
    expect(result!.label).toBe('On Red Axis');
    expect(result!.color).toBe(AXIS_COLORS.x);
    expect(result!.point.x).toBeCloseTo(40, 3);
    expect(result!.point.y).toBeCloseTo(10, 3);
    expect(result!.point.z).toBeCloseTo(20, 3);
    expect(result!.guides).toHaveLength(1);
    expect(result!.guides[0].from.distanceTo(anchor)).toBeCloseTo(0);
    expect(result!.guides[0].to.distanceTo(result!.point)).toBeCloseTo(0);
  });

  it('snaps to an edge extension with the magenta color', () => {
    const { camera, vp } = makeView(V(4, 4, 0));
    const anchor = V(0, 0, 0);
    const edgeDir = V(1, 1, 0);
    const target = V(8, 8, 0);
    const cursor = cursorAt(target, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(anchor, { edgeDirection: edgeDir })],
      camera,
      vp,
      cursor.ray,
      cursor.x,
      cursor.y,
    );
    expect(result).not.toBeNull();
    expect(result!.kind).toBe('axis');
    expect(result!.label).toBe('On Edge Extension');
    expect(result!.color).toBe(AXIS_COLORS.edge);
    expect(result!.point.distanceTo(target)).toBeLessThan(0.05);
  });

  it('snaps to a rotated local group axis', () => {
    const { camera, vp } = makeView(V(10, 10, 5));
    const localAxes: AxisDirections = {
      x: V(1, 1, 0).normalize(),
      y: V(-1, 1, 0).normalize(),
      z: V(0, 0, 1),
    };
    const anchor = V(0, 0, 5);
    const target = anchor.clone().addScaledVector(localAxes.x, 20);
    const cursor = cursorAt(target, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(anchor, { localAxes })],
      camera,
      vp,
      cursor.ray,
      cursor.x,
      cursor.y,
    );
    expect(result).not.toBeNull();
    expect(result!.kind).toBe('axis');
    expect(result!.label).toBe('On Local Red Axis');
    expect(result!.point.distanceTo(target)).toBeLessThan(0.05);
  });

  it('does not snap when the cursor is far from every alignment line', () => {
    const { camera, vp } = makeView();
    const anchor = V(10, 10, 20);
    const farTarget = V(40, 10, 20);
    const cursor = cursorAt(farTarget, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(anchor)],
      camera,
      vp,
      cursor.ray,
      cursor.x + 120,
      cursor.y + 90,
    );
    expect(result).toBeNull();
  });

  it('matches height along a horizontal line from a top corner anchor', () => {
    const { camera, vp } = makeView(V(10, 0, 10));
    const topCorner = V(0, 0, 10);
    const targetAtSameHeight = V(24, 0, 10);
    const cursor = cursorAt(targetAtSameHeight, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(topCorner)],
      camera,
      vp,
      cursor.ray,
      cursor.x,
      cursor.y,
    );
    expect(result).not.toBeNull();
    expect(result!.label).toBe('On Red Axis');
    expect(result!.point.z).toBeCloseTo(10, 3);
    expect(result!.point.distanceTo(targetAtSameHeight)).toBeLessThan(0.05);
  });

  it('snaps to the 3D intersection of X from anchor A and Y from anchor B with two guides', () => {
    const { camera, vp } = makeView(V(5, 5, 0));
    const a = V(0, 0, 0);
    const b = V(10, 10, 0);
    const corner = V(10, 0, 0);
    const cursor = cursorAt(corner, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(a), anchorInput(b)],
      camera,
      vp,
      cursor.ray,
      cursor.x,
      cursor.y,
    );
    expect(result).not.toBeNull();
    expect(result!.kind).toBe('intersection');
    expect(result!.label).toBe('Intersection');
    expect(result!.point.x).toBeCloseTo(10, 3);
    expect(result!.point.y).toBeCloseTo(0, 3);
    expect(result!.point.z).toBeCloseTo(0, 3);
    expect(result!.guides).toHaveLength(2);
    expect(result!.guides[0].from.distanceTo(a)).toBeCloseTo(0);
    expect(result!.guides[1].from.distanceTo(b)).toBeCloseTo(0);
    expect(result!.guides[0].to.distanceTo(corner)).toBeCloseTo(0);
    expect(result!.guides[1].to.distanceTo(corner)).toBeCloseTo(0);
    expect(result!.guides.map((guide) => guide.color)).toEqual([
      AXIS_COLORS.x,
      AXIS_COLORS.y,
    ]);
  });

  it('does not treat skew horizontal lines at different heights as a 3D intersection', () => {
    const { camera, vp } = makeView(V(5, 5, 5));
    const a = V(0, 0, 0);
    const b = V(10, 10, 5);
    const projectedCorner = V(10, 0, 0);
    const cursor = cursorAt(projectedCorner, camera, vp);
    const result = findAlignmentSnap(
      [anchorInput(a), anchorInput(b)],
      camera,
      vp,
      cursor.ray,
      cursor.x,
      cursor.y,
    );
    expect(result).not.toBeNull();
    expect(result!.kind).toBe('axis');
    expect(result!.label).toBe('On Red Axis');
    expect(result!.point.x).toBeCloseTo(10, 3);
    expect(result!.point.y).toBeCloseTo(0, 3);
    expect(result!.point.z).toBeCloseTo(0, 3);
  });
});
