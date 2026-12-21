import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { inferSnap, rayFromClient, type SnapResult, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import {
  CIRCLE_MAX_SEGMENTS,
  CIRCLE_MIN_SEGMENTS,
  CIRCLE_SEGMENTS,
  addCircleFace,
  addBox,
  circlePoints,
  clampCircleSegments,
  drawCircleOnFace,
} from '../src/core/ops';
import { CircleTool } from '../src/tools/circle';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w: number, d: number, h: number): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function groundFace(): Model {
  const m = new Model();
  const ids = [V(0, 0, 0), V(48, 0, 0), V(48, 48, 0), V(0, 48, 0)].map((p) => m.addVertex(p));
  m.addFace([ids]);
  m.prune();
  return m;
}

function makeMockApp(model: Model, gridSnap = false, circleSegments = CIRCLE_SEGMENTS) {
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const ray = new Ray();
  const state = {
    model,
    index: new ModelIndex(model),
    mouse: { x: 0, y: 0 },
    previewPolygon: null as Vector3[] | null,
    lastSnap: null as SnapResult | null,
    flashes: [] as string[],
  };
  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    ray,
    localCamera: camera,
    get snapIndex() {
      return state.index;
    },
    activeFaceIdForSnap(faceId: number) {
      return state.index.faces.has(faceId) ? faceId : null;
    },
    mouse: state.mouse,
    gridSnap,
    gridStep: 12,
    circleSegments,
    view: {
      camera,
      setPreviewPolygon(points: Vector3[] | null) {
        state.previewPolygon = points ? points.map((p) => p.clone()) : null;
      },
    },
    get vp() {
      return vp;
    },
    snap(clientX = state.mouse.x, clientY = state.mouse.y): SnapResult | null {
      return inferSnap(state.model, state.index, camera, vp, clientX, clientY, { gridSnap });
    },
    showSnap(snap: SnapResult | null) {
      state.lastSnap = snap;
    },
    hideSnap() {
      state.lastSnap = null;
    },
    showTip(_text: string) {},
    hideTip() {},
    flash(text: string) {
      state.flashes.push(text);
    },
    commit(_label: string, fn: (m: Model) => void): boolean {
      const before = state.model.serialize();
      const next = state.model.clone();
      fn(next);
      next.prune();
      if (before === next.serialize()) return false;
      state.model = next;
      state.index = new ModelIndex(next);
      return true;
    },
  };
  const setCursor = (world: Vector3): void => {
    const p = world.clone().project(camera);
    state.mouse.x = vp.left + (p.x * 0.5 + 0.5) * vp.width;
    state.mouse.y = vp.top + (-p.y * 0.5 + 0.5) * vp.height;
    rayFromClient(state.mouse.x, state.mouse.y, camera, vp, ray);
  };
  return { app: app as unknown as App, state, setCursor };
}

const polyArea = (segments: number, radius: number): number =>
  0.5 * segments * radius * radius * Math.sin((2 * Math.PI) / segments);

describe('circle geometry', () => {
  it('draws a circle on a face and splits it into a circle and a ring', () => {
    const m = makeBox(24, 36, 48);
    const top = [...m.faces.values()].find((f) => new ModelIndex(m).faces.get(f.id)!.normal.z > 0.99)!;
    expect(drawCircleOnFace(m, top.id, V(12, 18, 48), V(1, 0, 0), V(0, 1, 0), 6, 24)).toBe(true);
    expect(m.looseEdges).toHaveLength(0);
    expect(m.faces.size).toBe(7);

    const idx = new ModelIndex(m);
    const tops = [...idx.faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(tops).toHaveLength(2);
    const circle = tops.find((fi) => fi.area < 200)!;
    const ring = tops.find((fi) => fi.area > 200)!;
    expect(circle.area).toBeCloseTo(polyArea(24, 6), 6);
    expect(ring.area).toBeCloseTo(24 * 36 - polyArea(24, 6), 6);
    expect(ring.face.loops).toHaveLength(2);
    for (const fi of tops) {
      for (const id of fi.face.loops[0]) expect(m.position(id).z).toBeCloseTo(48, 6);
    }
  });

  it('adds a free-space circle face facing away from the view direction', () => {
    const m = new Model();
    expect(addCircleFace(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 10, V(0, 0, -1), 24)).toBe(true);
    expect(m.faces.size).toBe(1);
    expect(m.looseEdges).toHaveLength(0);
    const face = [...m.faces.values()][0];
    expect(face.loops[0]).toHaveLength(24);
    const fi = new ModelIndex(m).faces.get(face.id)!;
    expect(fi.normal.z).toBeCloseTo(1, 6);
    expect(fi.area).toBeCloseTo(polyArea(24, 10), 6);
    for (const p of circlePoints(V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 10, 24)) {
      expect(Math.hypot(p.x, p.y)).toBeCloseTo(10, 6);
    }
    expect(addCircleFace(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 10, V(0, 0, -1), 24)).toBe(false);
    expect(m.faces.size).toBe(1);
  });

  it('clamps circle segment counts to a valid polygon range', () => {
    expect(clampCircleSegments(Number.NaN)).toBe(CIRCLE_SEGMENTS);
    expect(clampCircleSegments(2)).toBe(CIRCLE_MIN_SEGMENTS);
    expect(clampCircleSegments(8.4)).toBe(8);
    expect(clampCircleSegments(999)).toBe(CIRCLE_MAX_SEGMENTS);
  });
});

describe('Circle tool', () => {
  it('previews a circle from the center to the cursor and commits it on a flat face', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(36, 24, 0));
    tool.onMove(app);
    expect(state.previewPolygon).not.toBeNull();
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(CIRCLE_SEGMENTS);
    expect(pts[0].x).toBeCloseTo(36, 4);
    expect(pts[0].y).toBeCloseTo(24, 4);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
      expect(p.z).toBeCloseTo(0, 6);
    }

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(2);
    expect(state.model.looseEdges).toHaveLength(0);
    const idx = new ModelIndex(state.model);
    const areas = [...idx.faces.values()].map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 12), 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - polyArea(CIRCLE_SEGMENTS, 12), 4);
    expect(state.previewPolygon).toBeNull();
  });

  it('uses the chosen segment count for an octagon preview and commit', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), false, 8);
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(36, 24, 0));
    tool.onMove(app);
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(8);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
      expect(p.z).toBeCloseTo(0, 6);
    }

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(2);
    expect(state.model.looseEdges).toHaveLength(0);
    const faces = [...new ModelIndex(state.model).faces.values()];
    const areas = faces.map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(polyArea(8, 12), 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - polyArea(8, 12), 4);
    const octagon = faces.find((fi) => fi.area < 1000)!;
    expect(octagon.face.loops[0]).toHaveLength(8);
  });

  it('uses the chosen segment count for a free-space polygon and typed radius', () => {
    const { app, state, setCursor } = makeMockApp(new Model(), false, 6);
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(30, 24, 0));
    tool.onMove(app);
    expect(state.previewPolygon).toHaveLength(6);
    tool.onSubmit(app, '12');
    expect(state.flashes).toHaveLength(0);
    expect(state.model.faces.size).toBe(1);
    const face = [...state.model.faces.values()][0];
    expect(face.loops[0]).toHaveLength(6);
    const fi = new ModelIndex(state.model).faces.get(face.id)!;
    expect(fi.area).toBeCloseTo(polyArea(6, 12), 4);
  });

  it('updates the preview when the segment count changes mid-draw', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(36, 24, 0));
    tool.onMove(app);
    expect(state.previewPolygon).toHaveLength(CIRCLE_SEGMENTS);

    app.circleSegments = 12;
    tool.onMove(app);
    expect(state.previewPolygon).toHaveLength(12);
    for (const p of state.previewPolygon!) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
    }
  });

  it('accepts a typed radius after the center click', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(30, 24, 0));
    tool.onMove(app);
    tool.onSubmit(app, '6');
    expect(state.flashes).toHaveLength(0);
    expect(state.model.faces.size).toBe(2);
    const idx = new ModelIndex(state.model);
    const areas = [...idx.faces.values()].map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 6), 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - polyArea(CIRCLE_SEGMENTS, 6), 4);
  });

  it('draws a circle on the top face of a box', () => {
    const { app, state, setCursor } = makeMockApp(makeBox(48, 48, 48));
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.lastSnap?.faceId).not.toBeNull();
    tool.onPointerDown(app);

    setCursor(V(36, 24, 48));
    tool.onMove(app);
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(CIRCLE_SEGMENTS);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
      expect(p.z).toBeCloseTo(48, 6);
    }

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(7);
    expect(state.model.looseEdges).toHaveLength(0);
    const tops = [...new ModelIndex(state.model).faces.values()].filter((fi) => fi.normal.z > 0.99);
    expect(tops).toHaveLength(2);
    const areas = tops.map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 12), 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - polyArea(CIRCLE_SEGMENTS, 12), 4);
  });

  it('draws a circle on the ground when there is no face', () => {
    const { app, state, setCursor } = makeMockApp(new Model());
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('ground');
    tool.onPointerDown(app);

    setCursor(V(36, 24, 0));
    tool.onMove(app);
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(CIRCLE_SEGMENTS);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
      expect(p.z).toBeCloseTo(0, 6);
    }

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(1);
    expect(state.model.looseEdges).toHaveLength(0);
    const fi = [...new ModelIndex(state.model).faces.values()][0];
    expect(fi.normal.z).toBeCloseTo(1, 6);
    expect(fi.area).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 12), 4);
  });

  it('draws a circle on a vertical face', () => {
    const { app, state, setCursor } = makeMockApp(makeBox(48, 48, 48));
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 0, 24));
    tool.onMove(app);
    expect(state.lastSnap?.faceId).not.toBeNull();
    tool.onPointerDown(app);

    setCursor(V(36, 0, 24));
    tool.onMove(app);
    const pts = state.previewPolygon!;
    expect(pts[0].x).toBeCloseTo(36, 4);
    expect(pts[0].z).toBeCloseTo(24, 4);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.z - 24)).toBeCloseTo(12, 4);
      expect(p.y).toBeCloseTo(0, 6);
    }

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(7);
    expect(state.model.looseEdges).toHaveLength(0);
    const fronts = [...new ModelIndex(state.model).faces.values()].filter((fi) => fi.normal.y < -0.99);
    expect(fronts).toHaveLength(2);
    const areas = fronts.map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 12), 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - polyArea(CIRCLE_SEGMENTS, 12), 4);
  });

  it('uses grid snapping for the radius point on the ground', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), true);
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    tool.onPointerDown(app);

    setCursor(V(34, 25, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    const pts = state.previewPolygon!;
    expect(pts[0].x).toBeCloseTo(36, 4);
    expect(pts[0].y).toBeCloseTo(24, 4);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
    }
  });

  it('uses grid snapping for the radius point on a face', () => {
    const { app, state, setCursor } = makeMockApp(makeBox(48, 48, 48), true);
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    tool.onPointerDown(app);

    setCursor(V(34, 25, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    const pts = state.previewPolygon!;
    expect(pts[0].x).toBeCloseTo(36, 4);
    expect(pts[0].y).toBeCloseTo(24, 4);
    expect(pts[0].z).toBeCloseTo(48, 6);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(12, 4);
    }

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(7);
    expect(state.model.looseEdges).toHaveLength(0);
  });

  it('snaps the radius point to the origin on the ground', () => {
    const { app, state, setCursor } = makeMockApp(new Model());
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(0.3, 0.3, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('origin');
    const pts = state.previewPolygon!;
    expect(pts[0].x).toBeCloseTo(0, 4);
    expect(pts[0].y).toBeCloseTo(0, 4);
    for (const p of pts) {
      expect(Math.hypot(p.x - 24, p.y - 24)).toBeCloseTo(Math.hypot(24, 24), 4);
      expect(p.z).toBeCloseTo(0, 6);
    }
  });

  it('accepts a typed radius on a face and converts feet', () => {
    const { app, state, setCursor } = makeMockApp(makeBox(48, 48, 48));
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(30, 24, 48));
    tool.onMove(app);
    tool.onSubmit(app, "1'");
    expect(state.flashes).toHaveLength(0);
    expect(state.model.faces.size).toBe(7);
    expect(state.model.looseEdges).toHaveLength(0);
    const tops = [...new ModelIndex(state.model).faces.values()].filter((fi) => fi.normal.z > 0.99);
    const areas = tops.map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 12), 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - polyArea(CIRCLE_SEGMENTS, 12), 4);
  });

  it('accepts a typed radius on the ground when there is no face', () => {
    const { app, state, setCursor } = makeMockApp(new Model());
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(24, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(30, 24, 0));
    tool.onMove(app);
    tool.onSubmit(app, '6');
    expect(state.flashes).toHaveLength(0);
    expect(state.model.faces.size).toBe(1);
    const fi = [...new ModelIndex(state.model).faces.values()][0];
    expect(fi.normal.z).toBeCloseTo(1, 6);
    expect(fi.area).toBeCloseTo(polyArea(CIRCLE_SEGMENTS, 6), 4);
  });
});
