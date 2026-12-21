import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import {
  ARC_MAX_SEGMENTS,
  ARC_MIN_SEGMENTS,
  ARC_SEGMENTS,
  addArcEdges,
  arcPoints,
  clampArcSegments,
  drawArcOnFace,
} from '../src/core/arc';
import { inferSnap, rayFromClient, type SnapResult, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox, addLooseEdge } from '../src/core/ops';
import { ArcTool } from '../src/tools/arc';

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

function hasVertex(model: Model, x: number, y: number, z: number): boolean {
  return [...model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4);
}

/** Area between the polyline arc and its chord, with N equal segments. */
function arcSegmentArea(chord: number, bulge: number, segments = ARC_SEGMENTS): number {
  const half = chord / 2;
  const radius = (half * half + bulge * bulge) / (2 * bulge);
  const theta = 2 * Math.asin(half / radius);
  return 0.5 * radius * radius * (segments * Math.sin(theta / segments) - Math.sin(theta));
}

describe('arc geometry', () => {
  it('builds a minor arc through the bulge point', () => {
    const pts = arcPoints(V(0, 0, 0), V(24, 0, 0), 6, V(0, 0, 1), 24);
    expect(pts).toHaveLength(25);
    expect(pts[0].distanceTo(V(0, 0, 0))).toBeLessThan(1e-9);
    expect(pts[24].distanceTo(V(24, 0, 0))).toBeLessThan(1e-9);
    expect(pts[12].x).toBeCloseTo(12, 6);
    expect(pts[12].y).toBeCloseTo(6, 6);
    expect(pts[12].z).toBeCloseTo(0, 6);
    const center = V(12, -9, 0);
    for (const p of pts) {
      expect(p.distanceTo(center)).toBeCloseTo(15, 6);
      expect(p.z).toBeCloseTo(0, 6);
    }
  });

  it('flips the arc with a negative bulge and can make a major arc', () => {
    const below = arcPoints(V(0, 0, 0), V(24, 0, 0), -6, V(0, 0, 1), 24);
    expect(below[12].x).toBeCloseTo(12, 6);
    expect(below[12].y).toBeCloseTo(-6, 6);

    const major = arcPoints(V(0, 0, 0), V(24, 0, 0), 24, V(0, 0, 1), 24);
    expect(major).toHaveLength(25);
    expect(major[12].x).toBeCloseTo(12, 6);
    expect(major[12].y).toBeCloseTo(24, 6);
    const center = V(12, 9, 0);
    for (const p of major) expect(p.distanceTo(center)).toBeCloseTo(15, 6);
  });

  it('rejects a zero bulge or a zero chord', () => {
    expect(arcPoints(V(0, 0, 0), V(24, 0, 0), 0, V(0, 0, 1))).toEqual([]);
    expect(arcPoints(V(0, 0, 0), V(0, 0, 0), 6, V(0, 0, 1))).toEqual([]);
  });

  it('clamps arc segment counts to a valid range', () => {
    expect(clampArcSegments(Number.NaN)).toBe(ARC_SEGMENTS);
    expect(clampArcSegments(1)).toBe(ARC_MIN_SEGMENTS);
    expect(clampArcSegments(8.4)).toBe(8);
    expect(clampArcSegments(999)).toBe(ARC_MAX_SEGMENTS);
  });

  it('splits a face when the arc runs between two boundary points', () => {
    const m = groundFace();
    const faceId = [...m.faces.keys()][0];
    expect(drawArcOnFace(m, faceId, V(0, 24, 0), V(48, 24, 0), 12, V(0, 0, 1))).toBe(true);
    m.prune();
    expect(m.faces.size).toBe(2);
    expect(m.looseEdges).toHaveLength(0);
    const areas = [...new ModelIndex(m).faces.values()].map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas[0] + areas[1]).toBeCloseTo(48 * 48, 4);
    expect(areas[0]).toBeCloseTo(48 * 24 - arcSegmentArea(48, 12), 3);
    expect(hasVertex(m, 24, 36, 0)).toBe(true);
  });

  it('keeps an open arc inside a face as loose edges', () => {
    const m = groundFace();
    const faceId = [...m.faces.keys()][0];
    expect(drawArcOnFace(m, faceId, V(12, 12, 0), V(36, 12, 0), 8, V(0, 0, 1))).toBe(true);
    m.prune();
    expect(m.faces.size).toBe(1);
    expect(m.looseEdges).toHaveLength(ARC_SEGMENTS);
    for (const [a, b] of m.looseEdges) {
      expect(m.position(a).z).toBeCloseTo(0, 6);
      expect(m.position(b).z).toBeCloseTo(0, 6);
    }
    expect([...new ModelIndex(m).faces.values()][0].area).toBeCloseTo(48 * 48, 4);
  });

  it('splits existing loose lines where an arc joins them at a corner', () => {
    const m = new Model();
    const bottom = m.addVertex(V(0, 0, 0));
    const corner = m.addVertex(V(0, 0, 48));
    const right = m.addVertex(V(48, 0, 48));
    addLooseEdge(m, bottom, corner);
    addLooseEdge(m, corner, right);
    m.prune();

    expect(addArcEdges(m, V(0, 0, 24), V(24, 0, 48), -8, V(0, 1, 0), V(0, 0, -1), 8)).toBe(true);
    m.prune();

    // The arc and the two corner pieces form the closed corner face; each long
    // line is now split at the arc end, so only the outer pieces stay loose.
    expect(m.faces.size).toBe(1);
    expect([...m.faces.values()][0].loops[0]).toHaveLength(10);
    expect(m.looseEdges).toHaveLength(2);
    expect(hasVertex(m, 0, 0, 24)).toBe(true);
    expect(hasVertex(m, 24, 0, 48)).toBe(true);
    const start = [...m.vertices.values()].find((v) => Math.hypot(v.x, v.y, v.z - 24) < 1e-4)!;
    const idx = new ModelIndex(m);
    const incident = idx.edgeList.filter((e) => e.a === start.id || e.b === start.id);
    expect(incident).toHaveLength(3);
    expect(
      m.looseEdges.some(([a, b]) => {
        const pa = m.position(a);
        const pb = m.position(b);
        return pa.z === 0 && pb.z === 48 && pa.x === 0 && pb.x === 0;
      }),
    ).toBe(false);
  });

  it('adds free-space arc edges and closes a face with an existing chord', () => {
    const m = new Model();
    expect(addArcEdges(m, V(0, 24, 0), V(48, 24, 0), 12, V(0, 0, 1), V(0, 0, -1))).toBe(true);
    m.prune();
    expect(m.faces.size).toBe(0);
    expect(m.looseEdges).toHaveLength(ARC_SEGMENTS);
    expect(m.vertices.size).toBe(ARC_SEGMENTS + 1);
    expect(hasVertex(m, 24, 36, 0)).toBe(true);

    const closed = new Model();
    const a = closed.addVertex(V(0, 24, 0));
    const b = closed.addVertex(V(48, 24, 0));
    addLooseEdge(closed, a, b);
    closed.prune();
    expect(addArcEdges(closed, V(0, 24, 0), V(48, 24, 0), 12, V(0, 0, 1), V(0, 0, -1))).toBe(true);
    closed.prune();
    expect(closed.faces.size).toBe(1);
    expect(closed.looseEdges).toHaveLength(0);
    const area = [...new ModelIndex(closed).faces.values()][0].area;
    expect(area).toBeCloseTo(arcSegmentArea(48, 12), 3);
  });
});

function makeMockApp(model: Model, gridSnap = false, arcSegments = ARC_SEGMENTS) {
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
    previewLines: null as number[] | null,
    lastSnap: null as SnapResult | null,
    lastTip: null as string | null,
    flashes: [] as string[],
    commits: [] as string[],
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
    arcSegments,
    view: {
      camera,
      setPreviewLines(lines: number[] | null) {
        state.previewLines = lines ? [...lines] : null;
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
    showTip(text: string) {
      state.lastTip = text;
    },
    hideTip() {
      state.lastTip = null;
    },
    flash(text: string) {
      state.flashes.push(text);
    },
    commit(label: string, fn: (m: Model) => void): boolean {
      state.commits.push(label);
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
    const worldPoint = world.clone();
    const p = worldPoint.project(camera);
    state.mouse.x = vp.left + (p.x * 0.5 + 0.5) * vp.width;
    state.mouse.y = vp.top + (-p.y * 0.5 + 0.5) * vp.height;
    rayFromClient(state.mouse.x, state.mouse.y, camera, vp, ray);
  };
  return { app: app as unknown as App, state, setCursor };
}

describe('2 Point Arc tool', () => {
  it('previews the chord and arc, then splits a ground face on the third click', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(48, 24, 0));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(6);
    expect(state.lastTip).toBe('4\'');
    tool.onPointerDown(app);

    setCursor(V(24, 36, 0));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(ARC_SEGMENTS * 6);
    expect(state.lastTip).toBe('1\'');
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.previewLines).toBeNull();
    expect(state.model.faces.size).toBe(2);
    expect(state.model.looseEdges).toHaveLength(0);
    const areas = [...new ModelIndex(state.model).faces.values()]
      .map((fi) => fi.area)
      .sort((a, b) => a - b);
    expect(areas[0] + areas[1]).toBeCloseTo(48 * 48, 4);
    expect(areas[0]).toBeCloseTo(48 * 24 - arcSegmentArea(48, 12), 3);
    expect(hasVertex(state.model, 24, 36, 0)).toBe(true);
  });

  it('uses the chosen segment count for the arc preview and commit', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), false, 6);
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(48, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 36, 0));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(6 * 6);
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(2);
    expect(state.model.looseEdges).toHaveLength(0);
    const areas = [...new ModelIndex(state.model).faces.values()]
      .map((fi) => fi.area)
      .sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(48 * 24 - arcSegmentArea(48, 12, 6), 3);
    expect(hasVertex(state.model, 24, 36, 0)).toBe(true);
  });

  it('uses the chosen segment count for free-space arc edges and a typed bulge', () => {
    const { app, state, setCursor } = makeMockApp(new Model(), false, 6);
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(48, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 36, 0));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(6 * 6);
    tool.onSubmit(app, "1'");

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(0);
    expect(state.model.looseEdges).toHaveLength(6);
    expect(state.model.vertices.size).toBe(7);
    expect(hasVertex(state.model, 24, 36, 0)).toBe(true);
  });

  it('updates the arc preview when the segment count changes mid-draw', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(48, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 36, 0));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(ARC_SEGMENTS * 6);

    app.arcSegments = 8;
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(8 * 6);
    for (let i = 2; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(0, 6);
    }
  });

  it('accepts a typed bulge, including a negative value that flips the arc', () => {
    {
      const { app, state, setCursor } = makeMockApp(groundFace());
      const tool = new ArcTool();
      tool.activate();

      setCursor(V(0, 24, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(48, 24, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(24, 36, 0));
      tool.onMove(app);
      expect(tool.onSubmit(app, "1'")).toBe(false);

      expect(state.commits).toEqual(['Arc']);
      expect(state.flashes).toHaveLength(0);
      expect(state.model.faces.size).toBe(2);
      const areas = [...new ModelIndex(state.model).faces.values()]
        .map((fi) => fi.area)
        .sort((a, b) => a - b);
      expect(areas[0]).toBeCloseTo(48 * 24 - arcSegmentArea(48, 12), 3);
    }
    {
      const { app, state, setCursor } = makeMockApp(groundFace());
      const tool = new ArcTool();
      tool.activate();

      setCursor(V(0, 24, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(48, 24, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(24, 36, 0));
      tool.onMove(app);
      tool.onSubmit(app, '-12');

      expect(state.commits).toEqual(['Arc']);
      expect(state.flashes).toHaveLength(0);
      expect(state.model.faces.size).toBe(2);
      expect(hasVertex(state.model, 24, 12, 0)).toBe(true);
      expect(hasVertex(state.model, 24, 36, 0)).toBe(false);
    }
  });

  it('rejects a bad typed bulge without changing the model', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(48, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 36, 0));
    tool.onMove(app);
    tool.onSubmit(app, 'wide');

    expect(state.flashes).toHaveLength(1);
    expect(state.commits).toHaveLength(0);
    expect(state.model.faces.size).toBe(1);
    expect(state.previewLines).not.toBeNull();
  });

  it('draws arc edges in free space with no face', () => {
    const { app, state, setCursor } = makeMockApp(new Model());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(48, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 36, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(0);
    expect(state.model.looseEdges).toHaveLength(ARC_SEGMENTS);
    expect(state.model.vertices.size).toBe(ARC_SEGMENTS + 1);
    expect(hasVertex(state.model, 0, 24, 0)).toBe(true);
    expect(hasVertex(state.model, 48, 24, 0)).toBe(true);
    expect(hasVertex(state.model, 24, 36, 0)).toBe(true);
  });

  it('draws a loose arc on the top face of a box', () => {
    const { app, state, setCursor } = makeMockApp(makeBox(48, 48, 48));
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(16, 24, 48));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(32, 24, 48));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 32, 48));
    tool.onMove(app);
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(6);
    expect(state.model.looseEdges).toHaveLength(ARC_SEGMENTS);
    for (const [a, b] of state.model.looseEdges) {
      expect(state.model.position(a).z).toBeCloseTo(48, 6);
      expect(state.model.position(b).z).toBeCloseTo(48, 6);
    }
  });

  it('snaps arc points to the grid when grid snap is on', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), true);
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(1, 23, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(47, 25, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(25, 37, 0));
    tool.onMove(app);
    expect(state.lastTip).toBe('1\'');
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(2);
    expect(hasVertex(state.model, 0, 24, 0)).toBe(true);
    expect(hasVertex(state.model, 48, 24, 0)).toBe(true);
    expect(hasVertex(state.model, 24, 36, 0)).toBe(true);
  });

  it('snaps the end point to a loose line off the start plane without an arrow key', () => {
    const m = new Model();
    const bottom = m.addVertex(V(0, 0, 0));
    const corner = m.addVertex(V(0, 0, 48));
    const right = m.addVertex(V(48, 0, 48));
    addLooseEdge(m, bottom, corner);
    addLooseEdge(m, corner, right);
    m.prune();

    const { app, state, setCursor } = makeMockApp(m);
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 0, 18));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    tool.onPointerDown(app);

    // The start plane is horizontal, but the end line is in the X-Z plane.
    // Hovering the line must snap the end point to it and choose the X-Z plane.
    setCursor(V(30, 0, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.lastSnap!.point.distanceTo(V(30, 0, 48))).toBeLessThan(1e-4);
    expect(state.previewLines).toHaveLength(6);
    expect(state.previewLines![3]).toBeCloseTo(30, 4);
    expect(state.previewLines![4]).toBeCloseTo(0, 4);
    expect(state.previewLines![5]).toBeCloseTo(48, 4);
    tool.onPointerDown(app);

    setCursor(V(8, 0, 40));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(ARC_SEGMENTS * 6);
    for (let i = 1; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(0, 4);
    }
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(hasVertex(state.model, 0, 0, 18)).toBe(true);
    expect(hasVertex(state.model, 30, 0, 48)).toBe(true);
    for (const v of state.model.vertices.values()) expect(v.y).toBeCloseTo(0, 4);
  });

  it('uses an arrow key after the first click to draw a vertical arc', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    expect(tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent)).toBe(true);
    setCursor(V(0, 24, 24));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(0, 12, 24));
    tool.onMove(app);
    expect(state.previewLines).toHaveLength(ARC_SEGMENTS * 6);
    for (let i = 0; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(0, 4);
    }
    expect(state.previewLines!.some((v, i) => i % 3 === 2 && v > 20)).toBe(true);
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(1);
    expect(state.model.looseEdges).toHaveLength(ARC_SEGMENTS);
    expect(hasVertex(state.model, 0, 12, 12)).toBe(true);
  });

  it('uses arrow keys before the first click and clears the lock first with Esc', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    expect(tool.onKeyDown(app, { key: 'ArrowLeft' } as KeyboardEvent)).toBe(true);
    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(24, 24, 0));
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    for (let i = 1; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(24, 4);
    }

    // Pressing the same arrow again returns to the ground face plane.
    tool.onKeyDown(app, { key: 'ArrowLeft' } as KeyboardEvent);
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    for (let i = 2; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(0, 4);
    }

    // Esc clears an active lock before it cancels the arc.
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    tool.onCancel(app);
    expect(state.previewLines).not.toBeNull();
    tool.onCancel(app);
    expect(state.previewLines).toBeNull();
  });

  it('refits an existing chord when an arrow key changes the plane', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(12, 24, 12));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(12, 30, 0));
    tool.onMove(app);
    for (let i = 0; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(12, 4);
    }

    // Pressing the same arrow unlocks back to the ground plane and moves the chord end.
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(18, 18, 0));
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    for (let i = 2; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(0, 4);
    }
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(1);
    expect(state.model.looseEdges).toHaveLength(ARC_SEGMENTS);
    for (const [a, b] of state.model.looseEdges) {
      expect(state.model.position(a).z).toBeCloseTo(0, 6);
      expect(state.model.position(b).z).toBeCloseTo(0, 6);
    }
    expect(hasVertex(state.model, 12, 24, 0)).toBe(true);
  });

  it('refits the chord when Esc clears the plane lock first', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    tool.onKeyDown(app, { key: 'ArrowLeft' } as KeyboardEvent);
    setCursor(V(24, 12, 12));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(18, 12, 18));
    tool.onMove(app);
    for (let i = 1; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(12, 4);
    }

    // The first Esc clears the lock and puts the chord back on the ground face.
    tool.onCancel(app);
    setCursor(V(18, 18, 0));
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    for (let i = 2; i < state.previewLines!.length; i += 3) {
      expect(state.previewLines![i]).toBeCloseTo(0, 4);
    }
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.faces.size).toBe(1);
    expect(state.model.looseEdges).toHaveLength(ARC_SEGMENTS);
    for (const [a, b] of state.model.looseEdges) {
      expect(state.model.position(a).z).toBeCloseTo(0, 6);
      expect(state.model.position(b).z).toBeCloseTo(0, 6);
    }
    expect(hasVertex(state.model, 24, 12, 0)).toBe(true);
  });

  it('asks for a new end point when a plane change collapses the chord', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(12, 12, 24));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Unlocking projects the vertical chord end onto the start point.
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(24, 12, 0));
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    tool.onPointerDown(app);
    setCursor(V(18, 18, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Arc']);
    expect(state.model.looseEdges).toHaveLength(ARC_SEGMENTS);
    for (const [a, b] of state.model.looseEdges) {
      expect(state.model.position(a).z).toBeCloseTo(0, 6);
      expect(state.model.position(b).z).toBeCloseTo(0, 6);
    }
    expect(hasVertex(state.model, 24, 12, 0)).toBe(true);
  });

  it('cancels with Escape and clears the preview', () => {
    const { app, state, setCursor } = makeMockApp(groundFace());
    const tool = new ArcTool();
    tool.activate();

    setCursor(V(0, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(48, 24, 0));
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    tool.onCancel(app);
    expect(state.previewLines).toBeNull();
    expect(state.commits).toHaveLength(0);
    expect(state.model.faces.size).toBe(1);
  });
});
