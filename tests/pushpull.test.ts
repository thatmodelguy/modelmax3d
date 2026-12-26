import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { pointSnap, rayFromClient, type SnapResult, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { prepareOffset } from '../src/core/offset';
import { clampPushDistance, pushPull, snapPushPullDistance } from '../src/core/pushpull';
import { PushPullTool } from '../src/tools/pushpull';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function volume(model: Model): number {
  const index = new ModelIndex(model);
  let v = 0;
  for (const t of index.tris) {
    v += t.a.dot(new Vector3().crossVectors(t.b, t.c)) / 6;
  }
  return v;
}

function mockApp(model: Model, gridSnap: boolean, gridStep = 12) {
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(180, -500, 400);
  camera.lookAt(180, 60, 80);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const state = {
    ghost: null as ModelIndex | null,
    lastSnap: null as SnapResult | null,
    lastTip: null as string | null,
    badge: null as string | null,
  };
  const app: {
    model: Model;
    index: ModelIndex;
    ray: Ray;
    localCamera: PerspectiveCamera;
    mouse: { x: number; y: number };
    gridSnap: boolean;
    gridStep: number;
    view: {
      camera: PerspectiveCamera;
      setGhost(ghost: ModelIndex | null): void;
      setHoverFace(index: ModelIndex, id: number | null): void;
    };
    readonly vp: Viewport;
    showSnap(snap: SnapResult | null): void;
    hideSnap(): void;
    showTip(text: string): void;
    hideTip(): void;
    showModifierBadge(symbol: string): void;
    hideModifierBadge(): void;
    commit(label: string, fn: (m: Model) => void): boolean;
  } = {
    model,
    index: new ModelIndex(model),
    ray: new Ray(),
    localCamera: camera,
    mouse: { x: 0, y: 0 },
    gridSnap,
    gridStep,
    view: {
      camera,
      setGhost(ghost) {
        state.ghost = ghost;
      },
      setHoverFace() {},
    },
    get vp() {
      return vp;
    },
    showSnap(snap) {
      state.lastSnap = snap;
    },
    hideSnap() {
      state.lastSnap = null;
    },
    showTip(text) {
      state.lastTip = text;
    },
    hideTip() {
      state.lastTip = null;
    },
    showModifierBadge(symbol) {
      state.badge = symbol;
    },
    hideModifierBadge() {
      state.badge = null;
    },
    commit(_label, fn) {
      const next = app.model.clone();
      fn(next);
      next.prune();
      const before = app.model.serialize();
      const after = next.serialize();
      if (before === after) return false;
      app.model = next;
      app.index = new ModelIndex(next);
      return true;
    },
  };
  const setCursor = (world: Vector3): void => {
    const p = world.clone().project(camera);
    app.mouse.x = vp.left + (p.x * 0.5 + 0.5) * vp.width;
    app.mouse.y = vp.top + (-p.y * 0.5 + 0.5) * vp.height;
    rayFromClient(app.mouse.x, app.mouse.y, camera, vp, app.ray);
  };
  return { app: app as unknown as App, state, setCursor };
}

/** Drag the top face of a box straight up by rawDistance with the Push/Pull tool. */
function dragTopUp(gridSnap: boolean, rawDistance: number, step = 12): Model {
  const { app } = mockApp(makeBox(24, 36, 48), gridSnap, step);
  const tool = new PushPullTool();
  tool.activate();
  const ev = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;

  // First press hits the top face at (12, 18, 48).
  app.ray.origin.set(12, 18, 100);
  app.ray.direction.set(0, 0, -1);
  tool.onPointerDown(app as unknown as App, ev);

  // Horizontal ray at height 48 + rawDistance gives that drag distance.
  app.ray.origin.set(12, 18, 48 + rawDistance);
  app.ray.direction.set(0, 1, 0);
  app.mouse = { x: 10, y: 10 };
  tool.onMove(app as unknown as App);
  tool.onPointerUp(app as unknown as App);
  return app.model;
}

const ctrlDown = { key: 'Control', repeat: false } as KeyboardEvent;
const ctrlUp = { key: 'Control' } as KeyboardEvent;
const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;

function topZValues(model: Model): number[] {
  return [...model.faces.values()]
    .filter((f) => model.faceNormal(f).z > 0.99)
    .map((f) => model.position(f.loops[0][0]).z)
    .sort((a, b) => a - b);
}

/** Start a drag from the top face of a 24 x 36 x 48 box at height z. */
const appBox = () => mockApp(makeBox(24, 36, 48), false);

function dragTopTo(app: App, tool: PushPullTool, height: number): void {
  app.ray.origin.set(12, 18, 100);
  app.ray.direction.set(0, 0, -1);
  tool.onPointerDown(app, plainPointer);
  app.ray.origin.set(12, 18, height);
  app.ray.direction.set(0, 1, 0);
  app.mouse = { x: 10, y: 10 };
  tool.onMove(app);
}

describe('PushPullTool copy modifier', () => {
  it('holds Ctrl to copy once and hides the badge when Ctrl is released', () => {
    const { app, state } = appBox();
    const tool = new PushPullTool();
    tool.activate();
    tool.onKeyDown(app, ctrlDown);
    expect(state.badge).toBe('+');

    dragTopTo(app, tool, 72);
    expect(state.lastTip).toContain('copy');
    tool.onPointerUp(app);
    tool.onKeyUp(app, ctrlUp);

    expect(state.badge).toBeNull();
    const zs = topZValues(app.model);
    expect(zs).toHaveLength(2);
    expect(zs[0]).toBeCloseTo(48, 4);
    expect(zs[1]).toBeCloseTo(72, 4);
  });

  it('taps Ctrl to toggle copy mode and keeps the badge on after a copy pull', () => {
    const { app, state } = appBox();
    const tool = new PushPullTool();
    tool.activate();
    tool.onKeyDown(app, ctrlDown);
    tool.onKeyUp(app, ctrlUp);
    expect(state.badge).toBe('+');

    dragTopTo(app, tool, 72);
    expect(state.lastTip).toContain('copy');
    tool.onPointerUp(app);
    expect(state.badge).toBe('+');
    const zs = topZValues(app.model);
    expect(zs).toHaveLength(2);
    expect(zs[0]).toBeCloseTo(48, 4);
    expect(zs[1]).toBeCloseTo(72, 4);

    // A second tap turns copy mode off.
    tool.onKeyDown(app, ctrlDown);
    tool.onKeyUp(app, ctrlUp);
    expect(state.badge).toBeNull();
  });

  it('does not leave copy mode on after a typed pull with Ctrl held', () => {
    const { app, state } = appBox();
    const tool = new PushPullTool();
    tool.activate();
    app.ray.origin.set(12, 18, 100);
    app.ray.direction.set(0, 0, -1);
    tool.onPointerDown(app, plainPointer);
    tool.onKeyDown(app, ctrlDown);
    expect(state.badge).toBe('+');

    tool.onSubmit(app, '24');
    tool.onKeyUp(app, ctrlUp);

    expect(state.badge).toBeNull();
    const zs = topZValues(app.model);
    expect(zs).toHaveLength(2);
    expect(zs[0]).toBeCloseTo(48, 4);
    expect(zs[1]).toBeCloseTo(72, 4);
  });

  it('does not toggle copy mode when Ctrl is used in a keyboard shortcut', () => {
    const { app, state } = appBox();
    const tool = new PushPullTool();
    tool.activate();
    tool.onKeyDown(app, ctrlDown);
    expect(state.badge).toBe('+');
    tool.onModifierChord(app);
    expect(state.badge).toBeNull();
    tool.onKeyUp(app, ctrlUp);
    expect(state.badge).toBeNull();
  });
});

describe('PushPullTool grid snapping', () => {
  it('snaps the drag distance to the grid step when Snap Grid is on', () => {
    const snapped = dragTopUp(true, 19);
    expect(volume(snapped)).toBeCloseTo(24 * 36 * (48 + 24));
    expect(Math.max(...[...snapped.vertices.values()].map((v) => v.z))).toBeCloseTo(48 + 24, 5);
  });

  it('keeps the raw drag distance when Snap Grid is off', () => {
    const raw = dragTopUp(false, 19);
    expect(volume(raw)).toBeCloseTo(24 * 36 * (48 + 19));
  });

  it('snaps to 1-inch steps when the grid unit is inches', () => {
    const inches = dragTopUp(true, 19, 1);
    expect(volume(inches)).toBeCloseTo(24 * 36 * (48 + 19));
  });

  it('rounds small drags to zero when Snap Grid is on', () => {
    const unchanged = dragTopUp(true, 5);
    expect(volume(unchanged)).toBeCloseTo(24 * 36 * 48);
  });

  it('rounds distances around the 12 inch grid step the same way for both signs', () => {
    expect(snapPushPullDistance(5)).toBe(0);
    expect(snapPushPullDistance(6)).toBe(12);
    expect(snapPushPullDistance(19)).toBe(24);
    expect(snapPushPullDistance(-5)).toBe(0);
    expect(snapPushPullDistance(-6)).toBe(-12);
    expect(snapPushPullDistance(-7)).toBe(-12);
  });

  it('rounds distances to 1-inch steps when the grid unit is inches', () => {
    expect(snapPushPullDistance(5.4, 1)).toBe(5);
    expect(snapPushPullDistance(5.6, 1)).toBe(6);
    expect(snapPushPullDistance(-5.6, 1)).toBe(-6);
  });

  it('applies the face limit after snapping when the limit is not on the grid', () => {
    const m = makeBox(24, 30, 48);
    const index = new ModelIndex(m);
    const front = [...index.faces.values()].find((fi) => fi.normal.y < -0.99)!;
    // -35 snaps to -36, but the box is only 30 deep, so the face limit wins.
    expect(clampPushDistance(m, front.face.id, snapPushPullDistance(-35))).toBeCloseTo(-30, 5);
  });
});

/** An L-shaped step: the lower top is at z=48, next to an upper top at z=72. */
function stepModel(): { model: Model; lowerTopId: number } {
  const m = new Model();
  const profile: Array<[number, number]> = [
    [0, 0],
    [48, 0],
    [48, 72],
    [24, 72],
    [24, 48],
    [0, 48],
  ];
  const front = profile.map(([x, z]) => m.addVertex(V(x, 0, z)));
  const back = profile.map(([x, z]) => m.addVertex(V(x, 24, z)));
  m.addFace([front]);
  m.addFace([[...back].reverse()]);
  let lowerTopId = -1;
  for (let i = 0; i < profile.length; i++) {
    const j = (i + 1) % profile.length;
    const id = m.addFace([[front[i], back[i], back[j], front[j]]]);
    if (i === 4) lowerTopId = id;
  }
  m.prune();
  return { model: m, lowerTopId };
}

/** A tall box at the origin and a flat square face on the ground to its right. */
function twoBoxes(): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 120, 120, 192);
  const ids = [V(240, 0, 0), V(360, 0, 0), V(360, 120, 0), V(240, 120, 0)].map((p) => m.addVertex(p));
  m.addFace([ids]);
  m.prune();
  return m;
}

describe('PushPullTool geometry snapping', () => {
  const ev = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;

  it('snaps a pushed face up to the height of another box', () => {
    const model = twoBoxes();
    const { app, state, setCursor } = mockApp(model, false);
    const tool = new PushPullTool();
    tool.activate();
    const leftTop = [...model.faces.values()].find(
      (f) => model.faceNormal(f).z > 0.99 && model.position(f.loops[0][0]).x < 100,
    )!;

    setCursor(V(300, 60, 0));
    tool.onPointerDown(app, ev);
    setCursor(V(40, 40, 192));
    tool.onMove(app);

    expect(state.lastSnap?.label).toBe('Align');
    expect(state.lastSnap?.faceId).toBe(leftTop.id);
    expect(state.lastTip).toContain("16'");
    expect(state.lastTip).toContain('snap');
    expect(state.ghost).not.toBeNull();
    const topZ = Math.max(...[...state.ghost!.model.vertices.values()].map((v) => v.z));
    expect(topZ).toBeCloseTo(192, 4);

    tool.onPointerDown(app, ev);
    const maxZ = Math.max(...[...app.model.vertices.values()].map((v) => v.z));
    expect(maxZ).toBeCloseTo(192, 4);
  });

  it('snaps along a horizontal axis to another face', () => {
    const m = new Model();
    addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 120, 120, 120);
    addBox(m, V(300, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 60, 60, 60);
    m.prune();
    const { app, state, setCursor } = mockApp(m, false);
    const tool = new PushPullTool();
    tool.activate();
    const target = [...m.faces.values()].find(
      (f) => m.faceNormal(f).x < -0.99 && m.position(f.loops[0][0]).x > 290,
    )!;

    setCursor(V(120, 60, 60));
    tool.onPointerDown(app, ev);
    setCursor(V(300, 30, 30));
    tool.onMove(app);

    expect(state.lastSnap?.label).toBe('Align');
    expect(state.lastSnap?.faceId).toBe(target.id);
    expect(state.ghost).not.toBeNull();
    const moved = [...state.ghost!.model.vertices.values()].some(
      (v) => Math.abs(v.x - 300) < 1e-4 && Math.abs(v.y - 120) < 1e-4 && Math.abs(v.z - 120) < 1e-4,
    );
    expect(moved).toBe(true);
  });

  it('does not snap to the face being pushed', () => {
    const model = twoBoxes();
    const { app, state, setCursor } = mockApp(model, false);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(300, 60, 0));
    tool.onPointerDown(app, ev);
    setCursor(V(320, 80, 0));
    tool.onMove(app);

    expect(state.lastSnap).toBeNull();
  });

  it('snaps to a vertex of another box', () => {
    const model = twoBoxes();
    const { app, state, setCursor } = mockApp(model, false);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(300, 60, 0));
    tool.onPointerDown(app, ev);
    setCursor(V(0, 0, 192));
    tool.onMove(app);

    expect(state.lastSnap?.label).toBe('Align');
    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.ghost).not.toBeNull();
    const topZ = Math.max(...[...state.ghost!.model.vertices.values()].map((v) => v.z));
    expect(topZ).toBeCloseTo(192, 4);
  });

  it('snaps to an edge of another box', () => {
    const model = twoBoxes();
    const { app, state, setCursor } = mockApp(model, false);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(300, 60, 0));
    tool.onPointerDown(app, ev);
    setCursor(V(30, 0, 192));
    tool.onMove(app);

    expect(state.lastSnap?.label).toBe('Align');
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.ghost).not.toBeNull();
    const topZ = Math.max(...[...state.ghost!.model.vertices.values()].map((v) => v.z));
    expect(topZ).toBeCloseTo(192, 4);
  });

  it('snaps an inward push down to another box top', () => {
    const m = new Model();
    addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 120, 120, 192);
    addBox(m, V(240, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 120, 120, 96);
    m.prune();
    const { app, state, setCursor } = mockApp(m, false);
    const tool = new PushPullTool();
    tool.activate();
    const shortTop = [...m.faces.values()].find(
      (f) => m.faceNormal(f).z > 0.99 && m.position(f.loops[0][0]).x > 200,
    )!;

    setCursor(V(60, 60, 192));
    tool.onPointerDown(app, ev);
    setCursor(V(280, 40, 96));
    tool.onMove(app);

    expect(state.lastSnap?.label).toBe('Align');
    expect(state.lastSnap?.faceId).toBe(shortTop.id);
    expect(state.ghost).not.toBeNull();
    const topZ = Math.max(
      ...[...state.ghost!.model.vertices.values()].filter((v) => v.x < 200).map((v) => v.z),
    );
    expect(topZ).toBeCloseTo(96, 4);

    tool.onPointerDown(app, ev);
    const tallMaxZ = Math.max(
      ...[...app.model.vertices.values()].filter((v) => v.x < 200).map((v) => v.z),
    );
    expect(tallMaxZ).toBeCloseTo(96, 4);
  });

  it('lets Snap Grid take priority over geometry snapping', () => {
    const model = twoBoxes();
    const { app, state, setCursor } = mockApp(model, true, 12);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(300, 60, 0));
    tool.onPointerDown(app, ev);
    setCursor(V(40, 40, 192));
    tool.onMove(app);

    expect(state.lastSnap).toBeNull();
    expect(state.ghost).not.toBeNull();
    const topZ = Math.max(...[...state.ghost!.model.vertices.values()].map((v) => v.z));
    expect(topZ).toBeCloseTo(204, 4);
  });

  it('previews only the changed faces on a large model', () => {
    const model = makeBox(24, 36, 48);
    for (let i = 0; i < 249; i++) {
      addBox(
        model,
        V(1000 + i * 60, 0, 0),
        V(1, 0, 0),
        V(0, 1, 0),
        V(0, 0, 1),
        24,
        36,
        48,
      );
    }
    model.prune();
    expect(model.faces.size).toBeGreaterThanOrEqual(1500);
    const before = model.serialize();
    const { app, state } = mockApp(model, false);
    const tool = new PushPullTool();
    tool.activate();

    dragTopTo(app, tool, 72);

    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBeLessThan(20);
    const topZ = Math.max(...[...state.ghost!.model.vertices.values()].map((v) => v.z));
    expect(topZ).toBeCloseTo(72, 4);
    expect(model.serialize()).toBe(before);
  });

  it('ignores centers and edge midpoints of excluded faces', () => {
    const model = makeBox(120, 120, 120);
    const { app, setCursor } = mockApp(model, false);
    const top = [...model.faces.values()].find((f) => model.faceNormal(f).z > 0.99)!;
    const exclude = new Set([top.id]);

    setCursor(V(60, 60, 120));
    const center = pointSnap(
      model,
      app.index,
      app.view.camera,
      app.vp,
      app.ray,
      app.mouse.x,
      app.mouse.y,
      null,
      undefined,
      exclude,
    );
    expect(center).toBeNull();

    setCursor(V(60, 0, 120));
    const midpoint = pointSnap(
      model,
      app.index,
      app.view.camera,
      app.vp,
      app.ray,
      app.mouse.x,
      app.mouse.y,
      null,
      undefined,
      exclude,
    );
    expect(midpoint).toBeNull();
  });
});

describe('PushPullTool large-model preview ghost vs commit', () => {
  it('matches the committed geometry when the pushed face merges with a coplanar neighbour', () => {
    const { model, lowerTopId } = stepModel();
    for (let i = 0; i < 250; i++) {
      addBox(
        model,
        V(1000 + i * 60, 0, 0),
        V(1, 0, 0),
        V(0, 1, 0),
        V(0, 0, 1),
        24,
        36,
        48,
      );
    }
    model.prune();
    expect(model.faces.size).toBeGreaterThanOrEqual(1500);
    const lowerTop = model.faces.get(lowerTopId)!;
    expect(model.faceNormal(lowerTop).z).toBeCloseTo(1, 6);

    const { app, state } = mockApp(model, true, 12);
    const tool = new PushPullTool();
    tool.activate();
    app.ray.origin.set(12, 12, 100);
    app.ray.direction.set(0, 0, -1);
    tool.onPointerDown(app, plainPointer);
    app.ray.origin.set(12, 12, 72);
    app.ray.direction.set(0, 1, 0);
    app.mouse = { x: 10, y: 10 };
    tool.onMove(app);

    expect(state.ghost).not.toBeNull();
    const ghost = state.ghost!;
    expect(ghost.model.faces.size).toBeLessThan(20);
    const ghostTop = [...new ModelIndex(ghost.model).faces.values()].filter(
      (fi) => fi.normal.z > 0.99 && Math.abs(fi.centroid.z - 72) < 1e-4,
    );
    expect(ghostTop).toHaveLength(1);
    expect(ghostTop[0].face.loops[0]).toHaveLength(6);
    expect(ghostTop[0].area).toBeCloseTo(48 * 24, 4);
    const mergedId = ghostTop[0].face.id;
    expect(model.position(lowerTop.loops[0][0]).z).toBeCloseTo(48, 4);

    tool.onPointerUp(app);
    const committed = app.model;
    const committedTop = [...new ModelIndex(committed).faces.values()].filter(
      (fi) => fi.normal.z > 0.99 && Math.abs(fi.centroid.z - 72) < 1e-4,
    );
    expect(committedTop).toHaveLength(1);
    expect(committedTop[0].face.id).toBe(mergedId);
    expect(committedTop[0].area).toBeCloseTo(48 * 24, 4);
    for (const ghostFace of ghost.model.faces.values()) {
      const committedFace = committed.faces.get(ghostFace.id);
      expect(committedFace).toBeDefined();
      expect(committedFace!.loops).toEqual(ghostFace.loops);
    }
  });

  it('merges with an indexed coplanar neighbour along a partial shared edge', () => {
    const make = () => {
      const m = new Model();
      addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 48);
      const neighbour = [
        m.addVertex(V(24, -12, 72)),
        m.addVertex(V(48, -12, 72)),
        m.addVertex(V(48, 36, 72)),
        m.addVertex(V(24, 36, 72)),
      ];
      m.addFace([neighbour]);
      m.prune();
      const top = [...m.faces.values()].find(
        (f) => m.faceNormal(f).z > 0.99 && m.position(f.loops[0][0]).z < 60,
      )!;
      return { m, topId: top.id };
    };
    const indexed = make();
    const index = new ModelIndex(indexed.m);
    expect(pushPull(indexed.m, indexed.topId, 24, { index })).toBe(true);
    const full = make();
    expect(pushPull(full.m, full.topId, 24)).toBe(true);

    const topFaces = [...new ModelIndex(indexed.m).faces.values()].filter(
      (fi) => fi.normal.z > 0.99 && Math.abs(fi.centroid.z - 72) < 1e-4,
    );
    expect(topFaces).toHaveLength(1);
    expect(topFaces[0].area).toBeCloseTo(24 * 24 + 24 * 48, 4);
    expect(indexed.m.serialize()).toBe(full.m.serialize());
  });
});

describe('Model.cloneShared', () => {
  it('leaves the source model unchanged when a preview edits the shared clone', () => {
    const model = makeBox(24, 36, 48);
    const top = [...model.faces.values()].find(
      (f) => model.faceNormal(f).z > 0.99 && model.position(f.loops[0][0]).z > 0,
    )!;
    const before = model.serialize();
    const shared = model.cloneShared();
    const changed = new Set<number>();
    expect(
      pushPull(shared, top.id, 24, {
        index: new ModelIndex(model),
        changed,
        prune: false,
      }),
    ).toBe(true);
    expect(changed.size).toBeGreaterThan(0);
    expect(model.serialize()).toBe(before);
    expect(shared.faces.get(top.id)).not.toBe(model.faces.get(top.id));
    expect(shared.faces.get(top.id)!.loops).not.toEqual(model.faces.get(top.id)!.loops);
  });
});

describe('pushPull with an outward-offset ring', () => {
  it('pulls a ring up with rim walls facing into the hole and keeps the box sides unchanged', () => {
    const m = makeBox(24, 36, 48);
    const top = [...m.faces.values()].find((f) => m.faceNormal(f).z > 0.99)!;
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [top.id], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, -6)).toBe(true);
    m.prune();
    const ring = [...m.faces.values()].find(
      (f) => f.id !== top.id && m.faceNormal(f).z > 0.99,
    )!;
    expect(ring.loops.map((l) => l.length).sort()).toEqual([4, 4]);

    expect(pushPull(m, ring.id, 12)).toBe(true);
    m.prune();
    const index = new ModelIndex(m);
    const zRange = (id: number): [number, number] => {
      const zs = index.faces.get(id)!.face.loops.flat().map((v) => m.position(v).z);
      return [Math.min(...zs), Math.max(...zs)];
    };

    // The pulled ring is at z = 60 and the original top face stays at z = 48.
    expect(
      index.faces.get(ring.id)!.face.loops.flat().every((v) => Math.abs(m.position(v).z - 60) < 1e-6),
    ).toBe(true);
    expect(zRange(top.id)).toEqual([48, 48]);

    // The four box side faces keep their height; no face reaches above the ring.
    const boxSides = [...index.faces.values()].filter((fi) => {
      if (Math.abs(fi.normal.z) > 0.01) return false;
      const z = zRange(fi.face.id);
      return fi.area > 800 && z[0] === 0 && z[1] === 48;
    });
    expect(boxSides).toHaveLength(4);
    for (const fi of index.faces.values()) {
      if (Math.abs(fi.normal.z) < 0.01) expect(zRange(fi.face.id)[1]).toBeLessThanOrEqual(60 + 1e-6);
    }

    // Eight rim walls from z = 48 to z = 60: four outer walls and four hole walls.
    const rimWalls = [...index.faces.values()].filter(
      (fi) => Math.abs(fi.normal.z) < 0.01 && zRange(fi.face.id)[0] > 47.9,
    );
    expect(rimWalls).toHaveLength(8);
    let holeWalls = 0;
    for (const fi of rimWalls) {
      const c = fi.centroid;
      const onHole =
        (Math.abs(fi.normal.x) > 0.99 && (Math.abs(c.x) < 1e-4 || Math.abs(c.x - 24) < 1e-4)) ||
        (Math.abs(fi.normal.y) > 0.99 && (Math.abs(c.y) < 1e-4 || Math.abs(c.y - 36) < 1e-4));
      if (!onHole) continue;
      holeWalls++;
      // Hole walls face the hole centre (12, 18), not the back of the hole.
      const towardCenter = new Vector3(12 - c.x, 18 - c.y, 0).normalize();
      expect(fi.normal.dot(towardCenter)).toBeGreaterThan(0.99);
    }
    expect(holeWalls).toBe(4);
  });
});

describe('PushPullTool hover', () => {
  it('shows the hover highlight again on the next move after a cancel such as undo', () => {
    const { app } = mockApp(makeBox(24, 36, 48), false);
    const tool = new PushPullTool();
    tool.activate();
    const top = [...app.index.faces.values()].find((fi) => fi.normal.z > 0.99)!;
    const calls: Array<number | null> = [];
    (app.view as unknown as { setHoverFace: (index: ModelIndex, id: number | null) => void }).setHoverFace =
      (_index, id) => calls.push(id);

    const screen = V(12, 18, 48).project(app.localCamera);
    app.mouse.x = (screen.x * 0.5 + 0.5) * 800;
    app.mouse.y = (-screen.y * 0.5 + 0.5) * 600;
    rayFromClient(app.mouse.x, app.mouse.y, app.localCamera, app.vp, app.ray);
    tool.onMove(app);
    expect(calls).toEqual([top.face.id]);

    tool.onCancel(app);
    expect(calls[calls.length - 1]).toBeNull();

    tool.onMove(app);
    expect(calls[calls.length - 1]).toBe(top.face.id);
  });
});
