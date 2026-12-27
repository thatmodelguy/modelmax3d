import { describe, expect, it, vi } from 'vitest';
import { Matrix4, PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { inferSnap, rayFromClient, type SnapResult, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox, addLooseEdge } from '../src/core/ops';
import { GroupNode, Scene, boxCorners, mergeModelInto } from '../src/core/scene';
import { aroundMatrix, resolvePivot } from '../src/core/transform';
import { MoveTool } from '../src/tools/move';
import { RotateTool } from '../src/tools/rotate';
import { ScaleTool } from '../src/tools/scale';
import { emptySelection, type SelectionView } from '../src/view/view';
import { copyExtrudedCylinder, expectFlatFaces } from './geometry-helpers';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
  m.prune();
  return m;
}

function faceIdByNormal(model: Model, normal: Vector3): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(normal) > 0.99) return f.id;
  }
  throw new Error('face not found');
}

function makeMockApp(gridSnap = false) {
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const ray = new Ray();
  const state = {
    model: makeBox(),
    index: null as unknown as ModelIndex,
    selection: emptySelection() as SelectionView,
    ghost: null as ModelIndex | null,
    lastTip: null as string | null,
    lastFlash: null as string | null,
    lastSnap: null as SnapResult | null,
    badge: null as string | null,
    pivotMarker: null as Vector3 | null,
    toolPivot: null as Vector3 | null,
  };
  state.index = new ModelIndex(state.model);
  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    get selection() {
      return state.selection;
    },
    setSelection(selection: SelectionView) {
      state.selection = selection;
      state.pivotMarker = state.toolPivot?.clone() ?? app.resolveCurrentPivot()?.clone() ?? null;
    },
    get snapIndex() {
      return state.index;
    },
    rotateAxis: 'z' as 'x' | 'y' | 'z',
    selectedGroupId: null as number | null,
    get selectedGroup() {
      return null;
    },
    localCamera: camera,
    resolveCurrentPivot() {
      return resolvePivot(state.model, state.selection, app.pivotMode, app.pivotPoint);
    },
    setToolPivot(point: Vector3 | null) {
      state.toolPivot = point ? point.clone() : null;
      state.pivotMarker = state.toolPivot ?? app.resolveCurrentPivot()?.clone() ?? null;
    },
    pivotMode: 'selection' as 'selection' | 'origin' | 'point',
    pivotPoint: null as Vector3 | null,
    scaleAxes: { x: true, y: true, z: true } as { x: boolean; y: boolean; z: boolean },
    gridSnap,
    gridStep: 12,
    mouse: { x: 0, y: 0 },
    ray,
    view: {
      camera,
      setGhost(ghost: ModelIndex | null) {
        state.ghost = ghost;
      },
    },
    get vp() {
      return vp;
    },
    snap(): SnapResult | null {
      return inferSnap(state.model, state.index, camera, vp, app.mouse.x, app.mouse.y, { gridSnap });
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
      state.lastFlash = text;
    },
    showModifierBadge(symbol: string) {
      state.badge = symbol;
    },
    hideModifierBadge() {
      state.badge = null;
    },
    commit(_label: string, fn: (m: Model) => void): boolean {
      const before = state.model.serialize();
      const next = state.model.clone();
      fn(next);
      next.prune();
      if (before === next.serialize()) return false;
      state.model = next;
      state.index = new ModelIndex(next);
      state.selection = emptySelection();
      return true;
    },
  };
  const setCursor = (world: Vector3): void => {
    const p = world.clone().project(camera);
    app.mouse.x = vp.left + (p.x * 0.5 + 0.5) * vp.width;
    app.mouse.y = vp.top + (-p.y * 0.5 + 0.5) * vp.height;
    rayFromClient(app.mouse.x, app.mouse.y, camera, vp, ray);
  };
  const selectFace = (id: number): void => {
    state.selection = { faces: [id], edges: [] };
  };
  const hasVertex = (x: number, y: number, z: number): boolean =>
    [...state.model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-3);
  return { app: app as unknown as App, state, setCursor, selectFace, hasVertex };
}

function makeLargeModel(extraBoxes = 260): Model {
  const model = makeBox();
  for (let i = 0; i < extraBoxes; i++) {
    const x = 200 + (i % 20) * 40;
    const y = 200 + Math.floor(i / 20) * 40;
    addBox(model, V(x, y, 100), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 12, 12, 12);
  }
  model.prune();
  return model;
}

function makeLargeMockApp() {
  const mock = makeMockApp();
  const model = makeLargeModel();
  mock.state.model = model;
  mock.state.index = new ModelIndex(model);
  mock.state.selection = emptySelection();
  return mock;
}

function mockAppWithCopyCylinder() {
  const mock = makeMockApp();
  const { m, top } = copyExtrudedCylinder();
  mock.state.model = m;
  mock.state.index = new ModelIndex(m);
  mock.selectFace(top);
  return { ...mock, top };
}

function makeGroupMockApp(
  initialTransform = new Matrix4(),
  options: { component?: boolean } = {},
) {
  let group: GroupNode;
  let componentSibling: GroupNode | null = null;
  if (options.component) {
    const scene = new Scene();
    const def = scene.createDefinition('Test Component', true, makeBox());
    group = scene.addComponentInstance(scene.root, def.defId, {
      localTransform: initialTransform,
    })!;
    componentSibling = scene.addComponentInstance(scene.root, def.defId)!;
  } else {
    group = new GroupNode(7, 'Group', initialTransform.clone(), makeBox());
  }
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const ray = new Ray();
  const activeMesh = new Model();
  const snapModel = new Model();
  mergeModelInto(snapModel, group.mesh, group.localTransform);
  const state = {
    model: activeMesh,
    index: new ModelIndex(activeMesh),
    snapModel,
    snapIndex: new ModelIndex(snapModel),
    selection: emptySelection() as SelectionView,
    ghost: null as ModelIndex | null,
    lastTip: null as string | null,
    lastFlash: null as string | null,
    lastSnap: null as SnapResult | null,
    badge: null as string | null,
    pivotMarker: null as Vector3 | null,
    toolPivot: null as Vector3 | null,
  };
  const boundsInActive = (target: GroupNode) => {
    const box = target.localBounds();
    if (!box) return null;
    const min = new Vector3(Infinity, Infinity, Infinity);
    const max = new Vector3(-Infinity, -Infinity, -Infinity);
    for (const corner of boxCorners(box)) {
      corner.applyMatrix4(target.localTransform);
      min.min(corner);
      max.max(corner);
    }
    return {
      min,
      max,
      center: min.clone().add(max).multiplyScalar(0.5),
      size: max.clone().sub(min),
    };
  };
  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    get selection() {
      return state.selection;
    },
    setSelection(selection: SelectionView) {
      state.selection = selection;
      state.pivotMarker = state.toolPivot?.clone() ?? app.resolveCurrentPivot()?.clone() ?? null;
    },
    get snapIndex() {
      return state.snapIndex;
    },
    selectedGroupId: group.id as number | null,
    get selectedGroup() {
      return app.selectedGroupId === group.id ? group : null;
    },
    rotateAxis: 'z' as 'x' | 'y' | 'z',
    localCamera: camera,
    pivotMode: 'selection' as 'selection' | 'origin' | 'point',
    pivotPoint: null as Vector3 | null,
    scaleAxes: { x: true, y: true, z: true } as { x: boolean; y: boolean; z: boolean },
    gridSnap: false,
    gridStep: 12,
    mouse: { x: 0, y: 0 },
    ray,
    view: {
      camera,
      setGhost(ghost: ModelIndex | null) {
        state.ghost = ghost;
      },
    },
    get vp() {
      return vp;
    },
    groupBoundsInActive(target: GroupNode) {
      return boundsInActive(target);
    },
    resolveCurrentPivot() {
      const target = app.selectedGroup;
      if (!target) return null;
      if (app.pivotMode === 'origin') return new Vector3();
      if (app.pivotMode === 'point') return app.pivotPoint ? app.pivotPoint.clone() : null;
      return boundsInActive(target)?.center ?? null;
    },
    setToolPivot(point: Vector3 | null) {
      state.toolPivot = point ? point.clone() : null;
      state.pivotMarker = state.toolPivot ?? app.resolveCurrentPivot()?.clone() ?? null;
    },
    snap(): SnapResult | null {
      return inferSnap(state.snapModel, state.snapIndex, camera, vp, app.mouse.x, app.mouse.y, {
        gridSnap: false,
      });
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
      state.lastFlash = text;
    },
    showModifierBadge(symbol: string) {
      state.badge = symbol;
    },
    hideModifierBadge() {
      state.badge = null;
    },
    moveGroup(id: number, offset: Vector3): boolean {
      if (id !== group.id) return false;
      group.localTransform = new Matrix4()
        .makeTranslation(offset.x, offset.y, offset.z)
        .multiply(group.localTransform);
      return true;
    },
    rotateGroup(id: number, pivot: Vector3, axis: Vector3, angleRad: number): boolean {
      if (id !== group.id) return false;
      const rotation = new Matrix4().makeRotationAxis(axis.clone().normalize(), angleRad);
      group.localTransform = aroundMatrix(pivot, rotation).multiply(group.localTransform);
      return true;
    },
    scaleGroup(id: number, pivot: Vector3, factors: { x: number; y: number; z: number }): boolean {
      if (id !== group.id) return false;
      const scale = new Matrix4().makeScale(factors.x, factors.y, factors.z);
      group.localTransform = aroundMatrix(pivot, scale).multiply(group.localTransform);
      return true;
    },
  };
  const setCursor = (world: Vector3): void => {
    const p = world.clone().project(camera);
    app.mouse.x = vp.left + (p.x * 0.5 + 0.5) * vp.width;
    app.mouse.y = vp.top + (-p.y * 0.5 + 0.5) * vp.height;
    rayFromClient(app.mouse.x, app.mouse.y, camera, vp, ray);
  };
  const hasGhostVertex = (x: number, y: number, z: number): boolean =>
    !!state.ghost &&
    [...state.ghost.model.vertices.values()].some(
      (v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-3,
    );
  return { app: app as unknown as App, state, group, componentSibling, setCursor, hasGhostVertex };
}

describe('Move, Rotate and Scale tools', () => {
  it('moves the selected face by typed distance along the cursor direction', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    const tool = new MoveTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    setCursor(V(0, 0, 48));
    tool.onPointerDown(app);
    expect(state.lastSnap).toBeNull();
    setCursor(V(24, 0, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('2\'');

    expect(tool.onSubmit(app, '12')).toBe(false);
    expect(hasVertex(12, 0, 48)).toBe(true);
    expect(hasVertex(36, 0, 48)).toBe(true);
    expect(hasVertex(0, 0, 0)).toBe(true);
    expect(state.model.faces.size).toBe(6);
    const topId = state.selection.faces[0];
    expect(state.selection.faces).toHaveLength(1);
    expect(state.ghost).toBeNull();

    // The moved face stays selected, so it can be moved again without reselecting.
    setCursor(V(36, 0, 48));
    tool.onPointerDown(app);
    setCursor(V(36, 24, 48));
    tool.onMove(app);
    expect(tool.onSubmit(app, '6')).toBe(false);
    expect(hasVertex(36, 6, 48)).toBe(true);
    expect(hasVertex(12, 42, 48)).toBe(true);
    expect(state.selection.faces).toEqual([topId]);
  });

  it('previews only the changed faces on a large model when moving', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeLargeMockApp();
    const totalFaces = state.model.faces.size;
    const topId = faceIdByNormal(state.model, V(0, 0, 1));
    const bottomId = faceIdByNormal(state.model, V(0, 0, -1));
    const before = state.model.serialize();
    const tool = new MoveTool();
    tool.activate();
    selectFace(topId);

    setCursor(V(0, 0, 48));
    tool.onPointerDown(app);
    setCursor(V(24, 0, 48));
    tool.onMove(app);

    expect(state.ghost).not.toBeNull();
    // Top face and its four walls change. The far boxes and bottom face do not.
    expect(state.ghost!.model.faces.size).toBe(5);
    expect(state.ghost!.model.faces.has(topId)).toBe(true);
    expect(state.ghost!.model.faces.has(bottomId)).toBe(false);
    expect(
      [...state.ghost!.model.vertices.values()].some(
        (v) => Math.hypot(v.x - 24, v.y - 0, v.z - 48) < 1e-3,
      ),
    ).toBe(true);
    expect(state.model.serialize()).toBe(before);

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(totalFaces);
    expect(hasVertex(24, 0, 48)).toBe(true);
    expect(state.ghost).toBeNull();
  });

  it('previews only the copied face on a large model when copying', () => {
    const { app, state, setCursor, selectFace } = makeLargeMockApp();
    const totalFaces = state.model.faces.size;
    const topId = faceIdByNormal(state.model, V(0, 0, 1));
    const before = state.model.serialize();
    const tool = new MoveTool();
    tool.activate();
    selectFace(topId);
    const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;

    setCursor(V(0, 0, 48));
    tool.onPointerDown(app, plainPointer);
    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    setCursor(V(24, 0, 48));
    tool.onMove(app);

    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(1);
    expect(state.ghost!.model.faces.has(topId)).toBe(false);
    expect(
      [...state.ghost!.model.vertices.values()].some(
        (v) => Math.hypot(v.x - 24, v.y - 0, v.z - 48) < 1e-3,
      ),
    ).toBe(true);
    expect(state.model.faces.size).toBe(totalFaces);
    expect(state.model.serialize()).toBe(before);
  });

  it('previews only the changed faces on a large model when rotating and scaling', () => {
    {
      const { app, state, setCursor, selectFace } = makeLargeMockApp();
      const totalFaces = state.model.faces.size;
      const topId = faceIdByNormal(state.model, V(0, 0, 1));
      const before = state.model.serialize();
      const tool = new RotateTool();
      tool.activate();
      selectFace(topId);

      setCursor(V(12, 18, 48));
      tool.onPointerDown(app);
      setCursor(V(24, 18, 48));
      tool.onPointerDown(app);
      setCursor(V(12, 36, 48));
      tool.onMove(app);

      expect(state.ghost).not.toBeNull();
      expect(state.ghost!.model.faces.size).toBeLessThan(totalFaces);
      expect(state.ghost!.model.faces.size).toBeGreaterThan(0);
      expect(
        [...state.ghost!.model.vertices.values()].some(
          (v) => Math.hypot(v.x - 30, v.y - 6, v.z - 48) < 1e-3,
        ),
      ).toBe(true);
      expect(state.model.serialize()).toBe(before);
      tool.onPointerDown(app);
      expect(state.ghost).toBeNull();
    }
    {
      const { app, state, selectFace } = makeLargeMockApp();
      const totalFaces = state.model.faces.size;
      const topId = faceIdByNormal(state.model, V(0, 0, 1));
      const before = state.model.serialize();
      const tool = new ScaleTool();
      tool.activate();
      selectFace(topId);
      app.pivotMode = 'origin';
      tool.onInput(app, '2, 0.5, 1');

      expect(state.ghost).not.toBeNull();
      expect(state.ghost!.model.faces.size).toBeLessThan(totalFaces);
      expect(state.ghost!.model.faces.size).toBeGreaterThan(0);
      expect(
        [...state.ghost!.model.vertices.values()].some(
          (v) => Math.hypot(v.x - 48, v.y - 0, v.z - 48) < 1e-3,
        ),
      ).toBe(true);
      expect(state.model.serialize()).toBe(before);
    }
  });

  it('updates a large transform preview once per frame and cancels it on reset', () => {
    const frames = new Map<number, FrameRequestCallback>();
    let nextId = 1;
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      const id = nextId++;
      frames.set(id, cb);
      return id;
    });
    vi.stubGlobal('cancelAnimationFrame', (id: number) => {
      frames.delete(id);
    });
    try {
      const { app, state, setCursor, selectFace } = makeLargeMockApp();
      const topId = faceIdByNormal(state.model, V(0, 0, 1));
      const tool = new MoveTool();
      tool.activate();
      selectFace(topId);

      setCursor(V(0, 0, 48));
      tool.onPointerDown(app);
      setCursor(V(12, 0, 48));
      tool.onMove(app);
      expect(state.ghost).toBeNull();
      expect(frames.size).toBe(1);

      // A second move before the frame replaces the pending preview.
      setCursor(V(24, 0, 48));
      tool.onMove(app);
      expect(frames.size).toBe(1);
      const callback = [...frames.values()][0];
      frames.clear();
      callback(0);

      expect(state.ghost).not.toBeNull();
      expect(state.ghost!.model.faces.size).toBe(5);
      expect(
        [...state.ghost!.model.vertices.values()].some(
          (v) => Math.hypot(v.x - 24, v.y - 0, v.z - 48) < 1e-3,
        ),
      ).toBe(true);

      setCursor(V(12, 0, 48));
      tool.onMove(app);
      expect(frames.size).toBe(1);
      tool.onCancel(app);
      expect(frames.size).toBe(0);
      expect(state.ghost).toBeNull();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('copies the selected face while moving when Ctrl is tapped', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    const topId = faceIdByNormal(state.model, V(0, 0, 1));
    const tool = new MoveTool();
    tool.activate();
    selectFace(topId);
    const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;

    setCursor(V(0, 0, 48));
    tool.onPointerDown(app, plainPointer);
    setCursor(V(24, 0, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(6);
    expect(state.lastTip).not.toContain('copy');

    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    expect(state.badge).toBe('+');
    // The same cursor now shows a clean copied face, not a stretched move preview.
    expect(state.ghost!.model.faces.size).toBe(7);
    expect(state.lastTip).toContain('copy');
    expect(
      [...state.ghost!.model.vertices.values()].some(
        (v) => Math.hypot(v.x - 0, v.y - 0, v.z - 48) < 1e-3,
      ),
    ).toBe(true);
    tool.onPointerDown(app, plainPointer);

    // Original top face stays put; the copy sits 24 inches along X and is selected.
    expect(state.model.faces.size).toBe(7);
    expect(hasVertex(0, 0, 48)).toBe(true);
    expect(hasVertex(0, 36, 48)).toBe(true);
    expect(hasVertex(24, 0, 48)).toBe(true);
    expect(hasVertex(48, 0, 48)).toBe(true);
    expect(hasVertex(48, 36, 48)).toBe(true);
    expect(hasVertex(24, 36, 48)).toBe(true);
    expect(state.selection.faces).toHaveLength(1);
    expect(state.selection.faces[0]).not.toBe(topId);
    expect(state.badge).toBeNull();
    expect(state.ghost).toBeNull();
  });

  it('holds Ctrl through the start click to copy the selected face', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    const tool = new MoveTool();
    tool.activate();

    setCursor(V(0, 0, 48));
    tool.onPointerDown(app, { ctrlKey: true, altKey: false, metaKey: false } as PointerEvent);
    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    expect(state.badge).toBe('+');
    setCursor(V(24, 0, 48));
    tool.onMove(app);
    expect(state.lastTip).toContain('copy');
    tool.onPointerDown(app, { ctrlKey: true, altKey: false, metaKey: false } as PointerEvent);
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);

    expect(state.badge).toBeNull();
    expect(state.model.faces.size).toBe(7);
    expect(hasVertex(0, 0, 48)).toBe(true);
    expect(hasVertex(48, 0, 48)).toBe(true);

    // Ctrl is released, so the next move moves the selected copy instead of copying it again.
    setCursor(V(48, 0, 48));
    tool.onPointerDown(app, { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent);
    setCursor(V(48, 36, 48));
    tool.onMove(app);
    expect(state.lastTip).not.toContain('copy');
    tool.onPointerDown(app, { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent);
    expect(state.model.faces.size).toBe(7);
    expect(hasVertex(48, 72, 48)).toBe(true);
    expect(hasVertex(48, 0, 48)).toBe(false);
  });

  it('copies a selected loose edge without moving the original', () => {
    const { app, state, setCursor, hasVertex } = makeMockApp();
    const a = state.model.addVertex(V(100, 0, 0));
    const b = state.model.addVertex(V(124, 0, 0));
    addLooseEdge(state.model, a, b);
    state.model.prune();
    state.index = new ModelIndex(state.model);
    state.selection = { faces: [], edges: [[a, b]] };
    const tool = new MoveTool();
    tool.activate();
    const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;

    setCursor(V(100, 0, 0));
    tool.onPointerDown(app, plainPointer);
    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    setCursor(V(124, 0, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toContain('copy');
    tool.onPointerDown(app, plainPointer);

    expect(state.model.looseEdges).toHaveLength(2);
    expect(hasVertex(100, 0, 0)).toBe(true);
    expect(hasVertex(124, 0, 0)).toBe(true);
    expect(hasVertex(148, 0, 0)).toBe(true);
    expect(state.selection.faces).toEqual([]);
    expect(state.selection.edges).toHaveLength(1);
    expect(state.model.faces.size).toBe(6);
  });

  it('copies by typed distance and turns copy mode off after the copy', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    const tool = new MoveTool();
    tool.activate();

    setCursor(V(0, 0, 48));
    tool.onPointerDown(app);
    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    setCursor(V(24, 0, 48));
    tool.onMove(app);
    expect(tool.onSubmit(app, '12')).toBe(false);

    expect(state.model.faces.size).toBe(7);
    expect(hasVertex(0, 0, 48)).toBe(true);
    expect(hasVertex(12, 0, 48)).toBe(true);
    expect(hasVertex(36, 0, 48)).toBe(true);
    expect(state.badge).toBeNull();
    expect(state.selection.faces).toHaveLength(1);
  });

  it('does not keep copy mode after a shortcut chord or window blur', () => {
    const { app, state, setCursor, selectFace } = makeMockApp();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    const tool = new MoveTool();
    tool.activate();
    setCursor(V(0, 0, 48));
    tool.onPointerDown(app);

    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    expect(state.badge).toBe('+');
    tool.onModifierChord(app);
    expect(state.badge).toBeNull();
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    expect(state.badge).toBeNull();
    setCursor(V(24, 0, 48));
    tool.onMove(app);
    expect(state.lastTip).not.toContain('copy');

    tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent);
    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    expect(state.badge).toBe('+');
    tool.onBlur(app);
    expect(state.badge).toBeNull();
    expect(state.ghost).toBeNull();
  });

  it('snaps Move start and target points to the grid when Snap Grid is on', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp(true);
    const tool = new MoveTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    setCursor(V(13, 11, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.x).toBeCloseTo(12, 6);
    expect(state.lastSnap?.point.y).toBeCloseTo(12, 6);
    tool.onPointerDown(app);

    setCursor(V(22, 13, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.x).toBeCloseTo(24, 6);
    expect(state.lastSnap?.point.y).toBeCloseTo(12, 6);
    expect(state.ghost).not.toBeNull();
    tool.onPointerDown(app);

    expect(hasVertex(12, 0, 48)).toBe(true);
    expect(hasVertex(36, 36, 48)).toBe(true);
    expect(hasVertex(0, 0, 48)).toBe(false);
  });

  it('rotates the selected face around the chosen axis with a typed angle', () => {
    const { app, state, selectFace, hasVertex } = makeMockApp();
    const tool = new RotateTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    expect(tool.onSubmit(app, '90')).toBe(false);
    // Top face rotates 90 degrees around its center (12, 18, 48).
    expect(hasVertex(30, 6, 48)).toBe(true);
    expect(hasVertex(30, 30, 48)).toBe(true);
    expect(hasVertex(0, 0, 0)).toBe(true);
    // The four twisted side faces split into flat triangles.
    expect(state.model.faces.size).toBe(10);
    expectFlatFaces(state.model);
    const topId = state.selection.faces[0];
    expect(state.selection.faces).toHaveLength(1);

    // The rotated face stays selected, so it can be rotated again without reselecting.
    expect(tool.onSubmit(app, '90')).toBe(false);
    expect(hasVertex(0, 0, 48)).toBe(true);
    expect(hasVertex(24, 36, 48)).toBe(true);
    expect(state.selection.faces).toEqual([topId]);

    state.selection = { faces: [...state.model.faces.keys()], edges: [] };
    app.rotateAxis = 'x';
    expect(tool.onSubmit(app, '90')).toBe(false);
    // Whole box rotates around its center (12, 18, 24): (0,0,0) -> (0, 42, 6).
    expect(hasVertex(0, 42, 6)).toBe(true);
  });

  it('scales the selected solid with a typed percentage', () => {
    const { app, state, hasVertex } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    state.selection = { faces: [...state.model.faces.keys()], edges: [] };

    expect(tool.onSubmit(app, '150%')).toBe(false);
    // Center is (12, 18, 24); factor 1.5.
    expect(hasVertex(-6, -9, -12)).toBe(true);
    expect(hasVertex(30, 45, 60)).toBe(true);
    expect(state.selection.faces).toHaveLength(6);

    // The scaled faces stay selected, so they can be scaled again without reselecting.
    expect(tool.onSubmit(app, '150%')).toBe(false);
    expect(hasVertex(-15, -22.5, -30)).toBe(true);
    expect(hasVertex(39, 58.5, 78)).toBe(true);
    expect(state.selection.faces).toHaveLength(6);
  });

  it('scales the top of a copy-extruded cylinder without bending its walls', () => {
    const { app, state, top } = mockAppWithCopyCylinder();
    const tool = new ScaleTool();
    tool.activate();

    expect(tool.onSubmit(app, '1.5')).toBe(false);
    expect(state.model.faces.size).toBe(99);
    expect(state.selection.faces).toEqual([top]);
    expectFlatFaces(state.model);
    const topRing = state.model.faces.get(top)!.loops[0].map((id) => state.model.position(id));
    for (const p of topRing) expect(Math.hypot(p.x, p.y)).toBeCloseTo(36, 6);

    // Separate axis factors also keep the walls flat.
    expect(tool.onSubmit(app, '120%, 80%, 100%')).toBe(false);
    expect(state.model.faces.size).toBe(147);
    expect(state.selection.faces).toEqual([top]);
    expectFlatFaces(state.model);
  });

  it('moves the top of a copy-extruded cylinder without bending its walls', () => {
    const { app, state, setCursor, top } = mockAppWithCopyCylinder();
    const tool = new MoveTool();
    tool.activate();
    setCursor(V(0, 0, 72));
    tool.onPointerDown(app);
    setCursor(V(12, 0, 72));
    tool.onMove(app);
    expect(state.lastTip).toBe("1'");
    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(99);
    expect(state.selection.faces).toEqual([top]);
    expectFlatFaces(state.model);
  });

  it('rotates the top of a copy-extruded cylinder without bending its walls', () => {
    const { app, state, top } = mockAppWithCopyCylinder();
    const tool = new RotateTool();
    tool.activate();

    expect(tool.onSubmit(app, '15')).toBe(false);
    expect(state.model.faces.size).toBe(147);
    expect(state.selection.faces).toEqual([top]);
    expectFlatFaces(state.model);
  });

  it('rotates and scales around the world origin when chosen', () => {
    {
      const { app, state, selectFace, hasVertex } = makeMockApp();
      const tool = new RotateTool();
      tool.activate();
      selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
      app.pivotMode = 'origin';
      expect(tool.onSubmit(app, '90')).toBe(false);
      // Top corner (24, 0, 48) turns to (0, 24, 48) around (0, 0, 0).
      expect(hasVertex(0, 24, 48)).toBe(true);
      expect(hasVertex(-36, 24, 48)).toBe(true);
    }
    {
      const { app, state, hasVertex } = makeMockApp();
      const tool = new ScaleTool();
      tool.activate();
      state.selection = { faces: [...state.model.faces.keys()], edges: [] };
      app.pivotMode = 'origin';
      expect(tool.onSubmit(app, '150%')).toBe(false);
      expect(hasVertex(0, 0, 0)).toBe(true);
      expect(hasVertex(36, 54, 72)).toBe(true);
    }
  });

  it('rotates and scales around a picked pivot point', () => {
    {
      const { app, state, selectFace, hasVertex } = makeMockApp();
      const tool = new RotateTool();
      tool.activate();
      selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
      app.pivotMode = 'point';
      app.pivotPoint = V(24, 0, 48);
      expect(tool.onSubmit(app, '90')).toBe(false);
      // Top corner (0, 0, 48) turns around (24, 0, 48) to (24, -24, 48).
      expect(hasVertex(24, -24, 48)).toBe(true);
    }
    {
      const { app, state, selectFace, hasVertex } = makeMockApp();
      const tool = new ScaleTool();
      tool.activate();
      selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
      app.pivotMode = 'point';
      app.pivotPoint = V(0, 0, 48);
      expect(tool.onSubmit(app, '2')).toBe(false);
      // Pivot stays fixed and the opposite top corner moves to (48, 72, 48).
      expect(hasVertex(0, 0, 48)).toBe(true);
      expect(hasVertex(48, 72, 48)).toBe(true);
    }
  });

  it('asks for a pivot point when picked mode has no point yet', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new RotateTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.pivotMode = 'point';
    app.pivotPoint = null;
    const before = state.model.serialize();
    expect(tool.onSubmit(app, '90')).toBe(false);
    expect(state.model.serialize()).toBe(before);
    expect(state.lastFlash).toContain('pivot');
  });

  it('rotates an edge-only selection around the edge midpoint', () => {
    const { app, state, hasVertex } = makeMockApp();
    const tool = new RotateTool();
    tool.activate();
    const find = (x: number, y: number, z: number): number => {
      for (const v of state.model.vertices.values()) {
        if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
      }
      throw new Error('vertex not found');
    };
    const a = find(0, 0, 48);
    const b = find(24, 0, 48);
    state.selection = { faces: [], edges: [[a, b]] };
    expect(tool.onSubmit(app, '90')).toBe(false);
    expect(hasVertex(12, -12, 48)).toBe(true);
    expect(hasVertex(12, 12, 48)).toBe(true);
  });

  it('scales a mixed face and edge selection together', () => {
    const { app, state, hasVertex } = makeMockApp();
    const a = state.model.addVertex(V(100, 0, 0));
    const b = state.model.addVertex(V(124, 0, 0));
    addLooseEdge(state.model, a, b);
    state.model.prune();
    state.index = new ModelIndex(state.model);
    state.selection = {
      faces: [faceIdByNormal(state.model, V(0, 0, 1))],
      edges: [[a, b]],
    };
    const tool = new ScaleTool();
    tool.activate();
    app.pivotMode = 'origin';
    expect(tool.onSubmit(app, '2')).toBe(false);
    expect(hasVertex(48, 72, 96)).toBe(true);
    expect(hasVertex(248, 0, 0)).toBe(true);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(24, 36, 0)).toBe(true);
  });

  it('does nothing quietly for a typed scale factor of 1', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    const before = state.model.serialize();
    expect(tool.onSubmit(app, '100%')).toBe(false);
    expect(state.model.serialize()).toBe(before);
    expect(state.lastFlash).toBeNull();
  });

  it('previews and commits a click rotation around a clicked pivot', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    const tool = new RotateTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    // First click sets the pivot at the face center (12, 18, 48).
    setCursor(V(12, 18, 48));
    tool.onPointerDown(app);
    // Second click sets the start of the rotation along +X from the pivot.
    setCursor(V(24, 18, 48));
    tool.onPointerDown(app);
    setCursor(V(12, 36, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('90\u00b0');
    tool.onPointerDown(app);

    // Top face rotated 90 degrees around its center (12, 18, 48).
    expect(hasVertex(30, 6, 48)).toBe(true);
    expect(hasVertex(30, 30, 48)).toBe(true);
    expect(state.ghost).toBeNull();
  });

  it('snaps a click rotation pivot, start and angle to grid points when Snap Grid is on', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp(true);
    const tool = new RotateTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    // Pivot and start snap to grid points on the top face plane z = 48.
    setCursor(V(13, 11, 48));
    tool.onPointerDown(app);
    setCursor(V(23, 13, 48));
    tool.onPointerDown(app);
    setCursor(V(25, 23, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.distanceTo(V(24, 24, 48))).toBeLessThan(1e-6);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('45\u00b0');
    tool.onPointerDown(app);

    // Top corner (24, 0, 48) turns 45 degrees around (12, 12, 48).
    expect(hasVertex(12 + 12 * Math.SQRT2, 12, 48)).toBe(true);
    expect(state.ghost).toBeNull();
  });

  it('snaps a click rotation start and angle to key points when Snap Grid is off', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    const tool = new RotateTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    setCursor(V(12, 18, 48));
    tool.onPointerDown(app);
    // Near the midpoint of the top face front edge (12, 0, 48).
    setCursor(V(12.6, 0, 48));
    tool.onPointerDown(app);
    // Near the midpoint of the top face right edge (24, 18, 48).
    setCursor(V(24, 18.6, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('midpoint');
    expect(state.lastSnap?.point.distanceTo(V(24, 18, 48))).toBeLessThan(1e-4);
    expect(state.lastTip).toBe('90\u00b0');
    tool.onPointerDown(app);

    // Top face rotated 90 degrees around its center (12, 18, 48).
    expect(hasVertex(30, 6, 48)).toBe(true);
    expect(hasVertex(30, 30, 48)).toBe(true);
  });

  it('picks the rotation axis from the hovered face when Axis is Auto', () => {
    const { app, state, setCursor, selectFace, hasVertex } = makeMockApp();
    app.rotateAxis = 'auto';
    const tool = new RotateTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    // Hover the +X side face and click pivot at (24, 18, 24).
    setCursor(V(24, 18, 24));
    tool.onPointerDown(app);
    expect(state.pivotMarker?.distanceTo(V(24, 18, 24))).toBeLessThan(1e-6);
    // Start straight up (+Z) on the side face plane x = 24.
    setCursor(V(24, 18, 48));
    tool.onPointerDown(app);
    // Turn to -Y: 90 degrees around the +X face normal.
    setCursor(V(24, 0, 24));
    tool.onMove(app);
    expect(state.lastTip).toBe('90\u00b0');
    tool.onPointerDown(app);

    // Top corner (0, 0, 48) turns to (0, -6, 6) around (24, 18, 24) on X.
    expect(hasVertex(0, -6, 6)).toBe(true);
    // The marker returns to the normal selection-center pivot after the rotation.
    const normalPivot = app.resolveCurrentPivot()!;
    expect(state.pivotMarker?.distanceTo(normalPivot)).toBeLessThan(1e-6);
    expect(state.pivotMarker?.distanceTo(V(24, 18, 24))).toBeGreaterThan(1);
  });

  it('previews and commits a non-uniform drag scale along chosen axes', () => {
    const { app, state, selectFace, hasVertex } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.pivotMode = 'origin';
    app.scaleAxes = { x: true, y: false, z: false };

    app.mouse.x = 100;
    app.mouse.y = 100;
    tool.onPointerDown(app);
    app.mouse.x = 200;
    app.mouse.y = 0;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('2.00\u00d7 X');
    tool.onPointerUp(app);

    // Top face stretches 2x along X only; Y and Z stay the same.
    expect(hasVertex(48, 36, 48)).toBe(true);
    expect(hasVertex(48, 0, 48)).toBe(true);
    expect(hasVertex(0, 36, 48)).toBe(true);
    expect(hasVertex(24, 0, 48)).toBe(false);
    expect(state.ghost).toBeNull();
  });

  it('scales a solid along two chosen axes with a typed factor', () => {
    const { app, state, hasVertex } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    state.selection = { faces: [...state.model.faces.keys()], edges: [] };
    app.pivotMode = 'origin';
    app.scaleAxes = { x: true, y: false, z: true };

    expect(tool.onSubmit(app, '2')).toBe(false);
    // Box stretches 2x along X and Z; Y stays 0..36.
    expect(hasVertex(48, 36, 96)).toBe(true);
    expect(hasVertex(0, 0, 0)).toBe(true);
    expect(hasVertex(0, 36, 0)).toBe(true);
    expect(hasVertex(24, 36, 48)).toBe(false);
  });

  it('rotates a mixed face and edge selection around the selection center', () => {
    const { app, state, hasVertex } = makeMockApp();
    const a = state.model.addVertex(V(100, 0, 0));
    const b = state.model.addVertex(V(124, 0, 0));
    addLooseEdge(state.model, a, b);
    state.model.prune();
    state.index = new ModelIndex(state.model);
    state.selection = {
      faces: [faceIdByNormal(state.model, V(0, 0, 1))],
      edges: [[a, b]],
    };
    const tool = new RotateTool();
    tool.activate();
    expect(tool.onSubmit(app, '90')).toBe(false);
    // Bounds center (62, 18, 24): loose edge a -> (80, 56, 0), top corner -> (80, -20, 48).
    expect(hasVertex(80, 56, 0)).toBe(true);
    expect(hasVertex(80, -20, 48)).toBe(true);
  });

  it('scales a mixed face and edge selection along X around the selection center', () => {
    const { app, state, hasVertex } = makeMockApp();
    const a = state.model.addVertex(V(100, 0, 0));
    const b = state.model.addVertex(V(124, 0, 0));
    addLooseEdge(state.model, a, b);
    state.model.prune();
    state.index = new ModelIndex(state.model);
    state.selection = {
      faces: [faceIdByNormal(state.model, V(0, 0, 1))],
      edges: [[a, b]],
    };
    const tool = new ScaleTool();
    tool.activate();
    app.scaleAxes = { x: true, y: false, z: false };
    expect(tool.onSubmit(app, '2')).toBe(false);
    // Center (62, 18, 24): top corners move in X only; loose edge becomes 138..186 in X.
    expect(hasVertex(-62, 36, 48)).toBe(true);
    expect(hasVertex(-14, 0, 48)).toBe(true);
    expect(hasVertex(138, 0, 0)).toBe(true);
    expect(hasVertex(186, 0, 0)).toBe(true);
    expect(hasVertex(24, 0, 0)).toBe(true);
  });

  it('scales non-uniformly around a picked pivot point', () => {
    const { app, state, selectFace, hasVertex } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.pivotMode = 'point';
    app.pivotPoint = V(0, 0, 48);
    app.scaleAxes = { x: true, y: false, z: false };
    expect(tool.onSubmit(app, '2')).toBe(false);
    expect(hasVertex(0, 0, 48)).toBe(true);
    expect(hasVertex(48, 36, 48)).toBe(true);
    expect(hasVertex(0, 36, 48)).toBe(true);
    expect(hasVertex(24, 0, 48)).toBe(false);
  });

  it('explains when the selection has no size along the chosen axis', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.scaleAxes = { x: false, y: false, z: true };
    const before = state.model.serialize();
    expect(tool.onSubmit(app, '2')).toBe(false);
    expect(state.model.serialize()).toBe(before);
    expect(state.lastFlash).toContain('no size');
  });

  it('previews and commits separate X, Y and Z scale factors', () => {
    const { app, state, selectFace, hasVertex } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.pivotMode = 'origin';
    app.scaleAxes = { x: true, y: false, z: false };

    tool.onInput(app, '2, 0.5, 1');
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('X 2.00\u00d7, Y 0.50\u00d7, Z 1.00\u00d7');
    tool.onInput(app, '2, 0.5');
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();

    tool.onInput(app, '2, 0.5, 1');
    expect(tool.onSubmit(app, '2, 0.5, 1')).toBe(false);
    // Top face stretches by X 2, Y 0.5 and Z 1 around the origin.
    expect(hasVertex(48, 18, 48)).toBe(true);
    expect(hasVertex(0, 0, 48)).toBe(true);
    expect(hasVertex(24, 36, 48)).toBe(false);
    expect(state.ghost).toBeNull();
  });

  it('does nothing quietly for unit X, Y and Z scale factors', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    const before = state.model.serialize();
    tool.onInput(app, '1, 1, 1');
    expect(state.ghost).toBeNull();
    expect(tool.onSubmit(app, '1, 1, 1')).toBe(false);
    expect(state.model.serialize()).toBe(before);
    expect(state.lastFlash).toBeNull();
  });

  it('asks for at least one scale axis', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.scaleAxes = { x: false, y: false, z: false };
    const before = state.model.serialize();
    expect(tool.onSubmit(app, '2')).toBe(false);
    expect(state.model.serialize()).toBe(before);
    expect(state.lastFlash).toContain('axis');
  });

  it('snaps a drag scale to grid steps when Snap Grid is on', () => {
    const { app, state, selectFace, hasVertex } = makeMockApp(true);
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    app.pivotMode = 'origin';
    app.scaleAxes = { x: true, y: false, z: false };

    app.mouse.x = 100;
    app.mouse.y = 100;
    tool.onPointerDown(app);
    app.mouse.x = 140;
    app.mouse.y = 100;
    tool.onMove(app);
    expect(state.ghost).toBeNull();

    app.mouse.x = 160;
    app.mouse.y = 100;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('1.50\u00d7 X');
    tool.onPointerUp(app);

    expect(hasVertex(36, 0, 48)).toBe(true);
    expect(hasVertex(36, 36, 48)).toBe(true);
    expect(hasVertex(0, 36, 48)).toBe(true);
    expect(hasVertex(24, 0, 48)).toBe(false);
    expect(state.ghost).toBeNull();
  });

  it('previews and commits a drag scale around the face center', () => {
    const { app, state, selectFace, hasVertex } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));

    app.mouse.x = 100;
    app.mouse.y = 100;
    tool.onPointerDown(app);
    app.mouse.x = 200;
    app.mouse.y = 0;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('2.00\u00d7');
    tool.onPointerUp(app);

    // Top face center (12, 18, 48), doubled around it.
    expect(hasVertex(-12, -18, 48)).toBe(true);
    expect(hasVertex(36, 54, 48)).toBe(true);
    expect(hasVertex(0, 0, 0)).toBe(true);
    expect(state.ghost).toBeNull();
  });
});

describe('group transform previews', () => {
  it('previews and commits a group move', () => {
    const { app, state, group, setCursor, hasGhostVertex } = makeGroupMockApp(
      new Matrix4().makeTranslation(10, 20, 30),
    );
    const tool = new MoveTool();
    tool.activate();

    setCursor(V(22, 38, 78));
    tool.onPointerDown(app);
    setCursor(V(34, 38, 78));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe("1'");
    // The preview includes the group's own transform plus the drag offset.
    expect(hasGhostVertex(22, 20, 30)).toBe(true);
    expect(group.localTransform.elements[12]).toBeCloseTo(10, 6);

    tool.onPointerDown(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    expect(group.localTransform.elements[12]).toBeCloseTo(22, 6);
    expect(group.localTransform.elements[13]).toBeCloseTo(20, 6);
    expect(group.localTransform.elements[14]).toBeCloseTo(30, 6);
    expect(app.selectedGroupId).toBe(group.id);
    expect(group.mesh.faces.size).toBe(6);
  });

  it('previews and commits a three-click group rotation', () => {
    const { app, state, group, setCursor, hasGhostVertex } = makeGroupMockApp();
    const tool = new RotateTool();
    tool.activate();

    // Pivot at the top front edge midpoint (12, 0, 48).
    setCursor(V(12, 0, 48));
    tool.onPointerDown(app);
    // Start from the top front corner (24, 0, 48).
    setCursor(V(24, 0, 48));
    tool.onPointerDown(app);
    setCursor(V(12, 36, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('90\u00b0');
    // (0, 0, 0) turns around (12, 0, 48) by 90 degrees to (12, -12, 0).
    expect(hasGhostVertex(12, -12, 0)).toBe(true);
    expect(group.localTransform.elements[0]).toBeCloseTo(1, 6);

    tool.onPointerDown(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    const p = V(0, 0, 0).applyMatrix4(group.localTransform);
    expect(p.x).toBeCloseTo(12, 5);
    expect(p.y).toBeCloseTo(-12, 5);
    expect(p.z).toBeCloseTo(0, 5);
    expect(group.mesh.faces.size).toBe(6);
    expect(app.selectedGroupId).toBe(group.id);
  });

  it('previews and commits a drag group scale', () => {
    const { app, state, group, hasGhostVertex } = makeGroupMockApp();
    const tool = new ScaleTool();
    tool.activate();

    app.mouse.x = 100;
    app.mouse.y = 100;
    tool.onPointerDown(app);
    app.mouse.x = 200;
    app.mouse.y = 0;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('2.00\u00d7');
    expect(hasGhostVertex(-12, -18, -24)).toBe(true);
    expect(group.localTransform.elements[0]).toBeCloseTo(1, 6);

    tool.onPointerUp(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    const p = V(0, 0, 0).applyMatrix4(group.localTransform);
    expect(p.x).toBeCloseTo(-12, 5);
    expect(p.y).toBeCloseTo(-18, 5);
    expect(p.z).toBeCloseTo(-24, 5);
    expect(group.mesh.faces.size).toBe(6);
    expect(app.selectedGroupId).toBe(group.id);
  });

  it('previews typed group scale factors', () => {
    const { app, state, group, hasGhostVertex } = makeGroupMockApp();
    const tool = new ScaleTool();
    tool.activate();

    tool.onInput(app, '2, 0.5, 1');
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('X 2.00\u00d7, Y 0.50\u00d7, Z 1.00\u00d7');
    // (0, 0, 0) scales around the center (12, 18, 24) by X 2, Y 0.5, Z 1.
    expect(hasGhostVertex(-12, 9, 0)).toBe(true);

    tool.onInput(app, '1, 1, 1');
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    expect(tool.onSubmit(app, '2, 0.5, 1')).toBe(false);
    const p = V(0, 0, 0).applyMatrix4(group.localTransform);
    expect(p.x).toBeCloseTo(-12, 5);
    expect(p.y).toBeCloseTo(9, 5);
    expect(p.z).toBeCloseTo(0, 5);
    expect(group.mesh.faces.size).toBe(6);
  });

  it('mirrors a component instance with negative typed factors and keeps the shared mesh unchanged', () => {
    const { app, state, group, componentSibling, hasGhostVertex } = makeGroupMockApp(
      new Matrix4(),
      { component: true },
    );
    expect(componentSibling).not.toBeNull();
    expect(componentSibling!.mesh).toBe(group.mesh);
    const sharedBefore = group.mesh.serialize();
    const siblingBefore = componentSibling!.localTransform.clone();
    const tool = new ScaleTool();
    tool.activate();
    app.pivotMode = 'origin';

    tool.onInput(app, '-1, 1, 1');
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('X -1.00\u00d7, Y 1.00\u00d7, Z 1.00\u00d7');
    expect(hasGhostVertex(-24, 0, 0)).toBe(true);

    expect(tool.onSubmit(app, '-1, 1, 1')).toBe(false);
    expect(group.localTransform.determinant()).toBeLessThan(0);
    const p = V(24, 36, 48).applyMatrix4(group.localTransform);
    expect(p.x).toBeCloseTo(-24, 5);
    expect(p.y).toBeCloseTo(36, 5);
    expect(p.z).toBeCloseTo(48, 5);
    expect(group.mesh.serialize()).toBe(sharedBefore);
    expect(componentSibling!.mesh.serialize()).toBe(sharedBefore);
    expect(componentSibling!.localTransform.elements).toEqual(siblingBefore.elements);
    expect(state.ghost).toBeNull();

    // A single negative factor mirrors all chosen axes.
    const single = makeGroupMockApp(new Matrix4(), { component: true });
    const singleTool = new ScaleTool();
    singleTool.activate();
    single.app.pivotMode = 'origin';
    expect(singleTool.onSubmit(single.app, '-1')).toBe(false);
    expect(single.group.localTransform.determinant()).toBeLessThan(0);
    const q = V(24, 36, 48).applyMatrix4(single.group.localTransform);
    expect(q.x).toBeCloseTo(-24, 5);
    expect(q.y).toBeCloseTo(-36, 5);
    expect(q.z).toBeCloseTo(-48, 5);
    expect(single.group.mesh.serialize()).toBe(sharedBefore);
  });

  it('rejects negative scale factors on raw face geometry', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new ScaleTool();
    tool.activate();
    selectFace(faceIdByNormal(state.model, V(0, 0, 1)));
    const before = state.model.serialize();
    tool.onInput(app, '-1, 1, 1');
    expect(state.ghost).toBeNull();
    expect(tool.onSubmit(app, '-1, 1, 1')).toBe(false);
    expect(tool.onSubmit(app, '-1')).toBe(false);
    expect(state.model.serialize()).toBe(before);
    expect(state.lastFlash).toContain('groups and components');
  });
});
