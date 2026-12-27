import { describe, expect, it } from 'vitest';
import { Matrix4, PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { projectToScreen, rayFromClient, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { Scene } from '../src/core/scene';
import { childGroupInRect } from '../src/core/selection';
import { SelectTool } from '../src/tools/select';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeMockApp() {
  const model = new Model();
  addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
  model.prune();
  const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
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
    selection: emptySelection() as SelectionView,
    hoverEdge: null as [number, number] | null,
    hoverEdges: [] as [number, number][],
  };
  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    view: {
      camera,
      setHoverFace() {},
      setHoverEdge(_index: ModelIndex, edge: [number, number] | null) {
        state.hoverEdge = edge;
        state.hoverEdges = edge ? [edge] : [];
      },
      setHoverEdges(_index: ModelIndex, edges: [number, number][] | null) {
        state.hoverEdge = null;
        state.hoverEdges = edges ? edges.map(([a, b]) => [a, b] as [number, number]) : [];
      },
    },
    get vp() {
      return vp;
    },
    ray,
    localCamera: camera,
    scene: { activeContextPath: [0] },
    mouse: { x: 0, y: 0 },
    pickChildGroup() {
      return null;
    },
    pickSceneAt() {
      return { kind: 'active' as const };
    },
    isOutsideActiveGroupAt() {
      return false;
    },
    get selection() {
      return state.selection;
    },
    selectedGroupId: null as number | null,
    selectGroupNode() {},
    childGroupInSelectionRect() {
      return null;
    },
    setSelection(sel: SelectionView) {
      state.selection = { faces: [...sel.faces], edges: sel.edges.map(([a, b]) => [a, b]) };
    },
    hideSelectBox() {},
    showSelectBox() {},
  };
  const setCursor = (world: Vector3): void => {
    const p = world.clone().project(camera);
    app.mouse.x = vp.left + (p.x * 0.5 + 0.5) * vp.width;
    app.mouse.y = vp.top + (-p.y * 0.5 + 0.5) * vp.height;
    rayFromClient(app.mouse.x, app.mouse.y, camera, vp, ray);
  };
  return { app: app as unknown as App, state, setCursor };
}

function screenBoundsOf(
  model: Model,
  camera: PerspectiveCamera,
  vp: Viewport,
  transform = new Matrix4(),
) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const v of model.vertices.values()) {
    const p = projectToScreen(V(v.x, v.y, v.z).applyMatrix4(transform), camera, vp);
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  return { minX, minY, maxX, maxY };
}

function makeGroupBoxMockApp() {
  const scene = new Scene();
  addBox(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
  scene.root.mesh.prune();
  const grouped = scene.addGroup(scene.root, 'Grouped');
  grouped.localTransform = new Matrix4()
    .makeTranslation(72, 0, 0)
    .multiply(new Matrix4().makeRotationZ(Math.PI / 6));
  addBox(grouped.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
  grouped.mesh.prune();

  const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const ray = new Ray();
  const state = {
    index: new ModelIndex(scene.root.mesh),
    selection: emptySelection() as SelectionView,
    selectedGroupId: null as number | null,
  };
  const app = {
    get model() {
      return scene.activeGroup.mesh;
    },
    get index() {
      return state.index;
    },
    view: {
      camera,
      setHoverFace() {},
      setHoverEdge() {},
      setHoverEdges() {},
    },
    get vp() {
      return vp;
    },
    ray,
    localCamera: camera,
    scene,
    mouse: { x: 0, y: 0 },
    pickChildGroup() {
      return null;
    },
    pickSceneAt() {
      return { kind: 'active' as const };
    },
    isOutsideActiveGroupAt() {
      return false;
    },
    get selection() {
      return state.selection;
    },
    get selectedGroupId() {
      return state.selectedGroupId;
    },
    selectGroupNode(id: number) {
      const group = scene.findGroup(id);
      if (!group || !group.parent) return;
      scene.activeContextPath = scene.pathTo(group.parent);
      state.selectedGroupId = id;
      state.selection = emptySelection();
    },
    childGroupInSelectionRect(ax: number, ay: number, bx: number, by: number) {
      return childGroupInRect(
        scene.activeGroup.children,
        new Matrix4(),
        camera,
        vp,
        ax,
        ay,
        bx,
        by,
      );
    },
    setSelection(sel: SelectionView) {
      state.selectedGroupId = null;
      state.selection = { faces: [...sel.faces], edges: sel.edges.map(([a, b]) => [a, b]) };
    },
    hideSelectBox() {},
    showSelectBox() {},
  };
  return { app: app as unknown as App, state, scene, grouped, camera, vp };
}

function dragRect(
  tool: SelectTool,
  app: App,
  camera: PerspectiveCamera,
  vp: Viewport,
  bounds: { minX: number; minY: number; maxX: number; maxY: number },
  rightToLeft = false,
): void {
  const margin = 10;
  const startX = rightToLeft ? bounds.maxX + margin : bounds.minX - margin;
  const startY = rightToLeft ? bounds.maxY + margin : bounds.minY - margin;
  const endX = rightToLeft ? bounds.minX - margin : bounds.maxX + margin;
  const endY = rightToLeft ? bounds.minY - margin : bounds.maxY + margin;
  app.mouse.x = startX;
  app.mouse.y = startY;
  tool.onPointerDown(app);
  app.mouse.x = endX;
  app.mouse.y = endY;
  tool.onMove(app);
  rayFromClient(endX, endY, camera, vp, app.ray);
  tool.onPointerUp(app, { shiftKey: false } as PointerEvent);
}

function click(
  tool: SelectTool,
  app: App,
  setCursor: (world: Vector3) => void,
  world: Vector3,
  shift = false,
  ctrl = false,
): void {
  setCursor(world);
  const event = { shiftKey: shift, ctrlKey: ctrl, metaKey: false } as PointerEvent;
  tool.onMove(app, event);
  tool.onPointerDown(app, event);
  tool.onPointerUp(app, event);
}

describe('Select tool multi-select', () => {
  it('Shift-click adds and removes edges until Shift is used again', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new SelectTool();
    tool.activate();

    click(tool, app, setCursor, V(12, 0, 48));
    expect(state.selection.edges).toHaveLength(1);
    expect(state.selection.faces).toHaveLength(0);

    click(tool, app, setCursor, V(24, 18, 48), true);
    expect(state.selection.edges).toHaveLength(2);

    click(tool, app, setCursor, V(12, 0, 48), true);
    expect(state.selection.edges).toHaveLength(1);

    // A plain click replaces the selection.
    click(tool, app, setCursor, V(24, 18, 48));
    expect(state.selection.edges).toHaveLength(1);
  });

  it('Shift-click adds faces and keeps mixed faces and edges selected', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new SelectTool();
    tool.activate();

    click(tool, app, setCursor, V(12, 0, 24));
    expect(state.selection.faces).toHaveLength(1);

    click(tool, app, setCursor, V(24, 18, 24), true);
    expect(state.selection.faces).toHaveLength(2);

    click(tool, app, setCursor, V(12, 0, 48), true);
    expect(state.selection.faces).toHaveLength(2);
    expect(state.selection.edges).toHaveLength(1);

    // Plain click on empty space clears the selection.
    app.mouse.x = 5;
    app.mouse.y = 5;
    rayFromClient(app.mouse.x, app.mouse.y, app.view.camera, app.vp, app.ray);
    tool.onPointerDown(app);
    tool.onPointerUp(app, { shiftKey: false } as PointerEvent);
    expect(state.selection.faces).toHaveLength(0);
    expect(state.selection.edges).toHaveLength(0);
  });

  it('Shift-click on empty space keeps the current selection', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new SelectTool();
    tool.activate();
    click(tool, app, setCursor, V(12, 0, 24));
    expect(state.selection.faces).toHaveLength(1);

    app.mouse.x = 5;
    app.mouse.y = 5;
    rayFromClient(app.mouse.x, app.mouse.y, app.view.camera, app.vp, app.ray);
    tool.onPointerDown(app);
    tool.onPointerUp(app, { shiftKey: true } as PointerEvent);
    expect(state.selection.faces).toHaveLength(1);
  });

  it('right-to-left drag selects the whole box', () => {
    const { app, state } = makeMockApp();
    const tool = new SelectTool();
    tool.activate();

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const v of state.model.vertices.values()) {
      const p = projectToScreen(V(v.x, v.y, v.z), app.view.camera, app.vp);
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
    app.mouse.x = maxX + 10;
    app.mouse.y = maxY + 10;
    tool.onPointerDown(app);
    app.mouse.x = minX - 10;
    app.mouse.y = minY - 10;
    tool.onMove(app);
    rayFromClient(app.mouse.x, app.mouse.y, app.view.camera, app.vp, app.ray);
    tool.onPointerUp(app, { shiftKey: false } as PointerEvent);
    expect(state.selection.faces).toHaveLength(6);
    expect(state.selection.edges).toHaveLength(12);
  });

  it('Shift-drag adds a window selection to the current selection', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new SelectTool();
    tool.activate();

    click(tool, app, setCursor, V(12, 0, 24));
    expect(state.selection.faces).toHaveLength(1);

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const v of state.model.vertices.values()) {
      const p = projectToScreen(V(v.x, v.y, v.z), app.view.camera, app.vp);
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
    app.mouse.x = minX - 10;
    app.mouse.y = minY - 10;
    tool.onPointerDown(app);
    app.mouse.x = maxX + 10;
    app.mouse.y = maxY + 10;
    tool.onMove(app);
    rayFromClient(app.mouse.x, app.mouse.y, app.view.camera, app.vp, app.ray);
    tool.onPointerUp(app, { shiftKey: true } as PointerEvent);
    expect(state.selection.faces).toHaveLength(6);
    expect(state.selection.edges).toHaveLength(12);
  });

  it('box-selecting a child group selects the group and an ungrouped box selects its faces', () => {
    const { app, state, scene, grouped, camera, vp } = makeGroupBoxMockApp();
    const tool = new SelectTool();
    tool.activate();

    const ungroupedBounds = screenBoundsOf(scene.root.mesh, camera, vp);
    dragRect(tool, app, camera, vp, ungroupedBounds);
    expect(state.selectedGroupId).toBeNull();
    expect(state.selection.faces).toHaveLength(6);
    expect(state.selection.edges).toHaveLength(12);

    // A box around the rotated child group selects the whole group and clears the faces.
    const groupBounds = screenBoundsOf(grouped.mesh, camera, vp, grouped.localTransform);
    dragRect(tool, app, camera, vp, groupBounds);
    expect(state.selectedGroupId).toBe(grouped.id);
    expect(state.selection.faces).toHaveLength(0);
    expect(state.selection.edges).toHaveLength(0);

    // Crossing selection around the same group also selects it as a whole.
    dragRect(tool, app, camera, vp, groupBounds, true);
    expect(state.selectedGroupId).toBe(grouped.id);
    expect(state.selection.faces).toHaveLength(0);
    expect(state.selection.edges).toHaveLength(0);
  });
});

describe('Select tool connected edge clicks', () => {
  const removeTopFace = (state: { model: Model; index: ModelIndex }): void => {
    const top = [...state.model.faces.values()].find(
      (face) => state.model.faceNormal(face).z > 0.99,
    );
    if (!top) throw new Error('top face not found');
    state.model.removeFace(top.id);
    state.model.prune();
    state.index = new ModelIndex(state.model);
  };

  it('Ctrl-click selects the full gap boundary and clears faces', () => {
    const { app, state, setCursor } = makeMockApp();
    removeTopFace(state);
    const tool = new SelectTool();
    tool.activate();

    click(tool, app, setCursor, V(12, 0, 24));
    expect(state.selection.faces).toHaveLength(1);

    click(tool, app, setCursor, V(12, 0, 48), false, true);
    expect(state.selection.faces).toHaveLength(0);
    expect(state.selection.edges).toHaveLength(4);
    for (const [a, b] of state.selection.edges) {
      expect(state.model.position(a).z).toBeCloseTo(48);
      expect(state.model.position(b).z).toBeCloseTo(48);
    }
  });

  it('Ctrl+Shift-click adds the loop to the current selection', () => {
    const { app, state, setCursor } = makeMockApp();
    removeTopFace(state);
    const tool = new SelectTool();
    tool.activate();

    click(tool, app, setCursor, V(12, 0, 24));
    expect(state.selection.faces).toHaveLength(1);

    click(tool, app, setCursor, V(12, 0, 48), true, true);
    expect(state.selection.faces).toHaveLength(1);
    expect(state.selection.edges).toHaveLength(4);
  });

  it('shows the full loop in the hover preview while Ctrl is held', () => {
    const { app, state, setCursor } = makeMockApp();
    removeTopFace(state);
    const tool = new SelectTool();
    tool.activate();

    setCursor(V(12, 0, 48));
    expect(tool.onKeyDown(app, { key: 'Control', repeat: false } as KeyboardEvent)).toBe(false);
    expect(state.hoverEdges).toHaveLength(4);

    tool.onKeyUp(app, { key: 'Control' } as KeyboardEvent);
    expect(state.hoverEdges).toHaveLength(1);

    setCursor(V(12, 0, 48));
    tool.onMove(app, { ctrlKey: true, metaKey: false } as PointerEvent);
    expect(state.hoverEdges).toHaveLength(4);
    tool.onMove(app, { ctrlKey: false, metaKey: false } as PointerEvent);
    expect(state.hoverEdges).toHaveLength(1);
  });
});
