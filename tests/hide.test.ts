import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { projectToScreen, rayFromClient, type Viewport } from '../src/core/infer';
import { ModelIndex, raycastFaces } from '../src/core/indexing';
import { Model, edgeKey } from '../src/core/model';
import { addBox, addLooseEdge } from '../src/core/ops';
import { Scene, type GroupNode } from '../src/core/scene';
import {
  filterHiddenEdgesFromIndex,
  hiddenSceneItemCount,
  hideNodeGeometry,
  unhideAllScene,
  visibleMeshForNode,
} from '../src/core/visibility';
import { HideTool } from '../src/tools/hide';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function topFaceId(model: Model): number {
  for (const face of model.faces.values()) {
    if (model.faceNormal(face).dot(V(0, 0, 1)) > 0.99) return face.id;
  }
  throw new Error('top face not found');
}

function findEdge(
  model: Model,
  match: (p: Vector3, q: Vector3) => boolean,
): [number, number] {
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        if (match(model.position(a), model.position(b))) return [a, b];
      }
    }
  }
  throw new Error('edge not found');
}

describe('hidden geometry helpers', () => {
  it('keeps hidden faces and edges through scene save, load, and clone', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Box');
    group.mesh = makeBox();
    const top = topFaceId(group.mesh);
    const loop = group.mesh.faces.get(top)!.loops[0];
    const key = edgeKey(loop[0], loop[1]);
    hideNodeGeometry(group, [top], [[loop[0], loop[1]]]);
    group.visible = false;

    const restored = Scene.deserialize(scene.serialize());
    const copy = restored.findGroup(group.id)!;
    expect(copy.visible).toBe(false);
    expect([...copy.hiddenFaces]).toEqual([top]);
    expect([...copy.hiddenEdges]).toEqual([key]);

    const cloned = scene.clone().findGroup(group.id)!;
    expect(cloned.hiddenFaces.has(top)).toBe(true);
    expect(cloned.hiddenEdges.has(key)).toBe(true);
  });

  it('leaves hidden faces, hidden loose edges, and hidden-only vertices out of the visible mesh', () => {
    const scene = new Scene();
    const node = scene.root;
    node.mesh = makeBox();
    const top = topFaceId(node.mesh);
    node.hiddenFaces.add(top);
    const visible = visibleMeshForNode(node);
    expect(visible.model.faces.size).toBe(5);
    expect(visible.model.faces.has(top)).toBe(false);
    const index = new ModelIndex(visible.model);
    expect(index.faces.has(top)).toBe(false);
    expect(index.tris.every((tri) => tri.faceId !== top)).toBe(true);

    // A standalone hidden face leaves no face or vertex behind.
    const lone = new Scene();
    const a = lone.root.mesh.addVertex(V(0, 0, 0));
    const b = lone.root.mesh.addVertex(V(12, 0, 0));
    const c = lone.root.mesh.addVertex(V(12, 12, 0));
    const faceId = lone.root.mesh.addFace([[a, b, c]]);
    lone.root.hiddenFaces.add(faceId);
    const loneVisible = visibleMeshForNode(lone.root);
    expect(loneVisible.model.faces.size).toBe(0);
    expect(loneVisible.model.vertices.size).toBe(0);

    // A hidden loose edge is removed from the model and a hidden face edge from the index.
    const loose = new Scene();
    const p = loose.root.mesh.addVertex(V(0, 0, 0));
    const q = loose.root.mesh.addVertex(V(12, 0, 0));
    addLooseEdge(loose.root.mesh, p, q);
    loose.root.hiddenEdges.add(edgeKey(p, q));
    const looseVisible = visibleMeshForNode(loose.root);
    expect(looseVisible.model.looseEdges).toHaveLength(0);

    const box = new Scene();
    box.root.mesh = makeBox();
    const loop = box.root.mesh.faces.get(topFaceId(box.root.mesh))!.loops[0];
    const key = edgeKey(loop[0], loop[1]);
    box.root.hiddenEdges.add(key);
    const filtered = visibleMeshForNode(box.root);
    const boxIndex = new ModelIndex(filtered.model);
    filterHiddenEdgesFromIndex(boxIndex, filtered.hiddenEdgeKeys);
    expect(boxIndex.edges.has(key)).toBe(false);
    expect(boxIndex.faces.get(topFaceId(box.root.mesh))).toBeDefined();
  });

  it('counts and clears hidden items across groups in one pass', () => {
    const scene = new Scene();
    const hiddenGroup = scene.addGroup(scene.root, 'Hidden');
    hiddenGroup.mesh = makeBox(12, 12, 12);
    hiddenGroup.visible = false;
    const active = scene.addGroup(scene.root, 'Active');
    active.mesh = makeBox();
    const top = topFaceId(active.mesh);
    const loop = active.mesh.faces.get(top)!.loops[0];
    hideNodeGeometry(active, [top], [[loop[0], loop[1]]]);
    expect(hiddenSceneItemCount(scene)).toBe(3);

    unhideAllScene(scene);
    expect(hiddenSceneItemCount(scene)).toBe(0);
    expect(hiddenGroup.visible).toBe(true);
    expect(active.hiddenFaces.size).toBe(0);
    expect(active.hiddenEdges.size).toBe(0);
  });
});

function makeMockApp() {
  const scene = new Scene();
  const node = scene.root;
  node.mesh = makeBox();
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const ray = new Ray();
  const state = {
    index: new ModelIndex(node.mesh),
    selection: emptySelection() as SelectionView,
    hoverFace: null as number | null,
    hoverEdge: null as [number, number] | null,
    hoverGroup: null as GroupNode | null,
    childGroup: null as GroupNode | null,
    hideCalls: [] as Array<{ faces: number[]; edges: [number, number][] }>,
    selectionHidden: 0,
    visibleCalls: [] as Array<{ id: number; visible: boolean }>,
    previews: [] as Array<number | null>,
  };
  const refresh = (): void => {
    const visible = visibleMeshForNode(node);
    state.index = new ModelIndex(visible.model);
    filterHiddenEdgesFromIndex(state.index, visible.hiddenEdgeKeys);
  };
  const app = {
    get scene() {
      return scene;
    },
    get model() {
      return node.mesh;
    },
    get index() {
      return state.index;
    },
    get selection() {
      return state.selection;
    },
    mouse: { x: 0, y: 0 },
    ray,
    localCamera: camera,
    get vp() {
      return vp;
    },
    view: {
      camera,
      setHoverFace(_index: ModelIndex, id: number | null) {
        state.hoverFace = id;
      },
      setHoverEdge(_index: ModelIndex, edge: [number, number] | null) {
        state.hoverEdge = edge;
      },
    },
    pickChildGroup() {
      return state.childGroup;
    },
    previewGroupBox(group: GroupNode | null) {
      state.hoverGroup = group;
      state.previews.push(group ? group.id : null);
    },
    hasHideSelection() {
      return state.selection.faces.length > 0 || state.selection.edges.length > 0;
    },
    hideSelection() {
      state.selectionHidden++;
      return true;
    },
    hideActiveGeometry(faces: readonly number[], edges: readonly [number, number][]) {
      state.hideCalls.push({ faces: [...faces], edges: edges.map(([a, b]) => [a, b]) });
      hideNodeGeometry(node, faces, edges);
      refresh();
      return true;
    },
    setGroupVisible(id: number, visible: boolean) {
      state.visibleCalls.push({ id, visible });
    },
  };
  const setCursor = (world: Vector3): void => {
    const p = projectToScreen(world, camera, vp);
    app.mouse.x = p.x;
    app.mouse.y = p.y;
    rayFromClient(p.x, p.y, camera, vp, ray);
  };
  return { app: app as unknown as App, state, setCursor };
}

describe('HideTool', () => {
  it('hides the clicked face and then the clicked edge', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new HideTool();
    tool.activate(app);
    const top = topFaceId(app.model);

    setCursor(V(12, 18, 48));
    tool.onMove(app);
    expect(state.hoverFace).toBe(top);
    tool.onPointerDown(app);
    expect(state.hideCalls).toHaveLength(1);
    expect(state.hideCalls[0].faces).toEqual([top]);
    expect(state.index.faces.has(top)).toBe(false);
    expect(raycastFaces(state.index, app.ray)?.faceId).not.toBe(top);

    // Top edge of the front face at y = 0.
    const edge = findEdge(
      app.model,
      (p, q) =>
        Math.abs(p.y) < 1e-6 &&
        Math.abs(q.y) < 1e-6 &&
        Math.abs(p.z - 48) < 1e-6 &&
        Math.abs(q.z - 48) < 1e-6,
    );
    const mid = app.model
      .position(edge[0])
      .add(app.model.position(edge[1]))
      .multiplyScalar(0.5);
    setCursor(mid);
    tool.onMove(app);
    tool.onPointerDown(app);
    expect(state.hideCalls).toHaveLength(2);
    expect(state.hideCalls[1].edges).toHaveLength(1);
    const key = edgeKey(state.hideCalls[1].edges[0][0], state.hideCalls[1].edges[0][1]);
    expect(state.index.edges.has(key)).toBe(false);
  });

  it('hides the current selection when it activates', () => {
    const { app, state } = makeMockApp();
    const top = topFaceId(app.model);
    state.selection = { faces: [top], edges: [] };
    const tool = new HideTool();
    tool.activate(app);
    expect(state.selectionHidden).toBe(1);
  });

  it('hides a group under the cursor and shows a hover box', () => {
    const { app, state, setCursor } = makeMockApp();
    const group = app.scene.addGroup(app.scene.root, 'Box');
    group.mesh = makeBox();
    group.localTransform.makeTranslation(50, 0, 0);
    state.childGroup = group;
    const tool = new HideTool();
    tool.activate(app);

    setCursor(V(12, 18, 48));
    tool.onMove(app);
    expect(state.hoverGroup?.id).toBe(group.id);

    tool.onPointerDown(app);
    expect(state.visibleCalls).toEqual([{ id: group.id, visible: false }]);
    expect(state.hideCalls).toHaveLength(0);
  });
});
