import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { flipFace, isBackFacing, orientClosedSolidsOutward, visibleBackFaceIds } from '../src/core/flip';
import { projectToScreen, rayFromClient, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { FlipTool } from '../src/tools/flip';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

/** Outer 48-inch box with a 24-inch cavity centered inside it. */
function makeHollowBox(): { model: Model; outer: number[]; inner: number[] } {
  const m = new Model();
  const outer = addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 48, 48, 48);
  const inner = addBox(m, V(12, 12, 12), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
  for (const id of inner) flipFace(m, id);
  m.prune();
  return { model: m, outer, inner };
}

function faceAtZ(model: Model, ids: number[], z: number): number {
  for (const id of ids) {
    const face = model.faces.get(id)!;
    if (face.loops[0].every((v) => Math.abs(model.position(v).z - z) < 1e-6)) return id;
  }
  throw new Error(`face at z=${z} not found`);
}

function faceIdByNormal(model: Model, normal: Vector3): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(normal) > 0.99) return f.id;
  }
  throw new Error('face not found');
}

function makeCamera(position = V(130, -170, 130), target = V(0, 0, 0)): PerspectiveCamera {
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.copy(position);
  camera.lookAt(target);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  return camera;
}

describe('flip faces', () => {
  it('reverses the outer loop and holes and flips the normal', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    const d = m.addVertex(V(0, 24, 0));
    const h0 = m.addVertex(V(6, 6, 0));
    const h1 = m.addVertex(V(6, 12, 0));
    const h2 = m.addVertex(V(12, 12, 0));
    const h3 = m.addVertex(V(12, 6, 0));
    const id = m.addFace([[a, b, c, d], [h0, h3, h2, h1]], true, 0.4);
    const before = m.faceNormal(m.faces.get(id)!);

    expect(flipFace(m, id)).toBe(true);
    const face = m.faces.get(id)!;
    expect(face.loops[0]).toEqual([d, c, b, a]);
    expect(face.loops[1]).toEqual([h1, h2, h3, h0]);
    expect(face.smooth).toBe(true);
    expect(face.smoothness).toBeCloseTo(0.4, 6);
    expect(m.faceNormal(face).dot(before)).toBeCloseTo(-1, 6);
    expect(flipFace(m, 999)).toBe(false);
  });

  it('orients an inside-out box outward, including hidden faces', () => {
    const box = makeBox();
    const top = faceIdByNormal(box, V(0, 0, 1));
    const bottom = faceIdByNormal(box, V(0, 0, -1));
    const front = faceIdByNormal(box, V(0, -1, 0));
    const back = faceIdByNormal(box, V(0, 1, 0));
    const left = faceIdByNormal(box, V(-1, 0, 0));
    const right = faceIdByNormal(box, V(1, 0, 0));
    for (const id of [...box.faces.keys()]) flipFace(box, id);
    expect(box.faceNormal(box.faces.get(top)!).z).toBeCloseTo(-1, 6);

    expect(orientClosedSolidsOutward(box)).toBe(6);

    expect(box.faceNormal(box.faces.get(top)!).z).toBeCloseTo(1, 6);
    expect(box.faceNormal(box.faces.get(bottom)!).z).toBeCloseTo(-1, 6);
    expect(box.faceNormal(box.faces.get(front)!).y).toBeCloseTo(-1, 6);
    expect(box.faceNormal(box.faces.get(back)!).y).toBeCloseTo(1, 6);
    expect(box.faceNormal(box.faces.get(left)!).x).toBeCloseTo(-1, 6);
    expect(box.faceNormal(box.faces.get(right)!).x).toBeCloseTo(1, 6);
    let volume = 0;
    for (const tri of new ModelIndex(box).tris) {
      volume += tri.a.dot(tri.b.clone().cross(tri.c)) / 6;
    }
    expect(volume).toBeCloseTo(24 * 36 * 48, 4);

    // A single flipped face on an otherwise outward box is repaired too.
    flipFace(box, top);
    expect(orientClosedSolidsOutward(box)).toBe(1);
    expect(box.faceNormal(box.faces.get(top)!).z).toBeCloseTo(1, 6);
  });

  it('keeps a hollow solid inner faces pointing into the cavity', () => {
    const { model, outer, inner } = makeHollowBox();
    const outerTop = faceAtZ(model, outer, 48);
    const innerTop = faceAtZ(model, inner, 36);
    const innerBottom = faceAtZ(model, inner, 12);

    expect(model.faceNormal(model.faces.get(outerTop)!).z).toBeCloseTo(1, 6);
    expect(model.faceNormal(model.faces.get(innerTop)!).z).toBeCloseTo(-1, 6);
    expect(model.faceNormal(model.faces.get(innerBottom)!).z).toBeCloseTo(1, 6);
    const before = model.serialize();
    expect(orientClosedSolidsOutward(model)).toBe(0);
    expect(model.serialize()).toBe(before);

    // One flipped inner face is repaired without touching the outer shell.
    flipFace(model, innerTop);
    expect(orientClosedSolidsOutward(model)).toBe(1);
    expect(model.faceNormal(model.faces.get(innerTop)!).z).toBeCloseTo(-1, 6);
    expect(model.faceNormal(model.faces.get(outerTop)!).z).toBeCloseTo(1, 6);

    // If the inner shell is reversed, repair it without turning the outer shell.
    for (const id of inner) flipFace(model, id);
    expect(model.faceNormal(model.faces.get(innerTop)!).z).toBeCloseTo(1, 6);
    expect(orientClosedSolidsOutward(model)).toBe(6);
    expect(model.faceNormal(model.faces.get(outerTop)!).z).toBeCloseTo(1, 6);
    expect(model.faceNormal(model.faces.get(innerTop)!).z).toBeCloseTo(-1, 6);
    expect(model.faceNormal(model.faces.get(innerBottom)!).z).toBeCloseTo(1, 6);

    // A completely inside-out hollow solid is repaired in one step too.
    for (const id of [...model.faces.keys()]) flipFace(model, id);
    expect(orientClosedSolidsOutward(model)).toBe(12);
    expect(model.faceNormal(model.faces.get(outerTop)!).z).toBeCloseTo(1, 6);
    expect(model.faceNormal(model.faces.get(innerTop)!).z).toBeCloseTo(-1, 6);
    expect(model.faceNormal(model.faces.get(innerBottom)!).z).toBeCloseTo(1, 6);
  });

  it('repairs a hidden flipped face on a closed box in one step', () => {
    const box = makeBox();
    const camera = makeCamera();
    // From the default camera the left (-X) face is hidden behind the box.
    const hidden = faceIdByNormal(box, V(-1, 0, 0));
    flipFace(box, hidden);
    expect(visibleBackFaceIds(new ModelIndex(box), camera)).toEqual([]);

    expect(orientClosedSolidsOutward(box)).toBe(1);
    expect(box.faceNormal(box.faces.get(hidden)!).x).toBeCloseTo(-1, 6);
  });

  it('leaves open surfaces alone when orienting closed solids', () => {
    const single = new Model();
    const a = single.addVertex(V(0, 0, 0));
    const b = single.addVertex(V(10, 0, 0));
    const c = single.addVertex(V(10, 10, 0));
    const d = single.addVertex(V(0, 10, 0));
    const id = single.addFace([[a, b, c, d]]);
    single.prune();
    flipFace(single, id);
    expect(orientClosedSolidsOutward(single)).toBe(0);
    expect(single.faceNormal(single.faces.get(id)!).z).toBeCloseTo(-1, 6);
  });

  it('finds a visible back face and ignores hidden back faces', () => {
    const single = new Model();
    const a = single.addVertex(V(0, 0, 0));
    const b = single.addVertex(V(10, 0, 0));
    const c = single.addVertex(V(10, 10, 0));
    const d = single.addVertex(V(0, 10, 0));
    const faceId = single.addFace([[a, b, c, d]]);
    single.prune();
    const above = makeCamera(V(5, 5, 100), V(5, 5, 0));
    above.up.set(0, 1, 0);
    above.lookAt(5, 5, 0);
    above.updateMatrixWorld();

    expect(isBackFacing(new ModelIndex(single), faceId, above)).toBe(false);
    expect(visibleBackFaceIds(new ModelIndex(single), above)).toEqual([]);
    flipFace(single, faceId);
    expect(isBackFacing(new ModelIndex(single), faceId, above)).toBe(true);
    expect(visibleBackFaceIds(new ModelIndex(single), above)).toEqual([faceId]);

    const box = makeBox();
    const camera = makeCamera();
    expect(visibleBackFaceIds(new ModelIndex(box), camera)).toEqual([]);
    const front = faceIdByNormal(box, V(0, -1, 0));
    const back = faceIdByNormal(box, V(0, 1, 0));
    flipFace(box, front);
    expect(visibleBackFaceIds(new ModelIndex(box), camera)).toEqual([front]);
    // The far face is back-facing after the flip, but the box hides it.
    flipFace(box, back);
    expect(visibleBackFaceIds(new ModelIndex(box), camera)).toEqual([front]);
    flipFace(box, front);
    expect(visibleBackFaceIds(new ModelIndex(box), camera)).toEqual([]);
    // The hidden face stays flipped because it was never visible.
    expect(box.faceNormal(box.faces.get(back)!).dot(V(0, 1, 0))).toBeCloseTo(-1, 6);
  });
});

function makeMockApp() {
  const model = makeBox();
  const camera = makeCamera();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const ray = new Ray();
  const state = {
    model,
    index: new ModelIndex(model),
    selection: emptySelection() as SelectionView,
    hoverFaceId: null as number | null,
    commits: [] as string[],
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
    mouse: { x: 0, y: 0 },
    ray,
    get vp() {
      return vp;
    },
    view: {
      camera,
      setHoverFace(_index: ModelIndex, id: number | null) {
        state.hoverFaceId = id;
      },
      setHoverEdge() {},
    },
    commit(label: string, fn: (m: Model) => void): boolean {
      state.commits.push(label);
      const before = state.model.serialize();
      const next = state.model.clone();
      fn(next);
      next.prune();
      if (next.serialize() === before) return false;
      state.model = next;
      state.index = new ModelIndex(next);
      state.selection = emptySelection();
      return true;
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

describe('Flip tool', () => {
  it('flips the clicked face and updates the hover', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new FlipTool();
    const top = faceIdByNormal(state.model, V(0, 0, 1));

    setCursor(V(12, 18, 48));
    tool.onMove(app);
    expect(state.hoverFaceId).toBe(top);
    tool.onPointerDown(app);

    expect(state.commits).toEqual(['Flip Face']);
    expect(state.model.faceNormal(state.model.faces.get(top)!)).toEqual(V(0, 0, -1));
    expect(state.hoverFaceId).toBe(top);
  });

  it('does nothing when clicking empty space', () => {
    const { app, state } = makeMockApp();
    const tool = new FlipTool();
    app.mouse.x = 5;
    app.mouse.y = 5;
    rayFromClient(5, 5, app.view.camera, app.vp, app.ray);
    tool.onPointerDown(app);
    expect(state.commits).toEqual([]);
    expect(state.model.faces.size).toBe(6);
  });
});
