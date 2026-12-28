import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import type { Pt } from '../src/core/arrange2d';
import { inferSnap, rayFromClient, type SnapResult, type Viewport } from '../src/core/infer';
import { ModelIndex, pointOnFace } from '../src/core/indexing';
import { Model } from '../src/core/model';
import {
  offsetClosedLoop2D,
  offsetOpenChain2D,
  prepareOffset,
} from '../src/core/offset';
import { eraseGeometry } from '../src/core/erase';
import { addBox, addLooseEdge, drawSegmentsOnFace, vertexNearOrAdd } from '../src/core/ops';
import { OffsetTool } from '../src/tools/offset';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

// A spear head outline: curved sides with short segments and three sharp corners.
// The plain vertex miter offset folds over near the tip and lower corners.
const SPEAR_HEAD: Pt[] = [
  { x: 0, y: 0 },
  { x: 3.0709, y: 0 },
  { x: 15.4761, y: 0 },
  { x: 18.547, y: 0 },
  { x: 18.3913, y: 0.0579 },
  { x: 17.786, y: 0.3313 },
  { x: 17.2141, y: 0.6689 },
  { x: 16.6823, y: 1.0666 },
  { x: 16.1969, y: 1.5199 },
  { x: 15.7636, y: 2.0232 },
  { x: 15.4761, y: 2.43 },
  { x: 15.0116, y: 2.8634 },
  { x: 13.3078, y: 4.7462 },
  { x: 11.8732, y: 6.8413 },
  { x: 10.7341, y: 9.1107 },
  { x: 9.9111, y: 11.5128 },
  { x: 9.4193, y: 14.004 },
  { x: 9.2735, y: 15.9035 },
  { x: 9.2293, y: 15.2721 },
  { x: 8.8548, y: 12.7699 },
  { x: 8.1696, y: 10.3345 },
  { x: 7.1843, y: 8.0041 },
  { x: 5.9146, y: 5.8158 },
  { x: 4.3806, y: 3.8039 },
  { x: 3.0709, y: 2.43 },
  { x: 2.9769, y: 2.2934 },
  { x: 2.5663, y: 1.7728 },
  { x: 2.104, y: 1.2975 },
  { x: 1.5949, y: 0.8727 },
  { x: 1.0445, y: 0.503 },
  { x: 0.4587, y: 0.1923 },
  { x: 0.1546, y: 0.0601 },
];

function makeBox(w = 48, d = 48, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

function faceIdByNormal(model: Model, normal: Vector3): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(normal) > 0.99) return f.id;
  }
  throw new Error('face not found');
}

function topFaceId(model: Model): number {
  return faceIdByNormal(model, V(0, 0, 1));
}

function topEdgeSelection(model: Model): [number, number][] {
  const face = model.faces.get(topFaceId(model))!;
  const loop = face.loops[0];
  const edges: [number, number][] = [];
  for (let i = 0; i < loop.length; i++) edges.push([loop[i], loop[(i + 1) % loop.length]]);
  return edges;
}

function hasVertex(model: Model, x: number, y: number, z: number): boolean {
  return [...model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4);
}

function manifoldOK(model: Model): boolean {
  if (model.looseEdges.length > 0) return false;
  return new ModelIndex(model).edgeList.every((e) => e.faces.length === 2);
}

function topAreas(model: Model): number[] {
  return [...new ModelIndex(model).faces.values()]
    .filter((fi) => fi.normal.z > 0.99)
    .map((fi) => fi.area)
    .sort((a, b) => a - b);
}

function addPlanarFace(model: Model, loops: Vector3[][]): void {
  model.addFace(loops.map((loop) => loop.map((p) => vertexNearOrAdd(model, p))));
}

function totalArea(model: Model): number {
  return topAreas(model).reduce((sum, area) => sum + area, 0);
}

function makeMockApp(model: Model = makeBox(), gridSnap = false) {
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
    selection: emptySelection() as SelectionView,
    ghost: null as ModelIndex | null,
    lastTip: null as string | null,
    lastFlash: null as string | null,
    lastSnap: null as SnapResult | null,
    hoverFaceId: null as number | null,
  };
  const app = {
    selectedGroupId: null as number | null,
    get selectedGroup() {
      return null;
    },
    localCamera: camera,
    resolveCurrentPivot() {
      return null;
    },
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
      state.selection = {
        faces: [...selection.faces],
        edges: selection.edges.map(([a, b]) => [a, b]),
      };
    },
    mouse: { x: 0, y: 0 },
    gridSnap,
    gridStep: 12,
    ray,
    view: {
      camera,
      setGhost(ghost: ModelIndex | null) {
        state.ghost = ghost;
      },
      setHoverFace(_index: ModelIndex, id: number | null) {
        state.hoverFaceId = id;
      },
    },
    get vp() {
      return vp;
    },
    snap(): SnapResult | null {
      return inferSnap(state.model, state.index, camera, vp, app.mouse.x, app.mouse.y);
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
  return { app: app as unknown as App, state, setCursor, selectFace };
}

function rect(x0: number, y0: number, x1: number, y1: number): Pt[] {
  return [
    { x: x0, y: y0 },
    { x: x1, y: y0 },
    { x: x1, y: y1 },
    { x: x0, y: y1 },
  ];
}

describe('offset geometry', () => {
  it('offsets a closed loop inward and outward and rejects a collapse', () => {
    const square = rect(0, 0, 24, 24);
    const inset = offsetClosedLoop2D(square, 4)!;
    expect(inset).toEqual([
      { x: 4, y: 4 },
      { x: 20, y: 4 },
      { x: 20, y: 20 },
      { x: 4, y: 20 },
    ]);
    const outset = offsetClosedLoop2D(square, -4)!;
    expect(outset).toEqual([
      { x: -4, y: -4 },
      { x: 28, y: -4 },
      { x: 28, y: 28 },
      { x: -4, y: 28 },
    ]);
    expect(offsetClosedLoop2D(square, 12)).toBeNull();
    expect(offsetClosedLoop2D(square, 0)).toBeNull();
  });

  it('offsets a clockwise loop in the same direction', () => {
    const square = rect(0, 0, 24, 24).reverse();
    const inset = offsetClosedLoop2D(square, 4)!;
    expect(inset).toHaveLength(4);
    for (const p of inset) {
      expect(p.x).toBeGreaterThanOrEqual(4 - 1e-6);
      expect(p.x).toBeLessThanOrEqual(20 + 1e-6);
      expect(p.y).toBeGreaterThanOrEqual(4 - 1e-6);
      expect(p.y).toBeLessThanOrEqual(20 + 1e-6);
    }
  });

  it('offsets an acute curved spear head inward without a self-intersection', () => {
    const inset = offsetClosedLoop2D(SPEAR_HEAD, 0.5)!;
    expect(inset).not.toBeNull();
    expect(inset.length).toBeGreaterThan(3);
    const origArea = Math.abs(SPEAR_HEAD.reduce((s, p, i) => {
      const q = SPEAR_HEAD[(i + 1) % SPEAR_HEAD.length];
      return s + p.x * q.y - q.x * p.y;
    }, 0) / 2);
    const newArea = Math.abs(inset.reduce((s, p, i) => {
      const q = inset[(i + 1) % inset.length];
      return s + p.x * q.y - q.x * p.y;
    }, 0) / 2);
    expect(newArea).toBeLessThan(origArea);
    expect(newArea).toBeGreaterThan(0);
    const distToEdge = (p: Pt): number => {
      let best = Infinity;
      for (let i = 0; i < SPEAR_HEAD.length; i++) {
        const a = SPEAR_HEAD[i];
        const b = SPEAR_HEAD[(i + 1) % SPEAR_HEAD.length];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const len2 = dx * dx + dy * dy;
        const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2));
        best = Math.min(best, Math.hypot(p.x - (a.x + dx * t), p.y - (a.y + dy * t)));
      }
      return best;
    };
    for (const p of inset) {
      expect(distToEdge(p)).toBeGreaterThan(0.45);
      expect(distToEdge(p)).toBeLessThan(0.56);
    }
  });

  it('offsets an open L-shaped chain with a mitered corner', () => {
    const chain: Pt[] = [
      { x: 0, y: 0 },
      { x: 24, y: 0 },
      { x: 24, y: 24 },
    ];
    const left = offsetOpenChain2D(chain, 4)!;
    expect(left[0].x).toBeCloseTo(0, 6);
    expect(left[0].y).toBeCloseTo(4, 6);
    expect(left[1].x).toBeCloseTo(20, 6);
    expect(left[1].y).toBeCloseTo(4, 6);
    expect(left[2].x).toBeCloseTo(20, 6);
    expect(left[2].y).toBeCloseTo(24, 6);
    const right = offsetOpenChain2D(chain, -4)!;
    expect(right[1].x).toBeCloseTo(28, 6);
    expect(right[1].y).toBeCloseTo(-4, 6);
  });
});

describe('offset targets', () => {
  it('offsets a face inward by splitting it into an inner face and a ring', () => {
    const m = makeBox();
    const id = topFaceId(m);
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [id], edges: [] });
    expect('target' in prep).toBe(true);
    if (!('target' in prep)) return;
    expect(prep.target.apply(m, 4)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
    const areas = topAreas(m);
    expect(areas[0]).toBeCloseTo(48 * 48 - 40 * 40, 4);
    expect(areas[1]).toBeCloseTo(40 * 40, 4);
    expect(hasVertex(m, 4, 4, 48)).toBe(true);
    expect(hasVertex(m, 44, 44, 48)).toBe(true);
  });

  it('insets a planar spear head face inward', () => {
    const m = new Model();
    addPlanarFace(m, [SPEAR_HEAD.map((p) => V(p.x, p.y, 0))]);
    m.prune();
    const faceId = [...m.faces.keys()][0];
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [faceId], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, 0.5)).toBe(true);
    expect(m.faces.size).toBe(2);
    expect(m.looseEdges).toHaveLength(0);
  });

  it('offsets a face outward by adding a ring without moving the box corners', () => {
    const m = makeBox();
    const id = topFaceId(m);
    const before = [...m.vertices.values()].map((v) => ({ id: v.id, x: v.x, y: v.y, z: v.z }));
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [id], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, -4)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    for (const v of before) {
      expect(m.vertices.get(v.id)).toEqual(v);
    }
    const index = new ModelIndex(m);
    expect(index.faces.get(id)!.area).toBeCloseTo(48 * 48, 4);
    const ring = [...index.faces.values()].find((fi) => fi.face.id !== id && fi.normal.z > 0.99)!;
    expect(ring.area).toBeCloseTo(56 * 56 - 48 * 48, 4);
    expect(hasVertex(m, -4, -4, 48)).toBe(true);
    expect(hasVertex(m, 52, 52, 48)).toBe(true);
  });

  it('trims a coplanar neighbour around an outward ring and splits the part outside the wall', () => {
    const m = new Model();
    addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 120, 12, 120);
    m.prune();
    const front = [...m.faces.values()].find((f) => m.faceNormal(f).y < -0.99)!;
    // A doorway face (40 wide, 60 high) touching the bottom edge of the wall.
    drawSegmentsOnFace(m, front.id, [
      [V(40, 0, 0), V(80, 0, 0)],
      [V(80, 0, 0), V(80, 0, 60)],
      [V(80, 0, 60), V(40, 0, 60)],
      [V(40, 0, 60), V(40, 0, 0)],
    ]);
    const before = new ModelIndex(m);
    const doorway = [...before.faces.values()].find(
      (fi) => fi.normal.y < -0.99 && Math.abs(fi.area - 2400) < 1e-3,
    )!;
    expect(doorway).toBeTruthy();
    const prep = prepareOffset(m, before, { faces: [doorway.face.id], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, -7)).toBe(true);
    m.prune();

    const index = new ModelIndex(m);
    const frontFaces = [...index.faces.values()].filter((fi) => fi.normal.y < -0.99);
    // Doorway (2400) + wall remnant (10782) + ring on the wall (1218) + strip below (378).
    const areas = frontFaces.map((fi) => fi.area).sort((a, b) => a - b);
    expect(areas).toHaveLength(4);
    expect(areas[0]).toBeCloseTo(378, 3);
    expect(areas[1]).toBeCloseTo(1218, 3);
    expect(areas[2]).toBeCloseTo(2400, 3);
    expect(areas[3]).toBeCloseTo(10782, 3);
    expect(index.faces.get(doorway.face.id)!.area).toBeCloseTo(2400, 4);

    // The part of the ring below the wall is its own face and can be erased.
    const strip = frontFaces.find((fi) => fi.area < 400)!;
    const stripZ = strip.face.loops[0].map((id) => m.position(id).z);
    expect(Math.min(...stripZ)).toBeCloseTo(-7, 4);
    expect(Math.max(...stripZ)).toBeCloseTo(0, 4);
    expect(hasVertex(m, 33, 0, 0)).toBe(true);
    expect(hasVertex(m, 87, 0, 0)).toBe(true);
    const bottom = [...index.faces.values()].find((fi) => fi.normal.z < -0.99)!;
    expect(
      bottom.face.loops[0].some(
        (id) =>
          Math.abs(m.position(id).x - 33) < 1e-3 &&
          Math.abs(m.position(id).y) < 1e-3 &&
          Math.abs(m.position(id).z) < 1e-3,
      ),
    ).toBe(true);

    const faceCount = m.faces.size;
    eraseGeometry(m, { faces: [strip.face.id], edges: [] });
    m.prune();
    expect(m.faces.size).toBe(faceCount - 1);
    expect(m.faces.has(strip.face.id)).toBe(false);
    expect(m.faces.has(doorway.face.id)).toBe(true);
  });

  it('keeps a hole open when an outward ring overlaps a coplanar neighbour of a holed face', () => {
    const m = new Model();
    addPlanarFace(m, [
      [V(0, 0, 0), V(40, 0, 0), V(40, 40, 0), V(0, 40, 0)],
      [V(10, 10, 0), V(10, 30, 0), V(30, 30, 0), V(30, 10, 0)],
    ]);
    addPlanarFace(m, [[V(-10, 0, 0), V(0, 0, 0), V(0, 40, 0), V(-10, 40, 0)]]);
    m.prune();
    const target = [...m.faces.values()].find((f) => f.loops.length > 1)!;
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [target.id], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, -5)).toBe(true);
    m.prune();

    // Target 1200 + ring 900 + the neighbour part left of the ring 200.
    expect(totalArea(m)).toBeCloseTo(2300, 3);
    // The hole stays open: no face covers its centre.
    const centre = V(20, 20, 0);
    const covering = [...new ModelIndex(m).faces.values()].filter(
      (fi) => fi.normal.z > 0.99 && pointOnFace(fi, centre),
    );
    expect(covering).toHaveLength(0);
  });

  it('trims a coplanar neighbour that crosses the target edge around an outward ring', () => {
    const m = new Model();
    addPlanarFace(m, [
      [V(0, 0, 0), V(40, 0, 0), V(40, 40, 0), V(0, 40, 0)],
      [V(10, 10, 0), V(10, 30, 0), V(30, 30, 0), V(30, 10, 0)],
    ]);
    addPlanarFace(m, [[V(-10, 0, 0), V(5, 0, 0), V(5, 40, 0), V(-10, 40, 0)]]);
    m.prune();
    const target = [...m.faces.values()].find((f) => f.loops.length > 1)!;
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [target.id], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, -5)).toBe(true);
    m.prune();

    // Target 1200 + ring 900 + the neighbour part outside the ring 200.
    expect(totalArea(m)).toBeCloseTo(2300, 3);
  });

  it('trims a coplanar neighbour that fully contains an outward ring', () => {
    const m = new Model();
    addPlanarFace(m, [[V(0, 0, 0), V(100, 0, 0), V(100, 100, 0), V(0, 100, 0)]]);
    addPlanarFace(m, [[V(40, 40, 0), V(60, 40, 0), V(60, 60, 0), V(40, 60, 0)]]);
    m.prune();
    const target = [...m.faces.values()].find(
      (f) =>
        Math.abs(new ModelIndex(m).faces.get(f.id)!.area - 20 * 20) < 1e-3,
    )!;
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [target.id], edges: [] });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, -5)).toBe(true);
    m.prune();

    // Target 400 + ring 500 + the rest of the neighbour 9100.
    expect(totalArea(m)).toBeCloseTo(10000, 3);
    expect(topAreas(m)).toHaveLength(3);
  });

  it('treats the selected outer face edges like the face outline', () => {
    const m = makeBox();
    const prep = prepareOffset(m, new ModelIndex(m), {
      faces: [],
      edges: topEdgeSelection(m),
    });
    expect('target' in prep).toBe(true);
    if (!('target' in prep)) return;
    expect(prep.target.apply(m, 4)).toBe(true);
    expect(m.faces.size).toBe(7);
    const areas = topAreas(m);
    expect(areas[0]).toBeCloseTo(48 * 48 - 40 * 40, 4);
    expect(areas[1]).toBeCloseTo(40 * 40, 4);
  });

  it('offsets an open loose edge chain and adds end connectors', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, b, c);
    m.prune();
    const prep = prepareOffset(m, new ModelIndex(m), {
      faces: [],
      edges: [
        [a, b],
        [b, c],
      ],
    });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.signedDistanceAt(V(12, 6, 0))).toBeCloseTo(6, 4);
    expect(prep.target.signedDistanceAt(V(12, -6, 0))).toBeCloseTo(-6, 4);
    expect(prep.target.apply(m, 4)).toBe(true);
    expect(m.faces.size).toBe(0);
    expect(m.looseEdges).toHaveLength(6);
    expect(hasVertex(m, 0, 4, 0)).toBe(true);
    expect(hasVertex(m, 20, 4, 0)).toBe(true);
    expect(hasVertex(m, 20, 24, 0)).toBe(true);
  });

  it('offsets a closed loop of loose edges', () => {
    const m = new Model();
    const ids = [V(0, 0, 0), V(24, 0, 0), V(24, 16, 0), V(0, 16, 0)].map((p) => m.addVertex(p));
    const edges: [number, number][] = [];
    for (let i = 0; i < 4; i++) {
      const a = ids[i];
      const b = ids[(i + 1) % 4];
      addLooseEdge(m, a, b);
      edges.push([a, b]);
    }
    m.prune();
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [], edges });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.signedDistanceAt(V(12, 8, 0))).toBeCloseTo(8, 4);
    expect(prep.target.signedDistanceAt(V(-6, 8, 0))).toBeCloseTo(-6, 4);
    expect(prep.target.apply(m, 4)).toBe(true);
    expect(m.faces.size).toBe(0);
    expect(m.looseEdges).toHaveLength(8);
    expect(hasVertex(m, 4, 4, 0)).toBe(true);
    expect(hasVertex(m, 20, 4, 0)).toBe(true);
    expect(hasVertex(m, 20, 12, 0)).toBe(true);
    expect(hasVertex(m, 4, 12, 0)).toBe(true);
  });

  it('offsets an open edge chain lying on a face and splits the face', () => {
    const m = makeBox(24, 36, 48);
    const top = topFaceId(m);
    const face = m.faces.get(top)!;
    const loop = face.loops[0];
    // Find two connected top boundary edges.
    const edges: [number, number][] = [
      [loop[0], loop[1]],
      [loop[1], loop[2]],
    ];
    const prep = prepareOffset(m, new ModelIndex(m), { faces: [], edges });
    if (!('target' in prep)) throw new Error('target missing');
    expect(prep.target.apply(m, 4)).toBe(true);
    expect(m.faces.size).toBe(7);
    expect(m.looseEdges).toHaveLength(0);
    expect(manifoldOK(m)).toBe(true);
  });

  it('rejects single, disconnected, and non-coplanar edges', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    const d = m.addVertex(V(24, 24, 12));
    const e = m.addVertex(V(48, 0, 0));
    const f = m.addVertex(V(72, 0, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, b, c);
    addLooseEdge(m, c, d);
    addLooseEdge(m, e, f);
    m.prune();
    const idx = new ModelIndex(m);
    expect('error' in prepareOffset(m, idx, { faces: [], edges: [] })).toBe(true);
    expect('error' in prepareOffset(m, idx, { faces: [], edges: [[a, b]] })).toBe(true);
    expect(
      'error' in prepareOffset(m, idx, { faces: [], edges: [[a, b], [e, f]] }),
    ).toBe(true);
    expect(
      'error' in prepareOffset(m, idx, { faces: [], edges: [[a, b], [b, c], [c, d]] }),
    ).toBe(true);
  });
});

describe('Offset tool', () => {
  it('previews from the cursor and commits an inward offset on a click', () => {
    const { app, state, setCursor, selectFace } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    selectFace(topFaceId(state.model));

    setCursor(V(10, 10, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('10"');

    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    expect(state.model.faces.size).toBe(7);
    const areas = topAreas(state.model);
    expect(areas[0]).toBeCloseTo(28 * 28, 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - 28 * 28, 4);
  });

  it('offsets outward when the cursor is outside the face', () => {
    const { app, state, setCursor, selectFace } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    selectFace(topFaceId(state.model));

    setCursor(V(60, 24, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('1\'');
    tool.onPointerDown(app);
    tool.onPointerUp(app);

    expect(state.model.faces.size).toBe(7);
    expect(new ModelIndex(state.model).faces.get(topFaceId(state.model))!.area).toBeCloseTo(48 * 48, 4);
    const ring = topAreas(state.model).find((a) => Math.abs(a - (72 * 72 - 48 * 48)) < 1e-3);
    expect(ring).toBeCloseTo(72 * 72 - 48 * 48, 4);
    expect(hasVertex(state.model, -12, -12, 48)).toBe(true);
    expect(hasVertex(state.model, 60, 60, 48)).toBe(true);
    expect(hasVertex(state.model, 0, 0, 48)).toBe(true);
    expect(hasVertex(state.model, 48, 48, 48)).toBe(true);
  });

  it('accepts typed distances and flips direction with a negative value', () => {
    {
      const { app, state, setCursor, selectFace } = makeMockApp();
      const tool = new OffsetTool();
      tool.activate();
      selectFace(topFaceId(state.model));
      setCursor(V(10, 10, 48));
      tool.onInput(app, 'x');
      expect(state.ghost).toBeNull();
      tool.onInput(app, '4');
      expect(state.ghost).not.toBeNull();
      expect(state.lastTip).toBe('4"');
      expect(tool.onSubmit(app, '4')).toBe(false);
      const areas = topAreas(state.model);
      expect(areas[0]).toBeCloseTo(48 * 48 - 40 * 40, 4);
      expect(areas[1]).toBeCloseTo(40 * 40, 4);
    }
    {
      const { app, state, setCursor, selectFace } = makeMockApp();
      const tool = new OffsetTool();
      tool.activate();
      selectFace(topFaceId(state.model));
      setCursor(V(10, 10, 48));
      expect(tool.onSubmit(app, '-4')).toBe(false);
      expect(state.model.faces.size).toBe(7);
      expect(new ModelIndex(state.model).faces.get(topFaceId(state.model))!.area).toBeCloseTo(
        48 * 48,
        4,
      );
      expect(topAreas(state.model)[0]).toBeCloseTo(56 * 56 - 48 * 48, 4);
      expect(hasVertex(state.model, -4, -4, 48)).toBe(true);
      expect(hasVertex(state.model, 52, 52, 48)).toBe(true);
    }
  });

  it('snaps the cursor offset distance to grid steps when Snap Grid is on', () => {
    const { app, state, setCursor, selectFace } = makeMockApp(makeBox(), true);
    const tool = new OffsetTool();
    tool.activate();
    selectFace(topFaceId(state.model));

    setCursor(V(10, 24, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe("1'");
    tool.onPointerDown(app);
    tool.onPointerUp(app);

    const areas = topAreas(state.model);
    expect(areas[0]).toBeCloseTo(24 * 24, 4);
    expect(areas[1]).toBeCloseTo(48 * 48 - 24 * 24, 4);
    expect(hasVertex(state.model, 12, 12, 48)).toBe(true);
    expect(hasVertex(state.model, 36, 36, 48)).toBe(true);
  });

  it('keeps typed distances exact with Snap Grid on, even when the cursor snaps to zero', () => {
    const { app, state, setCursor, selectFace } = makeMockApp(makeBox(), true);
    const tool = new OffsetTool();
    tool.activate();
    selectFace(topFaceId(state.model));

    setCursor(V(3, 24, 48));
    tool.onMove(app);
    expect(state.ghost).toBeNull();
    tool.onInput(app, '-5');
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('5"');
    expect(tool.onSubmit(app, '-5')).toBe(false);
    expect(topAreas(state.model)[0]).toBeCloseTo(58 * 58 - 48 * 48, 4);
    expect(hasVertex(state.model, -5, -5, 48)).toBe(true);
    expect(hasVertex(state.model, 53, 53, 48)).toBe(true);
  });

  it('offsets selected loose edges with a typed distance', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, b, c);
    m.prune();
    const { app, state, setCursor } = makeMockApp(m);
    state.selection = {
      faces: [],
      edges: [
        [a, b],
        [b, c],
      ],
    };
    const tool = new OffsetTool();
    tool.activate();
    setCursor(V(12, 6, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('6"');
    expect(tool.onSubmit(app, '4')).toBe(false);
    expect(state.model.looseEdges).toHaveLength(6);
    expect(hasVertex(state.model, 0, 4, 0)).toBe(true);
    expect(hasVertex(state.model, 20, 4, 0)).toBe(true);
    expect(hasVertex(state.model, 20, 24, 0)).toBe(true);
  });

  it('highlights a hovered face and offsets it with two clicks without selecting it', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    const top = topFaceId(state.model);

    setCursor(V(10, 10, 48));
    tool.onMove(app);
    expect(state.hoverFaceId).toBe(top);
    expect(state.selection.faces).toHaveLength(0);
    expect(state.selection.edges).toHaveLength(0);
    expect(state.ghost).toBeNull();

    // First click starts the offset and does not commit it.
    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.hoverFaceId).toBeNull();
    expect(state.model.faces.size).toBe(6);
    expect(state.ghost).toBeNull();

    setCursor(V(6, 6, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('6"');

    // Second click finishes it.
    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(7);
    expect(state.ghost).toBeNull();
    const areas = topAreas(state.model);
    expect(areas[0]).toBeCloseTo(48 * 48 - 36 * 36, 4);
    expect(areas[1]).toBeCloseTo(36 * 36, 4);
  });

  it('offsets preselected loose edges with a preview and a click', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 24, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, b, c);
    m.prune();
    const { app, state, setCursor } = makeMockApp(m);
    state.selection = {
      faces: [],
      edges: [
        [a, b],
        [b, c],
      ],
    };
    const tool = new OffsetTool();
    tool.activate();
    setCursor(V(12, 6, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('6"');
    expect(state.hoverFaceId).toBeNull();
    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    expect(state.model.looseEdges).toHaveLength(6);
    expect(hasVertex(state.model, 0, 6, 0)).toBe(true);
    expect(hasVertex(state.model, 18, 6, 0)).toBe(true);
  });

  it('clears the hover highlight and active session on Escape', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.hoverFaceId).not.toBeNull();
    tool.onCancel(app);
    expect(state.hoverFaceId).toBeNull();

    tool.onMove(app);
    expect(state.hoverFaceId).not.toBeNull();
    tool.onPointerDown(app);
    setCursor(V(10, 10, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    const before = state.model.serialize();
    tool.onCancel(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    expect(state.hoverFaceId).toBeNull();
    expect(state.model.serialize()).toBe(before);

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.hoverFaceId).not.toBeNull();
  });

  it('starts a hover offset on an outside point and commits when clicking again', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    setCursor(V(24, 24, 48));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(60, 24, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('1\'');
    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(7);
    expect(hasVertex(state.model, -12, -12, 48)).toBe(true);
    expect(hasVertex(state.model, 60, 60, 48)).toBe(true);
    expect(hasVertex(state.model, 0, 0, 48)).toBe(true);
  });

  it('accepts a typed distance after clicking a hovered face', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    setCursor(V(24, 24, 48));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(10, 10, 48));
    tool.onInput(app, '4');
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe('4"');
    expect(tool.onSubmit(app, '4')).toBe(false);
    const areas = topAreas(state.model);
    expect(areas[0]).toBeCloseTo(48 * 48 - 40 * 40, 4);
    expect(areas[1]).toBeCloseTo(40 * 40, 4);
  });

  it('clears the hover highlight off the face and ignores a click on empty ground', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.hoverFaceId).not.toBeNull();
    setCursor(V(120, 120, 0));
    tool.onMove(app);
    expect(state.hoverFaceId).toBeNull();
    const before = state.model.serialize();
    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.model.serialize()).toBe(before);
    expect(state.ghost).toBeNull();
  });

  it('explains why a selection cannot be offset', () => {
    const { app, state, selectFace } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    const before = state.model.serialize();
    expect(tool.onSubmit(app, '4')).toBe(false);
    expect(state.lastFlash).toContain('Hover over a face');
    expect(state.model.serialize()).toBe(before);
    selectFace(topFaceId(state.model));
    expect(tool.onSubmit(app, '0')).toBe(false);
    expect(state.lastFlash).toContain('Enter a distance');
  });

  it('cancels a preview without changing the model', () => {
    const { app, state, setCursor, selectFace } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    selectFace(topFaceId(state.model));
    setCursor(V(10, 10, 48));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    const before = state.model.serialize();
    tool.onCancel(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    expect(state.model.serialize()).toBe(before);
  });

  it('does not treat a selected group as an offset selection', () => {
    const { app, state, setCursor } = makeMockApp();
    const tool = new OffsetTool();
    tool.activate();
    app.selectedGroupId = 7;
    state.selection = { faces: [], edges: [] };

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.hoverFaceId).not.toBeNull();
    expect(state.ghost).toBeNull();

    const before = state.model.serialize();
    expect(tool.onSubmit(app, '4')).toBe(false);
    expect(state.lastFlash).toContain('Hover over a face');
    expect(state.model.serialize()).toBe(before);
  });
});

