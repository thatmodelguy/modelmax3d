import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import { projectToScreen, type Viewport } from '../src/core/infer';
import { ModelIndex, raycastFaces } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox, addLooseEdge, drawSegmentsOnFace } from '../src/core/ops';
import {
  clipPolygonToRect,
  clipSegmentToRect,
  connectedEdgeSelection,
  makeVisibility,
  pickEdge,
  selectInRect,
  type ScreenPoint,
} from '../src/core/selection';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** A 24 x 36 x 48 box at the origin and a camera at the same view as the app. */
function setup() {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
  m.prune();
  const index = new ModelIndex(m);
  const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  return { m, index, camera, vp };
}

function screenOf(p: Vector3, camera: PerspectiveCamera, vp: Viewport): ScreenPoint {
  const s = projectToScreen(p, camera, vp);
  return { x: s.x, y: s.y };
}

function screenBounds(model: Model, camera: PerspectiveCamera, vp: Viewport) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const v of model.vertices.values()) {
    const p = screenOf(V(v.x, v.y, v.z), camera, vp);
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  return { minX, minY, maxX, maxY };
}

function vertexId(model: Model, x: number, y: number, z: number): number {
  for (const v of model.vertices.values()) {
    if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
  }
  throw new Error(`vertex (${x}, ${y}, ${z}) not found`);
}

function edgePair(model: Model, p1: [number, number, number], p2: [number, number, number]): [number, number] {
  const a = vertexId(model, p1[0], p1[1], p1[2]);
  const b = vertexId(model, p2[0], p2[1], p2[2]);
  return a < b ? [a, b] : [b, a];
}

function sortedPairs(edges: [number, number][]): string[] {
  return edges.map(([a, b]) => (a < b ? `${a}-${b}` : `${b}-${a}`)).sort();
}

function faceIdByNormal(model: Model, dir: Vector3): number {
  for (const f of model.faces.values()) {
    if (model.faceNormal(f).dot(dir) > 0.99) return f.id;
  }
  throw new Error('face not found');
}

function rounded(p: ScreenPoint): string {
  return `${p.x.toFixed(3)},${p.y.toFixed(3)}`;
}

describe('rectangle clipping', () => {
  it('clips a polygon that crosses the rectangle', () => {
    const square = [
      { x: -5, y: -5 },
      { x: 15, y: -5 },
      { x: 15, y: 15 },
      { x: -5, y: 15 },
    ];
    const clipped = clipPolygonToRect(square, 0, 0, 10, 10);
    expect(clipped.map(rounded).sort()).toEqual(['0.000,0.000', '0.000,10.000', '10.000,0.000', '10.000,10.000']);
  });

  it('clips a triangle across one rectangle side', () => {
    const tri = [
      { x: -5, y: 0 },
      { x: 5, y: 5 },
      { x: -5, y: 10 },
    ];
    const clipped = clipPolygonToRect(tri, 0, 0, 10, 10);
    expect(clipped.map(rounded).sort()).toEqual(['0.000,2.500', '0.000,7.500', '5.000,5.000']);
    for (const p of clipped) {
      expect(p.x).toBeGreaterThanOrEqual(0 - 1e-9);
      expect(p.x).toBeLessThanOrEqual(10 + 1e-9);
      expect(p.y).toBeGreaterThanOrEqual(0 - 1e-9);
      expect(p.y).toBeLessThanOrEqual(10 + 1e-9);
    }
  });

  it('returns nothing when the polygon is outside the rectangle', () => {
    const poly = [
      { x: 20, y: 20 },
      { x: 30, y: 20 },
      { x: 30, y: 30 },
    ];
    expect(clipPolygonToRect(poly, 0, 0, 10, 10)).toEqual([]);
  });

  it('keeps a rectangle that lies fully inside the polygon', () => {
    const poly = [
      { x: -5, y: -5 },
      { x: 15, y: -5 },
      { x: 15, y: 15 },
      { x: -5, y: 15 },
    ];
    const clipped = clipPolygonToRect(poly, 2, 3, 8, 9);
    expect(clipped.map(rounded).sort()).toEqual(['2.000,3.000', '2.000,9.000', '8.000,3.000', '8.000,9.000']);
  });

  it('clips a segment to the rectangle range', () => {
    const range = clipSegmentToRect({ x: -5, y: 5 }, { x: 15, y: 5 }, 0, 0, 10, 10);
    expect(range).not.toBeNull();
    expect(range!.t0).toBeCloseTo(0.25, 9);
    expect(range!.t1).toBeCloseTo(0.75, 9);

    const inside = clipSegmentToRect({ x: 2, y: 2 }, { x: 8, y: 8 }, 0, 0, 10, 10);
    expect(inside).not.toBeNull();
    expect(inside!.t0).toBeCloseTo(0, 9);
    expect(inside!.t1).toBeCloseTo(1, 9);
  });

  it('returns nothing when the segment misses the rectangle', () => {
    expect(clipSegmentToRect({ x: -5, y: -5 }, { x: -1, y: -1 }, 0, 0, 10, 10)).toBeNull();
    expect(clipSegmentToRect({ x: -5, y: 12 }, { x: 15, y: 12 }, 0, 0, 10, 10)).toBeNull();
  });
});

describe('window and crossing selection', () => {
  it('window selection takes faces and edges fully inside the rectangle', () => {
    const { m, index, camera, vp } = setup();
    const b = screenBounds(m, camera, vp);
    const all = selectInRect(m, index, camera, vp, b.minX - 10, b.minY - 10, b.maxX + 10, b.maxY + 10);
    expect(all.faces).toHaveLength(6);
    expect(all.edges).toHaveLength(12);

    // A window around one corner contains no whole face or edge.
    const corner = screenOf(V(0, 0, 0), camera, vp);
    const tiny = selectInRect(m, index, camera, vp, corner.x - 4, corner.y - 4, corner.x + 4, corner.y + 4);
    expect(tiny.faces).toHaveLength(0);
    expect(tiny.edges).toHaveLength(0);
  });

  it('window selection needs the outer loop inside, not just a hole', () => {
    const { camera, vp } = setup();
    const m = new Model();
    const outer = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)].map((p) => m.addVertex(p));
    const hole = [V(8, 8, 0), V(8, 16, 0), V(16, 16, 0), V(16, 8, 0)].map((p) => m.addVertex(p));
    m.addFace([outer, hole]);
    m.prune();
    const index = new ModelIndex(m);
    const holeScreen = [V(8, 8, 0), V(8, 16, 0), V(16, 16, 0), V(16, 8, 0)].map((p) =>
      screenOf(p, camera, vp),
    );
    const minX = Math.min(...holeScreen.map((p) => p.x));
    const maxX = Math.max(...holeScreen.map((p) => p.x));
    const minY = Math.min(...holeScreen.map((p) => p.y));
    const maxY = Math.max(...holeScreen.map((p) => p.y));
    const sel = selectInRect(m, index, camera, vp, minX - 1, minY - 1, maxX + 1, maxY + 1);
    expect(sel.faces).toHaveLength(0);
  });

  it('crossing selection around a whole box takes all faces and edges', () => {
    const { m, index, camera, vp } = setup();
    const b = screenBounds(m, camera, vp);
    // Right to left: max corner first, min corner last.
    const sel = selectInRect(m, index, camera, vp, b.maxX + 10, b.maxY + 10, b.minX - 10, b.minY - 10);
    expect(sel.faces).toHaveLength(6);
    expect(sel.edges).toHaveLength(12);

    const normals = sel.faces.map((id) => index.faces.get(id)!.normal);
    expect(normals.some((n) => n.dot(V(1, 0, 0)) > 0.99)).toBe(true);
    expect(normals.some((n) => n.dot(V(0, -1, 0)) > 0.99)).toBe(true);
    expect(normals.some((n) => n.dot(V(0, 0, 1)) > 0.99)).toBe(true);
    expect(normals.some((n) => n.dot(V(-1, 0, 0)) > 0.99)).toBe(true);
    expect(normals.some((n) => n.dot(V(0, 1, 0)) > 0.99)).toBe(true);
    expect(normals.some((n) => n.dot(V(0, 0, -1)) > 0.99)).toBe(true);
  });

  it('crossing selection inside one face selects only that face and no edges', () => {
    const { m, index, camera, vp } = setup();
    const front = faceIdByNormal(m, V(0, -1, 0));
    const c = screenOf(V(12, 0, 24), camera, vp);
    const sel = selectInRect(m, index, camera, vp, c.x + 8, c.y + 8, c.x - 8, c.y - 8);
    expect(sel.faces).toEqual([front]);
    expect(sel.edges).toHaveLength(0);
  });

  it('crossing selection over an isolated loose edge selects exactly that edge', () => {
    const m = new Model();
    const a = m.addVertex(V(-24, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    addLooseEdge(m, a, b);
    const index = new ModelIndex(m);
    const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
    camera.up.set(0, 0, 1);
    camera.position.set(130, -170, 130);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
    const c = screenOf(V(0, 0, 0), camera, vp);
    const sel = selectInRect(m, index, camera, vp, c.x + 10, c.y + 10, c.x - 10, c.y - 10);
    expect(sortedPairs(sel.edges)).toEqual(sortedPairs([[a, b]]));
    expect(sel.faces).toHaveLength(0);
  });

  it('crossing selection over a solid edge includes that edge and its visible faces', () => {
    const { m, index, camera, vp } = setup();
    const c = screenOf(V(12, 0, 48), camera, vp);
    const sel = selectInRect(m, index, camera, vp, c.x + 15, c.y + 15, c.x - 15, c.y - 15);
    expect(sortedPairs(sel.edges)).toContain(sortedPairs([edgePair(m, [0, 0, 48], [24, 0, 48])])[0]);
    const top = faceIdByNormal(m, V(0, 0, 1));
    const front = faceIdByNormal(m, V(0, -1, 0));
    expect(sel.faces).toContain(top);
    expect(sel.faces).toContain(front);
    const hidden = edgePair(m, [0, 36, 0], [24, 36, 0]);
    expect(sortedPairs(sel.edges)).not.toContain(sortedPairs([hidden])[0]);
  });

  it('crossing selection over the hidden back bottom edge does not select hidden faces', () => {
    const { m, index, camera, vp } = setup();
    const hidden = edgePair(m, [0, 36, 0], [24, 36, 0]);
    const c = screenOf(V(12, 36, 0), camera, vp);
    const sel = selectInRect(m, index, camera, vp, c.x + 6, c.y + 6, c.x - 6, c.y - 6);
    expect(sortedPairs(sel.edges)).not.toContain(sortedPairs([hidden])[0]);
    for (const id of sel.faces) {
      const n = index.faces.get(id)!.normal;
      expect(n.dot(V(0, 1, 0))).toBeLessThan(0.99);
      expect(n.dot(V(0, 0, -1))).toBeLessThan(0.99);
      expect(n.dot(V(-1, 0, 0))).toBeLessThan(0.99);
    }
  });
});

describe('connected edge selection', () => {
  it('selects the full rim around a gap', () => {
    const { m } = setup();
    const top = faceIdByNormal(m, V(0, 0, 1));
    m.removeFace(top);
    m.prune();
    const index = new ModelIndex(m);
    const rim: [number, number][] = [
      edgePair(m, [0, 0, 48], [24, 0, 48]),
      edgePair(m, [24, 0, 48], [24, 36, 48]),
      edgePair(m, [24, 36, 48], [0, 36, 48]),
      edgePair(m, [0, 36, 48], [0, 0, 48]),
    ];
    expect(sortedPairs(connectedEdgeSelection(index, rim[0]))).toEqual(sortedPairs(rim));
  });

  it('selects the outline of a connected flat face section', () => {
    const m = new Model();
    const v00 = m.addVertex(V(0, 0, 0));
    const v10 = m.addVertex(V(12, 0, 0));
    const v20 = m.addVertex(V(24, 0, 0));
    const v01 = m.addVertex(V(0, 12, 0));
    const v11 = m.addVertex(V(12, 12, 0));
    const v21 = m.addVertex(V(24, 12, 0));
    m.addFace([[v00, v10, v11, v01]]);
    m.addFace([[v10, v20, v21, v11]]);
    m.prune();
    const index = new ModelIndex(m);
    const shared: [number, number] = [Math.min(v10, v11), Math.max(v10, v11)];
    const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
    camera.position.set(12, -20, 100);
    camera.lookAt(12, 6, 0);
    camera.updateMatrixWorld();
    const sel = connectedEdgeSelection(index, shared, camera);
    expect(sel).toHaveLength(6);
    expect(sortedPairs(sel)).not.toContain(sortedPairs([shared])[0]);
  });

  it('uses the face side toward the camera on an edge shared by two faces', () => {
    const { m, index } = setup();
    const topFront = edgePair(m, [0, 0, 48], [24, 0, 48]);
    const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
    camera.position.set(12, 0, 300);
    camera.lookAt(12, 0, 0);
    camera.updateMatrixWorld();
    const topRim = [
      edgePair(m, [0, 0, 48], [24, 0, 48]),
      edgePair(m, [24, 0, 48], [24, 36, 48]),
      edgePair(m, [24, 36, 48], [0, 36, 48]),
      edgePair(m, [0, 36, 48], [0, 0, 48]),
    ];
    expect(sortedPairs(connectedEdgeSelection(index, topFront, camera))).toEqual(sortedPairs(topRim));
  });

  it('follows a loose chain and stops at a branch', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(48, 0, 0));
    const d = m.addVertex(V(72, 0, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, b, c);
    addLooseEdge(m, c, d);
    expect(sortedPairs(connectedEdgeSelection(new ModelIndex(m), [a, b]))).toEqual(
      sortedPairs([[a, b], [b, c], [c, d]]),
    );

    const e = m.addVertex(V(48, 24, 0));
    addLooseEdge(m, c, e);
    expect(sortedPairs(connectedEdgeSelection(new ModelIndex(m), [a, b]))).toEqual(
      sortedPairs([[a, b], [b, c]]),
    );
  });
});

describe('visible-only picking', () => {
  it('picks a visible edge near the cursor', () => {
    const { m, index, camera, vp } = setup();
    const topFront = edgePair(m, [0, 0, 48], [24, 0, 48]);
    const mid = screenOf(V(12, 0, 48), camera, vp);
    expect(sortedPairs([pickEdge(m, index, camera, vp, mid.x, mid.y)!])).toEqual(sortedPairs([topFront]));
    // A few pixels off the edge still picks it.
    expect(sortedPairs([pickEdge(m, index, camera, vp, mid.x + 3, mid.y + 2)!])).toEqual(sortedPairs([topFront]));
  });

  it('does not pick a hidden edge', () => {
    const { m, index, camera, vp } = setup();
    const c = screenOf(V(12, 36, 0), camera, vp);
    expect(pickEdge(m, index, camera, vp, c.x, c.y)).toBeNull();
  });

  it('does not pick an edge from the middle of a face or from empty space', () => {
    const { m, index, camera, vp } = setup();
    const center = screenOf(V(12, 0, 24), camera, vp);
    expect(pickEdge(m, index, camera, vp, center.x, center.y)).toBeNull();
    expect(pickEdge(m, index, camera, vp, 5, 5)).toBeNull();
  });

  it('treats a front face point as visible and a hidden back point as not visible', () => {
    const { index, camera } = setup();
    const visible = makeVisibility(index, camera);
    expect(visible(V(12, 0, 24))).toBe(true);
    expect(visible(V(12, 36, 24))).toBe(false);
  });
});

describe('coplanar overlap picking', () => {
  it('picks the smaller face on top when two coplanar faces overlap', () => {
    // Add the small face first and second: the pick must not depend on face order.
    for (const smallFirst of [true, false]) {
      const m = new Model();
      const addQuad = (x0: number, x1: number): void => {
        const a = m.addVertex(V(x0, 0, 0));
        const b = m.addVertex(V(x1, 0, 0));
        const c = m.addVertex(V(x1, 0, x1));
        const d = m.addVertex(V(x0, 0, x1));
        m.addFace([[a, b, c, d]]);
      };
      if (smallFirst) {
        addQuad(2, 4);
        addQuad(0, 10);
      } else {
        addQuad(0, 10);
        addQuad(2, 4);
      }
      const index = new ModelIndex(m);
      const small = [...index.faces.values()].find((fi) => fi.area < 10)!;
      const big = [...index.faces.values()].find((fi) => fi.area > 10)!;
      const inside = raycastFaces(index, new Ray(V(3, -10, 3), V(0, 1, 0)));
      expect(inside?.faceId).toBe(small.face.id);
      const outside = raycastFaces(index, new Ray(V(8, -10, 8), V(0, 1, 0)));
      expect(outside?.faceId).toBe(big.face.id);
    }
  });

  it('picks a small face that lies on a larger wall face', () => {
    const m = new Model();
    addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 100, 100, 100);
    m.prune();
    const wall = [...m.faces.values()].find((f) => m.faceNormal(f).y < -0.99)!;
    drawSegmentsOnFace(m, wall.id, [
      [V(10, 0, 10), V(30, 0, 10)],
      [V(30, 0, 10), V(30, 0, 30)],
      [V(30, 0, 30), V(10, 0, 30)],
      [V(10, 0, 30), V(10, 0, 10)],
    ]);
    const index = new ModelIndex(m);
    const small = [...index.faces.values()].find((fi) => fi.normal.y < -0.99 && fi.area < 1000)!;
    const big = [...index.faces.values()].find((fi) => fi.normal.y < -0.99 && fi.area > 9000)!;
    expect(raycastFaces(index, new Ray(V(20, -50, 20), V(0, 1, 0)))?.faceId).toBe(small.face.id);
    expect(raycastFaces(index, new Ray(V(80, -50, 80), V(0, 1, 0)))?.faceId).toBe(big.face.id);
  });
});
