import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { addArcEdges } from '../src/core/arc';
import { followMe } from '../src/core/follow';
import { rayFromClient, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { edgeKey, faceUsesEdge, Model } from '../src/core/model';
import { addBox, addCircleFace, addLooseEdge, drawLineOnFace } from '../src/core/ops';
import { FollowTool } from '../src/tools/follow';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function vertexFor(model: Model, p: Vector3): number {
  const existing = model.findVertexNear(p, 1e-4);
  return existing !== null ? existing : model.addVertex(p);
}

function addFace(model: Model, pts: Vector3[]): number {
  const ids = pts.map((p) => vertexFor(model, p));
  return model.addFace([ids]);
}

function addPath(model: Model, pts: Vector3[], closed: boolean): [number, number][] {
  const ids = pts.map((p) => vertexFor(model, p));
  const edges: [number, number][] = [];
  for (let i = 0; i + 1 < ids.length; i++) {
    model.addLooseEdge(ids[i], ids[i + 1]);
    edges.push([ids[i], ids[i + 1]]);
  }
  if (closed && ids.length > 1) {
    model.addLooseEdge(ids[ids.length - 1], ids[0]);
    edges.push([ids[ids.length - 1], ids[0]]);
  }
  model.prune();
  return edges;
}

function hasVertex(model: Model, x: number, y: number, z: number): boolean {
  return [...model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4);
}

function faceEdgesAreManifold(model: Model): boolean {
  const counts = new Map<string, number>();
  for (const f of model.faces.values()) {
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        const key = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }
  return counts.size > 0 && [...counts.values()].every((n) => n === 2);
}

function signedVolume(model: Model): number {
  let volume = 0;
  const cross = new Vector3();
  for (const tri of new ModelIndex(model).tris) {
    cross.crossVectors(tri.b, tri.c);
    volume += tri.a.dot(cross) / 6;
  }
  return volume;
}

function hasCap(model: Model, normal: Vector3): boolean {
  return [...model.faces.values()].some((f) => model.faceNormal(f).dot(normal) > 0.999);
}

/** Rounded U path: two vertical lines, one top line, two corner arcs, and a circle profile. */
function roundedPathModel(arcSegments = 8, circleSegments = 12, removeCorners = true) {
  const m = new Model();
  const P = 48;
  const H = 48;
  const R = 12;
  addCircleFace(m, V(P, 0, 0), V(1, 0, 0), V(0, 1, 0), 3, V(0, 0, -1), circleSegments, 0);
  const profileId = [...m.faces.keys()][0];
  const bottomRight = m.addVertex(V(P, 0, 0));
  const topRight = m.addVertex(V(P, 0, H));
  const topLeft = m.addVertex(V(0, 0, H));
  const bottomLeft = m.addVertex(V(0, 0, 0));
  addLooseEdge(m, bottomRight, topRight);
  addLooseEdge(m, topRight, topLeft);
  addLooseEdge(m, topLeft, bottomLeft);
  m.prune();

  expect(addArcEdges(m, V(P, 0, H - R), V(P - R, 0, H), 3.5, V(0, 1, 0), V(0, 0, -1), arcSegments)).toBe(true);
  expect(addArcEdges(m, V(R, 0, H), V(0, 0, H - R), 3.5, V(0, 1, 0), V(0, 0, -1), arcSegments)).toBe(true);
  m.prune();

  // Delete the straight corner pieces; the arcs must stay attached to the lines.
  const cornerIds = [...m.vertices.values()]
    .filter((v) => Math.abs(v.z - H) < 1e-4 && (Math.abs(v.x - P) < 1e-4 || Math.abs(v.x) < 1e-4))
    .map((v) => v.id);
  expect(cornerIds).toHaveLength(2);
  const targets = new Map<string, [number, number]>();
  for (const face of m.faces.values()) {
    if (face.id === profileId) continue;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        if (cornerIds.includes(a) || cornerIds.includes(b)) targets.set(edgeKey(a, b), [a, b]);
      }
    }
  }
  expect(targets.size).toBe(4);
  if (removeCorners) {
    // Delete the corner faces; the arcs and the other lines they owned stay as loose edges.
    const cornerFaces = [...m.faces.values()].filter(
      (face) =>
        face.id !== profileId && [...targets.values()].some(([a, b]) => faceUsesEdge(face, a, b)),
    );
    const edgeCount = new Map<string, number>();
    const keep = new Map<string, [number, number]>();
    for (const face of cornerFaces) {
      for (const loop of face.loops) {
        for (let i = 0; i < loop.length; i++) {
          const a = loop[i];
          const b = loop[(i + 1) % loop.length];
          if (a === b) continue;
          const key = edgeKey(a, b);
          edgeCount.set(key, (edgeCount.get(key) ?? 0) + 1);
          keep.set(key, [a, b]);
        }
      }
    }
    const loose: [number, number][] = [];
    for (const [key, edge] of keep) {
      if (!targets.has(key) && edgeCount.get(key) === 1) loose.push(edge);
    }
    for (const face of cornerFaces) m.removeFace(face.id);
    for (const [a, b] of loose) m.addLooseEdge(a, b);
    m.prune();
  }
  const cleanEdges = removeCorners
    ? m.looseEdges.map(([a, b]) => [a, b] as [number, number])
    : new ModelIndex(m)
        .edgeList.filter(
          (e) => !cornerIds.includes(e.a) && !cornerIds.includes(e.b) && !e.faces.includes(profileId),
        )
        .map((e) => [e.a, e.b] as [number, number]);
  return {
    m,
    profileId,
    circleSegments,
    arcSegments,
    cleanEdges,
  };
}

describe('Follow Me geometry', () => {
  it('sweeps a rectangular profile along an open L path with mitered corners', () => {
    const m = new Model();
    const profileId = addFace(m, [V(0, 0, 0), V(0, 12, 0), V(0, 12, 12), V(0, 0, 12)]);
    const edges = addPath(m, [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0)], false);

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.size).toBe(8);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(m.looseEdges).toHaveLength(2);

    // Corner miter ring lies on the bisector plane x + y = 24.
    expect(hasVertex(m, 12, 12, 0)).toBe(true);
    expect(hasVertex(m, 12, 12, 12)).toBe(true);
    expect(hasVertex(m, 24, 24, 12)).toBe(true);
    expect(hasCap(m, V(-1, 0, 0))).toBe(true);
    expect(hasCap(m, V(0, 1, 0))).toBe(true);
    // The profile sits on one side of the path, so the inner side of the turn
    // travels a shorter distance than the outer side.
    expect(signedVolume(m)).toBeCloseTo(12 * 12 * (24 + 24 - 12), 4);
  });

  it('sweeps around a closed rectangular path with no caps', () => {
    const m = new Model();
    const profileId = addFace(m, [
      V(0, -12, 0),
      V(0, 0, 0),
      V(0, 0, 12),
      V(0, -12, 12),
    ]);
    const edges = addPath(
      m,
      [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)],
      true,
    );

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.size).toBe(10);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(m.looseEdges).toHaveLength(4);

    // Miter corners extend to the square frame corners.
    expect(hasVertex(m, -12, -12, 0)).toBe(true);
    expect(hasVertex(m, 36, -12, 0)).toBe(true);
    expect(hasVertex(m, 36, 36, 0)).toBe(true);
    expect(hasVertex(m, -12, 36, 0)).toBe(true);
    expect(hasVertex(m, -12, -12, 12)).toBe(true);
    expect(hasVertex(m, 36, 36, 12)).toBe(true);
    // Frame outer size 48 x 48 minus the 24 x 24 inner opening, 12 high.
    expect(signedVolume(m)).toBeCloseTo((48 * 48 - 24 * 24) * 12, 4);
  });

  it('keeps the profile orientation through a 3-D path without twisting', () => {
    const m = new Model();
    const profileId = addFace(m, [V(0, 0, 0), V(0, 8, 0), V(0, 8, 6), V(0, 0, 6)]);
    const edges = addPath(
      m,
      [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(24, 24, 24)],
      false,
    );

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(m.faces.size).toBe(10);
    expect(hasCap(m, V(-1, 0, 0))).toBe(true);
    expect(hasCap(m, V(0, 0, 1))).toBe(true);
    expect(signedVolume(m)).toBeCloseTo(2784, 4);

    // Parallel transport turns the initial y/z axes into -x/-y at the end.
    expect(hasVertex(m, 24, 24, 24)).toBe(true);
    expect(hasVertex(m, 24, 18, 24)).toBe(true);
    expect(hasVertex(m, 16, 24, 24)).toBe(true);
    expect(hasVertex(m, 16, 18, 24)).toBe(true);
  });

  it('projects an oblique profile and merges coplanar straight-run faces', () => {
    const m = new Model();
    const profileId = addFace(m, [
      V(0, 0, 0),
      V(8, -8, 0),
      V(8, -8, 12),
      V(0, 0, 12),
    ]);
    const edges = addPath(m, [V(0, 0, 0), V(24, 0, 0), V(48, 0, 0)], false);

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    // Two collinear segments merge into one face per profile side.
    expect(m.faces.size).toBe(6);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(signedVolume(m)).toBeCloseTo(8 * 12 * 48, 4);
  });

  it('sweeps along a single straight edge', () => {
    const m = new Model();
    const profileId = addFace(m, [V(0, 0, 0), V(0, 12, 0), V(0, 12, 6), V(0, 0, 6)]);
    const edges = addPath(m, [V(0, 0, 0), V(24, 0, 0)], false);
    expect(followMe(m, profileId, edges)).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.size).toBe(6);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(signedVolume(m)).toBeCloseTo(12 * 6 * 24, 4);
  });

  it('sweeps a radial vertical profile around a circle to make a cylinder', () => {
    const m = new Model();
    const N = 12;
    const R = 12;
    const H = 12;
    addCircleFace(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), R, V(0, 0, -1), N, 0);
    const circle = [...m.faces.values()][0];
    const loop = circle.loops[0];
    const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
    const profileId = addFace(m, [V(0, 0, 0), V(R, 0, 0), V(R, 0, H), V(0, 0, H)]);

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.has(circle.id)).toBe(false);
    expect(m.faces.size).toBe(N + 2);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(hasCap(m, V(0, 0, 1))).toBe(true);
    expect(hasCap(m, V(0, 0, -1))).toBe(true);
    const area = 0.5 * N * R * R * Math.sin((2 * Math.PI) / N);
    expect(signedVolume(m)).toBeCloseTo(area * H, 3);
  });

  it('sweeps a bottle-like radial profile around a circle into a clean closed solid', () => {
    const m = new Model();
    const N = 24;
    const R = 12;
    addCircleFace(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), R, V(0, 0, -1), N, 0);
    const circle = [...m.faces.values()][0];
    const loop = circle.loops[0];
    const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
    // Bottle silhouette in the radial plane y = 0: base, body, shoulder, neck, lip.
    const profileId = addFace(m, [
      V(0, 0, 0),
      V(12, 0, 0),
      V(12, 0, 2),
      V(10, 0, 4),
      V(10, 0, 14),
      V(4, 0, 20),
      V(4, 0, 24),
      V(5, 0, 24),
      V(5, 0, 26),
      V(4, 0, 26),
      V(0, 0, 26),
    ]);

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.has(circle.id)).toBe(false);
    // Six profile edges sweep around the circle. The flat bottom, the lip
    // underside, and the merged lip top plus top cap make three more faces.
    expect(m.faces.size).toBe(6 * N + 3);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(m.looseEdges).toHaveLength(0);
    expect(hasCap(m, V(0, 0, 1))).toBe(true);
    expect(hasCap(m, V(0, 0, -1))).toBe(true);

    const index = new ModelIndex(m);
    for (const fi of index.faces.values()) expect(fi.area).toBeGreaterThan(1e-6);
    const pts = [...m.vertices.keys()].map((id) => m.position(id));
    expect(Math.max(...pts.map((p) => p.z))).toBeCloseTo(26, 6);
    expect(Math.min(...pts.map((p) => p.z))).toBeCloseTo(0, 6);
    expect(Math.max(...pts.map((p) => Math.hypot(p.x, p.y)))).toBeCloseTo(12, 6);

    // Volume of the polygonal solid of revolution: (N/2) sin(2*pi/N) * integral r(z)^2 dz.
    const radialIntegral =
      144 * 2 +
      (2 / 3) * (144 + 120 + 100) +
      100 * 10 +
      (6 / 3) * (100 + 40 + 16) +
      16 * 4 +
      25 * 2;
    const expected = (N / 2) * Math.sin((2 * Math.PI) / N) * radialIntegral;
    expect(signedVolume(m)).toBeCloseTo(expected, 2);
  });

  it('keeps a slightly non-coplanar radial profile edge as a clean closed solid', () => {
    const m = new Model();
    const N = 48;
    const R = 12;
    addCircleFace(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), R, V(0, 0, -1), N, 0);
    const circle = [...m.faces.values()][0];
    const loop = circle.loops[0];
    const edges = loop.map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
    // The top edge is off horizontal by a few millionths of an inch, like real clicks.
    const profileId = addFace(m, [
      V(0, 0, 0),
      V(12, 0, 0),
      V(12, 0, 2),
      V(9, 0, 4),
      V(9, 0, 15),
      V(3, 0, 19),
      V(3, 0, 24),
      V(6, 0, 24),
      V(6, 0, 26.0000035),
      V(0, 0, 26),
    ]);

    const result = followMe(m, profileId, edges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.has(circle.id)).toBe(false);
    expect(faceEdgesAreManifold(m)).toBe(true);
    expect(m.looseEdges).toHaveLength(0);
    const index = new ModelIndex(m);
    for (const fi of index.faces.values()) expect(fi.area).toBeGreaterThan(1e-6);
  });

  it('sweeps a rounded line-and-arc path after the corner lines are removed', () => {
    const { m, profileId, circleSegments, arcSegments, cleanEdges } = roundedPathModel();
    expect(m.faces.size).toBe(1);
    expect(m.faces.has(profileId)).toBe(true);
    expect(cleanEdges).toHaveLength(3 + arcSegments * 2);

    const result = followMe(m, profileId, cleanEdges);
    expect(result).toEqual({ ok: true });
    expect(m.faces.has(profileId)).toBe(false);
    expect(m.faces.size).toBe(cleanEdges.length * circleSegments + 2);
    expect(faceEdgesAreManifold(m)).toBe(true);
  });

  it('rejects missing paths, branches, and removed profile faces', () => {
    const m = new Model();
    const profileId = addFace(m, [V(0, 0, 0), V(0, 12, 0), V(0, 12, 12), V(0, 0, 12)]);
    const single = addPath(m, [V(0, 0, 0), V(24, 0, 0)], false);
    expect(followMe(m, profileId, [])).toEqual({
      ok: false,
      error: 'Select connected edges first.',
    });

    const a = vertexFor(m, V(0, 0, 0));
    const b = vertexFor(m, V(24, 0, 0));
    const c = vertexFor(m, V(24, 24, 0));
    const d = vertexFor(m, V(0, 24, 0));
    addLooseEdge(m, a, b);
    addLooseEdge(m, a, c);
    addLooseEdge(m, a, d);
    m.prune();
    const branch: [number, number][] = [
      [a, b],
      [a, c],
      [a, d],
    ];
    const branchResult = followMe(m, profileId, branch);
    expect(branchResult.ok).toBe(false);
    if (!branchResult.ok) expect(branchResult.error).toMatch(/branches/);

    expect(followMe(m, 9999, single)).toEqual({ ok: false, error: 'Click a profile face.' });
  });
});

describe('Follow Me tool', () => {
  function wrapMockApp(
    model: Model,
    selection: SelectionView,
    cameraPos = V(130, -170, 130),
    lookAt = V(0, 0, 0),
  ) {
    const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
    camera.up.set(0, 0, 1);
    camera.position.copy(cameraPos);
    camera.lookAt(lookAt);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
    const ray = new Ray();
    const state = {
      model,
      index: new ModelIndex(model),
      selection,
      hoverFaceId: null as number | null,
      ghost: null as ModelIndex | null,
      lastFlash: null as string | null,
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
      localCamera: camera,
      view: {
        camera,
        setHoverFace(_index: ModelIndex, id: number | null) {
          state.hoverFaceId = id;
        },
        setHoverEdge() {},
        setGhost(index: ModelIndex | null) {
          state.ghost = index;
        },
      },
      setSelection(sel: SelectionView) {
        state.selection = sel;
      },
      get vp() {
        return vp;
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
    return { app: app as unknown as App, state, camera, setCursor };
  }

  function makeMockApp(longPath = false, closedLoop = false) {
    const model = new Model();
    const profileId = closedLoop
      ? addFace(model, [V(0, -12, 0), V(0, 0, 0), V(0, 0, 12), V(0, -12, 12)])
      : addFace(model, [V(0, 0, 0), V(0, 12, 0), V(0, 12, 12), V(0, 0, 12)]);
    const edges = closedLoop
      ? addPath(model, [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)], true)
      : addPath(model, [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0)], false);
    if (longPath) {
      addLooseEdge(model, vertexFor(model, V(24, 24, 0)), vertexFor(model, V(0, 24, 0)));
      model.prune();
    }
    return { ...wrapMockApp(model, { faces: [], edges }), profileId, edges };
  }

  it('hovers and sweeps the clicked profile face in one commit', () => {
    const { app, state, profileId, setCursor } = makeMockApp();
    const tool = new FollowTool();
    tool.activate(app);

    // Point at the profile face from the camera side.
    setCursor(V(0, 6, 6));
    tool.onMove(app);
    expect(state.hoverFaceId).toBe(profileId);

    tool.onPointerDown(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(8);
    expect(state.selection.edges).toHaveLength(0);
    expect(state.hoverFaceId).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('previews and sweeps a path traced after the profile face is selected', () => {
    const { app, state, profileId, setCursor } = makeMockApp();
    state.selection = { faces: [profileId], edges: [] };
    const tool = new FollowTool();
    tool.activate(app);

    // Trace the first path edge, then the second across the corner.
    setCursor(V(12, 0, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.hoverFaceId).toBeNull();
    setCursor(V(24, 12, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(8);

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(1);
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(8);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('drags along part of a path, previews it, and commits on release', () => {
    const { app, state, profileId, setCursor } = makeMockApp(true);
    state.selection = { faces: [profileId], edges: [] };
    const tool = new FollowTool();
    tool.activate(app);

    setCursor(V(12, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    // A profile edge and a non-adjacent edge do not join the drag chain.
    setCursor(V(0, 6, 0));
    tool.onMove(app);
    expect(state.model.faces.size).toBe(1);
    setCursor(V(12, 24, 0));
    tool.onMove(app);
    expect(state.model.faces.size).toBe(1);

    setCursor(V(24, 12, 0));
    tool.onMove(app);
    // The drag covers the first two edges, not the third edge.
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(8);
    expect(state.model.faces.size).toBe(1);

    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(8);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('drags around a closed loop, previews the closed sweep, and commits on release', () => {
    const { app, state, profileId, setCursor } = makeMockApp(false, true);
    state.selection = { faces: [profileId], edges: [] };
    const tool = new FollowTool();
    tool.activate(app);

    setCursor(V(12, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Dragging two edges previews an open sweep, not the closed loop.
    setCursor(V(24, 12, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(8);
    expect(state.model.faces.size).toBe(1);

    // Continue around the rest of the loop until it closes.
    setCursor(V(12, 24, 0));
    tool.onMove(app);
    setCursor(V(0, 12, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(10);
    expect(state.ghost!.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(1);

    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(10);
    expect(state.model.looseEdges).toHaveLength(4);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('cancels an active drag on blur and Escape without committing', () => {
    for (const cancel of ['blur', 'escape'] as const) {
      const { app, state, profileId, setCursor } = makeMockApp(true);
      state.selection = { faces: [profileId], edges: [] };
      const tool = new FollowTool();
      tool.activate(app);

      setCursor(V(12, 0, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(24, 12, 0));
      tool.onMove(app);
      expect(state.ghost).not.toBeNull();

      if (cancel === 'blur') tool.onBlur(app);
      else tool.onCancel(app);
      expect(state.ghost).toBeNull();
      expect(state.model.faces.size).toBe(1);

      // Releasing after cancel must not commit the old drag.
      tool.onPointerUp(app);
      expect(state.model.faces.size).toBe(1);
      expect(state.model.faces.has(profileId)).toBe(true);
    }
  });

  it('clicks a profile face, then drags along connected edges to sweep', () => {
    const { app, state, profileId, setCursor } = makeMockApp(true);
    state.selection = emptySelection();
    const tool = new FollowTool();
    tool.activate(app);

    setCursor(V(0, 6, 6));
    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.selection.faces).toEqual([profileId]);
    expect(state.model.faces.size).toBe(1);

    setCursor(V(12, 0, 0));
    tool.onPointerDown(app);
    setCursor(V(24, 12, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(8);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('clicks a profile face first, then sweeps along a hovered path edge', () => {
    const { app, state, profileId, setCursor } = makeMockApp();
    state.selection = emptySelection();
    const tool = new FollowTool();
    tool.activate(app);

    setCursor(V(0, 6, 6));
    tool.onMove(app);
    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(1);
    expect(state.selection.faces).toEqual([profileId]);
    expect(state.lastFlash).toBeNull();

    setCursor(V(12, 0, 0));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    setCursor(V(24, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(1);
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(8);
    expect(state.ghost).toBeNull();
  });

  it('traces a path around box corners as the mouse moves and commits on the next click', () => {
    const model = new Model();
    addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
    const right = [...model.faces.values()].find((f) => model.faceNormal(f).x > 0.99)!;
    // Triangle profile in the top-front corner of the right face.
    expect(drawLineOnFace(model, right.id, V(24, 6, 24), V(24, 0, 18)).changed).toBe(true);
    model.prune();
    const profileId = [...new ModelIndex(model).faces.values()].find(
      (fi) => fi.normal.x > 0.99 && Math.abs(fi.area - 18) < 1e-3,
    )!.face.id;
    const { app, state, setCursor } = wrapMockApp(model, emptySelection());
    const tool = new FollowTool();
    tool.activate(app);

    // Click the triangle profile face.
    setCursor(V(24, 2, 22));
    tool.onMove(app);
    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.selection.faces).toEqual([profileId]);
    expect(state.model.faces.has(profileId)).toBe(true);

    // Move along the top edges around three 90-degree corners.
    for (const p of [V(12, 0, 24), V(0, 12, 24), V(12, 24, 24), V(24, 18, 24)]) {
      setCursor(p);
      tool.onMove(app);
      expect(state.ghost).not.toBeNull();
      expect(state.model.faces.has(profileId)).toBe(true);
    }
    const preview = state.ghost!.model.serialize();
    expect(state.ghost!.model.faces.size).toBeGreaterThan(6);

    // Click again to finish.
    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.serialize()).toBe(preview);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('traces a circle path with skipped edges and commits a cylinder', () => {
    const model = new Model();
    const N = 10;
    const R = 12;
    const H = 12;
    addCircleFace(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), R, V(0, 0, -1), N, 0);
    const circle = [...model.faces.values()][0];
    const loop = circle.loops[0];
    const profileId = addFace(model, [V(0, 0, 0), V(R, 0, 0), V(R, 0, H), V(0, 0, H)]);
    const { app, state, setCursor } = wrapMockApp(
      model,
      { faces: [profileId], edges: [] },
      V(0, -10, 300),
    );
    const tool = new FollowTool();
    tool.activate(app);
    const mid = (i: number): Vector3 => {
      const a = model.position(loop[i]);
      const b = model.position(loop[(i + 1) % loop.length]);
      return a.clone().add(b).multiplyScalar(0.5);
    };

    // Move along every other edge; the tool fills the skipped edges.
    for (let i = 0; i < N; i += 2) {
      setCursor(mid(i));
      tool.onMove(app);
      expect(state.ghost).not.toBeNull();
    }
    setCursor(mid(N - 1));
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();

    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(N + 2);
    expect(faceEdgesAreManifold(state.model)).toBe(true);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('keeps the preview visible at every step of a circle trace, including just past half', () => {
    const model = new Model();
    const N = 12;
    const R = 12;
    const H = 12;
    addCircleFace(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), R, V(0, 0, -1), N, 0);
    const circle = [...model.faces.values()][0];
    const loop = circle.loops[0];
    const profileId = addFace(model, [V(0, 0, 0), V(R, 0, 0), V(R, 0, H), V(0, 0, H)]);
    const { app, state, setCursor } = wrapMockApp(
      model,
      { faces: [profileId], edges: [] },
      V(0, -10, 300),
    );
    const tool = new FollowTool();
    tool.activate(app);
    const mid = (i: number): Vector3 => {
      const a = model.position(loop[i]);
      const b = model.position(loop[(i + 1) % loop.length]);
      return a.clone().add(b).multiplyScalar(0.5);
    };

    for (let i = 0; i < N; i++) {
      setCursor(mid(i));
      tool.onMove(app);
      expect(state.ghost).not.toBeNull();
      if (i === N / 2) {
        // N/2 + 1 edges: just past half of the circle.
        expect(state.ghost!.model.faces.size).toBe(12);
      }
    }
    expect(state.ghost!.model.faces.size).toBe(N + 2);

    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(N + 2);
    expect(faceEdgesAreManifold(state.model)).toBe(true);
    expect(state.ghost).toBeNull();
  });

  it('traces a rounded line-and-arc path while skipping edges along the arcs', () => {
    const { m, profileId, circleSegments, arcSegments, cleanEdges } = roundedPathModel();
    const adj = new Map<number, number[]>();
    for (const [a, b] of cleanEdges) {
      adj.set(a, [...(adj.get(a) ?? []), b]);
      adj.set(b, [...(adj.get(b) ?? []), a]);
    }
    const profileEnd = [...adj.entries()].find(
      ([id, nbrs]) => nbrs.length === 1 && m.position(id).distanceTo(V(48, 0, 0)) < 1e-4,
    )?.[0];
    expect(profileEnd).toBeDefined();
    const walked: [number, number][] = [];
    let prev = -1;
    let cur = profileEnd!;
    for (let guard = 0; guard <= cleanEdges.length; guard++) {
      const next = (adj.get(cur) ?? []).find((n) => n !== prev);
      if (next === undefined) break;
      walked.push([cur, next]);
      prev = cur;
      cur = next;
    }
    expect(walked).toHaveLength(cleanEdges.length);

    const { app, state, setCursor } = wrapMockApp(
      m,
      { faces: [profileId], edges: [] },
      V(50, -115, 82),
      V(24, 0, 24),
    );
    const tool = new FollowTool();
    tool.activate(app);
    const indices = new Set<number>([0, walked.length - 1]);
    for (let i = 0; i < walked.length; i += 4) indices.add(i);
    for (const i of [...indices].sort((a, b) => a - b)) {
      const [a, b] = walked[i];
      const mid = m.position(a).add(m.position(b)).multiplyScalar(0.5);
      setCursor(mid);
      tool.onMove(app);
      expect(state.ghost, `preview at edge ${i}`).not.toBeNull();
    }
    expect(state.ghost!.model.faces.size).toBe(cleanEdges.length * circleSegments + 2);
    const preview = state.ghost!.model.serialize();

    tool.onPointerDown(app);
    tool.onPointerUp(app);
    expect(state.model.faces.has(profileId)).toBe(false);
    expect(state.model.faces.size).toBe(cleanEdges.length * circleSegments + 2);
    expect(cleanEdges.length).toBe(3 + arcSegments * 2);
    expect(state.model.serialize()).toBe(preview);
    expect(faceEdgesAreManifold(state.model)).toBe(true);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toBeNull();
  });

  it('skips arc edges even while the corner line pieces are still present', () => {
    const { m, profileId, cleanEdges, circleSegments } = roundedPathModel(8, 12, false);
    expect(m.faces.size).toBe(3);
    const adj = new Map<number, number[]>();
    for (const [a, b] of cleanEdges) {
      adj.set(a, [...(adj.get(a) ?? []), b]);
      adj.set(b, [...(adj.get(b) ?? []), a]);
    }
    const profileEnd = [...adj.entries()].find(
      ([id, nbrs]) => nbrs.length === 1 && m.position(id).distanceTo(V(48, 0, 0)) < 1e-4,
    )?.[0]!;
    const walked: [number, number][] = [];
    let prev = -1;
    let cur = profileEnd;
    for (let guard = 0; guard <= cleanEdges.length; guard++) {
      const next = (adj.get(cur) ?? []).find((n) => n !== prev);
      if (next === undefined) break;
      walked.push([cur, next]);
      prev = cur;
      cur = next;
    }
    expect(walked).toHaveLength(cleanEdges.length);

    const { app, state, setCursor } = wrapMockApp(
      m,
      { faces: [profileId], edges: [] },
      V(50, -115, 82),
      V(24, 0, 24),
    );
    const tool = new FollowTool();
    tool.activate(app);
    const indices = new Set<number>([0, walked.length - 1]);
    for (let i = 0; i < walked.length; i += 4) indices.add(i);
    for (const i of [...indices].sort((a, b) => a - b)) {
      const [a, b] = walked[i];
      const mid = m.position(a).add(m.position(b)).multiplyScalar(0.5);
      setCursor(mid);
      tool.onMove(app);
      expect(state.ghost, `preview at edge ${i}`).not.toBeNull();
    }
    // Two corner faces remain in the preview in addition to the full sweep.
    expect(state.ghost!.model.faces.size).toBe(cleanEdges.length * circleSegments + 4);
  });

  it('flashes when a selected profile has no path edge under the cursor', () => {
    const { app, state, profileId, setCursor } = makeMockApp();
    state.selection = { faces: [profileId], edges: [] };
    const tool = new FollowTool();
    tool.activate(app);
    setCursor(V(0, 6, 6));
    tool.onPointerDown(app);
    expect(state.lastFlash).toMatch(/Hover over a connected line/);
    expect(state.model.faces.size).toBe(1);
  });
});
