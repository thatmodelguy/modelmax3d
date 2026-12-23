import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { bevelEdges, type BevelOptions } from '../src/core/bevel';
import { projectToScreen } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { BevelTool } from '../src/tools/bevel';
import { makeToolHarness } from './tool-harness';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
  m.prune();
  return m;
}

function makeBevelHarness(gridSnap = false) {
  const harness = makeToolHarness(makeBox(), { gridSnap });
  const vertexId = (x: number, y: number, z: number): number => {
    for (const v of harness.state.model.vertices.values()) {
      if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
    }
    throw new Error('vertex not found');
  };
  const selectTopFrontEdge = (): [number, number] => {
    const edge: [number, number] = [vertexId(0, 0, 48), vertexId(24, 0, 48)];
    harness.state.selection = { faces: [], edges: [edge] };
    return edge;
  };
  const selectTopFace = (): number => {
    for (const face of harness.state.model.faces.values()) {
      if (harness.state.model.faceNormal(face).z > 0.99) {
        harness.state.selection = { faces: [face.id], edges: [] };
        return face.id;
      }
    }
    throw new Error('top face not found');
  };
  return { ...harness, selectTopFrontEdge, selectTopFace };
}

function dragUnit(tool: BevelTool): number {
  const session = (tool as unknown as { session: { unit: number } | null }).session;
  if (!session) throw new Error('bevel did not start');
  return session.unit;
}

/** Second click: finish the bevel at the current cursor position. */
function finishClick(app: Parameters<BevelTool['onPointerDown']>[0], tool: BevelTool): void {
  tool.onPointerDown(app);
}

describe('BevelTool preview', () => {
  it('stays in sync when angle, round and segments change during a drag', () => {
    const { app, state, selectTopFrontEdge } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const edge = selectTopFrontEdge();

    app.mouse.x = 0;
    app.mouse.y = 0;
    tool.onPointerDown(app);
    app.mouse.x = 4 / dragUnit(tool);
    const dist = app.mouse.x * dragUnit(tool);
    tool.onMove(app);

    const expectPreview = (options: BevelOptions): void => {
      const expected = state.model.clone();
      expect(bevelEdges(expected, [edge], dist, options)).toBe(true);
      expect(state.ghost).not.toBeNull();
      expect(state.ghost!.model.serialize()).toBe(expected.serialize());
      expect(state.lastTip).toBe('4"');
    };

    expectPreview({ angle: 45, round: false, segments: 6 });
    const flat45 = state.ghost!.model.serialize();

    // Zero distance clears the preview; dragging back restores it.
    app.mouse.x = 0;
    tool.onMove(app);
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
    app.mouse.x = 4 / dragUnit(tool);
    tool.onMove(app);
    expect(state.ghost!.model.serialize()).toBe(flat45);

    // Angle changes rebuild the flat chamfer.
    app.bevelAngle = 30;
    tool.onMove(app);
    expectPreview({ angle: 30, round: false, segments: 6 });
    const flat30 = state.ghost!.model.serialize();
    app.bevelAngle = 60;
    tool.onMove(app);
    expectPreview({ angle: 60, round: false, segments: 6 });
    const flat60 = state.ghost!.model.serialize();
    expect(flat60).not.toBe(flat30);

    // Segments do not affect the flat chamfer.
    app.bevelSegments = 4;
    tool.onMove(app);
    expect(state.ghost!.model.serialize()).toBe(flat60);

    // Round uses segments, and angle no longer changes the preview.
    app.bevelRound = true;
    app.bevelSegments = 6;
    tool.onMove(app);
    expectPreview({ angle: 60, round: true, segments: 6 });
    const round6 = state.ghost!.model.serialize();
    app.bevelSegments = 4;
    tool.onMove(app);
    expectPreview({ angle: 60, round: true, segments: 4 });
    expect(state.ghost!.model.serialize()).not.toBe(round6);
    const round4 = state.ghost!.model.serialize();
    app.bevelAngle = 30;
    tool.onMove(app);
    expect(state.ghost!.model.serialize()).toBe(round4);

    // Switching back to flat ignores segments and uses the current angle.
    app.bevelRound = false;
    tool.onMove(app);
    expectPreview({ angle: 30, round: false, segments: 4 });
  });

  it('snaps the dragged bevel distance to the grid step when Snap Grid is on', () => {
    const { app, state, selectTopFrontEdge } = makeBevelHarness(true);
    const tool = new BevelTool();
    tool.activate();
    const edge = selectTopFrontEdge();

    app.mouse.x = 0;
    app.mouse.y = 0;
    tool.onPointerDown(app);
    const unit = dragUnit(tool);

    // A small drag rounds to zero and clears the preview.
    app.mouse.x = 4 / unit;
    tool.onMove(app);
    expect(state.ghost).toBeNull();

    // Seven inches rounds to one grid foot (12 inches).
    app.mouse.x = 7 / unit;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    expect(state.lastTip).toBe("1'");
    const expected = state.model.clone();
    expect(bevelEdges(expected, [edge], 12, { angle: 45, round: false, segments: 6 })).toBe(true);
    finishClick(app, tool);
    expect(state.model.serialize()).toBe(expected.serialize());
  });

  it('bevels every edge of a selected face', () => {
    const { app, state, selectTopFace } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const faceId = selectTopFace();
    const face = state.model.faces.get(faceId)!;
    const edges: [number, number][] = [];
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) edges.push([loop[i], loop[(i + 1) % loop.length]]);
    }
    expect(edges).toHaveLength(4);

    app.mouse.x = 0;
    app.mouse.y = 0;
    tool.onPointerDown(app);
    const dist = 4;
    app.mouse.x = dist / dragUnit(tool);
    tool.onMove(app);

    const options: BevelOptions = { angle: 45, round: false, segments: 6 };
    const expected = state.model.clone();
    expect(bevelEdges(expected, edges, dist, options)).toBe(true);
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.serialize()).toBe(expected.serialize());
    expect(state.lastTip).toBe('4"');

    finishClick(app, tool);
    expect(state.model.serialize()).toBe(expected.serialize());
    expect(state.model.faces.size).toBe(10);
    const idx = new ModelIndex(state.model);
    const top = [...idx.faces.values()].find((fi) => fi.normal.z > 0.99)!;
    expect(top.area).toBeCloseTo((24 - 2 * dist) * (36 - 2 * dist), 4);
  });

  it('bevels the hovered face when nothing is selected', () => {
    const { app, state } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const top = [...state.model.faces.values()].find((face) => state.model.faceNormal(face).z > 0.99)!;
    const pts = top.loops[0].map((id) => state.model.position(id));
    const center = pts.reduce((sum, p) => sum.add(p), V(0, 0, 0)).multiplyScalar(1 / pts.length);
    const screen = projectToScreen(center, app.view.camera, app.vp);
    app.mouse.x = screen.x;
    app.mouse.y = screen.y;
    tool.onMove(app);
    expect(state.hoverFace).toBe(top.id);
    expect(state.hoverEdge).toBeNull();

    tool.onPointerDown(app);
    app.mouse.x = screen.x + 4 / dragUnit(tool);
    const dist = (app.mouse.x - screen.x) * dragUnit(tool);
    tool.onMove(app);
    finishClick(app, tool);

    const edges: [number, number][] = [];
    for (const loop of top.loops) {
      for (let i = 0; i < loop.length; i++) edges.push([loop[i], loop[(i + 1) % loop.length]]);
    }
    const expected = makeBox();
    expect(bevelEdges(expected, edges, dist, { angle: 45, round: false, segments: 6 })).toBe(true);
    expect(state.model.serialize()).toBe(expected.serialize());
    expect(state.hoverFace).toBeNull();
  });

  it('bevels the hovered edge when nothing is selected', () => {
    const { app, state } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const edge: [number, number] = [
      [...state.model.vertices.values()].find((v) => Math.hypot(v.x, v.y, v.z - 48) < 1e-4)!.id,
      [...state.model.vertices.values()].find((v) => Math.hypot(v.x - 24, v.y, v.z - 48) < 1e-4)!.id,
    ];
    const mid = state.model.position(edge[0]).add(state.model.position(edge[1])).multiplyScalar(0.5);
    const screen = projectToScreen(mid, app.view.camera, app.vp);
    app.mouse.x = screen.x;
    app.mouse.y = screen.y;
    tool.onMove(app);
    expect(state.hoverEdge).not.toBeNull();
    expect(state.hoverFace).toBeNull();

    tool.onPointerDown(app);
    app.mouse.x = screen.x + 4 / dragUnit(tool);
    const dist = (app.mouse.x - screen.x) * dragUnit(tool);
    tool.onMove(app);
    finishClick(app, tool);

    const expected = makeBox();
    expect(bevelEdges(expected, [edge], dist, { angle: 45, round: false, segments: 6 })).toBe(true);
    expect(state.model.serialize()).toBe(expected.serialize());
    expect(state.hoverEdge).toBeNull();
  });

  it('restores hover after a failed size and clears the error after a valid size', () => {
    const { app, state } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const top = [...state.model.faces.values()].find((face) => state.model.faceNormal(face).z > 0.99)!;
    const pts = top.loops[0].map((id) => state.model.position(id));
    const center = pts.reduce((sum, p) => sum.add(p), V(0, 0, 0)).multiplyScalar(1 / pts.length);
    const screen = projectToScreen(center, app.view.camera, app.vp);
    app.mouse.x = screen.x;
    app.mouse.y = screen.y;
    tool.onMove(app);
    expect(state.hoverFace).toBe(top.id);

    // Too large for the top face: the commit fails, the error shows and hover stays ready.
    tool.onSubmit(app, '20');
    expect(state.model.faces.size).toBe(6);
    expect(state.ghost).toBeNull();
    expect(state.lastFlash).toContain('Could not bevel');
    expect(state.hoverFace).toBe(top.id);

    // A valid size from the same hover bevels the face and clears the error.
    tool.onSubmit(app, '4');
    expect(state.model.faces.size).toBe(10);
    expect(state.lastFlash).toBeNull();
    expect(state.lastHint).toBe(tool.hint);
  });

  it('commits the latest options after a mid-drag change and clears the preview', () => {
    const { app, state, selectTopFrontEdge } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const edge = selectTopFrontEdge();
    app.bevelAngle = 30;

    app.mouse.x = 0;
    app.mouse.y = 0;
    tool.onPointerDown(app);
    app.mouse.x = 4 / dragUnit(tool);
    const dist = app.mouse.x * dragUnit(tool);
    tool.onMove(app);

    app.bevelRound = true;
    app.bevelSegments = 4;
    tool.onMove(app);
    const expected = state.model.clone();
    expect(bevelEdges(expected, [edge], dist, { angle: 30, round: true, segments: 4 })).toBe(true);
    expect(state.ghost!.model.serialize()).toBe(expected.serialize());

    finishClick(app, tool);
    expect(state.model.serialize()).toBe(expected.serialize());
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
  });

  it('starts on one click, previews in any direction, and finishes on the next click', () => {
    const { app, state, selectTopFrontEdge } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    const edge = selectTopFrontEdge();
    const options: BevelOptions = { angle: 45, round: false, segments: 6 };
    const before = state.model.serialize();

    // The first click starts the bevel and does not change the model.
    app.mouse.x = 200;
    app.mouse.y = 150;
    tool.onPointerDown(app);
    expect(state.ghost).toBeNull();
    expect(state.model.serialize()).toBe(before);
    const unit = dragUnit(tool);

    // Moving in any direction measures the distance from the click point.
    for (const [dx, dy] of [
      [4, 3],
      [-4, 3],
      [4, -3],
      [-4, -3],
    ]) {
      app.mouse.x = 200 + dx;
      app.mouse.y = 150 + dy;
      tool.onMove(app);
      const dist = 5 * unit;
      const expected = state.model.clone();
      expect(bevelEdges(expected, [edge], dist, options)).toBe(true);
      expect(state.ghost).not.toBeNull();
      expect(state.ghost!.model.serialize()).toBe(expected.serialize());
    }

    // A click back at the start point keeps the bevel open.
    app.mouse.x = 200;
    app.mouse.y = 150;
    tool.onMove(app);
    expect(state.ghost).toBeNull();
    tool.onPointerDown(app);
    expect(state.model.serialize()).toBe(before);

    // Moving again and clicking finishes the bevel.
    app.mouse.x = 200;
    app.mouse.y = 160;
    tool.onMove(app);
    finishClick(app, tool);
    const expected = makeBox();
    expect(bevelEdges(expected, [edge], 10 * unit, options)).toBe(true);
    expect(state.model.serialize()).toBe(expected.serialize());
    expect(state.ghost).toBeNull();
  });

  it('cancels an open bevel with Esc', () => {
    const { app, state, selectTopFrontEdge } = makeBevelHarness();
    const tool = new BevelTool();
    tool.activate();
    selectTopFrontEdge();
    const before = state.model.serialize();

    app.mouse.x = 100;
    app.mouse.y = 100;
    tool.onPointerDown(app);
    app.mouse.x = 108;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();

    tool.onCancel(app);
    expect(state.ghost).toBeNull();
    expect(state.model.serialize()).toBe(before);
    // A click after cancel needs a new target; it does not commit a bevel.
    tool.onPointerDown(app);
    expect(state.model.serialize()).toBe(before);
  });
});

describe('BevelTool on a box edge under a rim face', () => {
  function makeBoxWithRim(): { m: Model; rimId: number; rimLoops: number[][]; topId: number } {
    const m = makeBox();
    const top = [...m.faces.values()].find((f) => m.faceNormal(f).z > 0.99)!;
    const outer = [
      m.addVertex(V(-4, -4, 48)),
      m.addVertex(V(28, -4, 48)),
      m.addVertex(V(28, 40, 48)),
      m.addVertex(V(-4, 40, 48)),
    ];
    const rimId = m.addFace([outer, [...top.loops[0]].reverse()]);
    m.prune();
    return { m, rimId, rimLoops: m.faces.get(rimId)!.loops.map((l) => [...l]), topId: top.id };
  }

  it('hover-previews and commits a bevel on a box edge shared with the rim face', () => {
    const { m, rimId, rimLoops } = makeBoxWithRim();
    const { app, state } = makeToolHarness(m);
    const tool = new BevelTool();
    tool.activate();
    const edge: [number, number] = [
      [...state.model.vertices.values()].find((v) => Math.hypot(v.x, v.y, v.z - 48) < 1e-4)!.id,
      [...state.model.vertices.values()].find((v) => Math.hypot(v.x - 24, v.y, v.z - 48) < 1e-4)!.id,
    ];
    const mid = state.model.position(edge[0]).add(state.model.position(edge[1])).multiplyScalar(0.5);
    const screen = projectToScreen(mid, app.view.camera, app.vp);
    app.mouse.x = screen.x;
    app.mouse.y = screen.y;
    tool.onMove(app);
    expect(state.hoverEdge).not.toBeNull();

    tool.onPointerDown(app);
    app.mouse.x = screen.x + 4 / dragUnit(tool);
    const dist = (app.mouse.x - screen.x) * dragUnit(tool);
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    finishClick(app, tool);

    // Six box faces, the flat bevel strip, and the rim.
    expect(state.model.faces.size).toBe(8);
    expect(state.model.faces.get(rimId)!.loops).toEqual(rimLoops);
    expect(state.lastFlash).toBe(
      'Warning: some bevel edges have more or fewer than two faces. The bevel may break.',
    );
    const expected = m.clone();
    expect(bevelEdges(expected, [edge], dist, { angle: 45, round: false, segments: 6 })).toBe(true);
    expect(state.model.serialize()).toBe(expected.serialize());
  });

  it('bevels the selected top face of a rimmed box instead of refusing it', () => {
    const { m, rimId, rimLoops, topId } = makeBoxWithRim();
    const { app, state } = makeToolHarness(m);
    const tool = new BevelTool();
    tool.activate();
    state.selection = { faces: [topId], edges: [] };
    app.mouse.x = 0;
    app.mouse.y = 0;
    tool.onPointerDown(app);
    expect(state.lastFlash).toBeNull();
    const unit = dragUnit(tool);
    app.mouse.x = 4 / unit;
    tool.onMove(app);
    expect(state.ghost).not.toBeNull();
    finishClick(app, tool);
    // Six box faces, four flat bevel strips, and the rim.
    expect(state.model.faces.size).toBe(11);
    expect(state.model.faces.get(rimId)!.loops).toEqual(rimLoops);
  });
});

describe('BevelTool without the two-face restrictor', () => {
  const risky = 'Could not bevel. Some edges have more or fewer than two faces.';

  it('tries a lone flat face and reports the failure when it commits', () => {
    const m = new Model();
    const a = m.addVertex(V(0, 0, 0));
    const b = m.addVertex(V(24, 0, 0));
    const c = m.addVertex(V(24, 36, 0));
    const d = m.addVertex(V(0, 36, 0));
    const faceId = m.addFace([[a, b, c, d]]);
    const { app, state } = makeToolHarness(m);
    const tool = new BevelTool();
    tool.activate();
    state.selection = { faces: [faceId], edges: [] };

    tool.onPointerDown(app);
    expect(state.lastFlash).toBeNull();
    app.mouse.x = 4 / dragUnit(tool);
    tool.onMove(app);
    expect(state.ghost).toBeNull();
    finishClick(app, tool);
    expect(state.lastFlash).toBe(risky);
    expect(state.model.faces.size).toBe(1);
  });

  it('tries an edge that touches three faces, and keeps the prompt when nothing is hovered', () => {
    const m = makeBox();
    // A third face that meets the top-front edge at an angle has no flat pair,
    // but the tool still tries the bevel and warns when the result fails.
    const e0 = [...m.vertices.values()].find((v) => v.x === 0 && v.y === 0 && v.z === 48)!;
    const e1 = [...m.vertices.values()].find((v) => v.x === 24 && v.y === 0 && v.z === 48)!;
    const tip = m.addVertex(V(12, -12, 60));
    m.addFace([[e0.id, e1.id, tip]]);
    const { app, state, setCursor } = makeToolHarness(m);
    const tool = new BevelTool();
    tool.activate();

    setCursor(V(12, 0, 48));
    tool.onMove(app);
    tool.onSubmit(app, '2');
    expect(state.lastFlash).toBe(risky);
    expect(state.model.faces.size).toBe(7);

    // With nothing hovered or selected, the original prompt stays.
    setCursor(V(500, 500, 500));
    tool.onMove(app);
    tool.onSubmit(app, '2');
    expect(state.lastFlash).toBe(
      'Hover over a face or edge, or select faces or edges with the Select tool first.',
    );
  });
});
