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
  const drag = (tool as unknown as { drag: { unit: number } | null }).drag;
  if (!drag) throw new Error('drag did not start');
  return drag.unit;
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
    tool.onPointerUp(app);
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

    tool.onPointerUp(app);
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
    tool.onPointerUp(app);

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
    tool.onPointerUp(app);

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

    tool.onPointerUp(app);
    expect(state.model.serialize()).toBe(expected.serialize());
    expect(state.ghost).toBeNull();
    expect(state.lastTip).toBeNull();
  });
});
