import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { BoxTool } from '../src/tools/box';
import { CircleTool } from '../src/tools/circle';
import { LineTool } from '../src/tools/line';
import { MoveTool } from '../src/tools/move';
import { PushPullTool } from '../src/tools/pushpull';
import { makeToolHarness } from './tool-harness';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;
const keyEvent = (key: string) => ({ key }) as KeyboardEvent;

function makeBoxModel(): Model {
  const model = new Model();
  addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
  model.prune();
  return model;
}

function topFaceId(model: Model): number {
  for (const face of model.faces.values()) {
    if (model.faceNormal(face).z > 0.99) return face.id;
  }
  throw new Error('top face not found');
}

/**
 * Mock App with real alignment snapping. Anchors are pre-locked as if the
 * user hovered their key points for the wake delay.
 */
function makeHarness(
  model: Model,
  anchors: Vector3[] = [],
  options: { lineChain?: boolean; gridSnap?: boolean } = {},
) {
  return makeToolHarness(model, {
    ...options,
    anchors,
    cameraPosition: V(180, -240, 180),
    lookAt: V(24, 24, 24),
  });
}

const coords = (model: Model): number[][] =>
  [...model.vertices.values()].map((v) => [v.x, v.y, v.z]);

const hasVertex = (model: Model, x: number, y: number, z: number, tolerance = 0.05): boolean =>
  coords(model).some((c) => Math.hypot(c[0] - x, c[1] - y, c[2] - z) < tolerance);

describe('alignment snapping through the Box tool', () => {
  it('matches an anchor height when drawing on a vertical plane', () => {
    // Anchor at the top of a tall corner; the box starts on the ground.
    const { app, state, setCursor } = makeHarness(new Model(), [V(0, 0, 48)]);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(12, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Left arrow locks the rectangle to the Y plane (X-Z).
    expect(tool.onKeyDown(app, keyEvent('ArrowLeft'))).toBe(true);
    setCursor(V(36, 0, 48));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    expect(state.lastSnap?.point.y).toBeCloseTo(0, 4);
    expect(state.lastSnap?.point.z).toBeCloseTo(48, 4);
    const preview = state.previewPolygon!;
    expect(preview).not.toBeNull();
    expect(preview[2].x).toBeCloseTo(36, 3);
    expect(preview[2].y).toBeCloseTo(0, 5);
    expect(preview[2].z).toBeCloseTo(48, 4);

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(1);
    expect(hasVertex(state.model, 12, 0, 48)).toBe(true);
    expect(hasVertex(state.model, 36, 0, 48)).toBe(true);
    expect(hasVertex(state.model, 12, 0, 0)).toBe(true);
    expect(hasVertex(state.model, 36, 0, 0)).toBe(true);
  });

  it('snaps the second corner to the intersection of two anchor axes', () => {
    // X line from (0,0,0) and Y line from (48,48,0) cross at (48,0,0).
    const { app, state, setCursor } = makeHarness(new Model(), [V(0, 0, 0), V(48, 48, 0)]);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(36, 24, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(48, 0, 0));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('intersection');
    expect(state.lastSnap?.label).toBe('Intersection');
    expect(state.lastSnap?.inference?.guides).toHaveLength(2);
    expect(state.lastSnap?.point.distanceTo(V(48, 0, 0))).toBeLessThan(0.05);
    const preview = state.previewPolygon!;
    expect(preview[2].distanceTo(V(48, 0, 0))).toBeLessThan(0.05);

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(1);
    expect(hasVertex(state.model, 48, 0, 0)).toBe(true);
    expect(hasVertex(state.model, 36, 24, 0)).toBe(true);
  });

  it('lets Snap Grid win over an alignment line', () => {
    // The X line through (0,12,0) passes through (20,12,0), but the grid point is (24,12,0).
    const { app, state, setCursor } = makeHarness(new Model(), [V(0, 12, 0)], {
      gridSnap: true,
    });
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(0, 0, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    tool.onPointerDown(app);

    setCursor(V(20, 12, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.x).toBeCloseTo(24, 3);
    expect(state.lastSnap?.point.y).toBeCloseTo(12, 3);
    expect(state.previewPolygon![2].x).toBeCloseTo(24, 3);

    tool.onPointerDown(app);
    expect(hasVertex(state.model, 24, 12, 0)).toBe(true);
    expect(hasVertex(state.model, 20, 12, 0)).toBe(false);
  });
});

describe('alignment snapping on face-constrained tools', () => {
  it('does not let an off-plane height guide pull a circle off its face', () => {
    const model = makeBoxModel();
    // X line at y = -24, z = 48 passes above the top face at z = 24.
    const { app, state, setCursor } = makeHarness(model, [V(0, -24, 48)]);
    const tool = new CircleTool();
    tool.activate();

    setCursor(V(12, 12, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('center');
    tool.onPointerDown(app);

    setCursor(V(43, -24, 48));
    tool.onMove(app);
    expect(state.lastSnap?.label).not.toBe('On Red Axis');
    expect(state.previewPolygon).not.toBeNull();
    for (const p of state.previewPolygon!) expect(p.z).toBeCloseTo(24, 4);

    tool.onPointerDown(app);
    for (const c of coords(state.model)) {
      expect(Math.abs(c[2]) < 0.01 || Math.abs(c[2] - 24) < 0.01).toBe(true);
    }
  });
});

describe('alignment snapping through the Line tool', () => {
  it('matches an anchor height along a horizontal alignment line and creates the edge there', () => {
    const { app, state, setCursor } = makeHarness(new Model(), [V(0, 0, 48)], {
      lineChain: false,
    });
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(24, 0, 48));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    expect(state.lastSnap?.point.y).toBeCloseTo(0, 4);
    expect(state.lastSnap?.point.z).toBeCloseTo(48, 4);
    expect(state.lastSnap?.point.x).toBeCloseTo(24, 3);
    expect(state.previewLines).not.toBeNull();
    expect(state.previewLines![4]).toBeCloseTo(0, 4);
    expect(state.previewLines![5]).toBeCloseTo(48, 4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(state.model, 12, 12, 0)).toBe(true);
    expect(hasVertex(state.model, 24, 0, 48)).toBe(true);
  });

  it('snaps the line end to a two-anchor intersection with both guides', () => {
    // X line from (0,0,0) and Y line from (48,48,0) cross at (48,0,0).
    const { app, state, setCursor } = makeHarness(new Model(), [V(0, 0, 0), V(48, 48, 0)], {
      lineChain: false,
    });
    const tool = new LineTool();
    tool.activate();

    setCursor(V(60, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(48, 0, 0));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('intersection');
    expect(state.lastSnap?.label).toBe('Intersection');
    expect(state.lastSnap?.inference?.guides).toHaveLength(2);
    expect(state.lastSnap?.point.distanceTo(V(48, 0, 0))).toBeLessThan(0.05);
    expect(state.previewLines).not.toBeNull();
    expect(state.previewLines![3]).toBeCloseTo(48, 3);
    expect(state.previewLines![4]).toBeCloseTo(0, 3);
    expect(state.previewLines![5]).toBeCloseTo(0, 3);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(state.model, 48, 0, 0)).toBe(true);
  });
});

describe('alignment snapping through the Move tool', () => {
  it('moves the selected face to an anchor height alignment line', () => {
    const model = makeBoxModel();
    const top = topFaceId(model);
    // X line through this anchor has y = 24 and z = 48.
    const { app, state, setCursor } = makeHarness(model, [V(0, 24, 48)]);
    state.selection = { faces: [top], edges: [] };
    const tool = new MoveTool();
    tool.activate();

    setCursor(V(0, 0, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    tool.onPointerDown(app);

    setCursor(V(24, 24, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    expect(state.lastSnap?.point.y).toBeCloseTo(24, 4);
    expect(state.lastSnap?.point.z).toBeCloseTo(48, 4);
    expect(state.ghost).not.toBeNull();
    const ghostTopZ = Math.max(
      ...[...state.ghost!.model.vertices.values()].map((v) => v.z),
    );
    expect(ghostTopZ).toBeCloseTo(48, 4);
    expect(
      [...state.ghost!.model.vertices.values()].some(
        (v) => Math.hypot(v.x - 24, v.y - 24, v.z - 48) < 0.05,
      ),
    ).toBe(true);

    tool.onPointerDown(app);
    expect(hasVertex(state.model, 24, 24, 48)).toBe(true);
    expect(hasVertex(state.model, 48, 24, 48)).toBe(true);
    expect(hasVertex(state.model, 24, 48, 48)).toBe(true);
    expect(hasVertex(state.model, 48, 48, 48)).toBe(true);
  });

  it('moves the selected face to a two-anchor intersection', () => {
    const model = makeBoxModel();
    const top = topFaceId(model);
    // X line from (0,0,24) and Y line from (48,48,24) cross at (48,0,24).
    const { app, state, setCursor } = makeHarness(model, [V(0, 0, 24), V(48, 48, 24)]);
    state.selection = { faces: [top], edges: [] };
    const tool = new MoveTool();
    tool.activate();

    setCursor(V(0, 0, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    tool.onPointerDown(app);

    setCursor(V(48, 0, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('intersection');
    expect(state.lastSnap?.label).toBe('Intersection');
    expect(state.lastSnap?.inference?.guides).toHaveLength(2);
    expect(state.lastSnap?.point.distanceTo(V(48, 0, 24))).toBeLessThan(0.05);
    expect(state.ghost).not.toBeNull();
    expect(
      [...state.ghost!.model.vertices.values()].some(
        (v) => Math.hypot(v.x - 48, v.y - 0, v.z - 24) < 0.05,
      ),
    ).toBe(true);

    tool.onPointerDown(app);
    expect(hasVertex(state.model, 48, 0, 24)).toBe(true);
    expect(hasVertex(state.model, 72, 24, 24)).toBe(true);
  });
});

describe('alignment snapping through the Push/Pull tool', () => {
  it('pulls the top face to the height of an aligned anchor', () => {
    const model = makeBoxModel();
    const top = topFaceId(model);
    // X line through this anchor has y = 0 and z = 60.
    const { app, state, setCursor } = makeHarness(model, [V(0, 0, 60)]);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(12, 12, 24));
    tool.onPointerDown(app, plainPointer);

    setCursor(V(12, 0, 60));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    expect(state.lastSnap?.point.y).toBeCloseTo(0, 4);
    expect(state.lastSnap?.point.z).toBeCloseTo(60, 4);
    expect(state.lastTip).toContain('snap');
    expect(state.ghost).not.toBeNull();
    const ghostTopZ = Math.max(
      ...[...state.ghost!.model.vertices.values()].map((v) => v.z),
    );
    expect(ghostTopZ).toBeCloseTo(60, 4);

    tool.onPointerDown(app, plainPointer);
    const maxZ = Math.max(...[...state.model.vertices.values()].map((v) => v.z));
    expect(maxZ).toBeCloseTo(60, 4);
    const pulledTop = state.model.faces.get(top);
    expect(pulledTop).toBeDefined();
    expect(state.model.faceNormal(pulledTop!).z).toBeGreaterThan(0.99);
  });

  it('prefers an exact geometry endpoint over an axis guide', () => {
    const model = makeBoxModel();
    addBox(model, V(30, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 12, 12, 60);
    model.prune();
    // X line through (0,0,60) passes through the other box endpoint at (30,0,60).
    const { app, state, setCursor } = makeHarness(model, [V(0, 0, 60)]);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(12, 12, 24));
    tool.onPointerDown(app, plainPointer);
    setCursor(V(30, 0, 60));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.lastSnap?.label).toBe('Align');
    expect(state.ghost).not.toBeNull();
    tool.onPointerDown(app, plainPointer);
    const baseMaxZ = Math.max(
      ...[...state.model.vertices.values()].filter((v) => v.x < 25).map((v) => v.z),
    );
    expect(baseMaxZ).toBeCloseTo(60, 4);
  });

  it('pulls the top face to a two-anchor intersection height', () => {
    const model = makeBoxModel();
    // X line from (0,0,60) and Y line from (48,48,60) cross at (48,0,60).
    const { app, state, setCursor } = makeHarness(model, [V(0, 0, 60), V(48, 48, 60)]);
    const tool = new PushPullTool();
    tool.activate();

    setCursor(V(12, 12, 24));
    tool.onPointerDown(app, plainPointer);

    setCursor(V(48, 0, 60));
    tool.onMove(app);

    expect(state.lastSnap?.kind).toBe('intersection');
    expect(state.lastSnap?.label).toBe('Intersection');
    expect(state.lastSnap?.inference?.guides).toHaveLength(2);
    expect(state.lastSnap?.point.z).toBeCloseTo(60, 4);
    expect(state.ghost).not.toBeNull();
    const ghostTopZ = Math.max(
      ...[...state.ghost!.model.vertices.values()].map((v) => v.z),
    );
    expect(ghostTopZ).toBeCloseTo(60, 4);

    tool.onPointerDown(app, plainPointer);
    const maxZ = Math.max(...[...state.model.vertices.values()].map((v) => v.z));
    expect(maxZ).toBeCloseTo(60, 4);
  });
});
