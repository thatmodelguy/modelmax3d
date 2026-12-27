import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { LineTool } from '../src/tools/line';
import { makeToolHarness } from './tool-harness';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

const makeHarness = (model: Model = new Model(), options: { gridSnap?: boolean } = {}) =>
  makeToolHarness(model, { lineChain: false, ...options });

const hasVertex = (model: Model, x: number, y: number, z: number): boolean =>
  [...model.vertices.values()].some((v) => Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4);

const makeTwoBoxes = (): Model => {
  const model = new Model();
  addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
  addBox(model, V(48, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
  model.prune();
  return model;
};

describe('Line tool face splitting', () => {
  const makeBoxLineTool = () => {
    const model = new Model();
    addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 36, 48);
    model.prune();
    const harness = makeHarness(model);
    const tool = new LineTool();
    tool.activate();
    return { ...harness, tool };
  };

  type Harness = ReturnType<typeof makeHarness>;

  const drawLine = (
    app: Harness['app'],
    tool: LineTool,
    setCursor: Harness['setCursor'],
    from: Vector3,
    to: Vector3,
  ): void => {
    setCursor(from);
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(to);
    tool.onMove(app);
    tool.onPointerDown(app);
  };

  it('splits a box side from its top edge and snaps the centers of both halves', () => {
    const { app, state, setCursor, tool } = makeBoxLineTool();

    setCursor(V(12, 0, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('midpoint');
    drawLine(app, tool, setCursor, V(12, 0, 48), V(12, 0, 0));

    expect(state.model.faces.size).toBe(7);
    expect(state.model.looseEdges).toHaveLength(0);
    for (const point of [V(6, 0, 24), V(18, 0, 24)]) {
      setCursor(point);
      tool.onMove(app);
      expect(state.lastSnap?.kind).toBe('center');
      expect(state.lastSnap?.point.distanceTo(point)).toBeLessThan(1e-4);
    }
  });

  it('finds the centers of both triangles after a diagonal side split', () => {
    const { app, state, setCursor, tool } = makeBoxLineTool();

    drawLine(app, tool, setCursor, V(0, 0, 48), V(24, 0, 0));

    expect(state.model.faces.size).toBe(7);
    expect(state.model.looseEdges).toHaveLength(0);
    for (const point of [V(8, 0, 16), V(16, 0, 32)]) {
      setCursor(point);
      tool.onMove(app);
      expect(state.lastSnap?.kind).toBe('center');
      expect(state.lastSnap?.point.distanceTo(point)).toBeLessThan(1e-4);
    }
  });
});

describe('Line tool axis inference', () => {
  it('pulls a near-X line onto the X axis and releases when the cursor moves away', () => {
    const { app, state, setCursor } = makeHarness();
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Four pixels below the projected X axis: still close enough to align.
    setCursor(V(48, 12, 0), 0, 4);
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    let line = state.previewLines!;
    expect(line[0]).toBeCloseTo(12, 4);
    expect(line[1]).toBeCloseTo(12, 4);
    expect(line[2]).toBeCloseTo(0, 4);
    expect(line[4]).toBeCloseTo(12, 4);
    expect(line[5]).toBeCloseTo(0, 4);
    expect(line[3]).toBeGreaterThan(40);

    // Farther off axis: follow the cursor instead.
    setCursor(V(48, 32, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    line = state.previewLines!;
    expect(line[3]).toBeCloseTo(48, 4);
    expect(line[4]).toBeCloseTo(32, 4);
    expect(line[5]).toBeCloseTo(0, 4);
  });

  it('pulls a near-Y line onto the Y axis', () => {
    const { app, state, setCursor } = makeHarness();
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(15, 48, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Green Axis');
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(12, 4);
    expect(line[4]).toBeGreaterThan(40);
    expect(line[5]).toBeCloseTo(0, 4);
  });

  it('pulls a near-Z line onto the Z axis in free space', () => {
    const { app, state, setCursor } = makeHarness();
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(12, 12, 48));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Blue Axis');
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(12, 4);
    expect(line[4]).toBeCloseTo(12, 4);
    expect(line[5]).toBeCloseTo(48, 4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(state.model, 12, 12, 48)).toBe(true);
  });

  it('keeps the dotted axis when a nearby off-axis point would snap, and releases off axis', () => {
    const model = new Model();
    model.addLooseEdge(model.addVertex(V(0, 0, 0)), model.addVertex(V(48, 4, 0)));
    model.prune();
    const { app, state, setCursor } = makeHarness(model);
    const tool = new LineTool();
    tool.activate();

    setCursor(V(0, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Near the off-axis end of the loose edge: stay on the X axis with the guide.
    setCursor(V(48, 4, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    let line = state.previewLines!;
    expect(line[3]).toBeGreaterThan(40);
    expect(line[4]).toBeCloseTo(0, 4);
    expect(line[5]).toBeCloseTo(0, 4);

    // Far off the axis: the guide releases and following the cursor returns.
    setCursor(V(48, 32, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    line = state.previewLines!;
    expect(line[3]).toBeCloseTo(48, 4);
    expect(line[4]).toBeCloseTo(32, 4);
    expect(line[5]).toBeCloseTo(0, 4);
  });

  it.each([false, true])(
    'snaps to an exact point on the inferred axis and keeps the guide (grid %s)',
    (gridSnap) => {
      const model = new Model();
      model.addLooseEdge(model.addVertex(V(0, 0, 0)), model.addVertex(V(48, 0, 0)));
      model.prune();
      const { app, state, setCursor } = makeHarness(model, { gridSnap });
      const tool = new LineTool();
      tool.activate();

      setCursor(V(0, 0, 0));
      tool.onMove(app);
      tool.onPointerDown(app);

      setCursor(V(48, 0, 0), 2, 2);
      tool.onMove(app);
      expect(state.lastSnap?.kind).toBe('endpoint');
      expect(state.lastSnap?.point.distanceTo(V(48, 0, 0))).toBeLessThan(1e-4);
      expect(state.lastSnap?.inference?.guides).toHaveLength(1);
      const line = state.previewLines!;
      expect(line[3]).toBeCloseTo(48, 4);
      expect(line[4]).toBeCloseTo(0, 4);
      expect(line[5]).toBeCloseTo(0, 4);
    },
  );

  it('keeps the dotted axis over an off-axis point with Snap Grid on', () => {
    const model = new Model();
    model.addLooseEdge(model.addVertex(V(0, 0, 0)), model.addVertex(V(48, 4, 0)));
    model.prune();
    const { app, state, setCursor } = makeHarness(model, { gridSnap: true });
    const tool = new LineTool();
    tool.activate();

    setCursor(V(0, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Near the off-axis end of the loose edge and on the X axis: the grid point
    // on the axis keeps the guide. Farther off axis the guide releases.
    setCursor(V(48, 4, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.distanceTo(V(48, 0, 0))).toBeLessThan(1e-4);
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    let line = state.previewLines!;
    expect(line[3]).toBeCloseTo(48, 4);
    expect(line[4]).toBeCloseTo(0, 4);
    expect(line[5]).toBeCloseTo(0, 4);

    setCursor(V(48, 32, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.inference).toBeUndefined();
    line = state.previewLines!;
    expect(line[4]).toBeGreaterThan(12);
  });

  it('keeps an inferred on-face axis to the edge crossing instead of sliding along the edge', () => {
    const model = new Model();
    addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
    model.prune();
    const { app, state, setCursor } = makeHarness(model);
    const tool = new LineTool();
    tool.activate();

    setCursor(V(8, 8, 24));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Just past the right edge of the top face, a little off the X axis.
    setCursor(V(24.5, 9, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.lastSnap?.point.distanceTo(V(24, 8, 24))).toBeLessThan(1e-4);
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(24, 4);
    expect(line[4]).toBeCloseTo(8, 4);
    expect(line[5]).toBeCloseTo(24, 4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(state.model, 8, 8, 24)).toBe(true);
    expect(hasVertex(state.model, 24, 8, 24)).toBe(true);
  });

  it('keeps the dotted axis to the clicked edge with Snap Grid on', () => {
    const model = new Model();
    addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 30, 30, 24);
    model.prune();
    const { app, state, setCursor } = makeHarness(model, { gridSnap: true });
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.distanceTo(V(12, 12, 24))).toBeLessThan(1e-4);
    tool.onPointerDown(app);

    // Inside the top face near the right edge: a grid point would snap at (24, 12, 24),
    // but the followed X axis stays on the crossing at the clicked edge.
    setCursor(V(29.4, 12.5, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.lastSnap?.point.distanceTo(V(30, 12, 24))).toBeLessThan(1e-4);
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    const guide = state.lastSnap!.inference!.guides[0];
    expect(guide.from.distanceTo(V(12, 12, 24))).toBeLessThan(1e-4);
    expect(guide.to.distanceTo(V(30, 12, 24))).toBeLessThan(1e-4);
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(30, 4);
    expect(line[4]).toBeCloseTo(12, 4);
    expect(line[5]).toBeCloseTo(24, 4);
  });

  it('keeps the dotted axis to an edge crossing in free space with Snap Grid on', () => {
    const model = new Model();
    addBox(model, V(50, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
    model.prune();
    const { app, state, setCursor } = makeHarness(model, { gridSnap: true });
    const tool = new LineTool();
    tool.activate();

    setCursor(V(60, -24, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.distanceTo(V(60, -24, 0))).toBeLessThan(1e-4);
    tool.onPointerDown(app);

    // Follow +Y from the ground toward the bottom front edge of the box.
    setCursor(V(60, 0.4, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.lastSnap?.point.distanceTo(V(60, 0, 0))).toBeLessThan(1e-4);
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    const line = state.previewLines!;
    expect(line[0]).toBeCloseTo(60, 4);
    expect(line[1]).toBeCloseTo(-24, 4);
    expect(line[2]).toBeCloseTo(0, 4);
    expect(line[3]).toBeCloseTo(60, 4);
    expect(line[4]).toBeCloseTo(0, 4);
    expect(line[5]).toBeCloseTo(0, 4);
  });

  it('keeps grid stepping on the followed axis with the guide shown', () => {
    const model = new Model();
    const ids = [V(0, 0, 0), V(48, 0, 0), V(48, 48, 0), V(0, 48, 0)].map((p) =>
      model.addVertex(p),
    );
    model.addFace([ids]);
    model.prune();
    const { app, state, setCursor } = makeHarness(model, { gridSnap: true });
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    tool.onPointerDown(app);

    // The cursor heads along X; the nearest grid point on the face is (36, 12, 0).
    setCursor(V(32, 12, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.point.distanceTo(V(36, 12, 0))).toBeLessThan(1e-4);
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    let line = state.previewLines!;
    expect(line[3]).toBeCloseTo(36, 4);
    expect(line[4]).toBeCloseTo(12, 4);
    expect(line[5]).toBeCloseTo(0, 4);

    // Off the axis, grid snapping still wins with no axis guide.
    setCursor(V(24, 24, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    expect(state.lastSnap?.inference).toBeUndefined();
    expect(state.lastSnap?.point.distanceTo(V(24, 24, 0))).toBeLessThan(1e-4);
    line = state.previewLines!;
    expect(line[3]).toBeCloseTo(24, 4);
    expect(line[4]).toBeCloseTo(24, 4);
  });

  it('lets an alignment guide win over soft axis inference when Snap Grid is off', () => {
    const start = V(12, 12, 0);
    const cursor = V(24, 12, 96);
    // Without anchors the cursor heads along +Z from the start (soft Z axis).
    const plain = makeToolHarness(new Model(), { lineChain: false });
    const plainTool = new LineTool();
    plainTool.activate();
    plain.setCursor(start);
    plainTool.onMove(plain.app);
    plainTool.onPointerDown(plain.app);
    plain.setCursor(cursor);
    plainTool.onMove(plain.app);
    expect(plain.state.lastSnap?.label).toBe('On Blue Axis');

    // An anchor's X line crosses the cursor at (24, 12, 96); alignment wins.
    const { app, state, setCursor } = makeToolHarness(new Model(), {
      lineChain: false,
      anchors: [V(0, 12, 96)],
    });
    const tool = new LineTool();
    tool.activate();
    setCursor(start);
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(cursor);
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('axis');
    expect(state.lastSnap?.label).toBe('On Red Axis');
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    expect(state.lastSnap?.inference?.guides[0].from.distanceTo(V(0, 12, 96))).toBeLessThan(1e-4);
    expect(state.lastSnap?.point.distanceTo(cursor)).toBeLessThan(0.05);
  });

  it('pins an inferred axis to the crossing on an edge of another solid', () => {
    const { app, state, setCursor } = makeHarness(makeTwoBoxes());
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 6, 24));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Near the top edge of the second box, off the axis midpoint and endpoints.
    setCursor(V(48.4, 7, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.lastSnap?.point.distanceTo(V(48, 6, 24))).toBeLessThan(1e-4);
    expect(state.lastSnap?.inference?.guides).toHaveLength(1);
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(48, 4);
    expect(line[4]).toBeCloseTo(6, 4);
    expect(line[5]).toBeCloseTo(24, 4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(state.model, 48, 6, 24)).toBe(true);
  });

  it('keeps snapping to points on an arrow-key locked axis', () => {
    const model = new Model();
    model.addVertex(V(0, 0, 0));
    model.addVertex(V(48, 0, 0));
    const { app, state, setCursor } = makeHarness(model);
    const tool = new LineTool();
    tool.activate();

    setCursor(V(0, 0, 0));
    tool.onMove(app);
    expect(state.lastSnap?.point.distanceTo(V(0, 0, 0))).toBeLessThan(1e-4);
    tool.onPointerDown(app);

    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(48, 0, 0), 2, 2);
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.lastSnap?.point.distanceTo(V(48, 0, 0))).toBeLessThan(1e-4);
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(48, 4);
    expect(line[4]).toBeCloseTo(0, 4);
    expect(line[5]).toBeCloseTo(0, 4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    expect(hasVertex(state.model, 48, 0, 0)).toBe(true);
  });

  it('snaps a locked-axis end to a point on another solid and does not cut the start face', () => {
    const { app, state, setCursor } = makeHarness(makeTwoBoxes());
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('center');
    tool.onPointerDown(app);

    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(48, 12, 24), 2, 2);
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('midpoint');
    expect(state.lastSnap?.point.distanceTo(V(48, 12, 24))).toBeLessThan(1e-4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    const ends = state.model.looseEdges[0].map((id) =>
      state.model.position(id).toArray().map((n) => +n.toFixed(4)),
    );
    expect(ends).toContainEqual([12, 12, 24]);
    expect(ends).toContainEqual([48, 12, 24]);
  });

  it('toggles and releases an arrow-key lock, ignores key repeat, and clears the lock first with Esc', () => {
    const { app, state, setCursor } = makeHarness();
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(48, 32, 0));
    tool.onMove(app);
    let line = state.previewLines!;
    expect(line[3]).toBeGreaterThan(40);
    expect(line[4]).toBeCloseTo(12, 4);
    expect(line[5]).toBeCloseTo(0, 4);

    // Key repeat must not toggle the lock off and on.
    tool.onKeyDown(app, { key: 'ArrowRight', repeat: true } as KeyboardEvent);
    tool.onMove(app);
    line = state.previewLines!;
    expect(line[4]).toBeCloseTo(12, 4);
    expect(line[5]).toBeCloseTo(0, 4);

    // Pressing the same arrow again releases the lock.
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(24, 24, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    expect(state.previewLines?.[3]).toBeCloseTo(24, 4);
    expect(state.previewLines?.[4]).toBeCloseTo(24, 4);
    expect(state.previewLines?.[5]).toBeCloseTo(0, 4);

    // A different arrow switches the locked axis.
    tool.onKeyDown(app, { key: 'ArrowUp' } as KeyboardEvent);
    setCursor(V(12, 12, 48));
    tool.onMove(app);
    const locked = state.previewLines!;
    expect(locked[3]).toBeCloseTo(12, 4);
    expect(locked[4]).toBeCloseTo(12, 4);
    expect(locked[5]).toBeCloseTo(48, 4);

    // Esc clears the lock first; a second Esc ends the line.
    tool.onCancel(app);
    setCursor(V(24, 24, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    expect(state.previewLines?.[3]).toBeCloseTo(24, 4);
    expect(state.previewLines?.[4]).toBeCloseTo(24, 4);
    expect(state.previewLines?.[5]).toBeCloseTo(0, 4);
    tool.onCancel(app);
    expect(state.previewLines).toBeNull();
  });
});
