import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { BoxTool } from '../src/tools/box';
import { LineTool } from '../src/tools/line';
import { makeToolHarness } from './tool-harness';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** Two 24 inch cubes, 10 feet apart, on the ground. */
function makeTwoBoxes(secondHeight = 24): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
  addBox(m, V(144, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, secondHeight);
  m.prune();
  return m;
}

const makeMockApp = (model: Model, gridSnap = false) =>
  makeToolHarness(model, { lookAt: V(72, 12, 12), gridSnap, lineChain: false });

describe('drawing between separate solids', () => {
  it('Box tool draws a bridge rectangle between the top edges of two boxes', () => {
    const { app, state, setCursor } = makeMockApp(makeTwoBoxes());
    const tool = new BoxTool();
    tool.activate();

    // Click near the top corner of box A (24, 0, 24), with the cursor on its side face.
    setCursor(V(24, 0.5, 23));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.lastSnap?.point.distanceTo(V(24, 0, 24))).toBeLessThan(1e-4);
    tool.onPointerDown(app);

    // Across the gap the rectangle stays on the top plane z = 24.
    setCursor(V(84, 12, 24));
    tool.onMove(app);
    expect(state.previewPolygon).not.toBeNull();
    for (const p of state.previewPolygon!) expect(p.z).toBeCloseTo(24, 4);

    // The opposite corner snaps to the far top corner of box B.
    setCursor(V(144, 24, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.lastSnap?.point.distanceTo(V(144, 24, 24))).toBeLessThan(1e-4);
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(4);
    for (const p of pts) expect(p.z).toBeCloseTo(24, 4);
    expect(pts.some((p) => p.distanceTo(V(144, 24, 24)) < 1e-4)).toBe(true);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(0);
    const idx = new ModelIndex(state.model);
    const bridge = [...idx.faces.values()].find((fi) => fi.normal.z > 0.99 && Math.abs(fi.area - 120 * 24) < 1e-3);
    expect(bridge).toBeDefined();
    expect(bridge!.centroid.distanceTo(V(84, 12, 24))).toBeLessThan(1e-3);
  });

  it('Box tool connects a top corner to an edge on a taller box', () => {
    const { app, state, setCursor } = makeMockApp(makeTwoBoxes(60));
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(24, 0.5, 23));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Midpoint of the near top edge of the taller box: x = 144, y = 12, z = 60.
    setCursor(V(144, 12, 60));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('midpoint');
    expect(state.lastSnap?.point.distanceTo(V(144, 12, 60))).toBeLessThan(1e-4);
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(4);
    expect(pts.some((p) => p.distanceTo(V(144, 12, 60)) < 1e-4)).toBe(true);
    // Flat rectangle: all four corners share one plane.
    const normal = new Vector3()
      .crossVectors(pts[1].clone().sub(pts[0]), pts[3].clone().sub(pts[0]))
      .normalize();
    for (const p of pts) expect(Math.abs(p.clone().sub(pts[0]).dot(normal))).toBeLessThan(1e-4);
  });

  it('Box tool connects a top corner to a top corner on a taller box', () => {
    const { app, state, setCursor } = makeMockApp(makeTwoBoxes(60));
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(24, 0.5, 23));
    tool.onMove(app);
    tool.onPointerDown(app);

    setCursor(V(144, 24, 60));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.lastSnap?.point.distanceTo(V(144, 24, 60))).toBeLessThan(1e-4);
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(4);
    expect(pts.some((p) => p.distanceTo(V(144, 24, 60)) < 1e-4)).toBe(true);
    const normal = new Vector3()
      .crossVectors(pts[1].clone().sub(pts[0]), pts[3].clone().sub(pts[0]))
      .normalize();
    for (const p of pts) expect(Math.abs(p.clone().sub(pts[0]).dot(normal))).toBeLessThan(1e-4);
  });

  it('Line tool snaps the end to an edge on another box and joins the two edges', () => {
    const { app, state, setCursor } = makeMockApp(makeTwoBoxes());
    const tool = new LineTool();
    tool.activate();

    setCursor(V(24, 0.5, 23));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    tool.onPointerDown(app);

    setCursor(V(144, 24, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    expect(state.lastSnap?.point.distanceTo(V(144, 24, 24))).toBeLessThan(1e-4);
    const line = state.previewLines!;
    expect(line.slice(0, 3)).toEqual([24, 0, 24]);
    expect(line[3]).toBeCloseTo(144, 4);
    expect(line[4]).toBeCloseTo(24, 4);
    expect(line[5]).toBeCloseTo(24, 4);

    tool.onPointerDown(app);
    expect(state.model.looseEdges).toHaveLength(1);
    const [a, b] = state.model.looseEdges[0].map((id) => state.model.position(id));
    const ends = [a, b].map((p) => p.toArray().map((n) => +n.toFixed(4)));
    expect(ends).toContainEqual([24, 0, 24]);
    expect(ends).toContainEqual([144, 24, 24]);
  });

  it('Line tool snaps the end to an edge that is above the start plane', () => {
    const { app, state, setCursor } = makeMockApp(makeTwoBoxes(60));
    const tool = new LineTool();
    tool.activate();

    setCursor(V(24, 0, 24));
    tool.onMove(app);
    tool.onPointerDown(app);

    // Top near corner of the taller box.
    setCursor(V(144, 24, 60));
    tool.onMove(app);
    expect(state.lastSnap).not.toBeNull();
    expect(state.lastSnap?.point.distanceTo(V(144, 24, 60))).toBeLessThan(1e-4);
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(144, 4);
    expect(line[4]).toBeCloseTo(24, 4);
    expect(line[5]).toBeCloseTo(60, 4);
  });
});
