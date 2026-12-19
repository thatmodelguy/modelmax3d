import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { CIRCLE_SEGMENTS, addBox, addCircleFace } from '../src/core/ops';
import { BoxTool } from '../src/tools/box';
import { LineTool } from '../src/tools/line';
import { makeToolHarness } from './tool-harness';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** A 4 x 4 inch face on the ground, from (3, 3) to (7, 7). It holds no grid point. */
function smallFace(): Model {
  const m = new Model();
  const ids = [V(3, 3, 0), V(7, 3, 0), V(7, 7, 0), V(3, 7, 0)].map((p) => m.addVertex(p));
  m.addFace([ids]);
  m.prune();
  return m;
}

/** A flat 48 x 48 inch face on the ground. */
function groundFace(): Model {
  const m = new Model();
  const ids = [V(0, 0, 0), V(48, 0, 0), V(48, 48, 0), V(0, 48, 0)].map((p) => m.addVertex(p));
  m.addFace([ids]);
  m.prune();
  return m;
}

/** A 24 x 24 inch face on the ground with an 8 x 8 hole at (8, 8) - (16, 16). */
function faceWithHole(): Model {
  const m = new Model();
  const outer = [V(0, 0, 0), V(24, 0, 0), V(24, 24, 0), V(0, 24, 0)].map((p) => m.addVertex(p));
  const hole = [V(8, 8, 0), V(8, 16, 0), V(16, 16, 0), V(16, 8, 0)].map((p) => m.addVertex(p));
  m.addFace([outer, hole]);
  m.prune();
  return m;
}

const makeMockApp = (model: Model, gridSnap: boolean, lineChain = true) =>
  makeToolHarness(model, { gridSnap, lineChain });

const coords = (model: Model): number[][] =>
  [...model.vertices.values()].map((v) => [v.x, v.y, v.z]);

describe('grid snapping on a small face with no grid point inside', () => {
  it('Line tool keeps the end point on the face at the cursor, not at the off-face grid point', () => {
    const { app, state, setCursor } = makeMockApp(smallFace(), true);
    const tool = new LineTool();
    tool.activate();

    setCursor(V(5, 5, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('center');
    tool.onPointerDown(app);

    setCursor(V(6, 6, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    expect(state.previewLines).not.toBeNull();
    const line = state.previewLines!;
    expect(line[0]).toBeCloseTo(5, 4);
    expect(line[1]).toBeCloseTo(5, 4);
    expect(line[3]).toBeCloseTo(6, 4);
    expect(line[4]).toBeCloseTo(6, 4);
    expect(line[5]).toBeCloseTo(0, 6);

    tool.onPointerDown(app);
    const verts = coords(state.model);
    expect(verts.some((c) => Math.hypot(c[0] - 6, c[1] - 6, c[2]) < 1e-4)).toBe(true);
    expect(verts.some((c) => Math.hypot(c[0] - 12, c[1] - 12, c[2]) < 1e-4)).toBe(false);
    for (const c of verts) {
      expect(c[0]).toBeGreaterThanOrEqual(3 - 1e-4);
      expect(c[0]).toBeLessThanOrEqual(7 + 1e-4);
      expect(c[1]).toBeGreaterThanOrEqual(3 - 1e-4);
      expect(c[1]).toBeLessThanOrEqual(7 + 1e-4);
    }
  });

  it('Box tool preview stays on the face and matches the committed rectangle', () => {
    const { app, state, setCursor } = makeMockApp(smallFace(), true);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(5, 5, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('center');
    tool.onPointerDown(app);

    setCursor(V(6, 6, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    expect(state.previewPolygon).not.toBeNull();
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(4);
    for (const p of pts) {
      expect(p.x).toBeGreaterThanOrEqual(3 - 1e-4);
      expect(p.x).toBeLessThanOrEqual(7 + 1e-4);
      expect(p.y).toBeGreaterThanOrEqual(3 - 1e-4);
      expect(p.y).toBeLessThanOrEqual(7 + 1e-4);
      expect(p.z).toBeCloseTo(0, 6);
    }
    expect(pts[2].x).toBeCloseTo(6, 4);
    expect(pts[2].y).toBeCloseTo(6, 4);

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(2);
    const verts = coords(state.model);
    expect(verts.some((c) => Math.hypot(c[0] - 6, c[1] - 6, c[2]) < 1e-4)).toBe(true);
    expect(verts.some((c) => Math.hypot(c[0] - 12, c[1] - 12, c[2]) < 1e-4)).toBe(false);
    for (const c of verts) {
      expect(c[0]).toBeGreaterThanOrEqual(3 - 1e-4);
      expect(c[0]).toBeLessThanOrEqual(7 + 1e-4);
      expect(c[1]).toBeGreaterThanOrEqual(3 - 1e-4);
      expect(c[1]).toBeLessThanOrEqual(7 + 1e-4);
    }
  });

  it('Box tool draws on the top face when the start point is a shared box corner', () => {
    const m = new Model();
    addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 24, 24, 24);
    m.prune();
    const { app, state, setCursor } = makeMockApp(m, false);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(24, 0, 24));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('endpoint');
    tool.onPointerDown(app);

    setCursor(V(12, 12, 24));
    tool.onMove(app);
    expect(state.previewPolygon).not.toBeNull();
    for (const p of state.previewPolygon!) expect(p.z).toBeCloseTo(24, 5);

    tool.onPointerDown(app);
    expect(state.model.faces.size).toBe(7);
    const idx = new ModelIndex(state.model);
    const areas = [...idx.faces.values()]
      .filter((fi) => fi.normal.z > 0.99)
      .map((fi) => fi.area)
      .sort((a, b) => a - b);
    expect(areas[0]).toBeCloseTo(144);
    expect(areas[1]).toBeCloseTo(24 * 24 - 144);
  });

  it('Line tool chains lines by default and stops after one line when Continue Lines is off', () => {
    {
      const { app, state, setCursor } = makeMockApp(groundFace(), true, true);
      const tool = new LineTool();
      tool.activate();

      setCursor(V(12, 12, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(36, 12, 0));
      tool.onMove(app);
      tool.onPointerDown(app);

      // The next preview starts at the last end point.
      setCursor(V(36, 36, 0));
      tool.onMove(app);
      expect(state.previewLines).not.toBeNull();
      expect(state.previewLines![0]).toBeCloseTo(36, 4);
      expect(state.previewLines![1]).toBeCloseTo(12, 4);
      expect(state.previewLines![3]).toBeCloseTo(36, 4);
      expect(state.previewLines![4]).toBeCloseTo(36, 4);
    }
    {
      const { app, state, setCursor } = makeMockApp(groundFace(), true, false);
      const tool = new LineTool();
      tool.activate();

      setCursor(V(12, 12, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(36, 12, 0));
      tool.onMove(app);
      tool.onPointerDown(app);

      // No new preview starts after the line is finished.
      expect(state.previewLines).toBeNull();

      // The next click starts a new line at the cursor, not at the last end point.
      setCursor(V(36, 36, 0));
      tool.onMove(app);
      tool.onPointerDown(app);
      setCursor(V(12, 36, 0));
      tool.onMove(app);
      expect(state.previewLines).not.toBeNull();
      expect(state.previewLines![0]).toBeCloseTo(36, 4);
      expect(state.previewLines![1]).toBeCloseTo(36, 4);
      expect(state.previewLines![3]).toBeCloseTo(12, 4);
      expect(state.previewLines![4]).toBeCloseTo(36, 4);
    }
  });

  it('Line tool stops chaining after a typed length when Continue Lines is off', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), true, false);
    const tool = new LineTool();
    tool.activate();

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(36, 12, 0));
    tool.onMove(app);
    tool.onSubmit(app, '24');
    expect(state.previewLines).toBeNull();

    setCursor(V(36, 36, 0));
    tool.onMove(app);
    expect(state.previewLines).toBeNull();
    tool.onPointerDown(app);
    setCursor(V(12, 36, 0));
    tool.onMove(app);
    expect(state.previewLines).not.toBeNull();
    expect(state.previewLines![0]).toBeCloseTo(36, 4);
    expect(state.previewLines![1]).toBeCloseTo(36, 4);
  });

  it('Line tool stops at a hole edge when the grid point falls in the hole', () => {
    const { app, state, setCursor } = makeMockApp(faceWithHole(), true);
    const tool = new LineTool();
    tool.activate();

    // Hover near (3, 3) snaps to the grid corner (0, 0) on the face.
    setCursor(V(3, 3, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    tool.onPointerDown(app);

    // The cursor is inside the hole, so the nearest grid point (12, 12) is not on the face.
    setCursor(V(12, 12, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    const line = state.previewLines!;
    expect(line[3]).toBeCloseTo(8, 4);
    expect(line[4]).toBeCloseTo(8, 4);
    expect(line[5]).toBeCloseTo(0, 6);
  });

  it('Box tool snaps a vertical plane corner to the edge of a circle', () => {
    const m = new Model();
    const C = V(24, 24, 0);
    addCircleFace(m, C, V(1, 0, 0), V(0, 1, 0), 12, V(0, 0, -1), CIRCLE_SEGMENTS, 0.2);
    m.prune();
    const circle = [...m.faces.values()][0];
    const loop = circle.loops[0];
    let edgePt: Vector3 | null = null;
    for (let i = 0; i < loop.length && !edgePt; i++) {
      const a = m.position(loop[i]);
      const b = m.position(loop[(i + 1) % loop.length]);
      if ((a.y <= C.y && b.y >= C.y) || (a.y >= C.y && b.y <= C.y)) {
        if (Math.abs(a.y - b.y) < 1e-9) continue;
        const t = (C.y - a.y) / (b.y - a.y);
        if (t > 0 && t < 1) {
          const p = a.clone().lerp(b, t);
          if (p.x > C.x) edgePt = p;
        }
      }
    }
    expect(edgePt).not.toBeNull();

    const { app, state, setCursor } = makeMockApp(m, false);
    const tool = new BoxTool();
    tool.activate();

    setCursor(C);
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('center');
    tool.onPointerDown(app);

    tool.onKeyDown(app, { key: 'ArrowLeft' } as KeyboardEvent);
    setCursor(edgePt!);
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('edge');
    expect(state.lastSnap?.point.y).toBeCloseTo(C.y, 4);
    expect(state.lastSnap?.point.x).toBeCloseTo(edgePt!.x, 4);
    expect(state.lastSnap?.point.z).toBeCloseTo(0, 4);
  });

  it('Box tool arrow keys lock the rectangle to a vertical plane', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), true);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(0, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    const key = (k: string): boolean => tool.onKeyDown(app, { key: k } as KeyboardEvent);
    expect(key('ArrowRight')).toBe(true);
    setCursor(V(0, 12, 24));
    tool.onMove(app);
    const pts = state.previewPolygon!;
    expect(pts).not.toBeNull();
    for (const p of pts) expect(Math.abs(p.x)).toBeLessThan(1e-4);
    expect(pts.some((p) => Math.abs(p.y - 12) < 1e-4 && Math.abs(p.z - 24) < 1e-4)).toBe(true);

    tool.onPointerDown(app);
    const verts = coords(state.model);
    expect(verts.some((c) => Math.hypot(c[0], c[1] - 12, c[2] - 24) < 1e-4)).toBe(true);
    expect(state.model.faces.size).toBe(2);
  });

  it('Box tool arrow key toggles the plane lock off and Esc cancels the lock first', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), true);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(0, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);

    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(12, 12, 24));
    tool.onMove(app);
    expect(state.previewPolygon!.some((p) => p.z > 1)).toBe(true);

    // Pressing the same arrow again returns to the face plane.
    tool.onKeyDown(app, { key: 'ArrowRight' } as KeyboardEvent);
    setCursor(V(12, 12, 0));
    tool.onMove(app);
    expect(state.previewPolygon).not.toBeNull();
    for (const p of state.previewPolygon!) expect(Math.abs(p.z)).toBeLessThan(1e-4);

    // Esc clears an active lock before it cancels the rectangle.
    tool.onKeyDown(app, { key: 'ArrowLeft' } as KeyboardEvent);
    tool.onCancel(app);
    expect(state.previewPolygon).not.toBeNull();
    tool.onCancel(app);
    expect(state.previewPolygon).toBeNull();
  });

  it('Box tool uses arrow keys before the first corner and supports the down arrow', () => {
    const { app, state, setCursor } = makeMockApp(groundFace(), true);
    const tool = new BoxTool();
    tool.activate();

    tool.onKeyDown(app, { key: 'ArrowLeft' } as KeyboardEvent);
    setCursor(V(0, 0, 0));
    tool.onMove(app);
    tool.onPointerDown(app);
    setCursor(V(12, 0, 24));
    tool.onMove(app);
    const pts = state.previewPolygon!;
    expect(pts).not.toBeNull();
    for (const p of pts) expect(Math.abs(p.y)).toBeLessThan(1e-4);
    expect(pts.some((p) => Math.abs(p.x - 12) < 1e-4 && Math.abs(p.z - 24) < 1e-4)).toBe(true);

    expect(tool.onKeyDown(app, { key: 'ArrowDown' } as KeyboardEvent)).toBe(true);
    tool.onMove(app);
    const flat = state.previewPolygon!;
    expect(flat).not.toBeNull();
    for (const p of flat) expect(Math.abs(p.z)).toBeLessThan(1e-4);
  });

  it('Box tool stays on the face and stops at a hole edge when the grid point falls in the hole', () => {
    const { app, state, setCursor } = makeMockApp(faceWithHole(), true);
    const tool = new BoxTool();
    tool.activate();

    setCursor(V(3, 3, 0));
    tool.onMove(app);
    expect(state.lastSnap?.kind).toBe('grid');
    tool.onPointerDown(app);

    setCursor(V(12, 12, 0));
    tool.onMove(app);
    expect(state.lastSnap).toBeNull();
    const pts = state.previewPolygon!;
    expect(pts).toHaveLength(4);
    expect(pts[2].x).toBeCloseTo(8, 4);
    expect(pts[2].y).toBeCloseTo(8, 4);
    for (const p of pts) {
      expect(p.x).toBeGreaterThanOrEqual(-1e-4);
      expect(p.x).toBeLessThanOrEqual(24 + 1e-4);
      expect(p.y).toBeGreaterThanOrEqual(-1e-4);
      expect(p.y).toBeLessThanOrEqual(24 + 1e-4);
      expect(p.x > 8 + 1e-4 && p.x < 16 - 1e-4 && p.y > 8 + 1e-4 && p.y < 16 - 1e-4).toBe(false);
    }
  });
});
