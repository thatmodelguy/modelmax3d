import { describe, expect, it, vi } from 'vitest';
import type { App } from '../src/app';

const mocks = vi.hoisted(() => ({ raycastFaces: vi.fn() }));
vi.mock('../src/core/indexing', () => ({ raycastFaces: mocks.raycastFaces }));

import { PaintTool } from '../src/tools/paint';

function makePaintApp() {
  const state = {
    paintedFaces: [] as Array<{ faces: number[]; materialId: string | null }>,
    paintedGroups: [] as Array<{ ids: number[]; materialId: string | null }>,
    paintedSingle: [] as Array<{ faceId: number; materialId: string | null }>,
    strokes: 0,
    selectionFaces: [10, 11, 12] as number[],
    selectedGroupId: null as number | null,
    selectedGroupIds: [] as number[],
    activeMaterialId: 'tex-brick' as string | null,
    childGroupId: null as number | null,
  };
  const app = {
    index: {},
    ray: {},
    mouse: { x: 0, y: 0 },
    view: {
      setHoverFace() {},
    },
    get activeMaterialId() {
      return state.activeMaterialId;
    },
    get selection() {
      return { faces: state.selectionFaces, edges: [] };
    },
    get selectedGroupId() {
      return state.selectedGroupId;
    },
    get selectedGroupIds() {
      return state.selectedGroupIds;
    },
    pickChildGroup() {
      return state.childGroupId === null ? null : { id: state.childGroupId };
    },
    paintFaces(faces: readonly number[], materialId: string | null) {
      state.paintedFaces.push({ faces: [...faces], materialId });
    },
    paintFace(faceId: number, materialId: string | null) {
      state.paintedSingle.push({ faceId, materialId });
    },
    paintGroup(groupId: number, materialId: string | null) {
      state.paintedGroups.push({ ids: [groupId], materialId });
    },
    paintGroups(groupIds: readonly number[], materialId: string | null) {
      state.paintedGroups.push({ ids: [...groupIds], materialId });
    },
    endPaintStroke() {
      state.strokes++;
    },
  };
  return { app: app as unknown as App, state };
}

function pointerEvent(altKey = false): PointerEvent {
  return { altKey } as PointerEvent;
}

describe('Paint Bucket selected geometry', () => {
  it('paints every selected face when clicking inside the selection', () => {
    const { app, state } = makePaintApp();
    mocks.raycastFaces.mockReturnValue({ faceId: 11 });
    const tool = new PaintTool();

    tool.onPointerDown(app, pointerEvent());
    expect(state.paintedFaces).toEqual([{ faces: [10, 11, 12], materialId: 'tex-brick' }]);
    expect(state.paintedSingle).toEqual([]);

    tool.onPointerUp(app);
    expect(state.strokes).toBe(1);
  });

  it('clears every selected face with Alt-click', () => {
    const { app, state } = makePaintApp();
    mocks.raycastFaces.mockReturnValue({ faceId: 10 });
    const tool = new PaintTool();

    tool.onPointerDown(app, pointerEvent(true));
    expect(state.paintedFaces).toEqual([{ faces: [10, 11, 12], materialId: null }]);
  });

  it('paints only the clicked face when it is outside the selection', () => {
    const { app, state } = makePaintApp();
    mocks.raycastFaces.mockReturnValue({ faceId: 99 });
    const tool = new PaintTool();

    tool.onPointerDown(app, pointerEvent());
    expect(state.paintedFaces).toEqual([]);
    expect(state.paintedSingle).toEqual([{ faceId: 99, materialId: 'tex-brick' }]);
  });

  it('paints all selected groups together when clicking one of them', () => {
    const { app, state } = makePaintApp();
    state.selectionFaces = [];
    state.selectedGroupId = 4;
    state.selectedGroupIds = [3, 4];
    state.childGroupId = 4;
    const tool = new PaintTool();

    tool.onPointerDown(app, pointerEvent());
    expect(state.paintedGroups).toEqual([{ ids: [3, 4], materialId: 'tex-brick' }]);
  });

  it('paints the clicked group when another group stays selected', () => {
    const { app, state } = makePaintApp();
    state.selectionFaces = [];
    state.selectedGroupId = 4;
    state.selectedGroupIds = [4];
    state.childGroupId = 7;
    const tool = new PaintTool();

    tool.onPointerDown(app, pointerEvent());
    expect(state.paintedGroups).toEqual([{ ids: [7], materialId: 'tex-brick' }]);
    expect(state.paintedFaces).toEqual([]);
  });

  it('paints the clicked face even while a group selection is active', () => {
    const { app, state } = makePaintApp();
    state.selectionFaces = [];
    state.selectedGroupId = 4;
    state.selectedGroupIds = [4];
    mocks.raycastFaces.mockReturnValue({ faceId: 42 });
    const tool = new PaintTool();

    tool.onPointerDown(app, pointerEvent());
    expect(state.paintedSingle).toEqual([{ faceId: 42, materialId: 'tex-brick' }]);
    expect(state.paintedGroups).toEqual([]);
  });
});
