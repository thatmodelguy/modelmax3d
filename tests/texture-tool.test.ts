import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { projectToScreen, rayFromClient, type Viewport } from '../src/core/infer';
import { ModelIndex } from '../src/core/indexing';
import { mapTexturePoint, unmapPlanePoint } from '../src/core/meshGeometry';
import { Model } from '../src/core/model';
import { TextureTool } from '../src/tools/texture';

function makeFaceModel(): Model {
  const model = new Model();
  const ids = [
    [0, 0, 0],
    [48, 0, 0],
    [48, 48, 0],
    [0, 48, 0],
  ].map(([x, y, z]) => model.addVertex({ x, y, z }));
  model.addFace([ids], false, 1, 'wood');
  model.prune();
  return model;
}

function makeToolApp() {
  const model = makeFaceModel();
  const faceId = [...model.faces.keys()][0];
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 5000);
  camera.up.set(0, 0, 1);
  camera.position.set(40, -70, 90);
  camera.lookAt(24, 24, 0);
  camera.updateMatrixWorld(true);
  camera.updateProjectionMatrix();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const state = {
    model,
    index: new ModelIndex(model),
    activeTool: { id: 'select', hint: '' } as { id: string; hint: string },
    commits: [] as string[],
    setTools: [] as string[],
    tips: [] as string[],
    tip: null as string | null,
  };
  const view = {
    canvas: { style: { cursor: '' } },
    preview: null as {
      faceId: number | null;
      transform: number[] | null;
      tileWidth: number;
      tileHeight: number;
      materialId: string | null;
    } | null,
    lines: null as number[] | null,
    handles: null as Array<{ point: Vector3; color: string }> | null,
    cleared: 0,
    setTexturePreview(
      _index: unknown,
      faceIdValue: number | null,
      transform: readonly number[] | null,
      tileWidth: number,
      tileHeight: number,
      materialId: string | null,
    ) {
      view.preview = {
        faceId: faceIdValue,
        transform: transform ? [...transform] : null,
        tileWidth,
        tileHeight,
        materialId,
      };
    },
    clearTexturePreview() {
      view.preview = null;
      view.lines = null;
      view.handles = null;
      view.cleared++;
    },
    setPreviewLines(lines: number[] | null) {
      view.lines = lines ? [...lines] : null;
    },
    setTextureHandles(handles: Array<{ point: Vector3; color: string }> | null) {
      view.handles = handles ? handles.map((h) => ({ point: h.point.clone(), color: h.color })) : null;
    },
  };
  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    mouse: { x: 0, y: 0 },
    ray: new Ray(),
    localCamera: camera,
    vp,
    view,
    palette: {
      entries: new Map([
        [
          'wood',
          {
            kind: 'texture',
            tileWidth: 24,
            tileHeight: 12,
            opacity: 1,
            textures: { baseColor: {} },
          },
        ],
      ]),
    },
    scene: {
      activeGroup: { isLocked: false, defaultMaterial: null, parent: null },
      root: { defaultMaterial: null },
    },
    get activeTool() {
      return state.activeTool;
    },
    tools: {} as Record<string, { id: string; hint: string }>,
    commit(label: string, fn: (model: Model) => void) {
      const next = state.model.clone();
      fn(next);
      if (next.serialize() === state.model.serialize()) return false;
      state.model = next;
      state.index = new ModelIndex(next);
      state.commits.push(label);
      return true;
    },
    setTool(id: string) {
      state.setTools.push(id);
      state.activeTool = app.tools[id] ?? state.activeTool;
    },
    showTip(text: string) {
      state.tips.push(text);
      state.tip = text;
    },
    hideTip() {
      state.tip = null;
    },
    flash() {},
  };
  const tool = new TextureTool();
  app.tools = {
    select: { id: 'select', hint: '' },
    paint: { id: 'paint', hint: '' },
    texture: tool,
  };
  const setCursorAt = (point: Vector3) => {
    const screen = projectToScreen(point, camera, vp);
    app.mouse.x = screen.x;
    app.mouse.y = screen.y;
    rayFromClient(app.mouse.x, app.mouse.y, camera, vp, app.ray);
  };
  return { app: app as unknown as App, state, view, tool, faceId, camera, vp, setCursorAt };
}

function dragHandle(
  h: ReturnType<typeof makeToolApp>,
  handleIndex: number,
  target: Vector3,
): number[] {
  const { app, view, tool, setCursorAt } = h;
  const start = view.handles![handleIndex].point.clone();
  setCursorAt(start);
  tool.onMove(app);
  tool.onPointerDown(app);
  expect(view.canvas.style.cursor).toBe('grabbing');
  setCursorAt(target);
  tool.onMove(app);
  tool.onPointerUp(app);
  const transform = view.preview?.transform;
  expect(transform).not.toBeNull();
  return transform!;
}

describe('TextureTool', () => {
  it('shows a ghosted texture, tile outline and nine handles', () => {
    const h = makeToolApp();
    expect(h.tool.begin(h.app, h.faceId, 'paint')).toBe(true);
    expect(h.view.preview?.faceId).toBe(h.faceId);
    expect(h.view.preview?.materialId).toBe('wood');
    expect(h.view.preview?.transform).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    expect(h.view.preview?.tileWidth).toBe(24);
    expect(h.view.preview?.tileHeight).toBe(12);
    // Four outline edges plus the stem to the rotation handle.
    expect(h.view.lines?.length).toBe(5 * 6);
    expect(h.view.handles).toHaveLength(9);
  });

  it('uniformly scales from a corner handle and commits on Enter', () => {
    const h = makeToolApp();
    h.state.activeTool = h.app.tools.texture;
    expect(h.tool.begin(h.app, h.faceId, 'paint')).toBe(true);
    // Tile bounds are [12, 36] x [18, 30] around the face center.
    // Corner c11 (36, 30) moves to the face center: scale 0.5 around c00.
    const transform = dragHandle(h, 2, new Vector3(24, 24, 0));
    const moved = mapTexturePoint(transform, 36, 30);
    expect(moved.x).toBeCloseTo(24, 5);
    expect(moved.y).toBeCloseTo(24, 5);
    const pivot = mapTexturePoint(transform, 12, 18);
    expect(pivot.x).toBeCloseTo(12, 5);
    expect(pivot.y).toBeCloseTo(18, 5);
    expect(h.state.commits).toEqual([]);
    expect(h.tool.onKeyDown(h.app, { key: 'Enter' } as KeyboardEvent)).toBe(true);
    expect(h.state.commits).toEqual(['Position Texture']);
    const face = [...h.state.model.faces.values()][0];
    expect(face.uvTransform).toBeDefined();
    const committed = mapTexturePoint(face.uvTransform!, 36, 30);
    expect(committed.x).toBeCloseTo(24, 5);
    expect(committed.y).toBeCloseTo(24, 5);
    expect(h.state.activeTool.id).toBe('paint');
    expect(h.state.setTools[h.state.setTools.length - 1]).toBe('paint');
    expect(h.view.preview).toBeNull();
    expect(h.view.canvas.style.cursor).toBe('');
  });

  it('stretches one texture axis from an edge midpoint handle', () => {
    const h = makeToolApp();
    expect(h.tool.begin(h.app, h.faceId, 'select')).toBe(true);
    // Right edge midpoint (36, 24) dragged to x = 42.
    const transform = dragHandle(h, 4, new Vector3(42, 24, 0));
    const right = mapTexturePoint(transform, 36, 18);
    expect(right.x).toBeCloseTo(42, 5);
    expect(right.y).toBeCloseTo(18, 5);
    const unchanged = mapTexturePoint(transform, 12, 30);
    expect(unchanged.x).toBeCloseTo(12, 5);
    expect(unchanged.y).toBeCloseTo(30, 5);
    expect(mapTexturePoint(transform, 36, 30).x).toBeCloseTo(42, 5);
    expect(mapTexturePoint(transform, 36, 30).y).toBeCloseTo(30, 5);
    expect(h.state.tips[h.state.tips.length - 1]).toBe('Width 125%');
  });

  it('keeps a corner handle under the pointer on a projective face', () => {
    const h = makeToolApp();
    const face = [...h.state.model.faces.values()][0];
    const projective = [1, 0, 0.002, 0, 1, 0, 0, 0, 1];
    face.uvTransform = projective.slice();
    expect(h.tool.begin(h.app, h.faceId, 'select')).toBe(true);
    const tex = unmapPlanePoint(projective, 24, 24);
    const u0 = tex.x - 12;
    const u1 = tex.x + 12;
    const v0 = tex.y - 6;
    const v1 = tex.y + 6;
    // A projective map sends this texture diagonal to a plane line. The tile
    // center is half scale around the opposite corner (u0, v0).
    const target = mapTexturePoint(projective, (u0 + u1) / 2, (v0 + v1) / 2);
    const transform = dragHandle(h, 2, new Vector3(target.x, target.y, 0));
    const moved = mapTexturePoint(transform, u1, v1);
    expect(moved.x).toBeCloseTo(target.x, 5);
    expect(moved.y).toBeCloseTo(target.y, 5);
    const pivot = mapTexturePoint(transform, u0, v0);
    const startPivot = mapTexturePoint(projective, u0, v0);
    expect(pivot.x).toBeCloseTo(startPivot.x, 5);
    expect(pivot.y).toBeCloseTo(startPivot.y, 5);
  });

  it('moves the texture by dragging inside the tile', () => {
    const h = makeToolApp();
    expect(h.tool.begin(h.app, h.faceId, 'select')).toBe(true);
    h.setCursorAt(new Vector3(24, 24, 0));
    h.tool.onMove(h.app);
    h.tool.onPointerDown(h.app);
    h.setCursorAt(new Vector3(30, 27, 0));
    h.tool.onMove(h.app);
    h.tool.onPointerUp(h.app);
    const transform = h.view.preview!.transform!;
    const origin = mapTexturePoint(transform, 0, 0);
    expect(origin.x).toBeCloseTo(6, 5);
    expect(origin.y).toBeCloseTo(3, 5);
    const face = [...h.state.model.faces.values()][0];
    expect(face.uvTransform).toBeUndefined();
    expect(h.tool.onKeyDown(h.app, { key: 'Enter' } as KeyboardEvent)).toBe(true);
    expect(h.state.commits).toEqual(['Position Texture']);
    const nextFace = [...h.state.model.faces.values()][0];
    const committed = mapTexturePoint(nextFace.uvTransform!, 0, 0);
    expect(committed.x).toBeCloseTo(6, 5);
    expect(committed.y).toBeCloseTo(3, 5);
  });

  it('rotates the texture from the rotation handle and cancels with Esc', () => {
    const h = makeToolApp();
    expect(h.tool.begin(h.app, h.faceId, 'select')).toBe(true);
    // Rotation handle starts above the tile center (24, 24). Drag it to the
    // right of the center for a -90 degree turn.
    const transform = dragHandle(h, 8, new Vector3(33.6, 24, 0));
    const center = mapTexturePoint(transform, 24, 24);
    expect(center.x).toBeCloseTo(24, 5);
    expect(center.y).toBeCloseTo(24, 5);
    const rightEdge = mapTexturePoint(transform, 36, 24);
    expect(rightEdge.x).toBeCloseTo(24, 5);
    expect(rightEdge.y).toBeCloseTo(12, 5);
    expect(h.state.tips[h.state.tips.length - 1]).toBe('Rotate -90°');
    h.tool.onCancel(h.app);
    expect(h.state.commits).toEqual([]);
    expect(h.state.activeTool.id).toBe('select');
    expect(h.view.preview).toBeNull();
  });

  it('does not add a commit when Enter is pressed without a change', () => {
    const h = makeToolApp();
    expect(h.tool.begin(h.app, h.faceId, 'select')).toBe(true);
    expect(h.tool.onKeyDown(h.app, { key: 'Enter' } as KeyboardEvent)).toBe(true);
    expect(h.state.commits).toEqual([]);
    expect(h.state.activeTool.id).toBe('select');
    expect(h.view.preview).toBeNull();
  });

  it('clears the preview when another tool takes over', () => {
    const h = makeToolApp();
    expect(h.tool.begin(h.app, h.faceId, 'select')).toBe(true);
    h.tool.deactivate(h.app);
    expect(h.view.preview).toBeNull();
    expect(h.view.lines).toBeNull();
    expect(h.view.handles).toBeNull();
    expect(h.view.canvas.style.cursor).toBe('');
  });
});
