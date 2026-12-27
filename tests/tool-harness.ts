import { PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import {
  inferSnap,
  projectToScreen,
  rayFromClient,
  type SnapResult,
  type Viewport,
} from '../src/core/infer';
import { acceptsAlignmentSnap, findAlignmentSnap, type AxisDirections } from '../src/core/inference';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { ARC_SEGMENTS } from '../src/core/arc';
import { CIRCLE_SEGMENTS } from '../src/core/ops';
import { emptySelection, type SelectionView } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

const WORLD_AXES: AxisDirections = {
  x: V(1, 0, 0),
  y: V(0, 1, 0),
  z: V(0, 0, 1),
};

export interface ToolHarnessOptions {
  cameraPosition?: Vector3;
  lookAt?: Vector3;
  gridSnap?: boolean;
  lineChain?: boolean;
  anchors?: Vector3[];
  selection?: SelectionView;
  bevelAngle?: number;
  bevelRound?: boolean;
  bevelSegments?: number;
  circleSegments?: number;
  arcSegments?: number;
}

/**
 * Mock App for tool tests. Tools go through their normal snap, alignment snap,
 * preview and commit paths.
 */
export function makeToolHarness(model: Model, options: ToolHarnessOptions = {}) {
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.copy(options.cameraPosition ?? V(130, -170, 130));
  camera.lookAt(options.lookAt ?? V(0, 0, 0));
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
  const mouse = { x: 0, y: 0 };
  const ray = new Ray();
  const gridSnap = options.gridSnap ?? false;

  const state = {
    model,
    index: new ModelIndex(model),
    anchors: (options.anchors ?? []).map((point) => point.clone()),
    ghost: null as ModelIndex | null,
    previewLines: null as number[] | null,
    previewPolygon: null as Vector3[] | null,
    lastSnap: null as SnapResult | null,
    lastTip: null as string | null,
    lastFlash: null as string | null,
    lastHint: null as string | null,
    hoverFace: null as number | null,
    hoverEdge: null as [number, number] | null,
    selection: options.selection ?? emptySelection(),
  };

  const inferAlignmentSnap = (
    faceId: number | null = null,
    normal: Vector3 | null = null,
  ): SnapResult | null => {
    if (state.anchors.length === 0) return null;
    const inputs = state.anchors.map((point) => ({
      point: point.clone(),
      worldAxes: WORLD_AXES,
    }));
    const match = findAlignmentSnap(inputs, camera, vp, ray, mouse.x, mouse.y);
    if (!match) return null;
    const screen = projectToScreen(match.point, camera, vp);
    return {
      point: match.point,
      kind: match.kind,
      label: match.label,
      faceId,
      normal: normal ? normal.clone() : null,
      screen: { x: screen.x, y: screen.y },
      inference: {
        kind: match.kind,
        color: match.color,
        guides: match.guides,
      },
    };
  };

  const snap = (clientX = mouse.x, clientY = mouse.y): SnapResult | null => {
    const base = inferSnap(state.model, state.index, camera, vp, clientX, clientY, { gridSnap });
    const aligned = inferAlignmentSnap(base?.faceId ?? null, base?.normal ?? null);
    if (acceptsAlignmentSnap(aligned, base?.kind ?? null, gridSnap)) return aligned;
    return base;
  };

  const app = {
    get model() {
      return state.model;
    },
    get index() {
      return state.index;
    },
    get snapIndex() {
      return state.index;
    },
    get selection() {
      return state.selection;
    },
    setSelection(selection: SelectionView) {
      state.selection = selection;
    },
    selectedGroupId: null as number | null,
    selectedGroup: null,
    lineChain: options.lineChain ?? true,
    gridSnap,
    gridStep: 12,
    bevelAngle: options.bevelAngle ?? 45,
    bevelRound: options.bevelRound ?? false,
    bevelSegments: options.bevelSegments ?? 6,
    circleSegments: options.circleSegments ?? CIRCLE_SEGMENTS,
    arcSegments: options.arcSegments ?? ARC_SEGMENTS,
    localCamera: camera,
    mouse,
    ray,
    view: {
      camera,
      setGhost(ghost: ModelIndex | null) {
        state.ghost = ghost;
      },
      setPreviewLines(lines: number[] | null) {
        state.previewLines = lines ? [...lines] : null;
      },
      setPreviewPolygon(points: Vector3[] | null) {
        state.previewPolygon = points ? points.map((p) => p.clone()) : null;
      },
      setHoverFace(_index: ModelIndex, faceId: number | null) {
        state.hoverFace = faceId;
      },
      setHoverEdge(_index: ModelIndex, edge: [number, number] | null) {
        state.hoverEdge = edge;
      },
      setHoverEdges() {},
      setInferenceAnchors() {},
      setInferenceGuides() {},
    },
    get vp() {
      return vp;
    },
    activeFaceIdForSnap(faceId: number) {
      return state.index.faces.has(faceId) ? faceId : null;
    },
    inferAlignmentSnap,
    snap,
    showSnap(snapResult: SnapResult | null) {
      state.lastSnap = snapResult;
    },
    hideSnap() {
      state.lastSnap = null;
    },
    showTip(text: string) {
      state.lastTip = text;
    },
    hideTip() {
      state.lastTip = null;
    },
    flash(text: string) {
      state.lastFlash = text;
    },
    showHint(text: string) {
      state.lastHint = text;
      state.lastFlash = null;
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

  const setCursor = (world: Vector3, dx = 0, dy = 0): void => {
    const screen = projectToScreen(world, camera, vp);
    mouse.x = screen.x + dx;
    mouse.y = screen.y + dy;
    rayFromClient(mouse.x, mouse.y, camera, vp, ray);
  };

  return { app: app as unknown as App, state, setCursor };
}
