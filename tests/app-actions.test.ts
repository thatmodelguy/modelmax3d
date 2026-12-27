import { afterEach, describe, expect, it, vi } from 'vitest';
import { Box3, Matrix4, Object3D, PerspectiveCamera, Ray, Texture, TextureLoader, Vector3 } from 'three';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';
import { App } from '../src/app';
import { History } from '../src/core/history';
import { ArrayTool } from '../src/tools/array';
import { MoveTool } from '../src/tools/move';
import { PasteTool } from '../src/tools/paste';
import { ScaleFigureTool } from '../src/tools/scaleFigure';
import { SelectTool } from '../src/tools/select';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { flipAround } from '../src/core/flip';
import { addBox } from '../src/core/ops';
import { pushPull } from '../src/core/pushpull';
import { Scene, faceMaterial, visibleNodeBounds, type GroupNode } from '../src/core/scene';
import { EXPORT_UNITS, exportConversionMatrix, type ExportUnit } from '../src/core/exportModel';
import { TexturePalette, type TextureEntry } from '../src/view/textures';
import {
  transformTrianglesForRender,
  triNormals,
  triPositions,
} from '../src/view/geometry';
import { MIN_CAMERA_DISTANCE, emptySelection, type RenderNode } from '../src/view/view';
import { InferenceState } from '../src/core/inference';
import { projectToScreen, rayFromClient } from '../src/core/infer';
import { create } from 'openskp';
import { importSkpToScene } from '../src/core/skpImport';
import { bytesToBase64, parseProjectFile } from '../src/core/projectFile';
import type {
  DesktopBridge,
  DesktopExportRequest,
  DesktopMenuAction,
} from '../src/app/desktopBridge';
import {
  DEFAULT_WINDOW_PARAMS,
  WINDOW_NUMERIC_KEYS,
  WINDOW_TOGGLE_KEYS,
  insertWindowComponent,
  updateWindowComponent,
  windowParamsFromNode,
  type WindowParams,
} from '../src/core/window';
import {
  confirmImportDialog as confirmImportDialogChanges,
  openImportDialog as showImportDialog,
  previewImportFiles as previewImportDialogFiles,
  type ImportDialogHost,
} from '../src/app/importDialog';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

class FakeElement {
  children: FakeElement[] = [];
  className = '';
  textContent = '';
  title = '';
  value = '';
  files: Array<{ name: string }> = [];
  type = '';
  href = '';
  download = '';
  disabled = false;
  checked = false;
  offsetWidth = 150;
  dataset: Record<string, string> = {};
  style: Record<string, unknown> & { setProperty(name: string, value: string): void } = {
    setProperty(name: string, value: string) {
      this[name] = value;
    },
  };
  private classes = new Set<string>();
  private listeners = new Map<string, Array<(event: unknown) => void>>();
  classList = {
    add: (...names: string[]) => {
      for (const name of names) this.classes.add(name);
    },
    remove: (...names: string[]) => {
      for (const name of names) this.classes.delete(name);
    },
    contains: (name: string) => this.classes.has(name),
    toggle: (name: string, force?: boolean) => {
      if (force === undefined) {
        if (this.classes.has(name)) {
          this.classes.delete(name);
          return false;
        }
        this.classes.add(name);
        return true;
      }
      if (force) this.classes.add(name);
      else this.classes.delete(name);
      return force;
    },
  };

  constructor(public readonly tagName: string) {}

  get valueAsNumber(): number {
    return this.value.trim() === '' ? Number.NaN : Number(this.value);
  }

  append(...nodes: FakeElement[]): void {
    for (const node of nodes) this.children.push(node);
  }

  appendChild(node: FakeElement): FakeElement {
    this.children.push(node);
    return node;
  }

  replaceChildren(...nodes: FakeElement[]): void {
    this.children = [...nodes];
  }

  addEventListener(type: string, listener: (event: unknown) => void): void {
    const list = this.listeners.get(type);
    if (list) list.push(listener);
    else this.listeners.set(type, [listener]);
  }

  querySelectorAll(selector: string): FakeElement[] {
    const attr = selector.startsWith('[') && selector.endsWith(']') ? selector.slice(1, -1) : '';
    const key = attr.replace(/^data-/, '').replace(/-([a-z])/g, (_m, ch: string) => ch.toUpperCase());
    if (!key) return [];
    return this.children.filter(
      (child) => (child.dataset as Record<string, string>)[key] !== undefined,
    );
  }

  setAttribute(): void {}
  blur(): void {}
  remove(): void {}

  getBoundingClientRect(): {
    left: number;
    top: number;
    right: number;
    bottom: number;
    width: number;
    height: number;
  } {
    return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
  }

  dispatch(type: string, event: Record<string, unknown> = {}): void {
    for (const listener of this.listeners.get(type) ?? []) {
      listener({ preventDefault() {}, stopPropagation() {}, ...event });
    }
  }

  click(options: { shiftKey?: boolean } = {}): void {
    this.dispatch('click', { shiftKey: options.shiftKey ?? false });
  }
}

function addCubeMesh(model: Model, size = 10): void {
  addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), size, size, size);
  model.prune();
}

function makeNestedOuterComponents(scene: Scene) {
  const inner = scene.createDefinition('Inner', true, new Model());
  addCubeMesh(inner.mesh, 4);
  const child = scene.addComponentInstance(scene.root, inner.defId)!;
  const outerA = scene.makeComponent(
    scene.root,
    { faces: [], looseEdges: [], childIds: [child.id] },
    { name: 'Outer' },
  )!;
  const outerB = scene.addComponentInstance(scene.root, outerA.defId)!;
  return { outerA, outerB };
}

function makeOuterWithRemoveAndKeep(scene: Scene) {
  const removeDef = scene.createDefinition('Remove Child', true, new Model());
  addCubeMesh(removeDef.mesh, 4);
  const keepDef = scene.createDefinition('Keep', true, new Model());
  addCubeMesh(keepDef.mesh, 4);
  const removeNode = scene.addComponentInstance(scene.root, removeDef.defId, {
    name: 'Remove',
  })!;
  const keepNode = scene.addComponentInstance(scene.root, keepDef.defId, {
    name: 'Keep',
  })!;
  const outerA = scene.makeComponent(
    scene.root,
    { faces: [], looseEdges: [], childIds: [removeNode.id, keepNode.id] },
    { name: 'Outer' },
  )!;
  const outerB = scene.addComponentInstance(scene.root, outerA.defId)!;
  return { outerA, outerB };
}

interface AppHarness {
  app: App;
  undoBtn: FakeElement;
  redoBtn: FakeElement;
  hintEl: FakeElement;
  componentLibraryEl: FakeElement;
  groupListEl: FakeElement;
  purgeUnusedBtn: FakeElement;
  replaceDialog: FakeElement;
  replaceDefinitionSelect: FakeElement;
  replaceConfirmBtn: FakeElement;
  contextMenuEl: FakeElement;
  contextIntersectBtn: FakeElement;
  contextTextureResetBtn: FakeElement;
  flipMenuButtons: Record<'x' | 'y' | 'z', FakeElement>;
  controls: {
    enableZoom: boolean;
    target: Vector3;
    minDistance: number;
    maxDistance: number;
    update(): void;
  };
  renderNodes: () => RenderNode[];
  ghost: () => ModelIndex | null;
  figure: () => { visible: boolean; position: Vector3 };
  scaleFigureBtn: FakeElement;
  placeFigureBtn: FakeElement;
  importProgressEl: FakeElement;
  importProgressTitleEl: FakeElement;
  importProgressPercentEl: FakeElement;
  importProgressTrackEl: FakeElement;
  importProgressFillEl: FakeElement;
  importProgressDetailEl: FakeElement;
  body: FakeElement;
  exportDialog: FakeElement;
  exportNameInput: FakeElement;
  exportScopeInput: FakeElement;
  exportFormatInput: FakeElement;
  exportUnitsInput: FakeElement;
  exportTextureFormatInput: FakeElement;
  exportIncludeHiddenInput: FakeElement;
  exportHelpEl: FakeElement;
  exportErrorEl: FakeElement;
}

function makeAppHarness(scene: Scene): AppHarness {
  const elementsById = new Map<string, FakeElement>();
  const body = new FakeElement('body');
  vi.stubGlobal('document', {
    createElement: (tag: string) => new FakeElement(tag),
    createTextNode: (text: string) => {
      const node = new FakeElement('#text');
      node.textContent = text;
      return node;
    },
    getElementById: (id: string) => elementsById.get(id) ?? null,
    body,
  });
  vi.stubGlobal('window', {
    setTimeout: () => 1,
    clearTimeout: () => {},
  });
  FakeImportWorker.auto = true;
  FakeImportWorker.instances = [];
  vi.stubGlobal('Worker', FakeImportWorker);

  const camera = new PerspectiveCamera(45, 800 / 600, 0.5, 20000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const controls = {
    enableZoom: true,
    target: new Vector3(),
    minDistance: 0,
    maxDistance: 0,
    update() {},
  };
  let renderedNodes: RenderNode[] = [];
  let ghostIndex: ModelIndex | null = null;
  let figureVisible = false;
  const figurePosition = new Vector3();
  const view = {
    camera,
    controls,
    canvas: new FakeElement('canvas'),
    setActiveTransform() {},
    updateScene(nodes: RenderNode[]) {
      renderedNodes = nodes;
    },
    setSelection() {},
    setGroupBox() {},
    setPivot() {},
    setGhost(index: ModelIndex | null) {
      ghostIndex = index;
    },
    setPreviewLines() {},
    setPreviewPolygon() {},
    setHoverFace() {},
    setHoverEdge() {},
    setHoverEdges() {},
    setInferenceGuides() {},
    setInferenceAnchors() {},
    setSelectionPreview() {},
    clearTexturePreview() {},
    setScaleFigureVisible(visible: boolean) {
      figureVisible = visible;
    },
    setScaleFigurePosition(position: Vector3) {
      figurePosition.copy(position);
    },
  };

  const app = Object.create(App.prototype) as App;
  const raw = app as unknown as Record<string, unknown>;
  const index = new ModelIndex(scene.root.mesh);
  const hintEl = new FakeElement('div');
  const undoBtn = new FakeElement('button');
  const redoBtn = new FakeElement('button');
  const componentLibraryEl = new FakeElement('div');
  const groupListEl = new FakeElement('div');
  const purgeUnusedBtn = new FakeElement('button');
  const replaceDialog = new FakeElement('div');
  const replaceDefinitionSelect = new FakeElement('select');
  const replaceErrorEl = new FakeElement('div');
  const replaceConfirmBtn = new FakeElement('button');
  replaceDialog.classList.add('hidden');
  elementsById.set('purgeUnusedBtn', purgeUnusedBtn);
  elementsById.set('makeUniqueSelectedBtn', new FakeElement('button'));
  elementsById.set('replaceSelectedBtn', new FakeElement('button'));
  elementsById.set('replaceDialogClose', new FakeElement('button'));
  elementsById.set('replaceCancel', new FakeElement('button'));
  elementsById.set('replaceConfirm', replaceConfirmBtn);
  const selectTool = {
    id: 'select',
    name: 'Select',
    measurementLabel: null,
    hint: 'Ready',
    onMove() {},
    onPointerDown() {},
  };
  const texturePanel = new FakeElement('div');
  const texturePanelBtn = new FakeElement('button');
  const scaleFigureBtn = new FakeElement('button');
  const placeFigureBtn = new FakeElement('button');
  const measureBox = new FakeElement('div');
  const measureLabel = new FakeElement('span');
  const measureInput = new FakeElement('input');
  const modifierBadge = new FakeElement('span');
  const importProgressEl = new FakeElement('div');
  importProgressEl.classList.add('hidden');
  const importProgressTitleEl = new FakeElement('span');
  const importProgressPercentEl = new FakeElement('span');
  const importProgressTrackEl = new FakeElement('div');
  const importProgressFillEl = new FakeElement('div');
  const importProgressDetailEl = new FakeElement('div');
  const importSkpBtn = new FakeElement('button');
  const exportDialog = new FakeElement('div');
  exportDialog.classList.add('hidden');
  const exportNameInput = new FakeElement('input');
  const exportScopeInput = new FakeElement('select');
  exportScopeInput.value = 'all';
  const exportFormatInput = new FakeElement('select');
  exportFormatInput.value = 'obj';
  const exportUnitsInput = new FakeElement('select');
  exportUnitsInput.value = 'in';
  const exportTextureFormatInput = new FakeElement('select');
  exportTextureFormatInput.value = 'png';
  const exportIncludeHiddenInput = new FakeElement('input');
  const exportHelpEl = new FakeElement('p');
  elementsById.set('exportHelp', exportHelpEl);
  const exportErrorEl = new FakeElement('div');
  const contextMenuEl = new FakeElement('div');
  contextMenuEl.classList.add('hidden');
  const contextIntersectBtn = new FakeElement('button');
  contextIntersectBtn.classList.add('hidden');
  const contextTexturePositionBtn = new FakeElement('button');
  const contextTextureRotateBtn = new FakeElement('button');
  const contextTextureResetBtn = new FakeElement('button');
  contextTexturePositionBtn.classList.add('hidden');
  contextTextureRotateBtn.classList.add('hidden');
  contextTextureResetBtn.classList.add('hidden');
  const contextFlipSubmenuEl = new FakeElement('div');
  const flipMenuButtons = {
    x: new FakeElement('button'),
    y: new FakeElement('button'),
    z: new FakeElement('button'),
  };
  for (const axis of ['x', 'y', 'z'] as const) {
    flipMenuButtons[axis].dataset.flipAxis = axis;
    contextFlipSubmenuEl.append(flipMenuButtons[axis]);
  }

  Object.assign(raw, {
    scene,
    history: new History(),
    index,
    snapIndex: index,
    pickIndex: index,
    activePickIndex: index,
    pickFaceMap: new Map(),
    activePickFaceMap: new Map(),
    snapFaceMap: new Map(),
    clipboard: null,
    selectedGroupId: null,
    selectedGroupIds: [],
    selection: emptySelection(),
    view,
    palette: new TexturePalette(),
    tools: { select: selectTool, paste: new PasteTool(), scaleFigure: new ScaleFigureTool() },
    toolButtons: [],
    activeTool: selectTool,
    activeMaterialId: null,
    localCamera: new PerspectiveCamera(45, 1, 0.5, 20000),
    activeWorld: new Matrix4(),
    activeInverse: new Matrix4(),
    ray: new Ray(),
    inference: new InferenceState(),
    inferenceTimer: null,
    mouse: { x: 0, y: 0 },
    gridSnap: false,
    gridUnit: 'feet',
    scaleFigureVisible: false,
    scaleFigurePosition: new Vector3(),
    scaleFigureStart: null,
    scaleFigureReturnTool: null,
    pivotMode: 'selection',
    pivotPoint: null,
    pickingPivot: false,
    groupPickMode: false,
    paintRotation: 0,
    paintStroke: null,
    paintStrokeFaces: new Set<number>(),
    shadeDrag: null,
    flashTimer: null,
    hintEl,
    undoBtn,
    redoBtn,
    snapDot: new FakeElement('span'),
    snapLabel: new FakeElement('span'),
    selectBox: new FakeElement('div'),
    measureTip: new FakeElement('div'),
    measureBox,
    measureLabel,
    measureInput,
    modifierBadge,
    importSkpBtn,
    importProgressEl,
    importProgressTitleEl,
    importProgressPercentEl,
    importProgressTrackEl,
    importProgressFillEl,
    importProgressDetailEl,
    exportDialog,
    exportNameInput,
    exportScopeInput,
    exportFormatInput,
    exportUnitsInput,
    exportTextureFormatInput,
    exportIncludeHiddenInput,
    exportErrorEl,
    projectName: 'model',
    recentProjects: [],
    customCategories: [],
    skpImporting: false,
    texturePanel,
    texturePanelBtn,
    scaleFigureBtn,
    placeFigureBtn,
    groupContextLabel: new FakeElement('span'),
    exitGroupBtn: new FakeElement('button'),
    componentLibraryEl,
    groupListEl,
    replaceDialog,
    replaceDefinitionSelect,
    replaceErrorEl,
    replaceTargetIds: [],
    contextMenuEl,
    contextFlipSubmenuEl,
    contextIntersectBtn,
    contextTexturePositionBtn,
    contextTextureRotateBtn,
    contextTextureResetBtn,
    contextFaceId: null,
    updateToolOptionsUI: () => {},
    updatePivotMarker: () => {},
    updateAxisWidget: () => {},
  });
  const bindings = app as unknown as {
    bindGroupActionButtons(): void;
    bindContextMenuItems(): void;
  };
  bindings.bindGroupActionButtons();
  bindings.bindContextMenuItems();

  app.rebuild();
  return {
    app,
    undoBtn,
    redoBtn,
    hintEl,
    componentLibraryEl,
    groupListEl,
    purgeUnusedBtn,
    replaceDialog,
    replaceDefinitionSelect,
    replaceConfirmBtn,
    contextMenuEl,
    contextIntersectBtn,
    contextTextureResetBtn,
    flipMenuButtons,
    controls,
    renderNodes: () => renderedNodes,
    ghost: () => ghostIndex,
    figure: () => ({ visible: figureVisible, position: figurePosition }),
    scaleFigureBtn,
    placeFigureBtn,
    importProgressEl,
    importProgressTitleEl,
    importProgressPercentEl,
    importProgressTrackEl,
    importProgressFillEl,
    importProgressDetailEl,
    body,
    exportDialog,
    exportNameInput,
    exportScopeInput,
    exportFormatInput,
    exportUnitsInput,
    exportTextureFormatInput,
    exportIncludeHiddenInput,
    exportHelpEl,
    exportErrorEl,
  };
}

function descendText(el: FakeElement): string {
  return [el.textContent, ...el.children.map(descendText)].filter(Boolean).join(' ');
}

function hasClass(el: FakeElement, name: string): boolean {
  return el.className.split(/\s+/).includes(name);
}

function findByClass(el: FakeElement, className: string): FakeElement | undefined {
  if (hasClass(el, className)) return el;
  for (const child of el.children) {
    const found = findByClass(child, className);
    if (found) return found;
  }
  return undefined;
}

function rowForName(h: AppHarness, name: string): FakeElement {
  const row = h.groupListEl.children.find((candidate) => {
    const nameBtn = candidate.children.find((child) => hasClass(child, 'group-name-btn'));
    const text = nameBtn?.textContent ?? '';
    return text === name || text === `${name} (Component)`;
  });
  if (!row) throw new Error(`No group row for ${name}`);
  return row;
}

function groupNameButton(h: AppHarness, name: string): FakeElement {
  const button = rowForName(h, name).children.find((child) => hasClass(child, 'group-name-btn'));
  if (!button) throw new Error(`No name button on row ${name}`);
  return button;
}

function rowActionButton(h: AppHarness, name: string, label: string): FakeElement {
  const actions = rowForName(h, name).children.find((child) =>
    hasClass(child, 'group-row-actions'),
  );
  const button = actions?.children.find((child) => child.textContent === label);
  if (!button) throw new Error(`No ${label} button on row ${name}`);
  return button;
}

function selectRows(h: AppHarness, ...names: string[]): void {
  const [first, ...rest] = names;
  groupNameButton(h, first).click();
  for (const name of rest) groupNameButton(h, name).click({ shiftKey: true });
}

function confirmArray(h: AppHarness, count: number, endOffset: Vector3): void {
  let snapPoint = V(0, 0, 0);
  (h.app as unknown as { snap: () => unknown }).snap = () => ({
    point: snapPoint.clone(),
    kind: 'grid',
    label: 'Point',
    faceId: null,
    normal: null,
    screen: { x: 0, y: 0 },
  });
  const tool = new ArrayTool();
  tool.activate();
  tool.onPointerDown(h.app);
  snapPoint = endOffset.clone();
  tool.onSubmit(h.app, String(count));
  tool.onPointerDown(h.app);
}

function placePasteAt(h: AppHarness, point: Vector3): void {
  (h.app as unknown as { snap: () => unknown }).snap = () => ({
    point: point.clone(),
    kind: 'grid',
    label: 'Point',
    faceId: null,
    normal: null,
    screen: { x: 0, y: 0 },
  });
  h.app.activeTool.onMove(h.app);
  h.app.activeTool.onPointerDown(h.app, { button: 0 } as PointerEvent);
}

function pressKey(
  h: AppHarness,
  key: string,
  modifiers: {
    ctrlKey?: boolean;
    metaKey?: boolean;
    altKey?: boolean;
    shiftKey?: boolean;
    repeat?: boolean;
  } = {},
): boolean {
  let prevented = false;
  const event = {
    key,
    ctrlKey: modifiers.ctrlKey ?? false,
    metaKey: modifiers.metaKey ?? false,
    altKey: modifiers.altKey ?? false,
    shiftKey: modifiers.shiftKey ?? false,
    repeat: modifiers.repeat ?? false,
    target: null,
    preventDefault() {
      prevented = true;
    },
  };
  (h.app as unknown as { onKeyDown(event: KeyboardEvent): void }).onKeyDown(
    event as unknown as KeyboardEvent,
  );
  return prevented;
}

function makeImportSkpBytes(): Uint8Array {
  const builder = create();
  builder.addGroup(
    (def) => {
      def.addFace([
        [0, 0, 0],
        [4, 0, 0],
        [0, 4, 0],
      ]);
    },
    { name: 'Hidden Far', translation: [1000, 0, 0], hidden: true },
  );
  builder.addFace([
    [0, 0, 0],
    [10, 0, 0],
    [0, 10, 0],
  ]);
  return builder.toBytes();
}

function fakeSkpFile(name: string, bytes: Uint8Array): File {
  const data = bytes.slice().buffer;
  return {
    name,
    size: bytes.byteLength,
    arrayBuffer: async () => data,
  } as unknown as File;
}

class FakeImportWorker {
  static auto = true;
  static instances: FakeImportWorker[] = [];
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  terminated = false;

  constructor(
    public readonly url: URL | string,
    public readonly options?: WorkerOptions,
  ) {
    FakeImportWorker.instances.push(this);
  }

  postMessage(message: unknown): void {
    const request = message as { type?: string; buffer?: ArrayBuffer };
    if (request.type !== 'import' || !request.buffer) return;
    if (!FakeImportWorker.auto) return;
    queueMicrotask(() => {
      if (this.terminated) return;
      try {
        const result = importSkpToScene(new Uint8Array(request.buffer!));
        const { scene, materials, ...stats } = result;
        this.emit({ type: 'done', serializedScene: scene.serialize(), stats, materials });
      } catch (error) {
        this.emit({ type: 'error', message: error instanceof Error ? error.message : String(error) });
      }
    });
  }

  emit(data: unknown): void {
    this.onmessage?.({ data } as MessageEvent);
  }

  terminate(): void {
    this.terminated = true;
  }
}

function addLShape(mesh: Model): void {
  addBox(mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 20, 6, 4);
  addBox(mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 6, 24, 4);
  mesh.prune();
}

function nodeWorldBounds(node: GroupNode) {
  const box = node.localBounds()!;
  const world = node.worldTransform();
  const min = V(Infinity, Infinity, Infinity);
  const max = V(-Infinity, -Infinity, -Infinity);
  for (const x of [box.min.x, box.max.x]) {
    for (const y of [box.min.y, box.max.y]) {
      for (const z of [box.min.z, box.max.z]) {
        const p = V(x, y, z).applyMatrix4(world);
        min.min(p);
        max.max(p);
      }
    }
  }
  return { min, max, center: min.clone().add(max).multiplyScalar(0.5) };
}

function expectBoxFacesOutward(model: GroupNode['mesh'], world: Matrix4): void {
  const index = new ModelIndex(model);
  const positions = triPositions(index);
  const normals = triNormals(index);
  const rendered = transformTrianglesForRender(positions, normals, world);
  const box = new ModelIndex(model);
  const center = new Vector3();
  for (const v of box.model.vertices.values()) center.add(V(v.x, v.y, v.z));
  center.multiplyScalar(1 / Math.max(1, box.model.vertices.size)).applyMatrix4(world);
  for (let i = 0; i + 8 < rendered.positions.length; i += 9) {
    const a = V(rendered.positions[i], rendered.positions[i + 1], rendered.positions[i + 2]);
    const b = V(rendered.positions[i + 3], rendered.positions[i + 4], rendered.positions[i + 5]);
    const c = V(rendered.positions[i + 6], rendered.positions[i + 7], rendered.positions[i + 8]);
    const geo = b.clone().sub(a).cross(c.clone().sub(a));
    const normal = V(rendered.normals![i], rendered.normals![i + 1], rendered.normals![i + 2]);
    expect(geo.dot(normal)).toBeGreaterThan(0);
    const centroid = a.clone().add(b).add(c).multiplyScalar(1 / 3);
    expect(geo.dot(centroid.sub(center))).toBeGreaterThan(0);
  }
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('App group and component actions', () => {
  it('copies and pastes a group in place with an independent definition', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 12);
    const h = makeAppHarness(scene);

    h.app.selectGroupNode(source.id);
    h.app.copySelection();
    h.app.pasteInPlace();

    const current = h.app.scene;
    expect(current.root.children).toHaveLength(2);
    const pasted = current.root.children.find((child) => child.id !== source.id)!;
    const original = current.findGroup(source.id)!;
    expect(pasted).toBeDefined();
    expect(pasted.name).toBe('Box');
    expect(pasted.defId).not.toBe(original.defId);
    expect(pasted.mesh).not.toBe(original.mesh);
    expect(pasted.mesh.faces.size).toBe(6);
    expect(original.mesh.faces.size).toBe(6);
    expect(h.app.selectedGroupId).toBe(pasted.id);
    expect(h.app.selectedGroupIds).toEqual([pasted.id]);
    expect(h.groupListEl.children.some((row) => row.classList.contains('active'))).toBe(true);
  });

  it('copies a component and pastes it linked into another group context', () => {
    const scene = new Scene();
    const def = scene.createDefinition('Bolt', true, new Model());
    addCubeMesh(def.mesh, 6);
    const source = scene.addComponentInstance(scene.root, def.defId, {
      name: 'Bolt 1',
      localTransform: new Matrix4().makeTranslation(10, 0, 0),
    })!;
    const assembly = scene.addGroup(scene.root, 'Assembly');
    assembly.localTransform = new Matrix4().makeTranslation(5, 2, 0);
    const h = makeAppHarness(scene);

    h.app.selectGroupNode(source.id);
    h.app.copySelection();
    h.app.selectGroupNode(assembly.id);
    h.app.enterGroup(assembly.id);
    h.app.pasteInPlace();

    const currentAssembly = h.app.scene.findGroup(assembly.id)!;
    expect(currentAssembly.children).toHaveLength(1);
    const pasted = currentAssembly.children[0];
    expect(pasted.name).toBe('Bolt 1');
    expect(pasted.defId).toBe(def.defId);
    expect(pasted.mesh).toBe(h.app.scene.getDefinition(def.defId)!.mesh);
    expect(h.app.scene.findGroup(source.id)!.mesh).toBe(pasted.mesh);
    expect(pasted.localTransform.elements[12]).toBeCloseTo(5, 6);
    expect(pasted.localTransform.elements[13]).toBeCloseTo(-2, 6);
    const world = pasted.worldTransform();
    expect(world.elements[12]).toBeCloseTo(10, 6);
    expect(world.elements[13]).toBeCloseTo(0, 6);
    expect(h.app.selectedGroupId).toBe(pasted.id);
    expect(pasted.mesh.faces.size).toBe(6);
  });

  it('shows a paste preview at the cursor and places the copy on click', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 8);
    source.localTransform = new Matrix4().makeTranslation(5, 6, 0);
    const h = makeAppHarness(scene);

    h.app.selectGroupNode(source.id);
    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    let snapPoint = V(20, 30, 0);
    (h.app as unknown as { snap: () => unknown }).snap = () => ({
      point: snapPoint.clone(),
      kind: 'grid',
      label: 'Point',
      faceId: null,
      normal: null,
      screen: { x: 0, y: 0 },
    });
    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(1);
    expect(h.ghost()).not.toBeNull();
    const firstGhost = h.ghost()!;

    snapPoint = V(40, 50, 0);
    h.app.activeTool.onMove(h.app);
    expect(h.app.scene.root.children).toHaveLength(1);
    expect(h.ghost()).not.toBeNull();
    expect(h.ghost()).not.toBe(firstGhost);
    const ghostMin = V(Infinity, Infinity, Infinity);
    for (const vertex of h.ghost()!.model.vertices.values()) {
      ghostMin.min(V(vertex.x, vertex.y, vertex.z));
    }
    expect(ghostMin.distanceTo(V(40, 50, 0))).toBeLessThan(1e-6);

    h.app.activeTool.onPointerDown(h.app, { button: 0 } as PointerEvent);
    expect(h.app.scene.root.children).toHaveLength(2);
    const pasted = h.app.scene.root.children.find((child) => child.id !== source.id)!;
    expect(pasted.localTransform.elements[12]).toBeCloseTo(40, 6);
    expect(pasted.localTransform.elements[13]).toBeCloseTo(50, 6);
    expect(pasted.localTransform.elements[14]).toBeCloseTo(0, 6);
    expect(h.app.selectedGroupId).toBe(pasted.id);
    expect(h.app.activeTool.id).toBe('select');
    expect(h.ghost()).toBeNull();
  });

  it('cancels paste placement with Escape without changing the scene', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 8);
    const h = makeAppHarness(scene);

    h.app.selectGroupNode(source.id);
    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    (h.app as unknown as { snap: () => unknown }).snap = () => ({
      point: V(20, 30, 0),
      kind: 'grid',
      label: 'Point',
      faceId: null,
      normal: null,
      screen: { x: 0, y: 0 },
    });
    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.ghost()).not.toBeNull();

    expect(pressKey(h, 'Escape')).toBe(true);
    expect(h.app.activeTool.id).toBe('select');
    expect(h.ghost()).toBeNull();
    expect(h.app.scene.root.children).toHaveLength(1);
    expect(h.app.selectedGroupId).toBe(source.id);
  });

  it('copies a selected group while moving with Ctrl and undoes in one step', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 12);
    source.localTransform = new Matrix4().makeTranslation(5, 0, 0);
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(source.id);
    const tool = new MoveTool();
    tool.activate();
    h.app.activeTool = tool;

    let snapPoint = V(5, 0, 0);
    (h.app as unknown as { snap: () => unknown }).snap = () => ({
      point: snapPoint.clone(),
      kind: 'grid',
      label: 'Point',
      faceId: null,
      normal: null,
      screen: { x: 0, y: 0 },
    });
    const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;
    tool.onPointerDown(h.app, plainPointer);
    expect(pressKey(h, 'Control')).toBe(true);
    tool.onKeyUp(h.app, { key: 'Control' } as KeyboardEvent);

    snapPoint = V(29, 0, 0);
    tool.onMove(h.app);
    expect(h.ghost()).not.toBeNull();
    tool.onPointerDown(h.app, { ctrlKey: true, altKey: false, metaKey: false } as PointerEvent);
    tool.onKeyUp(h.app, { key: 'Control' } as KeyboardEvent);

    expect(h.app.scene.root.children).toHaveLength(2);
    const original = h.app.scene.findGroup(source.id)!;
    expect(original.localTransform.elements[12]).toBeCloseTo(5, 6);
    const copy = h.app.scene.root.children.find((child) => child.id !== source.id)!;
    expect(copy.name).toBe('Box');
    expect(copy.defId).not.toBe(original.defId);
    expect(copy.localTransform.elements[12]).toBeCloseTo(29, 6);
    expect(copy.mesh.faces.size).toBe(6);
    expect(h.app.selectedGroupId).toBe(copy.id);
    expect(h.app.selectedGroupIds).toEqual([copy.id]);
    expect(h.ghost()).toBeNull();

    h.app.undo();
    expect(h.app.scene.root.children).toHaveLength(1);
    expect(h.app.scene.findGroup(source.id)!.localTransform.elements[12]).toBeCloseTo(5, 6);

    h.app.redo();
    expect(h.app.scene.root.children).toHaveLength(2);
    const redone = h.app.scene.root.children.find((child) => child.id !== source.id)!;
    expect(redone.localTransform.elements[12]).toBeCloseTo(29, 6);
  });

  it('copies a linked component instance while moving with Ctrl', () => {
    const scene = new Scene();
    const def = scene.createDefinition('Bolt', true, new Model());
    addCubeMesh(def.mesh, 6);
    const source = scene.addComponentInstance(scene.root, def.defId, {
      name: 'Bolt 1',
      localTransform: new Matrix4().makeTranslation(10, 0, 0),
    })!;
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(source.id);
    const tool = new MoveTool();
    tool.activate();
    h.app.activeTool = tool;

    let snapPoint = V(10, 0, 0);
    (h.app as unknown as { snap: () => unknown }).snap = () => ({
      point: snapPoint.clone(),
      kind: 'grid',
      label: 'Point',
      faceId: null,
      normal: null,
      screen: { x: 0, y: 0 },
    });
    const plainPointer = { ctrlKey: false, altKey: false, metaKey: false } as PointerEvent;
    tool.onPointerDown(h.app, plainPointer);
    tool.onKeyDown(h.app, { key: 'Control', repeat: false } as KeyboardEvent);
    tool.onKeyUp(h.app, { key: 'Control' } as KeyboardEvent);
    snapPoint = V(35, 0, 0);
    tool.onMove(h.app);
    tool.onPointerDown(h.app, plainPointer);

    expect(h.app.scene.root.children).toHaveLength(2);
    const original = h.app.scene.findGroup(source.id)!;
    const copy = h.app.scene.root.children.find((child) => child.id !== source.id)!;
    expect(original.localTransform.elements[12]).toBeCloseTo(10, 6);
    expect(copy.defId).toBe(def.defId);
    expect(copy.mesh).toBe(h.app.scene.getDefinition(def.defId)!.mesh);
    expect(copy.localTransform.elements[12]).toBeCloseTo(35, 6);
    expect(h.app.selectedGroupId).toBe(copy.id);
  });

  it('keeps wall cuts separate when copying a linked window component', () => {
    const scene = new Scene();
    const faceId = scene.root.mesh.addFace([
      [V(48, 0, 0), V(0, 0, 0), V(0, 0, 60), V(48, 0, 60)].map((point) =>
        scene.root.mesh.addVertex(point),
      ),
    ]);
    const placed = insertWindowComponent(scene, scene.root, faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: false,
    })!;
    expect(scene.root.mesh.faces.size).toBe(0);
    const h = makeAppHarness(scene);

    expect(h.app.copyGroupAtOffset(placed.node.id, V(120, 0, 0))).toBe(true);
    const original = h.app.scene.findGroup(placed.node.id)!;
    const copy = h.app.scene.root.children.find((child) => child.id !== placed.node.id)!;
    expect(copy.defId).toBe(original.defId);
    expect(windowParamsFromNode(original)?.cut_wall_opening).toBe(true);
    expect(windowParamsFromNode(copy)?.cut_wall_opening).toBe(false);
    expect(windowParamsFromNode(copy)?.cut_through_wall).toBe(false);

    updateWindowComponent(h.app.scene, copy.id, {
      ...windowParamsFromNode(copy)!,
      cut_wall_opening: true,
    });
    expect(h.app.scene.root.mesh.faces.size).toBe(0);
    expect(windowParamsFromNode(original)?.cut_wall_opening).toBe(true);
    updateWindowComponent(h.app.scene, original.id, {
      ...windowParamsFromNode(original)!,
      cut_wall_opening: false,
    });
    expect(h.app.scene.root.mesh.faces.size).toBe(1);
    expect(windowParamsFromNode(original)?.cut_wall_opening).toBe(false);
  });

  it('supports Ctrl+C, Ctrl+V, and Ctrl+X for a selected group', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 12);
    const h = makeAppHarness(scene);
    groupNameButton(h, 'Box').click();

    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([source.id]);

    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(1);
    placePasteAt(h, V(30, 0, 0));
    expect(h.app.activeTool.id).toBe('select');
    expect(h.app.scene.root.children).toHaveLength(2);
    const pasted = h.app.scene.root.children.find((child) => child.id !== source.id)!;
    expect(pasted.defId).not.toBe(source.defId);
    expect(pasted.localTransform.elements[12]).toBeCloseTo(30, 6);
    expect(h.app.selectedGroupId).toBe(pasted.id);
    expect(h.undoBtn.disabled).toBe(false);

    groupNameButton(h, 'Box').click();
    expect(h.app.selectedGroupId).toBe(source.id);
    expect(pressKey(h, 'x', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([pasted.id]);
    expect(h.app.selectedGroupId).toBeNull();

    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(1);
    placePasteAt(h, V(0, 0, 0));
    expect(h.app.scene.root.children).toHaveLength(2);
    const cutPasted = h.app.scene.root.children.find((child) => child.id !== pasted.id)!;
    expect(cutPasted.name).toBe('Box');
    expect(cutPasted.defId).not.toBe(pasted.defId);
    expect(cutPasted.mesh.faces.size).toBe(6);
    expect(h.app.selectedGroupId).toBe(cutPasted.id);
  });

  it('copies and cuts all selected groups when multiple rows are selected', () => {
    const scene = new Scene();
    const a = scene.addGroup(scene.root, 'A');
    addCubeMesh(a.mesh, 6);
    const b = scene.addGroup(scene.root, 'B');
    addCubeMesh(b.mesh, 8);
    b.localTransform = new Matrix4().makeTranslation(20, 0, 0);
    const c = scene.addGroup(scene.root, 'C');
    addCubeMesh(c.mesh, 10);
    const h = makeAppHarness(scene);

    selectRows(h, 'A', 'B');
    expect(h.app.selectedGroupIds).toEqual([a.id, b.id]);
    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([a.id, b.id, c.id]);

    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(3);
    placePasteAt(h, V(30, 0, 0));
    expect(h.app.scene.root.children).toHaveLength(5);
    const copies = h.app.scene.root.children.filter(
      (child) => child.id !== a.id && child.id !== b.id && child.id !== c.id,
    );
    expect(copies.map((child) => child.name)).toEqual(['A', 'B']);
    expect(h.app.selectedGroupIds).toEqual(copies.map((child) => child.id));
    expect(h.app.selectedGroupId).toBe(copies[1].id);
    expect(copies[0].defId).not.toBe(h.app.scene.findGroup(a.id)!.defId);
    expect(copies[1].defId).not.toBe(h.app.scene.findGroup(b.id)!.defId);
    expect(copies[0].localTransform.elements[12]).toBeCloseTo(30, 6);
    expect(copies[1].localTransform.elements[12]).toBeCloseTo(50, 6);

    selectRows(h, 'A', 'B');
    expect(h.app.selectedGroupIds).toEqual([a.id, b.id]);
    expect(pressKey(h, 'x', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([
      c.id,
      copies[0].id,
      copies[1].id,
    ]);
    expect(h.app.selectedGroupIds).toEqual([]);
    expect(h.app.selectedGroupId).toBeNull();

    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(3);
    placePasteAt(h, V(80, 10, 0));
    expect(h.app.scene.root.children).toHaveLength(5);
    const cutCopies = h.app.scene.root.children.filter(
      (child) => child.id !== c.id && child.id !== copies[0].id && child.id !== copies[1].id,
    );
    expect(cutCopies.map((child) => child.name)).toEqual(['A', 'B']);
    expect(cutCopies[0].defId).not.toBe(copies[0].defId);
    expect(cutCopies[1].defId).not.toBe(copies[1].defId);
    expect(cutCopies[1].localTransform.elements[12]).toBeCloseTo(100, 6);
    expect(cutCopies[1].localTransform.elements[13]).toBeCloseTo(10, 6);
    expect(h.app.selectedGroupIds).toEqual(cutCopies.map((child) => child.id));
    expect(h.undoBtn.disabled).toBe(false);
  });

  it('copies a group and a linked component instance together', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Group');
    addCubeMesh(group.mesh, 6);
    const def = scene.createDefinition('Bolt', true, new Model());
    addCubeMesh(def.mesh, 4);
    const component = scene.addComponentInstance(scene.root, def.defId, {
      name: 'Bolt 1',
      localTransform: new Matrix4().makeTranslation(20, 0, 0),
    })!;
    const h = makeAppHarness(scene);

    selectRows(h, 'Group', 'Bolt 1');
    expect(h.app.selectedGroupIds).toEqual([group.id, component.id]);
    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.root.children).toHaveLength(2);

    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(2);
    placePasteAt(h, V(30, 0, 0));
    const children = h.app.scene.root.children;
    expect(children).toHaveLength(4);
    const copies = children.filter(
      (child) => child.id !== group.id && child.id !== component.id,
    );
    expect(copies.map((child) => child.name)).toEqual(['Group', 'Bolt 1']);
    expect(copies[0].defId).not.toBe(group.defId);
    expect(copies[0].mesh.faces.size).toBe(6);
    expect(copies[1].defId).toBe(def.defId);
    expect(copies[1].mesh).toBe(h.app.scene.getDefinition(def.defId)!.mesh);
    expect(copies[0].localTransform.elements[12]).toBeCloseTo(30, 6);
    expect(copies[1].localTransform.elements[12]).toBeCloseTo(50, 6);
    expect(h.app.selectedGroupIds).toEqual(copies.map((child) => child.id));
    expect(h.app.selectedGroupId).toBe(copies[1].id);
  });

  it('blocks Copy and Cut when a selected group is locked', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Source');
    addCubeMesh(source.mesh, 6);
    const locked = scene.addGroup(scene.root, 'Locked');
    addCubeMesh(locked.mesh, 6);
    locked.isLocked = true;
    const other = scene.addGroup(scene.root, 'Other');
    addCubeMesh(other.mesh, 6);
    const h = makeAppHarness(scene);

    groupNameButton(h, 'Source').click();
    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    selectRows(h, 'Locked', 'Other');
    expect(h.app.selectedGroupIds).toEqual([locked.id, other.id]);

    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    expect(h.hintEl.textContent).toBe('This group is locked.');
    expect(pressKey(h, 'x', { ctrlKey: true })).toBe(true);
    expect(h.hintEl.textContent).toBe('This group is locked.');
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([
      source.id,
      locked.id,
      other.id,
    ]);
    expect(h.app.selectedGroupIds).toEqual([locked.id, other.id]);
    expect(h.app.history.canUndo()).toBe(false);

    // The blocked Copy did not replace the earlier Source clipboard.
    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.root.children).toHaveLength(3);
    placePasteAt(h, V(0, 0, 0));
    const children = h.app.scene.root.children;
    expect(children).toHaveLength(4);
    const pasted = children.find(
      (child) => child.id !== source.id && child.id !== locked.id && child.id !== other.id,
    )!;
    expect(pasted.name).toBe('Source');
    expect(pasted.defId).not.toBe(source.defId);
  });

  it('pastes copied groups into a transformed context at their world positions and selects them all', () => {
    const scene = new Scene();
    const sourceContext = scene.addGroup(scene.root, 'Source');
    sourceContext.localTransform = new Matrix4().makeTranslation(40, 10, 0);
    const a = scene.addGroup(sourceContext, 'A');
    addCubeMesh(a.mesh, 4);
    a.localTransform = new Matrix4().makeTranslation(2, 3, 0);
    const b = scene.addGroup(sourceContext, 'B');
    addCubeMesh(b.mesh, 4);
    b.localTransform = new Matrix4().makeTranslation(12, 3, 0);
    const targetContext = scene.addGroup(scene.root, 'Target');
    targetContext.localTransform = new Matrix4()
      .makeTranslation(100, 50, 0)
      .multiply(new Matrix4().makeRotationZ(Math.PI / 2));
    const h = makeAppHarness(scene);

    h.app.enterGroup(sourceContext.id);
    selectRows(h, 'A', 'B');
    expect(pressKey(h, 'c', { ctrlKey: true })).toBe(true);
    h.app.exitActiveContext();
    h.app.enterGroup(targetContext.id);
    expect(pressKey(h, 'v', { ctrlKey: true })).toBe(true);
    expect(h.app.activeTool.id).toBe('paste');
    expect(h.app.scene.findGroup(targetContext.id)!.children).toHaveLength(0);
    placePasteAt(h, V(0, 0, 0));

    const target = h.app.scene.findGroup(targetContext.id)!;
    expect(target.children).toHaveLength(2);
    expect(target.children.map((child) => child.name)).toEqual(['A', 'B']);
    const positions = target.children.map((child) => {
      const world = child.worldTransform();
      return V(world.elements[12], world.elements[13], world.elements[14]);
    });
    expect(positions[0].distanceTo(V(100, 50, 0))).toBeLessThan(1e-6);
    expect(positions[1].distanceTo(V(110, 50, 0))).toBeLessThan(1e-6);
    expect(target.children[0].defId).not.toBe(h.app.scene.findGroup(a.id)!.defId);
    expect(target.children[1].defId).not.toBe(h.app.scene.findGroup(b.id)!.defId);
    expect(h.app.selectedGroupIds).toEqual(target.children.map((child) => child.id));
    expect(h.app.selectedGroupId).toBe(target.children[1].id);
    expect(h.app.scene.activeGroup.id).toBe(targetContext.id);
  });

  it('runs Make Unique for all selected component rows through the Groups panel', () => {
    const scene = new Scene();
    const def = scene.createDefinition('Door', true, new Model());
    addCubeMesh(def.mesh, 8);
    const ids = ['A', 'B', 'C', 'D'].map(
      (name, i) =>
        scene.addComponentInstance(scene.root, def.defId, {
          name,
          localTransform: new Matrix4().makeTranslation(i * 10, 0, 0),
        })!.id,
    );
    const h = makeAppHarness(scene);

    selectRows(h, 'A', 'B');
    expect(h.app.selectedGroupIds).toEqual([ids[0], ids[1]]);
    expect(rowForName(h, 'A').classList.contains('active')).toBe(true);
    expect(rowForName(h, 'B').classList.contains('active')).toBe(true);
    expect(rowForName(h, 'C').classList.contains('active')).toBe(false);

    rowActionButton(h, 'A', 'Make Unique').click();

    const current = h.app.scene;
    const a = current.findGroup(ids[0])!;
    const b = current.findGroup(ids[1])!;
    const c = current.findGroup(ids[2])!;
    const d = current.findGroup(ids[3])!;
    const oldDefId = def.defId;
    const newDefId = a.defId;
    expect(newDefId).not.toBe(oldDefId);
    expect(b.defId).toBe(newDefId);
    expect(c.defId).toBe(oldDefId);
    expect(d.defId).toBe(oldDefId);
    expect(a.mesh).toBe(b.mesh);
    expect(c.mesh).toBe(d.mesh);
    expect(a.mesh).not.toBe(c.mesh);
    expect(current.getDefinition(newDefId)!.name).toBe('Door Unique');
    expect(current.definitionUsageCount(newDefId)).toBe(2);
    expect(current.definitionUsageCount(oldDefId)).toBe(2);
    expect(a.localTransform.elements[12]).toBeCloseTo(0, 6);
    expect(b.localTransform.elements[12]).toBeCloseTo(10, 6);
    expect(h.app.selectedGroupIds).toEqual([ids[0], ids[1]]);
    expect(h.app.selectedGroupId).toBe(ids[1]);
    expect(h.hintEl.textContent).toContain('new linked definition');
    expect(rowForName(h, 'A').classList.contains('active')).toBe(true);
    expect(rowForName(h, 'B').classList.contains('active')).toBe(true);
  });

  it('undoes and redoes Make Unique through keyboard shortcuts', () => {
    const scene = new Scene();
    const def = scene.createDefinition('Door', true, new Model());
    addCubeMesh(def.mesh, 8);
    const ids = ['A', 'B', 'C'].map(
      (name, i) =>
        scene.addComponentInstance(scene.root, def.defId, {
          name,
          localTransform: new Matrix4().makeTranslation(i * 10, 0, 0),
        })!.id,
    );
    const h = makeAppHarness(scene);

    selectRows(h, 'A', 'B');
    rowActionButton(h, 'A', 'Make Unique').click();
    const uniqueDefId = h.app.scene.findGroup(ids[0])!.defId;
    expect(uniqueDefId).not.toBe(def.defId);
    expect(descendText(h.componentLibraryEl)).toContain('Door Unique');

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.findGroup(ids[0])!.defId).toBe(def.defId);
    expect(h.app.scene.findGroup(ids[1])!.defId).toBe(def.defId);
    expect(h.app.scene.definitions.has(uniqueDefId)).toBe(false);
    expect(descendText(h.componentLibraryEl)).not.toContain('Door Unique');
    expect(h.undoBtn.disabled).toBe(true);
    expect(h.redoBtn.disabled).toBe(false);

    expect(pressKey(h, 'z', { ctrlKey: true, shiftKey: true })).toBe(true);
    expect(h.app.scene.findGroup(ids[0])!.defId).toBe(uniqueDefId);
    expect(h.app.scene.findGroup(ids[1])!.defId).toBe(uniqueDefId);
    expect(h.app.scene.findGroup(ids[2])!.defId).toBe(def.defId);
    expect(h.app.scene.definitions.has(uniqueDefId)).toBe(true);
    expect(descendText(h.componentLibraryEl)).toContain('Door Unique');
    expect(h.undoBtn.disabled).toBe(false);
    expect(h.redoBtn.disabled).toBe(true);
  });

  it('opens Replace from a multi-selected component row and replaces every selected instance', () => {
    const scene = new Scene();
    const door = scene.createDefinition('Door', true, new Model());
    addCubeMesh(door.mesh, 8);
    const windowDef = scene.createDefinition('Window', true, new Model());
    addCubeMesh(windowDef.mesh, 4);
    const ids = ['A', 'B', 'C'].map(
      (name, i) =>
        scene.addComponentInstance(scene.root, door.defId, {
          name,
          localTransform: new Matrix4().makeTranslation(i * 10, 0, 0),
        })!.id,
    );
    const h = makeAppHarness(scene);

    selectRows(h, 'A', 'B');
    rowActionButton(h, 'A', 'Replace').click();

    expect(h.replaceDialog.classList.contains('hidden')).toBe(false);
    const optionValues = h.replaceDefinitionSelect.children.map((child) => child.value);
    expect(optionValues).toEqual([door.defId, windowDef.defId]);
    // The dialog defaults to the other component definition.
    expect(h.replaceDefinitionSelect.value).toBe(windowDef.defId);

    h.replaceConfirmBtn.click();

    expect(h.replaceDialog.classList.contains('hidden')).toBe(true);
    const current = h.app.scene;
    const a = current.findGroup(ids[0])!;
    const b = current.findGroup(ids[1])!;
    const c = current.findGroup(ids[2])!;
    expect(a.defId).toBe(windowDef.defId);
    expect(b.defId).toBe(windowDef.defId);
    expect(c.defId).toBe(door.defId);
    expect(a.mesh).toBe(current.getDefinition(windowDef.defId)!.mesh);
    expect(b.mesh).toBe(a.mesh);
    expect(c.mesh).toBe(current.getDefinition(door.defId)!.mesh);
    expect(a.mesh).not.toBe(c.mesh);
    expect(current.definitionUsageCount(windowDef.defId)).toBe(2);
    expect(current.definitionUsageCount(door.defId)).toBe(1);
    expect(a.localTransform.elements[12]).toBeCloseTo(0, 6);
    expect(b.localTransform.elements[12]).toBeCloseTo(10, 6);
    expect(c.localTransform.elements[12]).toBeCloseTo(20, 6);
    expect(h.app.selectedGroupIds).toEqual([ids[0], ids[1]]);
    expect(h.app.selectedGroupId).toBe(ids[1]);
    expect(rowForName(h, 'A').classList.contains('active')).toBe(true);
    expect(rowForName(h, 'B').classList.contains('active')).toBe(true);
  });

  it('makes nested children unique in two sibling outer instances without losing the second selection', () => {
    const scene = new Scene();
    const { outerA, outerB } = makeNestedOuterComponents(scene);
    const childAId = outerA.children[0].id;
    const childBId = outerB.children[0].id;
    const innerDefId = outerA.children[0].defId;
    const h = makeAppHarness(scene);

    h.app.selectGroupNode(childAId);
    h.app.makeUniqueSelected();
    const firstUniqueDefId = h.app.scene.findGroup(childAId)!.defId;
    expect(firstUniqueDefId).not.toBe(innerDefId);
    expect(h.app.scene.findGroup(childBId)!.defId).toBe(firstUniqueDefId);
    expect(h.app.selectedGroupIds).toEqual([childAId]);

    h.app.selectGroupNode(childBId);
    expect(h.app.selectedGroupId).toBe(childBId);
    expect(h.app.selectedGroupIds).toEqual([childBId]);
    h.app.makeUniqueSelected();
    const secondUniqueDefId = h.app.scene.findGroup(childBId)!.defId;
    expect(secondUniqueDefId).not.toBe(firstUniqueDefId);
    expect(h.app.scene.findGroup(childAId)!.defId).toBe(secondUniqueDefId);
    expect(h.app.selectedGroupIds).toEqual([childBId]);
  });

  it('replaces nested children in two sibling outer instances without losing the second selection', () => {
    const scene = new Scene();
    const { outerA, outerB } = makeNestedOuterComponents(scene);
    const replacement = scene.createDefinition('Replacement', true, new Model());
    addCubeMesh(replacement.mesh, 6);
    const childAId = outerA.children[0].id;
    const childBId = outerB.children[0].id;
    const innerDefId = outerA.children[0].defId;
    const h = makeAppHarness(scene);

    h.app.selectGroupNode(childAId);
    h.app.replaceSelectedComponent(replacement.defId);
    expect(h.app.scene.findGroup(childAId)!.defId).toBe(replacement.defId);
    expect(h.app.scene.findGroup(childBId)!.defId).toBe(replacement.defId);
    expect(h.app.selectedGroupIds).toEqual([childAId]);

    h.app.selectGroupNode(childBId);
    expect(h.app.selectedGroupId).toBe(childBId);
    expect(h.app.selectedGroupIds).toEqual([childBId]);
    h.app.replaceSelectedComponent(innerDefId);
    expect(h.app.scene.findGroup(childAId)!.defId).toBe(innerDefId);
    expect(h.app.scene.findGroup(childBId)!.defId).toBe(innerDefId);
    expect(h.app.selectedGroupIds).toEqual([childBId]);
  });

  it('keeps an unchanged sibling child id and selection when another outer instance adds and removes children', () => {
    const scene = new Scene();
    const { outerA, outerB } = makeOuterWithRemoveAndKeep(scene);
    const keepAId = outerA.children[1].id;
    const h = makeAppHarness(scene);
    const activeRows = () =>
      h.groupListEl.children.filter((row) => row.classList.contains('active'));
    const expectKeepSelected = () => {
      expect(h.app.scene.findGroup(keepAId)).not.toBeNull();
      expect(h.app.selectedGroupIds).toEqual([keepAId]);
      expect(h.app.selectedGroupId).toBe(keepAId);
      expect(h.app.selectedGroup?.id).toBe(keepAId);
      expect(activeRows()).toHaveLength(1);
      expect(descendText(activeRows()[0])).toContain('Keep');
    };

    h.app.selectGroupNode(keepAId);
    expectKeepSelected();

    const added = h.app.scene.addGroup(outerB, 'Added');
    expect(outerA.children.map((child) => child.name)).toEqual(['Remove', 'Keep', 'Added']);
    expect(outerA.children[1].id).toBe(keepAId);
    expect(outerA.children[2].id).not.toBe(added.id);
    h.app.rebuild();
    expectKeepSelected();

    const removedAId = outerA.children[0].id;
    expect(h.app.scene.explodeGroup(outerB.children[0])).toBe(true);
    expect(outerA.children.map((child) => child.name)).toEqual(['Keep', 'Added']);
    expect(h.app.scene.findGroup(removedAId)).toBeNull();
    expect(outerA.children[0].id).toBe(keepAId);
    expect(outerA.children[1].id).not.toBe(added.id);
    h.app.rebuild();
    expectKeepSelected();
  });

  it('keeps an unchanged sibling child id and selection when another outer instance groups a nested child', () => {
    const scene = new Scene();
    const { outerA, outerB } = makeOuterWithRemoveAndKeep(scene);
    const keepAId = outerA.children[1].id;
    const keepBId = outerB.children[1].id;
    const removeBId = outerB.children[0].id;
    const h = makeAppHarness(scene);
    const activeRows = () =>
      h.groupListEl.children.filter((row) => row.classList.contains('active'));
    const expectKeepSelected = () => {
      expect(h.app.scene.findGroup(keepAId)).not.toBeNull();
      expect(h.app.selectedGroupIds).toEqual([keepAId]);
      expect(h.app.selectedGroupId).toBe(keepAId);
      expect(h.app.selectedGroup?.id).toBe(keepAId);
      expect(activeRows()).toHaveLength(1);
      expect(descendText(activeRows()[0])).toContain('Keep');
    };

    h.app.selectGroupNode(keepAId);
    expectKeepSelected();

    const bundle = h.app.scene.makeGroup(
      outerB,
      { faces: [], looseEdges: [], childIds: [removeBId] },
      { name: 'Bundle' },
    )!;
    expect(bundle.children.map((child) => child.name)).toEqual(['Remove']);
    expect(bundle.children[0].id).toBe(removeBId);
    expect(outerA.children.map((child) => child.name)).toEqual(['Keep', 'Bundle']);
    expect(outerB.children.map((child) => child.name)).toEqual(['Keep', 'Bundle']);
    expect(outerA.children[0].id).toBe(keepAId);
    expect(outerB.children[0].id).toBe(keepBId);
    expect(outerA.children[1].children[0].name).toBe('Remove');
    expect(outerB.children[1].children[0].name).toBe('Remove');

    h.app.rebuild();
    expectKeepSelected();
  });

  it('undoes and redoes Replace through keyboard shortcuts', () => {
    const scene = new Scene();
    const door = scene.createDefinition('Door', true, new Model());
    addCubeMesh(door.mesh, 8);
    const windowDef = scene.createDefinition('Window', true, new Model());
    addCubeMesh(windowDef.mesh, 4);
    const ids = ['A', 'B', 'C'].map(
      (name, i) =>
        scene.addComponentInstance(scene.root, door.defId, {
          name,
          localTransform: new Matrix4().makeTranslation(i * 10, 0, 0),
        })!.id,
    );
    const h = makeAppHarness(scene);

    selectRows(h, 'A', 'B');
    rowActionButton(h, 'A', 'Replace').click();
    h.replaceConfirmBtn.click();
    expect(h.app.scene.findGroup(ids[0])!.defId).toBe(windowDef.defId);
    expect(h.app.scene.findGroup(ids[1])!.defId).toBe(windowDef.defId);

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    const undone = h.app.scene;
    expect(undone.findGroup(ids[0])!.defId).toBe(door.defId);
    expect(undone.findGroup(ids[1])!.defId).toBe(door.defId);
    expect(undone.findGroup(ids[2])!.defId).toBe(door.defId);
    expect(undone.definitionUsageCount(door.defId)).toBe(3);
    expect(undone.definitionUsageCount(windowDef.defId)).toBe(0);
    expect(h.undoBtn.disabled).toBe(true);
    expect(h.redoBtn.disabled).toBe(false);

    expect(pressKey(h, 'y', { ctrlKey: true })).toBe(true);
    const redone = h.app.scene;
    expect(redone.findGroup(ids[0])!.defId).toBe(windowDef.defId);
    expect(redone.findGroup(ids[1])!.defId).toBe(windowDef.defId);
    expect(redone.findGroup(ids[2])!.defId).toBe(door.defId);
    expect(redone.definitionUsageCount(door.defId)).toBe(1);
    expect(redone.definitionUsageCount(windowDef.defId)).toBe(2);
    expect(h.undoBtn.disabled).toBe(false);
    expect(h.redoBtn.disabled).toBe(true);
  });

  it('renders array copies with one shared index, applies them from the row UI, and locks zoom', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 10);
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(source.id);

    expect(h.controls.enableZoom).toBe(true);
    h.app.setCameraZoomLock(true);
    expect(h.controls.enableZoom).toBe(false);
    h.app.setCameraZoomLock(false);
    expect(h.controls.enableZoom).toBe(true);

    expect(
      h.app.setArrayModifier(source.id, {
        enabled: true,
        count: 3,
        end_offset: V(20, 0, 0),
      }),
    ).toBe(true);
    const rendered = () => h.renderNodes().filter((node) => node.index.faces.size === 6);
    expect(rendered()).toHaveLength(3);
    expect(new Set(rendered().map((node) => node.index)).size).toBe(1);
    expect(rendered().map((node) => node.transform.elements[12])).toEqual([0, 10, 20]);

    // Editing the original mesh updates the shared index used by every copy.
    h.app.enterGroup(source.id);
    const top = [...h.app.model.faces.values()].find(
      (face) => h.app.model.faceNormal(face).z > 0.99,
    )!;
    expect(pushPull(h.app.model, top.id, 5)).toBe(true);
    h.app.rebuild();
    expect(rendered()).toHaveLength(3);
    expect(new Set(rendered().map((node) => node.index)).size).toBe(1);
    expect(Math.max(...[...h.app.scene.findGroup(source.id)!.mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(15);
    h.app.exitActiveContext();
    groupNameButton(h, 'Box').click();
    expect(rowForName(h, 'Box').classList.contains('active')).toBe(true);

    rowActionButton(h, 'Box', 'Apply Array').click();
    const current = h.app.scene;
    expect(current.root.children).toHaveLength(3);
    const baked = current.root.children;
    expect(baked.every((child) => child.array_modifier === undefined)).toBe(true);
    expect(baked[1].defId).not.toBe(baked[0].defId);
    expect(baked[2].defId).not.toBe(baked[0].defId);
    expect(h.hintEl.textContent).toBe('Array applied.');
  });

  it('confirms a group array, applies it, and keeps undo/redo and scene save/load consistent', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'Box');
    addCubeMesh(source.mesh, 8);
    source.localTransform = new Matrix4().makeTranslation(5, 0, 0);
    const h = makeAppHarness(scene);
    groupNameButton(h, 'Box').click();
    confirmArray(h, 3, V(24, 0, 0));

    let group = h.app.scene.findGroup(source.id)!;
    expect(group.array_modifier?.enabled).toBe(true);
    expect(group.array_modifier?.count).toBe(3);
    expect(group.array_modifier!.end_offset.distanceTo(V(24, 0, 0))).toBeLessThan(1e-6);
    expect(h.controls.enableZoom).toBe(true);
    const rendered = () => h.renderNodes().filter((node) => node.index.faces.size === 6);
    expect(rendered().map((node) => node.transform.elements[12])).toEqual([5, 17, 29]);

    const loadedWithArray = Scene.deserialize(h.app.scene.serialize());
    const loadedGroup = loadedWithArray.findGroup(source.id)!;
    expect(loadedGroup.array_modifier?.count).toBe(3);
    expect(loadedGroup.array_modifier!.end_offset.distanceTo(V(24, 0, 0))).toBeLessThan(1e-6);
    h.app.scene = loadedWithArray;
    h.app.rebuild();

    rowActionButton(h, 'Box', 'Apply Array').click();
    let current = h.app.scene;
    expect(current.root.children).toHaveLength(3);
    expect(current.root.children.every((child) => child.array_modifier === undefined)).toBe(true);
    expect(new Set(current.root.children.map((child) => child.defId)).size).toBe(3);
    expect(current.root.children.map((child) => child.localTransform.elements[12])).toEqual([
      5, 17, 29,
    ]);
    expect(h.hintEl.textContent).toBe('Array applied.');

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    current = h.app.scene;
    expect(current.root.children).toHaveLength(1);
    expect(current.findGroup(source.id)!.array_modifier?.count).toBe(3);
    expect(rendered().map((node) => node.transform.elements[12])).toEqual([5, 17, 29]);
    expect(h.undoBtn.disabled).toBe(false);
    expect(h.redoBtn.disabled).toBe(false);

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    current = h.app.scene;
    expect(current.root.children).toHaveLength(1);
    expect(current.findGroup(source.id)!.array_modifier).toBeUndefined();
    expect(rendered()).toHaveLength(1);
    expect(h.undoBtn.disabled).toBe(true);
    expect(h.redoBtn.disabled).toBe(false);

    expect(pressKey(h, 'z', { ctrlKey: true, shiftKey: true })).toBe(true);
    expect(h.app.scene.findGroup(source.id)!.array_modifier?.count).toBe(3);
    expect(pressKey(h, 'z', { ctrlKey: true, shiftKey: true })).toBe(true);
    const saved = Scene.deserialize(h.app.scene.serialize());
    expect(saved.root.children).toHaveLength(3);
    expect(saved.root.children.every((child) => child.array_modifier === undefined)).toBe(true);
    expect(saved.root.children.every((child) => child.mesh.faces.size === 6)).toBe(true);
    expect(new Set(saved.root.children.map((child) => child.defId)).size).toBe(3);
    expect(saved.root.children.map((child) => child.localTransform.elements[12])).toEqual([
      5, 17, 29,
    ]);
  });

  it('confirms and applies a component array through undo/redo and scene save/load', () => {
    const scene = new Scene();
    const def = scene.createDefinition('Bolt', true, new Model());
    addCubeMesh(def.mesh, 6);
    const component = scene.addComponentInstance(scene.root, def.defId, {
      name: 'Bolt 1',
      localTransform: new Matrix4().makeTranslation(2, 0, 0),
    })!;
    const h = makeAppHarness(scene);
    groupNameButton(h, 'Bolt 1').click();
    confirmArray(h, 3, V(24, 0, 0));

    const rendered = () => h.renderNodes().filter((node) => node.index.faces.size === 6);
    expect(h.app.scene.findGroup(component.id)!.array_modifier?.count).toBe(3);
    expect(rendered()).toHaveLength(3);
    expect(new Set(rendered().map((node) => node.index)).size).toBe(1);
    expect(rendered().map((node) => node.transform.elements[12])).toEqual([2, 14, 26]);

    const loadedWithArray = Scene.deserialize(h.app.scene.serialize());
    const loadedComponent = loadedWithArray.findGroup(component.id)!;
    expect(loadedComponent.defId).toBe(def.defId);
    expect(loadedComponent.array_modifier?.count).toBe(3);
    expect(loadedComponent.mesh).toBe(loadedWithArray.getDefinition(def.defId)!.mesh);
    h.app.scene = loadedWithArray;
    h.app.rebuild();

    rowActionButton(h, 'Bolt 1', 'Apply Array').click();
    let current = h.app.scene;
    expect(current.root.children).toHaveLength(3);
    const baked = current.root.children;
    expect(baked.every((child) => child.array_modifier === undefined)).toBe(true);
    expect(baked.every((child) => child.defId === def.defId)).toBe(true);
    expect(baked.every((child) => child.mesh === current.getDefinition(def.defId)!.mesh)).toBe(true);
    expect(current.definitionUsageCount(def.defId)).toBe(3);
    expect(baked.map((child) => child.localTransform.elements[12])).toEqual([2, 14, 26]);
    expect(h.hintEl.textContent).toBe('Array applied.');

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    current = h.app.scene;
    expect(current.root.children).toHaveLength(1);
    expect(current.findGroup(component.id)!.array_modifier?.count).toBe(3);
    expect(current.definitionUsageCount(def.defId)).toBe(1);
    expect(rendered()).toHaveLength(3);
    expect(new Set(rendered().map((node) => node.index)).size).toBe(1);

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    current = h.app.scene;
    expect(current.findGroup(component.id)!.array_modifier).toBeUndefined();
    expect(rendered()).toHaveLength(1);
    expect(h.undoBtn.disabled).toBe(true);
    expect(h.redoBtn.disabled).toBe(false);

    expect(pressKey(h, 'z', { ctrlKey: true, shiftKey: true })).toBe(true);
    expect(h.app.scene.findGroup(component.id)!.array_modifier?.count).toBe(3);
    expect(pressKey(h, 'z', { ctrlKey: true, shiftKey: true })).toBe(true);
    const saved = Scene.deserialize(h.app.scene.serialize());
    expect(saved.root.children).toHaveLength(3);
    expect(saved.root.children.every((child) => child.array_modifier === undefined)).toBe(true);
    expect(saved.root.children.every((child) => child.defId === def.defId)).toBe(true);
    expect(saved.root.children.every((child) => child.mesh === saved.getDefinition(def.defId)!.mesh)).toBe(true);
    expect(saved.definitionUsageCount(def.defId)).toBe(3);
    expect(saved.root.children.map((child) => child.localTransform.elements[12])).toEqual([
      2, 14, 26,
    ]);
  });

  it('purges unused component definitions from the panel button and restores them with undo/redo', () => {
    const scene = new Scene();
    const used = scene.createDefinition('Used', true, new Model());
    addCubeMesh(used.mesh, 10);
    scene.addComponentInstance(scene.root, used.defId, { name: 'Used 1' });
    const unused = scene.createDefinition('Unused', true, new Model());
    addCubeMesh(unused.mesh, 5);
    const h = makeAppHarness(scene);

    expect(descendText(h.componentLibraryEl)).toContain('Unused');
    expect(descendText(h.componentLibraryEl)).toContain('Used');
    h.purgeUnusedBtn.click();

    expect(h.app.scene.definitions.has(unused.defId)).toBe(false);
    expect(h.app.scene.definitions.has(used.defId)).toBe(true);
    expect(h.hintEl.textContent).toBe('Purged 1 unused definitions.');
    expect(descendText(h.componentLibraryEl)).not.toContain('Unused');
    expect(descendText(h.componentLibraryEl)).toContain('Used');
    expect(h.app.history.canUndo()).toBe(true);
    expect(h.undoBtn.disabled).toBe(false);
    expect(h.redoBtn.disabled).toBe(true);

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.definitions.has(unused.defId)).toBe(true);
    expect(descendText(h.componentLibraryEl)).toContain('Unused');
    expect(h.undoBtn.disabled).toBe(true);
    expect(h.redoBtn.disabled).toBe(false);

    expect(pressKey(h, 'z', { ctrlKey: true, shiftKey: true })).toBe(true);
    expect(h.app.scene.definitions.has(unused.defId)).toBe(false);
    expect(descendText(h.componentLibraryEl)).not.toContain('Unused');
    expect(h.undoBtn.disabled).toBe(false);
    expect(h.redoBtn.disabled).toBe(true);

    h.purgeUnusedBtn.click();
    expect(h.app.scene.definitions.has(used.defId)).toBe(true);
    expect(h.hintEl.textContent).toBe('No unused definitions.');
  });

  it('flips an L-shaped group in place with F6/F5/F4 and restores it with undo/redo', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'L');
    addLShape(group.mesh);
    group.localTransform = new Matrix4().makeTranslation(50, 60, 7);
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(group.id);

    const before = nodeWorldBounds(h.app.scene.findGroup(group.id)!);
    const baseline = h.app.scene.findGroup(group.id)!.localTransform.elements.slice();
    const localCenter = h.app.scene.findGroup(group.id)!.localBounds()!.getCenter(V(0, 0, 0));
    const expected = {
      F6: new Matrix4().fromArray(baseline).multiply(flipAround(localCenter, 'x')).elements,
      F5: new Matrix4().fromArray(baseline).multiply(flipAround(localCenter, 'y')).elements,
      F4: new Matrix4().fromArray(baseline).multiply(flipAround(localCenter, 'z')).elements,
    };
    for (const key of ['F6', 'F5', 'F4'] as const) {
      expect(pressKey(h, key)).toBe(true);
      const flipped = h.app.scene.findGroup(group.id)!;
      expect(flipped.localTransform.determinant()).toBeLessThan(0);
      for (let i = 0; i < 16; i++) {
        expect(flipped.localTransform.elements[i]).toBeCloseTo(expected[key][i], 6);
      }
      const after = nodeWorldBounds(flipped);
      expect(after.center.distanceTo(before.center)).toBeLessThan(1e-6);
      expect(after.min.distanceTo(before.min)).toBeLessThan(1e-6);
      expect(after.max.distanceTo(before.max)).toBeLessThan(1e-6);

      h.app.undo();
      expect(h.app.scene.findGroup(group.id)!.localTransform.elements).toEqual(baseline);
      h.app.redo();
      expect(h.app.scene.findGroup(group.id)!.localTransform.determinant()).toBeLessThan(0);
      h.app.undo();
      expect(h.app.scene.findGroup(group.id)!.localTransform.elements).toEqual(baseline);
      h.app.selectGroupNode(group.id);
    }
  });

  it('flips a rotated single group on its local axis and renders negative scale outward', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Box');
    addCubeMesh(group.mesh, 10);
    group.localTransform = new Matrix4()
      .makeTranslation(40, 20, 0)
      .multiply(new Matrix4().makeRotationZ(Math.PI / 2));
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(group.id);
    const localCenter = h.app.scene.findGroup(group.id)!.localBounds()!.getCenter(V(0, 0, 0));
    const baseline = h.app.scene.findGroup(group.id)!.localTransform.clone();
    expect(h.app.flipSelection('x')).toBe(true);
    const flipped = h.app.scene.findGroup(group.id)!;
    const expected = baseline.clone().multiply(flipAround(localCenter, 'x'));
    for (let i = 0; i < 16; i++) {
      expect(flipped.localTransform.elements[i]).toBeCloseTo(expected.elements[i], 6);
    }
    expect(flipped.worldTransform().determinant()).toBeLessThan(0);
    expectBoxFacesOutward(flipped.mesh, flipped.worldTransform());

    // A second flip restores outward normal winding when determinant is positive.
    expect(h.app.flipSelection('y')).toBe(true);
    const twiceFlipped = h.app.scene.findGroup(group.id)!;
    expect(twiceFlipped.worldTransform().determinant()).toBeGreaterThan(0);
  });

  it('flips multiple selected groups around the combined center using context axes', () => {
    const scene = new Scene();
    const a = scene.addGroup(scene.root, 'A');
    addCubeMesh(a.mesh, 10);
    const b = scene.addGroup(scene.root, 'B');
    addCubeMesh(b.mesh, 10);
    b.localTransform = new Matrix4().makeTranslation(30, 0, 0);
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(a.id);
    h.app.selectGroupNode(b.id, true);
    expect(h.app.flipSelection('x')).toBe(true);
    const current = h.app.scene;
    const flippedA = current.findGroup(a.id)!;
    const flippedB = current.findGroup(b.id)!;
    expect(flippedA.localTransform.determinant()).toBeLessThan(0);
    expect(flippedB.localTransform.determinant()).toBeLessThan(0);
    expect(nodeWorldBounds(flippedA).center.x).toBeCloseTo(35, 5);
    expect(nodeWorldBounds(flippedB).center.x).toBeCloseTo(5, 5);
    const combinedMin = Math.min(nodeWorldBounds(flippedA).min.x, nodeWorldBounds(flippedB).min.x);
    const combinedMax = Math.max(nodeWorldBounds(flippedA).max.x, nodeWorldBounds(flippedB).max.x);
    expect(combinedMin).toBeCloseTo(0, 5);
    expect(combinedMax).toBeCloseTo(40, 5);
    expect(h.app.selectedGroupIds).toEqual([a.id, b.id]);
  });

  it('flips multiple selected groups on axes local to the active context', () => {
    const scene = new Scene();
    const context = scene.addGroup(scene.root, 'Context');
    context.localTransform = new Matrix4()
      .makeTranslation(100, 50, 0)
      .multiply(new Matrix4().makeRotationZ(Math.PI / 2));
    const a = scene.addGroup(context, 'A');
    addCubeMesh(a.mesh, 10);
    const b = scene.addGroup(context, 'B');
    addCubeMesh(b.mesh, 10);
    b.localTransform = new Matrix4().makeTranslation(30, 0, 0);
    const h = makeAppHarness(scene);
    h.app.enterGroup(context.id);
    selectRows(h, 'A', 'B');
    expect(h.app.selectedGroupIds).toEqual([a.id, b.id]);

    expect(h.app.flipSelection('x')).toBe(true);
    const flippedA = h.app.scene.findGroup(a.id)!;
    const flippedB = h.app.scene.findGroup(b.id)!;
    expect(nodeWorldBounds(flippedA).center.distanceTo(V(95, 85, 5))).toBeLessThan(1e-5);
    expect(nodeWorldBounds(flippedB).center.distanceTo(V(95, 55, 5))).toBeLessThan(1e-5);
    expect(flippedA.worldTransform().determinant()).toBeLessThan(0);
    expect(flippedB.worldTransform().determinant()).toBeLessThan(0);
    expectBoxFacesOutward(flippedA.mesh, flippedA.worldTransform());
    expectBoxFacesOutward(flippedB.mesh, flippedB.worldTransform());
    expect(h.app.selectedGroupIds).toEqual([a.id, b.id]);
  });

  it('flips raw geometry around its bounds, reverses winding, and supports undo/redo', () => {
    const scene = new Scene();
    addBox(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 10);
    scene.root.mesh.prune();
    const h = makeAppHarness(scene);
    h.app.setSelection({ faces: [...h.app.model.faces.keys()], edges: [] });
    const before = h.app.model.serialize();
    expect(h.app.flipSelection('x')).toBe(true);
    const flipped = h.app.scene.root.mesh;
    expect(flipped.serialize()).not.toBe(before);
    expectBoxFacesOutward(flipped, new Matrix4());
    const flippedState = flipped.serialize();

    h.app.undo();
    expect(h.app.scene.root.mesh.serialize()).toBe(before);
    h.app.redo();
    expect(h.app.scene.root.mesh.serialize()).toBe(flippedState);
    expectBoxFacesOutward(h.app.scene.root.mesh, new Matrix4());

    // Push/Pull still extrudes outward from the flipped top face.
    const model = h.app.scene.root.mesh;
    const top = [...model.faces.values()].find((face) => model.faceNormal(face).z > 0.99)!;
    expect(pushPull(model, top.id, 5)).toBe(true);
    expect(Math.max(...[...model.vertices.values()].map((v) => v.z))).toBeCloseTo(15, 6);
    expectBoxFacesOutward(model, new Matrix4());
  });

  it('flips raw geometry by edge-only selection, keeps outward normals, and undoes', () => {
    const scene = new Scene();
    addBox(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 10);
    scene.root.mesh.prune();
    const h = makeAppHarness(scene);
    const edges = new ModelIndex(h.app.model).edgeList.map(
      (edge) => [edge.a, edge.b] as [number, number],
    );
    expect(edges).toHaveLength(12);
    h.app.setSelection({ faces: [], edges });
    const before = h.app.model.serialize();

    expect(h.app.flipSelection('x')).toBe(true);
    const flipped = h.app.scene.root.mesh;
    expect(flipped.serialize()).not.toBe(before);
    expectBoxFacesOutward(flipped, new Matrix4());

    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(true);
    expect(h.app.scene.root.mesh.serialize()).toBe(before);
    expectBoxFacesOutward(h.app.scene.root.mesh, new Matrix4());
  });

  it('opens the Flip Along context menu, flips from a menu item, and closes with Escape', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Box');
    addCubeMesh(group.mesh, 10);
    const h = makeAppHarness(scene);
    groupNameButton(h, 'Box').click();
    expect(rowForName(h, 'Box').classList.contains('active')).toBe(true);
    const openMenu = () =>
      (h.app as unknown as { onContextMenu(e: MouseEvent): void }).onContextMenu({
        preventDefault() {},
        clientX: 120,
        clientY: 90,
      } as MouseEvent);

    expect(h.contextMenuEl.classList.contains('hidden')).toBe(true);
    openMenu();
    expect(h.contextMenuEl.classList.contains('hidden')).toBe(false);
    expect(h.contextMenuEl.style.left).toBe('120px');
    expect(h.contextMenuEl.style.top).toBe('90px');

    h.flipMenuButtons.x.click();
    expect(h.contextMenuEl.classList.contains('hidden')).toBe(true);
    expect(h.app.scene.findGroup(group.id)!.localTransform.determinant()).toBeLessThan(0);
    expect(h.app.selectedGroupIds).toEqual([group.id]);
    expect(rowForName(h, 'Box').classList.contains('active')).toBe(true);

    openMenu();
    expect(h.contextMenuEl.classList.contains('hidden')).toBe(false);
    pressKey(h, 'Escape');
    expect(h.contextMenuEl.classList.contains('hidden')).toBe(true);
  });

  it('intersects overlapping selected groups from the context menu, merges them, and undoes', () => {
    const scene = new Scene();
    const base = scene.addGroup(scene.root, 'Base');
    addCubeMesh(base.mesh, 20);
    const column = scene.addGroup(scene.root, 'Column');
    addBox(column.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 20);
    column.mesh.prune();
    column.localTransform = new Matrix4().makeTranslation(5, 5, 10);
    const h = makeAppHarness(scene);
    const openMenu = () =>
      (h.app as unknown as { onContextMenu(e: MouseEvent): void }).onContextMenu({
        preventDefault() {},
        clientX: 120,
        clientY: 90,
      } as MouseEvent);

    h.app.selectGroupNode(base.id);
    openMenu();
    expect(h.contextIntersectBtn.classList.contains('hidden')).toBe(true);
    pressKey(h, 'Escape');

    h.app.selectGroupNode(column.id, true);
    openMenu();
    expect(h.contextMenuEl.classList.contains('hidden')).toBe(false);
    expect(h.contextIntersectBtn.classList.contains('hidden')).toBe(false);
    h.contextIntersectBtn.click();

    const merged = h.app.scene;
    expect(merged.root.children).toHaveLength(0);
    expect(merged.root.mesh.faces.size).toBe(17);
    expect(new ModelIndex(merged.root.mesh).edgeList.every((edge) => edge.faces.length >= 2)).toBe(
      true,
    );
    expect(h.app.selectedGroupIds).toEqual([]);

    h.app.undo();
    const undone = h.app.scene;
    expect(undone.root.children).toHaveLength(2);
    expect(undone.root.mesh.faces.size).toBe(0);
    expect(undone.findGroup(base.id)!.mesh.faces.size).toBe(6);
    expect(undone.findGroup(column.id)!.mesh.faces.size).toBe(6);

    h.app.redo();
    expect(h.app.scene.root.mesh.faces.size).toBe(17);
  });

  it('intersects selected raw faces through the context menu and leaves groups intact when nothing crosses', () => {
    const scene = new Scene();
    addBox(
      scene.root.mesh,
      V(0, 0, 0),
      V(1, 0, 0),
      V(0, 1, 0),
      V(0, 0, 1),
      20,
      20,
      20,
    );
    addBox(scene.root.mesh, V(5, 5, 10), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 20);
    scene.root.mesh.prune();
    const h = makeAppHarness(scene);
    const openMenu = () =>
      (h.app as unknown as { onContextMenu(e: MouseEvent): void }).onContextMenu({
        preventDefault() {},
        clientX: 120,
        clientY: 90,
      } as MouseEvent);

    h.app.setSelection({ faces: [...h.app.model.faces.keys()], edges: [] });
    openMenu();
    expect(h.contextIntersectBtn.classList.contains('hidden')).toBe(false);
    h.contextIntersectBtn.click();
    expect(h.app.model.faces.size).toBe(17);

    h.app.undo();
    expect(h.app.model.faces.size).toBe(12);

    const separated = new Scene();
    const a = separated.addGroup(separated.root, 'A');
    addCubeMesh(a.mesh, 10);
    const b = separated.addGroup(separated.root, 'B');
    addCubeMesh(b.mesh, 10);
    b.localTransform = new Matrix4().makeTranslation(30, 0, 0);
    const h2 = makeAppHarness(separated);
    h2.app.selectGroupNode(a.id);
    h2.app.selectGroupNode(b.id, true);
    expect(h2.app.intersectSelection()).toBe(false);
    expect(h2.app.scene.root.children).toHaveLength(2);
    expect(h2.app.scene.findGroup(a.id)!.mesh.faces.size).toBe(6);
    expect(h2.app.scene.findGroup(b.id)!.mesh.faces.size).toBe(6);
  });

  it('resets a painted face texture from the context menu and restores it with undo', () => {
    const scene = new Scene();
    addCubeMesh(scene.root.mesh, 10);
    const faceId = [...scene.root.mesh.faces.keys()][0];
    const face = scene.root.mesh.faces.get(faceId)!;
    face.materialId = 'tex';
    face.uvTransform = [1, 0, 0, 0, 1, 0, 12, 34, 1];
    face.uvProjected = true;
    face.uvAuto = false;
    const h = makeAppHarness(scene);
    h.app.palette.entries.set('tex', {
      kind: 'texture',
      id: 'tex',
      name: 'Brick',
      tileWidth: 24,
      tileHeight: 12,
      textures: {},
      material: {},
    } as unknown as TextureEntry);
    (h.app as unknown as { contextFaceId: number | null }).contextFaceId = faceId;

    h.contextTextureResetBtn.click();
    const reset = h.app.model.faces.get(faceId)!;
    expect(reset.uvTransform).toBeUndefined();
    expect(reset.uvProjected).toBeUndefined();
    expect(reset.uvAuto).toBeUndefined();
    expect(h.app.resetFaceTexture(faceId)).toBe(false);

    h.app.undo();
    const undone = h.app.model.faces.get(faceId)!;
    expect(undone.uvTransform).toEqual([1, 0, 0, 0, 1, 0, 12, 34, 1]);
    expect(undone.uvProjected).toBe(true);
  });

  it('restores the automatic default wrap on a curved painted patch', () => {
    const scene = new Scene();
    const model = scene.root.mesh;
    const a = model.addVertex({ x: 0, y: 0, z: 0 });
    const b = model.addVertex({ x: 10, y: 0, z: 0 });
    const c = model.addVertex({ x: 0, y: 10, z: 0 });
    const d = model.addVertex({ x: 0, y: 8.66, z: 5 });
    const first = model.addFace([[a, b, c]], true, 1, 'tex');
    model.addFace([[a, b, d]], true, 1, 'tex');
    const h = makeAppHarness(scene);
    h.app.palette.entries.set('tex', {
      kind: 'texture',
      id: 'tex',
      name: 'Brick',
      tileWidth: 24,
      tileHeight: 12,
      textures: {},
      material: {},
    } as unknown as TextureEntry);

    expect(h.app.resetFaceTexture(first)).toBe(true);
    for (const face of h.app.model.faces.values()) {
      expect(face.uvAuto).toBe(true);
      expect(face.uvTransform).toHaveLength(9);
    }
  });

  it('imports a SketchUp model, clears clipboard state, frames visible geometry, and reports counts', async () => {
    const scene = new Scene();
    const old = scene.addGroup(scene.root, 'Old');
    addCubeMesh(old.mesh, 10);
    const h = makeAppHarness(scene);
    const rawApp = h.app as unknown as {
      clipboard: unknown;
      pasteReturnTool: string | null;
      pastePreviewKey: string;
      updateAxisWidget(): void;
    };
    rawApp.clipboard = { kind: 'mesh' };
    rawApp.pasteReturnTool = 'paste';
    rawApp.pastePreviewKey = 'old';
    (window as unknown as { setTimeout: (fn?: () => void) => number }).setTimeout = (fn) => {
      fn?.();
      return 1;
    };

    await h.app.importSkpFile(fakeSkpFile('hidden.skp', makeImportSkpBytes()));

    expect(h.app.scene.root.children).toHaveLength(1);
    expect(h.app.scene.root.children[0].name).toBe('Hidden Far');
    expect(h.app.scene.root.children[0].visible).toBe(false);
    expect(h.app.scene.root.mesh.faces.size).toBe(1);
    expect(rawApp.clipboard).toBeNull();
    expect(rawApp.pasteReturnTool).toBeNull();
    expect(rawApp.pastePreviewKey).toBe('');
    expect(h.hintEl.textContent).toBe('Imported hidden.skp: 2 faces, 1 group, 0 components.');
    expect(h.undoBtn.disabled).toBe(true);
    expect(h.controls.target.x).toBeCloseTo(5, 6);
    expect(h.controls.target.y).toBeCloseTo(5, 6);
    expect(h.controls.target.z).toBeCloseTo(0, 6);
    expect(h.importProgressEl.classList.contains('hidden')).toBe(true);
  });

  it('shows progress while the SketchUp worker parses and builds a model', async () => {
    const h = makeAppHarness(new Scene());
    FakeImportWorker.auto = false;
    const importing = h.app.importSkpFile(fakeSkpFile('big.skp', makeImportSkpBytes()));
    for (let i = 0; i < 20 && FakeImportWorker.instances.length === 0; i++) await Promise.resolve();
    expect(FakeImportWorker.instances).toHaveLength(1);
    const worker = FakeImportWorker.instances[0];
    expect(String(worker.url)).toContain('skpImport.worker');
    expect(worker.options?.type).toBe('module');
    expect(h.importProgressEl.classList.contains('hidden')).toBe(false);
    expect(h.importProgressTitleEl.textContent).toBe('Importing big.skp');
    expect(h.importProgressDetailEl.textContent).toBe('Reading file...');
    expect(h.importProgressTrackEl.classList.contains('indeterminate')).toBe(true);

    worker.emit({
      type: 'progress',
      progress: { phase: 'parsing', fraction: 0.5, message: 'Parsing file: 50 of 100 parts' },
    });
    expect(h.importProgressDetailEl.textContent).toBe('Parsing file: 50 of 100 parts');
    expect(h.importProgressTrackEl.classList.contains('indeterminate')).toBe(false);
    expect(h.importProgressFillEl.style.width).toBe('38%');
    expect(h.importProgressPercentEl.textContent).toBe('38%');

    worker.emit({
      type: 'progress',
      progress: { phase: 'building', fraction: 0.5, message: 'Building model' },
    });
    expect(h.importProgressFillEl.style.width).toBe('84%');
    expect(h.importProgressPercentEl.textContent).toBe('84%');

    const result = importSkpToScene(makeImportSkpBytes());
    const { scene, materials, ...stats } = result;
    worker.emit({ type: 'done', serializedScene: scene.serialize(), stats, materials });
    await importing;

    expect(worker.terminated).toBe(true);
    expect(h.importProgressEl.classList.contains('hidden')).toBe(true);
    expect(h.hintEl.textContent).toContain('Imported big.skp');
  });

  it('hides the progress indicator when the SketchUp worker reports an error', async () => {
    const h = makeAppHarness(new Scene());
    FakeImportWorker.auto = false;
    const importing = h.app.importSkpFile(fakeSkpFile('broken.skp', makeImportSkpBytes()));
    for (let i = 0; i < 20 && FakeImportWorker.instances.length === 0; i++) await Promise.resolve();
    const worker = FakeImportWorker.instances[0];
    worker.emit({ type: 'error', message: 'Bad SketchUp data' });
    await importing;

    expect(worker.terminated).toBe(true);
    expect(h.importProgressEl.classList.contains('hidden')).toBe(true);
    expect(h.hintEl.textContent).toContain('Could not import broken.skp: Bad SketchUp data');
  });

  it('picks a SketchUp model with the native desktop dialog and imports it', async () => {
    const h = makeAppHarness(new Scene());
    const openSkpFile = vi.fn(async () => ({
      name: 'desk.skp',
      data: makeImportSkpBytes(),
    }));
    (h.app as unknown as { desktop: DesktopBridge }).desktop = {
      openSkpFile,
    } as unknown as DesktopBridge;

    await (h.app as unknown as { openSkpPicker(): Promise<void> }).openSkpPicker();

    expect(openSkpFile).toHaveBeenCalledTimes(1);
    expect(h.hintEl.textContent).toContain('Imported desk.skp: 2 faces, 1 group, 0 components.');
  });

  it('picks an image with the native desktop dialog and starts image placement', async () => {
    const h = makeAppHarness(new Scene());
    const openImageFile = vi.fn(async () => ({
      name: 'plan.jpg',
      data: new Uint8Array([1, 2, 3]),
    }));
    const startImageImport = vi.fn(async (_file: File) => true);
    (h.app as unknown as { desktop: DesktopBridge }).desktop = {
      openImageFile,
    } as unknown as DesktopBridge;
    (h.app as unknown as { startImageImport(file: File): Promise<boolean> }).startImageImport =
      startImageImport;

    await (h.app as unknown as { openImagePicker(): Promise<void> }).openImagePicker();

    expect(openImageFile).toHaveBeenCalledTimes(1);
    expect(startImageImport).toHaveBeenCalledTimes(1);
    const file = startImageImport.mock.calls[0][0];
    expect(file.name).toBe('plan.jpg');
    expect(file.type).toBe('image/jpeg');
    expect(file.size).toBe(3);
  });

  it('imports SketchUp colors and textures into the palette and scene', async () => {
    const builder = create();
    const paint = builder.addMaterial('Paint', [200, 40, 40]);
    const png = new Uint8Array([
      137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0,
      0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99,
      248, 255, 255, 255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69,
      78, 68, 174, 66, 96, 130,
    ]);
    const brick = builder.addTextureMaterialBytes('Brick', png, { width: 24, height: 12 });
    builder.addFace([[0, 0, 0], [10, 0, 0], [0, 10, 0]], { material: paint });
    builder.addFace([[0, 0, 10], [24, 0, 10], [24, 12, 10], [0, 12, 10]], { material: brick });
    const h = makeAppHarness(new Scene());
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const addTexture = vi
      .spyOn(h.app.palette, 'addTexture')
      .mockImplementation((spec) => {
        const entry = { ...spec, textures: {}, material: {} } as unknown as ReturnType<
          typeof h.app.palette.addTexture
        >;
        h.app.palette.entries.set(spec.id, entry);
        return entry;
      });
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:imported-texture');
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      await h.app.importSkpFile(fakeSkpFile('paints.skp', builder.toBytes()));
      expect(addTexture).toHaveBeenCalledTimes(1);
      const entries = [...h.app.palette.entries.values()];
      const color = entries.find((entry) => entry.name === 'Paint');
      const texture = entries.find((entry) => entry.name === 'Brick');
      expect(color?.kind).toBe('color');
      if (color?.kind === 'color') expect(color.color).toBe('#c82828');
      expect(texture?.kind).toBe('texture');
      if (texture?.kind === 'texture') {
        expect(texture.tileWidth).toBe(24);
        expect(texture.tileHeight).toBe(12);
        expect(texture.urls.baseColor).toBe('blob:imported-texture');
        expect([...new Uint8Array(await texture.files.baseColor.arrayBuffer())]).toEqual([...png]);
      }
      const rootFaces = [...h.app.scene.root.mesh.faces.values()];
      expect(rootFaces[0].materialId).toBe(color!.id);
      expect(rootFaces[1].materialId).toBe(texture!.id);
      expect(h.hintEl.textContent).toBe('Imported paints.skp: 2 faces, 0 groups, 0 components, 2 materials (1 texture).');
    } finally {
      addTexture.mockRestore();
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('applies a colorized texture tint to the palette material', () => {
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    try {
      const palette = new TexturePalette();
      const entry = palette.addTexture({
        kind: 'texture',
        id: 'tinted',
        name: 'Tinted',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: false,
        urls: { baseColor: 'blob:tinted' },
        files: { baseColor: new Blob(['tinted']) },
        tint: '#FFCC00',
      });
      expect(entry.tint).toBe('#ffcc00');
      expect(entry.material.color.getHexString()).toBe('ffcc00');
    } finally {
      loadSpy.mockRestore();
    }
  });

  it('forwards imported SketchUp texture tints to the palette', () => {
    const h = makeAppHarness(new Scene());
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const addTexture = vi
      .spyOn(h.app.palette, 'addTexture')
      .mockImplementation((spec) => {
        const entry = { ...spec, textures: {}, material: {} } as unknown as ReturnType<
          typeof h.app.palette.addTexture
        >;
        h.app.palette.entries.set(spec.id, entry);
        return entry;
      });
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:tinted');
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      (
        h.app as unknown as {
          applySkpMaterials(materials: Array<Record<string, unknown>>): boolean;
        }
      ).applySkpMaterials([
        {
          id: 'skp-material-2',
          name: 'Tinted Texture',
          kind: 'texture',
          color: '#c8cc38',
          tileWidth: 24,
          tileHeight: 24,
          opacity: 1,
          mimeType: 'image/png',
          image: new Uint8Array([137, 80, 78, 71]),
          tint: '#c8cc38',
          colorizeType: 0,
        },
      ]);
      expect(addTexture).toHaveBeenCalledWith(expect.objectContaining({ tint: '#c8cc38' }));
    } finally {
      addTexture.mockRestore();
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('creates transparent palette materials for colors and textures with opacity', () => {
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    try {
      const palette = new TexturePalette();
      const glass = palette.addColor({
        kind: 'color',
        id: 'glass',
        name: 'Glass',
        color: '#a0d2ff',
        opacity: 0.35,
      });
      expect(glass.material.transparent).toBe(true);
      expect(glass.material.opacity).toBeCloseTo(0.35, 6);
      expect(glass.material.depthWrite).toBe(false);

      const tint = palette.addTexture({
        kind: 'texture',
        id: 'tint',
        name: 'Tint',
        category: 'Textures',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: false,
        urls: { baseColor: 'blob:tint' },
        files: { baseColor: new Blob(['tint']) },
        opacity: 0.4,
      });
      expect(tint.opacity).toBeCloseTo(0.4, 6);
      expect(tint.material.transparent).toBe(true);
      expect(tint.material.opacity).toBeCloseTo(0.4, 6);
      expect(tint.material.depthWrite).toBe(false);
    } finally {
      loadSpy.mockRestore();
    }
  });

  it('imports SketchUp material opacity for colors, textures, groups and components', async () => {
    const builder = create();
    const glass = builder.addMaterial('Glass', [160, 210, 255], 0.35);
    const png = new Uint8Array([
      137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0,
      0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99,
      248, 255, 255, 255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69,
      78, 68, 174, 66, 96, 130,
    ]);
    const tint = builder.addTextureMaterialBytes('Tint', png, {
      width: 24,
      height: 12,
      opacity: 0.4,
    });
    builder.addGroup(
      (def) => {
        def.addFace([[0, 0, 0], [10, 0, 0], [0, 10, 0]]);
      },
      { name: 'Glass Group', material: glass },
    );
    const panel = builder.addComponentDefinition('Panel', (def) => {
      def.addFace([[0, 0, 0], [4, 0, 0], [0, 4, 0]]);
    });
    builder.addInstance(panel, { name: 'Glass Panel', material: glass });
    builder.addFace(
      [[0, 0, 10], [24, 0, 10], [24, 12, 10], [0, 12, 10]],
      { material: tint },
    );
    const h = makeAppHarness(new Scene());
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const addTexture = vi
      .spyOn(h.app.palette, 'addTexture')
      .mockImplementation((spec) => {
        const entry = { ...spec, textures: {}, material: {} } as unknown as ReturnType<
          typeof h.app.palette.addTexture
        >;
        h.app.palette.entries.set(spec.id, entry);
        return entry;
      });
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:imported-texture');
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      await h.app.importSkpFile(fakeSkpFile('transparent.skp', builder.toBytes()));
      const entries = [...h.app.palette.entries.values()];
      const glassEntry = entries.find((entry) => entry.name === 'Glass');
      expect(glassEntry?.kind).toBe('color');
      if (glassEntry?.kind === 'color') {
        expect(glassEntry.opacity).toBeCloseTo(0.35, 6);
        expect(glassEntry.material.transparent).toBe(true);
        expect(glassEntry.material.opacity).toBeCloseTo(0.35, 6);
        expect(glassEntry.material.depthWrite).toBe(false);
      }
      expect(addTexture).toHaveBeenCalledWith(expect.objectContaining({ name: 'Tint', opacity: 0.4 }));
      const tintEntry = entries.find((entry) => entry.name === 'Tint');
      expect(tintEntry?.kind).toBe('texture');
      expect(tintEntry?.opacity).toBeCloseTo(0.4, 6);

      const group = h.app.scene.root.children.find((node) => node.name === 'Glass Group')!;
      expect(group.defaultMaterial).toBe(glassEntry!.id);
      expect(faceMaterial([...group.mesh.faces.values()][0], group)).toBe(glassEntry!.id);
      const component = h.app.scene.root.children.find((node) => node.name === 'Glass Panel')!;
      expect(component.defaultMaterial).toBe(glassEntry!.id);
      expect(faceMaterial([...component.mesh.faces.values()][0], component)).toBe(glassEntry!.id);
      expect([...h.app.scene.root.mesh.faces.values()][0].materialId).toBe(tintEntry!.id);
    } finally {
      addTexture.mockRestore();
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('replaces old SketchUp palette materials and falls back to color for missing texture data', () => {
    const h = makeAppHarness(new Scene());
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    h.app.palette.addColor({ kind: 'color', id: 'skp-material-1', name: 'Old', color: '#000000' });
    h.app.palette.addColor({ kind: 'color', id: 'custom', name: 'Custom', color: '#ffffff' });
    const apply = (
      h.app as unknown as {
        applySkpMaterials(materials: Array<Record<string, unknown>>): boolean;
      }
    ).applySkpMaterials.bind(h.app);

    const changed = apply([
      {
        id: 'skp-material-2',
        name: 'New Paint',
        kind: 'color',
        color: '#112233',
        tileWidth: 24,
        tileHeight: 24,
        opacity: 1,
      },
      {
        id: 'skp-material-3',
        name: 'Broken Texture',
        kind: 'texture',
        color: '#445566',
        tileWidth: 24,
        tileHeight: 24,
        opacity: 0.5,
      },
    ]);

    expect(changed).toBe(true);
    expect([...h.app.palette.entries.keys()].sort()).toEqual([
      'custom',
      'skp-material-2',
      'skp-material-3',
    ]);
    const fallback = h.app.palette.entries.get('skp-material-3');
    expect(fallback?.kind).toBe('color');
    if (fallback?.kind === 'color') {
      expect(fallback.color).toBe('#445566');
      expect(fallback.opacity).toBeCloseTo(0.5, 6);
    }
  });

  it('keeps the old palette when creating an imported texture URL fails', () => {
    const h = makeAppHarness(new Scene());
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    h.app.palette.addColor({ kind: 'color', id: 'skp-material-1', name: 'Old', color: '#000000' });
    const apply = (
      h.app as unknown as {
        applySkpMaterials(materials: Array<Record<string, unknown>>): boolean;
      }
    ).applySkpMaterials.bind(h.app);
    const createSpy = vi
      .spyOn(URL, 'createObjectURL')
      .mockReturnValueOnce('blob:first')
      .mockImplementationOnce(() => {
        throw new Error('URL failed');
      });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      expect(() =>
        apply([
          {
            id: 'skp-material-2',
            name: 'First',
            kind: 'texture',
            color: '#112233',
            tileWidth: 24,
            tileHeight: 24,
            opacity: 1,
            mimeType: 'image/png',
            image: new Uint8Array([137, 80, 78, 71]),
          },
          {
            id: 'skp-material-3',
            name: 'Second',
            kind: 'texture',
            color: '#445566',
            tileWidth: 24,
            tileHeight: 24,
            opacity: 1,
            mimeType: 'image/png',
            image: new Uint8Array([137, 80, 78, 71]),
          },
        ]),
      ).toThrow('URL failed');
      expect(revokeSpy).toHaveBeenCalledWith('blob:first');
      expect([...h.app.palette.entries.keys()]).toEqual(['skp-material-1']);
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('asks before replacing a non-empty model and keeps it when cancelled', async () => {
    const scene = new Scene();
    const old = scene.addGroup(scene.root, 'Old');
    addCubeMesh(old.mesh, 10);
    const h = makeAppHarness(scene);
    const confirm = vi.fn(() => false);
    (window as unknown as { confirm: () => boolean }).confirm = confirm;

    await h.app.importSkpFile(fakeSkpFile('hidden.skp', makeImportSkpBytes()));

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([old.id]);
    expect(h.app.scene.root.mesh.faces.size).toBe(0);
  });
});

function fakeTextFile(name: string, text: string): File {
  return {
    name,
    size: new TextEncoder().encode(text).byteLength,
    text: async () => text,
  } as unknown as File;
}

describe('App open, save and export', () => {
  it('saves the scene to a project file and opens it again', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    box.localTransform = new Matrix4().makeTranslation(6, 0, 0);
    const h = makeAppHarness(scene);
    (h.app as unknown as { projectName: string }).projectName = 'Test.Room';
    h.app.palette.addColor({ kind: 'color', id: 'skp-material-17', name: 'Paint', color: '#c82828' });
    h.app.palette.addColor({
      kind: 'color',
      id: 'skp-material-18',
      name: 'Glass',
      color: '#a0d2ff',
      opacity: 0.35,
    });

    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      await h.app.saveProjectFile();
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }

    const anchor = h.body.children.find((child) => child.tagName === 'a')!;
    expect(anchor.download).toBe('Test.Room.modelmax.json');
    expect(blobs).toHaveLength(1);
    const text = await blobs[0].text();
    const parsed = parseProjectFile(text);
    expect(parsed.name).toBe('Test.Room');
    expect(parsed.scene.serialize()).toBe(scene.serialize());
    expect(parsed.colors).toEqual([
      { id: 'skp-material-17', name: 'Paint', color: '#c82828' },
      { id: 'skp-material-18', name: 'Glass', color: '#a0d2ff', opacity: 0.35 },
    ]);
    expect(h.hintEl.textContent).toBe('Saved Test.Room.modelmax.json.');

    const before = h.app.scene.serialize();
    const extra = h.app.scene.addGroup(h.app.scene.root, 'Extra');
    addCubeMesh(extra.mesh, 5);
    h.app.rebuild();
    await h.app.openProjectFile(fakeTextFile('test.modelmax.json', text));

    expect(h.app.scene.serialize()).toBe(before);
    expect((h.app as unknown as { projectName: string }).projectName).toBe('Test.Room');
    expect(h.hintEl.textContent).toBe('Opened test.modelmax.json.');
    expect(h.app.history.canUndo()).toBe(false);
    expect(h.app.selectedGroupId).toBeNull();
  });

  it('asks before replacing the current model when opening a project', async () => {
    const scene = new Scene();
    const old = scene.addGroup(scene.root, 'Old');
    addCubeMesh(old.mesh, 10);
    const h = makeAppHarness(scene);
    const confirm = vi.fn(() => false);
    (window as unknown as { confirm: () => boolean }).confirm = confirm;
    const text = JSON.stringify({
      format: 'modelmax3d-project',
      version: 1,
      name: 'Other',
      scene: JSON.parse(new Scene().serialize()),
      textures: [],
    });

    await h.app.openProjectFile(fakeTextFile('other.modelmax.json', text));

    expect(confirm).toHaveBeenCalledTimes(1);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([old.id]);
  });

  it('starts a new project after confirmation and resets editing and camera state', () => {
    const scene = new Scene();
    const old = scene.addGroup(scene.root, 'Old');
    addCubeMesh(old.mesh, 10);
    const h = makeAppHarness(scene);
    (h.app as unknown as { projectName: string }).projectName = 'Room';
    h.app.history.record(scene.serialize());
    h.app.selectGroupNode(old.id);
    h.app.palette.addColor({ kind: 'color', id: 'skp-material-1', name: 'Old', color: '#123456' });
    h.app.palette.addColor({ kind: 'color', id: 'project-red', name: 'Project Red', color: '#ff0000' });
    h.app.activeMaterialId = 'skp-material-1';
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const confirm = vi.fn(() => false);
    (window as unknown as { confirm: () => boolean }).confirm = confirm;

    h.app.newProject();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(h.app.scene.root.children.map((child) => child.id)).toEqual([old.id]);
    expect(h.app.scene.findGroup(old.id)).not.toBeNull();
    expect(h.app.palette.entries.has('skp-material-1')).toBe(true);

    h.app.view.camera.position.set(2400, -1800, 900);
    h.app.view.controls.target.set(500, 400, 300);
    h.app.view.camera.up.set(0, 1, 0);
    h.app.view.camera.zoom = 1.5;
    h.app.view.controls.maxDistance = 9000;
    confirm.mockReturnValue(true);
    h.app.newProject();
    expect(confirm).toHaveBeenCalledTimes(2);
    expect(h.app.scene.root.children).toHaveLength(0);
    expect(h.app.scene.root.mesh.faces.size).toBe(0);
    expect((h.app as unknown as { projectName: string }).projectName).toBe('model');
    expect(h.app.history.canUndo()).toBe(false);
    expect(h.app.history.canRedo()).toBe(false);
    expect(h.app.selectedGroupId).toBeNull();
    expect(h.app.palette.entries.has('skp-material-1')).toBe(false);
    expect(h.app.palette.entries.has('project-red')).toBe(false);
    expect(h.app.palette.entries.has('color-white')).toBe(true);
    expect(h.app.activeMaterialId).toBeNull();
    expect(h.hintEl.textContent).toBe('Started a new project.');
    expect(h.app.view.camera.position.x).toBeCloseTo(130, 5);
    expect(h.app.view.camera.position.y).toBeCloseTo(-170, 5);
    expect(h.app.view.camera.position.z).toBeCloseTo(130, 5);
    expect(h.app.view.controls.target.length()).toBeCloseTo(0, 5);
    expect(h.app.view.camera.up.x).toBeCloseTo(0, 5);
    expect(h.app.view.camera.up.y).toBeCloseTo(0, 5);
    expect(h.app.view.camera.up.z).toBeCloseTo(1, 5);
    expect(h.app.view.camera.zoom).toBe(1);
    expect(h.app.view.controls.maxDistance).toBe(6000);
    expect(h.app.view.camera.near).toBe(MIN_CAMERA_DISTANCE);
    expect(h.app.view.camera.far).toBe(20000);
  });

  it('guards unsaved changes before unload and clears after save, undo, new, and open', async () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const cleanEvent = { preventDefault: vi.fn(), returnValue: '' as string | null };
    h.app.handleBeforeUnload(cleanEvent as unknown as BeforeUnloadEvent);
    expect(cleanEvent.preventDefault).not.toHaveBeenCalled();
    expect(h.app.hasUnsavedChanges).toBe(false);

    expect(h.app.commit('Add Box', (model) => addCubeMesh(model, 10))).toBe(true);
    expect(h.app.hasUnsavedChanges).toBe(true);
    const dirtyEvent = { preventDefault: vi.fn(), returnValue: '' as string | null };
    h.app.handleBeforeUnload(dirtyEvent as unknown as BeforeUnloadEvent);
    expect(dirtyEvent.preventDefault).toHaveBeenCalledTimes(1);
    expect(dirtyEvent.returnValue).toBe('');

    h.app.undo();
    expect(h.app.hasUnsavedChanges).toBe(false);
    const undoEvent = { preventDefault: vi.fn(), returnValue: '' as string | null };
    h.app.handleBeforeUnload(undoEvent as unknown as BeforeUnloadEvent);
    expect(undoEvent.preventDefault).not.toHaveBeenCalled();
    h.app.redo();
    expect(h.app.hasUnsavedChanges).toBe(true);

    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      await h.app.saveProjectFile();
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
    expect(h.app.hasUnsavedChanges).toBe(false);
    const savedEvent = { preventDefault: vi.fn(), returnValue: '' as string | null };
    h.app.handleBeforeUnload(savedEvent as unknown as BeforeUnloadEvent);
    expect(savedEvent.preventDefault).not.toHaveBeenCalled();

    expect(h.app.commit('Add Box 2', (model) => addCubeMesh(model, 8))).toBe(true);
    expect(h.app.hasUnsavedChanges).toBe(true);
    const confirm = vi.fn(() => true);
    (window as unknown as { confirm: () => boolean }).confirm = confirm;
    h.app.newProject();
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(h.app.hasUnsavedChanges).toBe(false);

    expect(h.app.commit('Add Box 3', (model) => addCubeMesh(model, 6))).toBe(true);
    expect(h.app.hasUnsavedChanges).toBe(true);
    const text = JSON.stringify({
      format: 'modelmax3d-project',
      version: 1,
      name: 'Other',
      scene: JSON.parse(new Scene().serialize()),
      textures: [],
    });
    await h.app.openProjectFile(fakeTextFile('other.modelmax.json', text));
    expect(confirm).toHaveBeenCalledTimes(2);
    expect(h.app.hasUnsavedChanges).toBe(false);
    const openedEvent = { preventDefault: vi.fn(), returnValue: '' as string | null };
    h.app.handleBeforeUnload(openedEvent as unknown as BeforeUnloadEvent);
    expect(openedEvent.preventDefault).not.toHaveBeenCalled();
  });

  it('uses the desktop bridge for native save, open, and dirty state', async () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    let savedText = '';
    let openedText = JSON.stringify({
      format: 'modelmax3d-project',
      version: 1,
      name: 'Opened',
      scene: JSON.parse(new Scene().serialize()),
      textures: [],
    });
    const openProject = vi.fn(async () => ({
      path: 'C:\\Work\\Opened.modelmax.json',
      text: openedText,
    }));
    const saveProject = vi.fn(
      async (request: {
        text: string;
        suggestedName: string;
        existingPath: string | null;
      }): Promise<{ path: string } | null> => {
        savedText = request.text;
        return { path: 'C:\\Work\\Room.modelmax.json' };
      },
    );
    const saveExportFiles = vi.fn(async () => null);
    const setDirty = vi.fn();
    const onSaveBeforeClose = vi.fn();
    const bridge: DesktopBridge = {
      openProject,
      openProjectPath: vi.fn(),
      saveProject,
      saveExportFiles,
      setDirty,
      getSetting: vi.fn(() => null),
      setSetting: vi.fn(),
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose,
    };
    (h.app as unknown as { desktop: DesktopBridge }).desktop = bridge;

    expect(h.app.commit('Add Box', (model) => addCubeMesh(model, 10))).toBe(true);
    expect(setDirty).toHaveBeenLastCalledWith(true);
    expect(await h.app.saveProjectFile()).toBe(true);
    expect(saveProject).toHaveBeenCalledTimes(1);
    expect(saveProject.mock.calls[0][0].existingPath).toBeNull();
    expect(saveProject.mock.calls[0][0].suggestedName).toBe('model.modelmax.json');
    expect(JSON.parse(savedText).format).toBe('modelmax3d-project');
    expect(h.app.hasUnsavedChanges).toBe(false);
    expect(setDirty).toHaveBeenLastCalledWith(false);
    expect((h.app as unknown as { projectName: string }).projectName).toBe('Room');

    expect(await h.app.saveProjectFile()).toBe(true);
    expect(saveProject).toHaveBeenLastCalledWith(
      expect.objectContaining({ existingPath: 'C:\\Work\\Room.modelmax.json' }),
    );

    expect(h.app.commit('Add Box 2', (model) => addCubeMesh(model, 8))).toBe(true);
    saveProject.mockResolvedValueOnce(null);
    expect(await h.app.saveProjectFile()).toBe(false);
    expect(h.app.hasUnsavedChanges).toBe(true);
    expect(h.hintEl.textContent).toBe('Save cancelled.');

    openedText = savedText;
    const confirm = vi.fn(() => true);
    (window as unknown as { confirm: () => boolean }).confirm = confirm;
    await (h.app as unknown as { openProjectFromDesktop(): Promise<void> }).openProjectFromDesktop();
    expect(openProject).toHaveBeenCalledTimes(1);
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(h.app.hasUnsavedChanges).toBe(false);
    expect((h.app as unknown as { projectName: string }).projectName).toBe('Room');
    expect((h.app as unknown as { currentProjectPath: string | null }).currentProjectPath).toBe(
      'C:\\Work\\Opened.modelmax.json',
    );
    expect(setDirty).toHaveBeenLastCalledWith(false);

    h.app.newProject();
    expect((h.app as unknown as { currentProjectPath: string | null }).currentProjectPath).toBeNull();
  });

  it('saves a project through the chunked desktop save bridge and cancels on failure', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    h.app.palette.addColor({ kind: 'color', id: 'color-custom', name: 'Custom', color: '#123456' });
    const chunks: string[] = [];
    let nextId = 0;
    const saveProject = vi.fn();
    const saveProjectBegin = vi.fn(
      async (_request: {
        suggestedName: string;
        existingPath: string | null;
        saveAs?: boolean;
      }): Promise<{ id: number; path: string } | null> => {
        nextId += 1;
        return { id: nextId, path: 'C:\\Work\\Room.modelmax.json' };
      },
    );
    const saveProjectWrite = vi.fn(async (_id: number, chunk: string) => {
      chunks.push(chunk);
    });
    const saveProjectFinish = vi.fn(async (_id: number) => ({
      path: 'C:\\Work\\Room.modelmax.json',
    }));
    const saveProjectCancel = vi.fn(async (_id: number) => {});
    const setDirty = vi.fn();
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath: vi.fn(),
      saveProject,
      saveProjectBegin,
      saveProjectWrite,
      saveProjectFinish,
      saveProjectCancel,
      saveExportFiles: vi.fn(),
      setDirty,
      getSetting: vi.fn(() => null),
      setSetting: vi.fn(),
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    (h.app as unknown as { desktop: DesktopBridge }).desktop = bridge;
    expect(h.app.commit('Add Box', (model) => addCubeMesh(model, 10))).toBe(true);

    expect(await h.app.saveProjectFile()).toBe(true);
    expect(saveProject).not.toHaveBeenCalled();
    expect(saveProjectBegin).toHaveBeenCalledWith({
      suggestedName: 'model.modelmax.json',
      existingPath: null,
      saveAs: false,
    });
    expect(saveProjectWrite.mock.calls.length).toBeGreaterThan(1);
    expect(saveProjectWrite.mock.calls[0][0]).toBe(1);
    expect(saveProjectFinish).toHaveBeenCalledWith(1);
    expect(saveProjectCancel).not.toHaveBeenCalled();
    const parsed = parseProjectFile(chunks.join(''));
    expect(parsed.scene.serialize()).toBe(h.app.scene.serialize());
    expect(parsed.colors).toEqual([{ id: 'color-custom', name: 'Custom', color: '#123456' }]);
    expect((h.app as unknown as { currentProjectPath: string | null }).currentProjectPath).toBe(
      'C:\\Work\\Room.modelmax.json',
    );
    expect(h.app.hasUnsavedChanges).toBe(false);
    expect(setDirty).toHaveBeenLastCalledWith(false);
    expect(h.hintEl.textContent).toBe('Saved Room.modelmax.json.');

    // Cancelled dialog leaves the project dirty.
    saveProjectBegin.mockResolvedValueOnce(null);
    expect(h.app.commit('Add Box 2', (model) => addCubeMesh(model, 8))).toBe(true);
    expect(await h.app.saveProjectFile(true)).toBe(false);
    expect(h.hintEl.textContent).toBe('Save cancelled.');
    expect(h.app.hasUnsavedChanges).toBe(true);

    // A failed write cancels the save session and keeps the project dirty.
    saveProjectWrite.mockRejectedValueOnce(new Error('Disk full'));
    expect(await h.app.saveProjectFile()).toBe(false);
    expect(saveProjectCancel).toHaveBeenCalledWith(2);
    expect(h.hintEl.textContent).toBe('Could not save the project: Disk full');
    expect(h.app.hasUnsavedChanges).toBe(true);
  });

  it('saves under a new name without changing the original project on Save As', async () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const saveProject = vi.fn(async () => ({ path: 'C:\\Work\\Room Copy.modelmax.json' }));
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath: vi.fn(),
      saveProject,
      saveExportFiles: vi.fn(),
      setDirty: vi.fn(),
      getSetting: vi.fn(() => null),
      setSetting: vi.fn(),
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    const raw = h.app as unknown as {
      desktop: DesktopBridge;
      projectName: string;
      currentProjectPath: string | null;
    };
    raw.desktop = bridge;
    raw.projectName = 'Room';
    raw.currentProjectPath = 'C:\\Work\\Room.modelmax.json';
    expect(h.app.commit('Add Box', (model) => addCubeMesh(model, 10))).toBe(true);
    expect(h.app.hasUnsavedChanges).toBe(true);

    expect(await h.app.saveProjectFile(true)).toBe(true);
    expect(saveProject).toHaveBeenCalledTimes(1);
    expect(saveProject).toHaveBeenCalledWith(
      expect.objectContaining({
        suggestedName: 'Room.modelmax.json',
        existingPath: 'C:\\Work\\Room.modelmax.json',
        saveAs: true,
      }),
    );
    expect(raw.currentProjectPath).toBe('C:\\Work\\Room Copy.modelmax.json');
    expect(raw.projectName).toBe('Room Copy');
    expect(h.app.hasUnsavedChanges).toBe(false);
    expect(h.hintEl.textContent).toBe('Saved Room Copy.modelmax.json.');
  });

  it('keeps the current project unchanged when Save As is cancelled or fails', async () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const saveProject = vi.fn(async (): Promise<{ path: string } | null> => null);
    const setSetting = vi.fn();
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath: vi.fn(),
      saveProject,
      saveExportFiles: vi.fn(),
      setDirty: vi.fn(),
      getSetting: vi.fn(() => null),
      setSetting,
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    const raw = h.app as unknown as {
      desktop: DesktopBridge;
      projectName: string;
      currentProjectPath: string | null;
      recentProjects: string[];
    };
    raw.desktop = bridge;
    raw.projectName = 'Room';
    raw.currentProjectPath = 'C:\\Work\\Room.modelmax.json';
    raw.recentProjects = ['C:\\Work\\Room.modelmax.json'];
    expect(h.app.commit('Add Box', (model) => addCubeMesh(model, 10))).toBe(true);

    expect(await h.app.saveProjectFile(true)).toBe(false);
    expect(saveProject).toHaveBeenLastCalledWith(
      expect.objectContaining({
        existingPath: 'C:\\Work\\Room.modelmax.json',
        saveAs: true,
      }),
    );
    expect(raw.currentProjectPath).toBe('C:\\Work\\Room.modelmax.json');
    expect(raw.projectName).toBe('Room');
    expect(raw.recentProjects).toEqual(['C:\\Work\\Room.modelmax.json']);
    expect(setSetting).not.toHaveBeenCalled();
    expect(h.app.hasUnsavedChanges).toBe(true);
    expect(h.hintEl.textContent).toBe('Save cancelled.');

    saveProject.mockRejectedValueOnce(new Error('Disk full'));
    expect(await h.app.saveProjectFile(true)).toBe(false);
    expect(raw.currentProjectPath).toBe('C:\\Work\\Room.modelmax.json');
    expect(raw.projectName).toBe('Room');
    expect(raw.recentProjects).toEqual(['C:\\Work\\Room.modelmax.json']);
    expect(setSetting).not.toHaveBeenCalled();
    expect(h.app.hasUnsavedChanges).toBe(true);
    expect(h.hintEl.textContent).toBe('Could not save the project: Disk full');
  });

  it('routes desktop menu commands to the matching app actions', async () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    const calls: string[] = [];
    const raw = h.app as unknown as Record<string, unknown>;
    raw.newProject = vi.fn(() => calls.push('new'));
    raw.openProjectFromDesktop = vi.fn(async () => {
      calls.push('open');
    });
    raw.openRecentProject = vi.fn(async (filePath: string) => {
      calls.push(`open-recent:${filePath}`);
    });
    raw.saveProjectFile = vi.fn(async (saveAs = false) => {
      calls.push(saveAs ? 'save-as' : 'save');
      return true;
    });
    raw.openExportDialog = vi.fn(() => calls.push('export'));
    raw.openImagePicker = vi.fn(() => calls.push('import-image'));
    raw.openSkpPicker = vi.fn(() => calls.push('import-skp'));
    raw.openSettingsDialog = vi.fn(() => calls.push('settings'));
    const api = h.app as unknown as {
      handleDesktopMenuAction(action: DesktopMenuAction, filePath?: string): void;
    };

    const actions: Array<[DesktopMenuAction, string?]> = [
      ['new'],
      ['open'],
      ['open-recent', 'C:\\Work\\Room.modelmax.json'],
      ['save'],
      ['save-as'],
      ['export'],
      ['import-image'],
      ['import-skp'],
      ['settings'],
    ];
    for (const [action, filePath] of actions) api.handleDesktopMenuAction(action, filePath);
    await Promise.resolve();

    expect(calls).toEqual([
      'new',
      'open',
      'open-recent:C:\\Work\\Room.modelmax.json',
      'save',
      'save-as',
      'export',
      'import-image',
      'import-skp',
      'settings',
    ]);
  });

  it('saves and opens recent projects from the desktop menu', async () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const openedText = JSON.stringify({
      format: 'modelmax3d-project',
      version: 1,
      name: 'Recent Room',
      scene: JSON.parse(new Scene().serialize()),
      textures: [],
    });
    const openProjectPath = vi.fn(async (filePath: string) => ({
      path: filePath,
      text: openedText,
    }));
    const setSetting = vi.fn();
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath,
      saveProject: vi.fn(async () => ({ path: 'C:\\Work\\Room.modelmax.json' })),
      saveExportFiles: vi.fn(),
      setDirty: vi.fn(),
      getSetting: vi.fn(() => null),
      setSetting,
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    (h.app as unknown as { desktop: DesktopBridge }).desktop = bridge;
    (window as unknown as { modelmaxDesktop?: DesktopBridge }).modelmaxDesktop = bridge;
    const confirm = vi.fn(() => true);
    (window as unknown as { confirm: () => boolean }).confirm = confirm;
    expect(h.app.commit('Add Box', (model) => addCubeMesh(model, 10))).toBe(true);
    expect(await h.app.saveProjectFile()).toBe(true);
    expect(JSON.parse(setSetting.mock.calls[0][1])).toEqual([
      'C:\\Work\\Room.modelmax.json',
    ]);

    const actions = h.app as unknown as {
      openRecentProject(filePath: string): Promise<void>;
    };

    confirm.mockReturnValueOnce(false);
    await actions.openRecentProject('C:\\Work\\Room.modelmax.json');
    expect(openProjectPath).toHaveBeenCalledTimes(1);
    expect((h.app as unknown as { projectName: string }).projectName).toBe('Room');

    await actions.openRecentProject('C:\\Work\\Room.modelmax.json');
    expect(confirm).toHaveBeenLastCalledWith(
      'Replace the current model with Room.modelmax.json? This cannot be undone.',
    );
    expect((h.app as unknown as { projectName: string }).projectName).toBe('Recent Room');
    expect((h.app as unknown as { currentProjectPath: string | null }).currentProjectPath).toBe(
      'C:\\Work\\Room.modelmax.json',
    );
    expect(h.hintEl.textContent).toBe('Opened Room.modelmax.json.');

    openProjectPath.mockRejectedValueOnce(new Error('The file no longer exists.'));
    await actions.openRecentProject('C:\\Work\\Room.modelmax.json');
    expect(JSON.parse(setSetting.mock.calls.at(-1)![1])).toEqual([]);
    expect(h.hintEl.textContent).toContain('Could not open Room.modelmax.json:');
  });

  it('shows a clear error for an invalid project file and keeps the model', async () => {
    const scene = new Scene();
    const old = scene.addGroup(scene.root, 'Old');
    addCubeMesh(old.mesh, 10);
    const h = makeAppHarness(scene);
    const before = h.app.scene.serialize();

    await h.app.openProjectFile(fakeTextFile('bad.modelmax.json', 'not json'));

    expect(h.app.scene.serialize()).toBe(before);
    expect(h.hintEl.textContent).toBe('Could not open bad.modelmax.json: The file is not valid JSON.');
    expect(h.hintEl.classList.contains('error')).toBe(true);
  });

  it('exports OBJ and FBX from the Export dialog with groups and units', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const firstFace = [...box.mesh.faces.values()][0];
    firstFace.materialId = 'color-red';
    const hidden = scene.addGroup(scene.root, 'Hidden');
    hidden.visible = false;
    addCubeMesh(hidden.mesh, 4);
    const h = makeAppHarness(scene);
    h.app.palette.addColor({ kind: 'color', id: 'color-red', name: 'Red', color: '#dc2626' });
    (h.app as unknown as { projectName: string }).projectName = 'Room';

    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };
    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      actions.openExportDialog();
      expect(h.exportDialog.classList.contains('hidden')).toBe(false);
      expect(h.exportHelpEl.textContent).toContain('downloaded');
      expect(h.exportHelpEl.textContent).not.toContain('beside the model');
      h.exportFormatInput.value = 'obj';
      h.exportUnitsInput.value = 'cm';
      h.exportIncludeHiddenInput.checked = false;
      await actions.confirmExportDialog();

      expect(h.exportDialog.classList.contains('hidden')).toBe(true);
      expect(h.exportErrorEl.textContent).toBe('');
      expect(h.hintEl.textContent).toContain('Exported Room.obj.');
      expect(blobs).toHaveLength(1);
      let anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('Room.obj');
      const objText = await blobs[0].text();
      expect(objText).toContain('o Box');
      expect(objText).toContain('usemtl Red');
      expect(objText).toContain('# Units: centimeters');
      expect(objText).not.toContain('Hidden');

      actions.openExportDialog();
      h.exportFormatInput.value = 'obj';
      h.exportUnitsInput.value = 'in';
      h.exportIncludeHiddenInput.checked = true;
      await actions.confirmExportDialog();
      expect(blobs).toHaveLength(2);
      anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('Room.obj');
      const withHidden = await blobs[1].text();
      expect(withHidden).toContain('o Hidden');
      expect(withHidden).toContain('# Units: inches');

      actions.openExportDialog();
      h.exportFormatInput.value = 'fbx';
      h.exportUnitsInput.value = 'in';
      h.exportIncludeHiddenInput.checked = false;
      await actions.confirmExportDialog();
      expect(blobs).toHaveLength(3);
      anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('Room.fbx');
      const fbxBuffer = await blobs[2].arrayBuffer();
      expect(new TextDecoder().decode(new Uint8Array(fbxBuffer, 0, 23))).toBe(
        'Kaydara FBX Binary  \u0000\u001a\u0000',
      );
      expect(h.hintEl.textContent).toContain('Exported Room.fbx.');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });


  it('exports imported SketchUp textures separately with OBJ/MTL files and FBX files', async () => {
    const png = new Uint8Array([
      137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0,
      0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99,
      248, 255, 255, 255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69,
      78, 68, 174, 66, 96, 130,
    ]);
    const builder = create();
    const brick = builder.addTextureMaterialBytes('Brick', png, { width: 10, height: 20 });
    builder.addFace([[0, 0, 0], [10, 0, 0], [10, 20, 0], [0, 20, 0]], { material: brick });
    const h = makeAppHarness(new Scene());
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const addTexture = vi
      .spyOn(h.app.palette, 'addTexture')
      .mockImplementation((spec) => {
        const entry = { ...spec, textures: {}, material: {} } as unknown as ReturnType<
          typeof h.app.palette.addTexture
        >;
        h.app.palette.entries.set(spec.id, entry);
        return entry;
      });
    const blobs: Blob[] = [];
    const blobByUrl = new Map<string, Blob>();
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      const url = `blob:test-${blobs.length}`;
      blobByUrl.set(url, blob as Blob);
      return url;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      await h.app.importSkpFile(fakeSkpFile('texture-check.skp', builder.toBytes()));
      expect([...h.app.palette.entries.values()].some((entry) => entry.kind === 'texture')).toBe(true);
      (h.app as unknown as { projectName: string }).projectName = 'Room';
      const actions = h.app as unknown as {
        openExportDialog(): void;
        confirmExportDialog(): Promise<void>;
      };
      const beforeAnchors = h.body.children.filter((child) => child.tagName === 'a').length;

      actions.openExportDialog();
      h.exportFormatInput.value = 'obj';
      h.exportUnitsInput.value = 'in';
      h.exportScopeInput.value = 'all';
      await actions.confirmExportDialog();
      expect(h.exportErrorEl.textContent).toBe('');
      const objAnchors = h.body.children.filter((child) => child.tagName === 'a').slice(beforeAnchors);
      expect(objAnchors.map((anchor) => anchor.download)).toEqual(['Room.mtl', 'Brick_color.png', 'Room.obj']);
      const objText = await blobByUrl.get(objAnchors[2].href)!.text();
      const mtlText = await blobByUrl.get(objAnchors[0].href)!.text();
      expect(objText).toContain('mtllib Room.mtl');
      expect(objText).toContain('usemtl Brick');
      expect(objText.split('\n').some((line) => line.startsWith('vt '))).toBe(true);
      expect(mtlText).toContain('newmtl Brick');
      expect(mtlText).toContain('map_Kd Brick_color.png');
      expect([...new Uint8Array(await blobByUrl.get(objAnchors[1].href)!.arrayBuffer())]).toEqual([
        ...png,
      ]);

      const beforeFbxAnchors = h.body.children.filter((child) => child.tagName === 'a').length;
      actions.openExportDialog();
      h.exportFormatInput.value = 'fbx';
      h.exportUnitsInput.value = 'in';
      h.exportScopeInput.value = 'all';
      await actions.confirmExportDialog();
      const fbxAnchors = h.body.children.filter((child) => child.tagName === 'a').slice(beforeFbxAnchors);
      expect(fbxAnchors.map((anchor) => anchor.download)).toEqual(['Room.fbx', 'Brick_color.png']);
      const fbxBytes = new Uint8Array(await blobByUrl.get(fbxAnchors[0].href)!.arrayBuffer());
      expect(fbxBytes.length).toBeGreaterThan(0);
      const fbxText = new TextDecoder('latin1').decode(fbxBytes);
      expect(fbxText).toContain('Brick_color.png');
      expect(fbxText).toContain('LayerElementUV');
      expect(fbxBytes.some((_, i) => fbxBytes[i] === 137 && fbxBytes[i + 1] === 80 && fbxBytes[i + 2] === 78 && fbxBytes[i + 3] === 71)).toBe(true);
      expect(blobByUrl.get(fbxAnchors[1].href)!.type).toBe('image/png');
      expect([...new Uint8Array(await blobByUrl.get(fbxAnchors[1].href)!.arrayBuffer())]).toEqual([
        ...png,
      ]);

      const beforeDdsAnchors = h.body.children.filter((child) => child.tagName === 'a').length;
      actions.openExportDialog();
      h.exportFormatInput.value = 'fbx';
      h.exportTextureFormatInput.value = 'dds';
      h.exportUnitsInput.value = 'in';
      h.exportScopeInput.value = 'all';
      await actions.confirmExportDialog();
      expect(h.exportErrorEl.textContent).toBe('');
      const ddsAnchors = h.body.children.filter((child) => child.tagName === 'a').slice(beforeDdsAnchors);
      expect(ddsAnchors.map((anchor) => anchor.download)).toEqual(['Room.fbx', 'Brick_color.dds']);
      const ddsBytes = new Uint8Array(await blobByUrl.get(ddsAnchors[1].href)!.arrayBuffer());
      expect(blobByUrl.get(ddsAnchors[1].href)!.type).toBe('image/vnd-ms.dds');
      expect(ddsBytes.length).toBe(128 + 4);
      expect(new TextDecoder('latin1').decode(ddsBytes.slice(0, 4))).toBe('DDS ');
      const ddsView = new DataView(ddsBytes.buffer, ddsBytes.byteOffset, ddsBytes.byteLength);
      expect(ddsView.getUint32(4, true)).toBe(124);
      expect(ddsView.getUint32(12, true)).toBe(1);
      expect(ddsView.getUint32(16, true)).toBe(1);
      expect(ddsView.getUint32(88, true)).toBe(32);
      const ddsFbxBytes = new Uint8Array(await blobByUrl.get(ddsAnchors[0].href)!.arrayBuffer());
      const ddsFbxText = new TextDecoder('latin1').decode(ddsFbxBytes);
      expect(ddsFbxText).toContain('Brick_color.dds');
      expect(ddsFbxText.indexOf('DDS ')).toBeGreaterThan(0);
      h.exportTextureFormatInput.value = 'png';
    } finally {
      addTexture.mockRestore();
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('sends every texture map file and MTL map reference to desktop export', async () => {
    const png = new Uint8Array([
      137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8,
      6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 255, 255,
      255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
      130,
    ]);
    const namedBlob = (name: string): Blob => {
      const blob = new Blob([png.slice()], { type: 'image/png' });
      Object.defineProperty(blob, 'name', { value: name });
      return blob;
    };
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const firstFace = [...box.mesh.faces.values()][0];
    firstFace.materialId = 'tex-pbr';
    const h = makeAppHarness(scene);
    h.app.palette.entries.set('tex-pbr', {
      kind: 'texture',
      id: 'tex-pbr',
      name: 'PBR Brick',
      category: 'Textures',
      tileWidth: 10,
      tileHeight: 20,
      lockTile: false,
      opacity: 1,
      urls: { baseColor: 'blob:pbr' },
      files: {
        baseColor: namedBlob('Brick_Base.png'),
        normal: namedBlob('Brick_Normal.png'),
        roughness: namedBlob('Brick_Roughness.png'),
        metalness: namedBlob('Brick_Metalness.png'),
        ao: namedBlob('Brick_AO.png'),
        height: namedBlob('Brick_Height.png'),
      },
      textures: {},
      material: {},
    } as unknown as TextureEntry);
    (h.app as unknown as { projectName: string }).projectName = 'Room';
    const saveExportFiles = vi.fn(
      async (
        _request: DesktopExportRequest,
      ): Promise<{ path: string; directory: string; files: string[] } | null> => ({
        path: 'C:\\Exports\\New Folder\\Models\\Room.obj',
        directory: 'C:\\Exports\\New Folder\\Models',
        files: [],
      }),
    );
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath: vi.fn(),
      saveProject: vi.fn(),
      saveExportFiles,
      setDirty: vi.fn(),
      getSetting: vi.fn(() => null),
      setSetting: vi.fn(),
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    (h.app as unknown as { desktop: DesktopBridge }).desktop = bridge;
    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };

    actions.openExportDialog();
    h.exportFormatInput.value = 'obj';
    h.exportUnitsInput.value = 'in';
    h.exportScopeInput.value = 'all';
    await actions.confirmExportDialog();

    expect(h.exportErrorEl.textContent).toBe('');
    expect(saveExportFiles).toHaveBeenCalledTimes(1);
    const request = saveExportFiles.mock.calls[0][0];
    expect(request.extras.map((extra) => extra.filename)).toEqual([
      'Room.mtl',
      'PBR_Brick_color.png',
      'PBR_Brick_normal.png',
      'PBR_Brick_roughness.png',
      'PBR_Brick_metallic.png',
      'PBR_Brick_ambient_occlusion.png',
      'PBR_Brick_height.png',
    ]);
    const mtl = request.extras[0].data;
    for (const line of [
      'map_Kd PBR_Brick_color.png',
      'norm PBR_Brick_normal.png',
      'map_Pr PBR_Brick_roughness.png',
      'map_Pm PBR_Brick_metallic.png',
      'map_Ka PBR_Brick_ambient_occlusion.png',
      'disp PBR_Brick_height.png',
    ]) {
      expect(mtl).toContain(line);
    }
    expect(h.hintEl.textContent).toContain('Exported Room.obj.');
    expect(h.hintEl.textContent).toContain('Files saved in C:\\Exports\\New Folder\\Models.');
  });

  it('paints every selected face as one undo step and keeps the selection', () => {
    const scene = new Scene();
    addCubeMesh(scene.root.mesh, 10);
    const h = makeAppHarness(scene);
    h.app.palette.addColor({ kind: 'color', id: 'color-red', name: 'Red', color: '#dc2626' });
    h.app.palette.addColor({ kind: 'color', id: 'color-blue', name: 'Blue', color: '#2563eb' });
    const ids = [...h.app.model.faces.keys()].slice(0, 3);
    h.app.setSelection({ faces: ids, edges: [] });
    h.app.activeMaterialId = 'color-red';
    h.app.paintFaces(ids, 'color-red');
    for (const id of ids) expect(h.app.model.faces.get(id)?.materialId).toBe('color-red');
    expect([...h.app.model.faces.values()].filter((face) => face.materialId === 'color-red')).toHaveLength(3);
    expect(h.app.selection.faces).toEqual(ids);
    h.app.endPaintStroke();
    expect(h.app.selection.faces).toEqual(ids);
    h.app.paintFaces(ids, 'color-blue');
    h.app.endPaintStroke();
    for (const id of ids) expect(h.app.model.faces.get(id)?.materialId).toBe('color-blue');
    expect(h.app.selection.faces).toEqual(ids);
    expect(h.undoBtn.disabled).toBe(false);
    h.app.undo();
    h.app.undo();
    for (const id of ids) expect(h.app.model.faces.get(id)?.materialId).toBeNull();
  });

  it('rotates new texture paint by the paint angle and supports repaint and undo', () => {
    const scene = new Scene();
    addCubeMesh(scene.root.mesh, 10);
    const faceId = [...scene.root.mesh.faces.keys()][0];
    const h = makeAppHarness(scene);
    h.app.palette.entries.set('tex', {
      kind: 'texture',
      id: 'tex',
      name: 'Wood',
      tileWidth: 24,
      tileHeight: 24,
      textures: {},
      material: {},
    } as unknown as TextureEntry);
    h.app.paintRotation = 0;
    h.app.paintFaces([faceId], 'tex');
    h.app.endPaintStroke();
    let face = h.app.model.faces.get(faceId)!;
    expect(face.materialId).toBe('tex');
    expect(face.uvTransform).toBeUndefined();
    expect(face.uvAuto).toBeUndefined();

    h.app.paintRotation = 45;
    h.app.paintFaces([faceId], 'tex');
    h.app.endPaintStroke();
    face = h.app.model.faces.get(faceId)!;
    expect(face.uvAutoRotation).toBeCloseTo(Math.PI / 4, 6);
    expect(face.uvAuto).toBe(true);
    expect(face.uvTransform).toHaveLength(9);
    const rotated = face.uvTransform!.slice();

    h.app.undo();
    face = h.app.model.faces.get(faceId)!;
    expect(face.materialId).toBe('tex');
    expect(face.uvTransform).toBeUndefined();
    expect(face.uvAuto).toBeUndefined();
    expect(face.uvAutoRotation).toBeUndefined();
    h.app.redo();
    expect(h.app.model.faces.get(faceId)!.uvTransform).toEqual(rotated);

    h.app.paintRotation = 0;
    h.app.paintFaces([faceId], 'tex');
    h.app.endPaintStroke();
    face = h.app.model.faces.get(faceId)!;
    expect(face.uvTransform).toBeUndefined();
    expect(face.uvAuto).toBeUndefined();
    expect(face.uvAutoRotation).toBeUndefined();
  });

  it('rotates textures painted on a group before mapping', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Wood Panel');
    addCubeMesh(group.mesh, 10);
    const h = makeAppHarness(scene);
    h.app.palette.entries.set('tex', {
      kind: 'texture',
      id: 'tex',
      name: 'Wood',
      tileWidth: 24,
      tileHeight: 24,
      textures: {},
      material: {},
    } as unknown as TextureEntry);
    const groupId = group.id;
    h.app.paintRotation = 30;
    h.app.paintGroup(groupId, 'tex');
    for (const face of h.app.scene.findGroup(groupId)!.mesh.faces.values()) {
      expect(face.materialId).toBe('tex');
      expect(face.uvAutoRotation).toBeCloseTo(Math.PI / 6, 6);
      expect(face.uvAuto).toBe(true);
      expect(face.uvTransform).toHaveLength(9);
    }
    h.app.undo();
    for (const face of h.app.scene.findGroup(groupId)!.mesh.faces.values()) {
      expect(face.materialId).toBeNull();
      expect(face.uvAutoRotation).toBeUndefined();
      expect(face.uvTransform).toBeUndefined();
    }
  });

  it('paints every face in a group and its child groups, keeps the group selected, and undoes in one step', () => {
    const scene = new Scene();
    const outer = scene.addGroup(scene.root, 'Outer');
    addCubeMesh(outer.mesh, 10);
    const inner = scene.addGroup(outer, 'Inner');
    addCubeMesh(inner.mesh, 4);
    const outerFaces = [...outer.mesh.faces.values()];
    const innerFaces = [...inner.mesh.faces.values()];
    outerFaces[0].materialId = 'color-blue';
    outer.defaultMaterial = 'color-blue';
    innerFaces[0].materialId = 'color-blue';
    const h = makeAppHarness(scene);
    const outerId = outer.id;
    const innerId = inner.id;
    const faceIds = outerFaces.map((face) => face.id);
    const innerIds = innerFaces.map((face) => face.id);
    h.app.palette.addColor({ kind: 'color', id: 'color-red', name: 'Red', color: '#dc2626' });
    h.app.palette.addColor({ kind: 'color', id: 'color-blue', name: 'Blue', color: '#2563eb' });
    h.app.selectGroupNode(outerId);
    h.app.activeMaterialId = 'color-red';
    h.app.paintGroup(outerId, 'color-red');
    for (const face of h.app.scene.findGroup(outerId)!.mesh.faces.values()) {
      expect(face.materialId).toBe('color-red');
    }
    for (const face of h.app.scene.findGroup(innerId)!.mesh.faces.values()) {
      expect(face.materialId).toBe('color-red');
    }
    expect(h.app.scene.findGroup(outerId)!.defaultMaterial).toBe('color-red');
    expect(h.app.scene.findGroup(innerId)!.defaultMaterial).toBe('color-red');
    expect(h.app.selectedGroupId).toBe(outerId);
    expect(h.app.selectedGroupIds).toEqual([outerId]);
    expect(h.undoBtn.disabled).toBe(false);
    h.app.undo();
    const undoOuter = h.app.scene.findGroup(outerId)!;
    const undoInner = h.app.scene.findGroup(innerId)!;
    expect(undoOuter.defaultMaterial).toBe('color-blue');
    expect(undoOuter.mesh.faces.get(faceIds[0])?.materialId).toBe('color-blue');
    expect(undoOuter.mesh.faces.get(faceIds[1])?.materialId).toBeNull();
    expect(undoInner.defaultMaterial).toBeNull();
    expect(undoInner.mesh.faces.get(innerIds[0])?.materialId).toBe('color-blue');
    expect(undoInner.mesh.faces.get(innerIds[1])?.materialId).toBeNull();
  });

  it('keeps linked component instances separate when painting one instance', () => {
    const scene = new Scene();
    const first = scene.addGroup(scene.root, 'Panel');
    addCubeMesh(first.mesh, 8);
    const def = scene.convertGroupToComponent(first.id)!;
    const second = scene.addComponentInstance(scene.root, def.defId)!;
    const faces = [...first.mesh.faces.values()];
    const explicit = faces[0];
    const blank = faces[1];
    explicit.materialId = 'color-blue';
    const h = makeAppHarness(scene);
    const firstId = first.id;
    const secondId = second.id;
    h.app.palette.addColor({ kind: 'color', id: 'color-red', name: 'Red', color: '#dc2626' });
    h.app.palette.addColor({ kind: 'color', id: 'color-blue', name: 'Blue', color: '#2563eb' });
    h.app.paintGroup(firstId, 'color-red');
    const painted = h.app.scene.findGroup(firstId)!;
    const sibling = h.app.scene.findGroup(secondId)!;
    expect(painted.defaultMaterial).toBe('color-red');
    expect(sibling.defaultMaterial).toBeNull();
    for (const face of painted.mesh.faces.values()) {
      expect(face.materialId).not.toBe('color-red');
    }
    expect(faceMaterial(painted.mesh.faces.get(explicit.id)!, painted)).toBe('color-blue');
    expect(faceMaterial(painted.mesh.faces.get(blank.id)!, painted)).toBe('color-red');
    expect(faceMaterial(sibling.mesh.faces.get(blank.id)!, sibling)).toBeNull();
  });

  it('writes desktop settings through the bridge instead of localStorage', () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    const setSetting = vi.fn();
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath: vi.fn(),
      saveProject: vi.fn(),
      saveExportFiles: vi.fn(),
      setDirty: vi.fn(),
      getSetting: vi.fn(() => null),
      setSetting,
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    (window as unknown as { modelmaxDesktop?: DesktopBridge }).modelmaxDesktop = bridge;
    const raw = h.app as unknown as Record<string, unknown>;
    raw.themeBtn = new FakeElement('button');
    (raw.view as { setTheme(theme: string): void }).setTheme = () => {};

    h.app.setTheme('dark');

    expect(setSetting).toHaveBeenCalledWith('modelmax3d.theme', 'dark');
  });

  it('routes desktop OBJ, FBX, MTL, and texture exports through the native bridge', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const firstFace = [...box.mesh.faces.values()][0];
    firstFace.materialId = 'tex-brick';
    const png = new Uint8Array([
      137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0,
      0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99,
      248, 255, 255, 255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69,
      78, 68, 174, 66, 96, 130,
    ]);
    const h = makeAppHarness(scene);
    h.app.palette.entries.set('tex-brick', {
      kind: 'texture',
      id: 'tex-brick',
      name: 'Brick',
      category: 'Textures',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: false,
      urls: { baseColor: 'blob:brick' },
      files: { baseColor: new Blob([png.slice()], { type: 'image/png' }) },
      textures: {},
      material: {},
    } as unknown as TextureEntry);
    (h.app as unknown as { projectName: string }).projectName = 'Room';
    const saveExportFiles = vi.fn(
      async (
        _request: DesktopExportRequest,
      ): Promise<{ path: string; directory: string; files: string[] } | null> => ({
        path: 'C:\\Exports\\Room.obj',
        directory: 'C:\\Exports',
        files: ['C:\\Exports\\Room.obj'],
      }),
    );
    const bridge: DesktopBridge = {
      openProject: vi.fn(),
      openProjectPath: vi.fn(),
      saveProject: vi.fn(),
      saveExportFiles,
      setDirty: vi.fn(),
      getSetting: vi.fn(() => null),
      setSetting: vi.fn(),
      loadTextureLibrary: vi.fn(async () => []),
      saveTexture: vi.fn(async () => {}),
      deleteTexture: vi.fn(async () => {}),
      onSaveBeforeClose: vi.fn(),
    };
    (h.app as unknown as { desktop: DesktopBridge }).desktop = bridge;
    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };

    actions.openExportDialog();
    expect(h.exportHelpEl.textContent).toContain('saved as separate files beside the model');
    expect(h.exportHelpEl.textContent).not.toContain('downloaded');
    h.exportFormatInput.value = 'obj';
    h.exportUnitsInput.value = 'in';
    h.exportScopeInput.value = 'all';
    await actions.confirmExportDialog();

    expect(saveExportFiles).toHaveBeenCalledTimes(1);
    const objRequest = saveExportFiles.mock.calls[0][0];
    expect(objRequest.format).toBe('obj');
    expect(objRequest.suggestedName).toBe('Room.obj');
    expect(objRequest.main.encoding).toBe('utf8');
    expect(objRequest.main.data).toContain('mtllib Room.mtl');
    expect(objRequest.main.data).toContain('usemtl Brick');
    expect(objRequest.extras.map((file) => file.filename)).toEqual(['Room.mtl', 'Brick_color.png']);
    expect(objRequest.extras[0].encoding).toBe('utf8');
    expect(objRequest.extras[0].data).toContain('newmtl Brick');
    expect(objRequest.extras[0].data).toContain('map_Kd Brick_color.png');
    expect(objRequest.extras[1].encoding).toBe('base64');
    expect(objRequest.extras[1].data).toBe(bytesToBase64(png));
    expect(h.exportDialog.classList.contains('hidden')).toBe(true);
    expect(h.exportErrorEl.textContent).toBe('');
    expect(h.hintEl.textContent).toContain('Exported Room.obj.');
    expect(h.body.children.filter((child) => child.tagName === 'a')).toHaveLength(0);

    actions.openExportDialog();
    h.exportFormatInput.value = 'fbx';
    h.exportUnitsInput.value = 'in';
    h.exportScopeInput.value = 'all';
    await actions.confirmExportDialog();

    expect(saveExportFiles).toHaveBeenCalledTimes(2);
    const fbxRequest = saveExportFiles.mock.calls[1][0];
    expect(fbxRequest.format).toBe('fbx');
    expect(fbxRequest.suggestedName).toBe('Room.fbx');
    expect(fbxRequest.main.encoding).toBe('base64');
    const fbxBytes = Uint8Array.from(atob(fbxRequest.main.data), (char) => char.charCodeAt(0));
    expect(new TextDecoder().decode(fbxBytes.slice(0, 23))).toBe(
      'Kaydara FBX Binary  \u0000\u001a\u0000',
    );
    expect(fbxRequest.extras.map((file) => file.filename)).toEqual(['Brick_color.png']);
    expect(fbxRequest.extras[0].data).toBe(bytesToBase64(png));
    expect(h.exportDialog.classList.contains('hidden')).toBe(true);
    expect(h.hintEl.textContent).toContain('Exported Room.fbx.');
    expect(h.body.children.filter((child) => child.tagName === 'a')).toHaveLength(0);

    saveExportFiles.mockResolvedValueOnce(null);
    actions.openExportDialog();
    h.exportFormatInput.value = 'obj';
    h.exportScopeInput.value = 'all';
    await actions.confirmExportDialog();
    expect(saveExportFiles).toHaveBeenCalledTimes(3);
    expect(h.exportDialog.classList.contains('hidden')).toBe(false);
    expect(h.hintEl.textContent).toBe('Export cancelled.');
  });

  it('keeps program texture library entries when opening a project', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const oldTexture = {
      kind: 'texture',
      id: 'skp-material-99',
      name: 'Old Import',
      category: 'Textures',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: false,
      urls: { baseColor: 'blob:old-import' },
      files: { baseColor: new Blob(['old']) },
      textures: { baseColor: { dispose: vi.fn() } },
      material: { dispose: vi.fn() },
    } as unknown as TextureEntry;
    h.app.palette.entries.set('skp-material-99', oldTexture);
    h.app.palette.addColor({ kind: 'color', id: 'custom', name: 'Custom', color: '#ffffff' });
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:new');
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      const data = {
        format: 'modelmax3d-project',
        version: 1,
        name: 'Painted',
        scene: JSON.parse(scene.serialize()),
        textures: [],
        colors: [{ id: 'skp-material-1', name: 'Paint', color: '#c82828' }],
      };
      await h.app.openProjectFile(fakeTextFile('painted.modelmax.json', JSON.stringify(data)));

      expect([...h.app.palette.entries.keys()].sort()).toEqual([
        'custom',
        'skp-material-1',
        'skp-material-99',
      ]);
      expect(h.app.palette.entries.has('skp-material-99')).toBe(true);
      expect(revokeSpy).not.toHaveBeenCalledWith('blob:old-import');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('restores imported palette colors when opening a project file', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const faceId = [...box.mesh.faces.keys()][0];
    box.mesh.faces.get(faceId)!.materialId = 'skp-material-17';
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    h.app.palette.addColor({ kind: 'color', id: 'skp-material-17', name: 'Old Paint', color: '#000000' });
    const data = {
      format: 'modelmax3d-project',
      version: 1,
      name: 'Painted',
      scene: JSON.parse(scene.serialize()),
      textures: [],
      colors: [{ id: 'skp-material-17', name: 'Paint', color: '#c82828', opacity: 0.35 }],
    };
    await h.app.openProjectFile(fakeTextFile('painted.modelmax.json', JSON.stringify(data)));
    const entry = h.app.palette.entries.get('skp-material-17');
    expect(entry?.kind).toBe('color');
    if (entry?.kind === 'color') {
      expect(entry.name).toBe('Paint');
      expect(entry.color).toBe('#c82828');
      expect(entry.opacity).toBeCloseTo(0.35, 6);
      expect(entry.material.transparent).toBe(true);
      expect(entry.material.opacity).toBeCloseTo(0.35, 6);
    }
    expect(h.hintEl.textContent).toBe('Opened painted.modelmax.json.');
  });

  it('restores embedded textures when opening a project file', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};

    const added: Array<{
      id: string;
      name: string;
      category: string;
      tileWidth: number;
      tileHeight: number;
      opacity?: number;
      files: { baseColor: Blob };
    }> = [];
    vi.spyOn(h.app.palette, 'addTexture').mockImplementation((spec) => {
      added.push(spec as unknown as (typeof added)[number]);
      return {
        ...spec,
        textures: {},
        material: {},
      } as unknown as ReturnType<typeof h.app.palette.addTexture>;
    });
    const urls: string[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation(() => {
      const url = `blob:test-${urls.length}`;
      urls.push(url);
      return url;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      const data = {
        format: 'modelmax3d-project',
        version: 1,
        name: 'Textured',
        scene: JSON.parse(scene.serialize()),
        textures: [
          {
            id: 'tex-1',
            name: 'Brick Wall',
            category: 'Brick',
            tileWidth: 24,
            tileHeight: 12,
            lockTile: false,
            opacity: 0.4,
            files: {
              baseColor: { type: 'image/png', data: bytesToBase64(new Uint8Array([1, 2, 3, 250])) },
            },
          },
        ],
      };
      await h.app.openProjectFile(fakeTextFile('textured.modelmax.json', JSON.stringify(data)));

      expect(added).toHaveLength(1);
      expect(added[0].id).toBe('tex-1');
      expect(added[0].name).toBe('Brick Wall');
      expect(added[0].category).toBe('Brick');
      expect(added[0].tileWidth).toBe(24);
      expect(added[0].tileHeight).toBe(12);
      expect(added[0].opacity).toBeCloseTo(0.4, 6);
      expect([...new Uint8Array(await added[0].files.baseColor.arrayBuffer())]).toEqual([1, 2, 3, 250]);
      expect(urls).toHaveLength(1);
      expect(h.app.scene.serialize()).toBe(scene.serialize());
      expect(h.hintEl.textContent).toBe('Opened textured.modelmax.json.');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('replaces an existing project texture and revokes its old URL', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const oldTexture = {
      kind: 'texture',
      id: 'tex-1',
      name: 'Old Brick',
      category: 'Textures',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: false,
      urls: { baseColor: 'blob:old-base' },
      files: { baseColor: new Blob(['old']) },
      textures: { baseColor: { dispose: vi.fn() } },
      material: { dispose: vi.fn() },
    } as unknown as TextureEntry;
    h.app.palette.entries.set('tex-1', oldTexture);
    const added: Array<{
      id: string;
      name: string;
      category: string;
      tileWidth: number;
      tileHeight: number;
      urls: { baseColor: string };
      files: { baseColor: Blob };
    }> = [];
    vi.spyOn(h.app.palette, 'addTexture').mockImplementation((spec) => {
      added.push(spec as unknown as (typeof added)[number]);
      return {
        ...spec,
        textures: {},
        material: {},
      } as unknown as ReturnType<typeof h.app.palette.addTexture>;
    });
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:new-base');
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      const data = {
        format: 'modelmax3d-project',
        version: 1,
        name: 'Textured',
        scene: JSON.parse(scene.serialize()),
        textures: [
          {
            id: 'tex-1',
            name: 'New Brick',
            category: 'Brick',
            tileWidth: 12,
            tileHeight: 6,
            lockTile: false,
            files: {
              baseColor: { type: 'image/png', data: bytesToBase64(new Uint8Array([9, 8, 7])) },
            },
          },
        ],
      };
      await h.app.openProjectFile(fakeTextFile('textured.modelmax.json', JSON.stringify(data)));

      expect(added).toHaveLength(1);
      expect(added[0].id).toBe('tex-1');
      expect(added[0].name).toBe('New Brick');
      expect(added[0].category).toBe('Brick');
      expect(added[0].tileWidth).toBe(12);
      expect(added[0].tileHeight).toBe(6);
      expect(added[0].urls.baseColor).toBe('blob:new-base');
      expect([...new Uint8Array(await added[0].files.baseColor.arrayBuffer())]).toEqual([9, 8, 7]);
      expect(revokeSpy).toHaveBeenCalledWith('blob:old-base');
      expect(
        (oldTexture.material as unknown as { dispose: ReturnType<typeof vi.fn> }).dispose,
      ).toHaveBeenCalled();
      expect(h.hintEl.textContent).toBe('Opened textured.modelmax.json.');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('ignores corrupt texture data when opening a project file', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    (h.app as unknown as { updateTexturePaletteUI(): void }).updateTexturePaletteUI = () => {};
    const beforeKeys = [...h.app.palette.entries.keys()];
    const data = {
      format: 'modelmax3d-project',
      version: 1,
      name: 'Corrupt',
      scene: JSON.parse(scene.serialize()),
      textures: [
        {
          id: 'broken',
          name: 'Broken',
          category: 'Brick',
          tileWidth: 24,
          tileHeight: 24,
          lockTile: true,
          files: { baseColor: { type: 'image/png', data: '***' } },
        },
      ],
    };
    await h.app.openProjectFile(fakeTextFile('broken.modelmax.json', JSON.stringify(data)));

    expect(h.app.palette.entries.has('broken')).toBe(false);
    expect([...h.app.palette.entries.keys()]).toEqual(beforeKeys);
    expect(h.hintEl.textContent).toBe('Opened broken.modelmax.json.');
  });


  it('exports only the selected group when Selection only is chosen', async () => {
    const scene = new Scene();
    const a = scene.addGroup(scene.root, 'Kit Piece A');
    addCubeMesh(a.mesh, 10);
    const b = scene.addGroup(scene.root, 'Kit Piece B');
    addCubeMesh(b.mesh, 10);
    const h = makeAppHarness(scene);
    h.app.selectGroupNode(a.id);
    (h.app as unknown as { projectName: string }).projectName = 'Kit';
    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };
    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      actions.openExportDialog();
      h.exportScopeInput.value = 'selection';
      h.exportFormatInput.value = 'obj';
      h.exportUnitsInput.value = 'in';
      await actions.confirmExportDialog();

      expect(blobs).toHaveLength(1);
      const text = await blobs[0].text();
      expect(text).toContain('o Kit Piece A');
      expect(text).not.toContain('Kit Piece B');
      expect(h.hintEl.textContent).toBe('Exported Kit.obj from the selection.');
      expect(h.exportDialog.classList.contains('hidden')).toBe(true);

      h.app.selectGroupNode(b.id);
      actions.openExportDialog();
      h.exportScopeInput.value = 'selection';
      await actions.confirmExportDialog();
      expect(blobs).toHaveLength(2);
      const onlyB = await blobs[1].text();
      expect(onlyB).toContain('o Kit Piece B');
      expect(onlyB).not.toContain('Kit Piece A');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('lets the user choose the export file name', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    (h.app as unknown as { projectName: string }).projectName = 'Room';
    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };
    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      actions.openExportDialog();
      expect(h.exportNameInput.value).toBe('Room');
      h.exportNameInput.value = 'My Model';
      h.exportFormatInput.value = 'fbx';
      await actions.confirmExportDialog();
      let anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('My Model.fbx');
      expect(h.hintEl.textContent).toContain('Exported My Model.fbx.');

      actions.openExportDialog();
      expect(h.exportNameInput.value).toBe('Room');
      h.exportNameInput.value = 'bad/name';
      h.exportFormatInput.value = 'obj';
      await actions.confirmExportDialog();
      anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('bad_name.obj');

      actions.openExportDialog();
      h.exportNameInput.value = 'Report.fbx';
      h.exportFormatInput.value = 'obj';
      await actions.confirmExportDialog();
      anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('Report.obj');

      actions.openExportDialog();
      h.exportNameInput.value = '   ';
      await actions.confirmExportDialog();
      anchors = h.body.children.filter((child) => child.tagName === 'a');
      expect(anchors[anchors.length - 1].download).toBe('Room.obj');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('shows an error for Selection only when nothing is selected', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const h = makeAppHarness(scene);
    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:test');
    try {
      actions.openExportDialog();
      h.exportScopeInput.value = 'selection';
      await actions.confirmExportDialog();
      expect(h.exportErrorEl.textContent).toBe(
        'Select a group, component, or faces first, or choose Entire model.',
      );
      expect(h.exportDialog.classList.contains('hidden')).toBe(false);
      expect(createSpy).not.toHaveBeenCalled();
    } finally {
      createSpy.mockRestore();
    }
  });

  it('exports only selected faces when faces are selected', async () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    addCubeMesh(box.mesh, 10);
    const other = scene.addGroup(scene.root, 'Other');
    addCubeMesh(other.mesh, 6);
    const h = makeAppHarness(scene);
    h.app.enterGroup(box.id);
    const faceId = [...box.mesh.faces.keys()][0];
    h.app.setSelection({ faces: [faceId], edges: [] });
    (h.app as unknown as { projectName: string }).projectName = 'Kit';
    const actions = h.app as unknown as {
      openExportDialog(): void;
      confirmExportDialog(): Promise<void>;
    };
    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      actions.openExportDialog();
      h.exportScopeInput.value = 'selection';
      h.exportFormatInput.value = 'obj';
      h.exportUnitsInput.value = 'in';
      await actions.confirmExportDialog();

      expect(blobs).toHaveLength(1);
      const text = await blobs[0].text();
      expect(text).toContain('o Box');
      expect(text).not.toContain('Other');
      const faces = text.split('\n').filter((line) => line.startsWith('f ')).length;
      expect(faces).toBeGreaterThan(0);
      expect(faces).toBeLessThan(12);
      expect(h.hintEl.textContent).toBe('Exported Kit.obj from the selection.');
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('does not open the Export dialog for an empty model', () => {
    const h = makeAppHarness(new Scene());
    const actions = h.app as unknown as { openExportDialog(): void };
    actions.openExportDialog();
    expect(h.exportDialog.classList.contains('hidden')).toBe(true);
    expect(h.hintEl.textContent).toBe('There is nothing to export.');
  });

  it('picks nested active geometry through dimmed outer geometry and still reports outside hits', () => {
    const scene = new Scene();
    const outer = scene.addGroup(scene.root, 'Outer');
    addCubeMesh(outer.mesh, 40);
    const inner = scene.addGroup(outer, 'Inner');
    inner.localTransform = new Matrix4().makeTranslation(5, 5, 5);
    addCubeMesh(inner.mesh, 10);
    const h = makeAppHarness(scene);
    h.app.enterGroup(outer.id);
    h.app.enterGroup(inner.id);
    const center = projectToScreen(V(10, 10, 10), h.app.view.camera, h.app.vp);
    const activeHit = h.app.pickSceneAt(center.x, center.y);
    expect(activeHit.kind).toBe('active');
    const outerOnly = projectToScreen(V(35, 0, 35), h.app.view.camera, h.app.vp);
    const outsideHit = h.app.pickSceneAt(outerOnly.x, outerOnly.y);
    expect(outsideHit.kind).toBe('outside');
  });

  it('exits the active group on dimmed outside clicks and double-clicks into a nested child', () => {
    const scene = new Scene();
    const outer = scene.addGroup(scene.root, 'Outer');
    addCubeMesh(outer.mesh, 40);
    const inner = scene.addGroup(outer, 'Inner');
    inner.localTransform = new Matrix4().makeTranslation(5, 5, 5);
    addCubeMesh(inner.mesh, 10);
    const visibleChild = scene.addGroup(outer, 'Visible Child');
    visibleChild.localTransform = new Matrix4().makeTranslation(60, 0, 0);
    addCubeMesh(visibleChild.mesh, 10);
    const h = makeAppHarness(scene);
    const tool = new SelectTool();
    tool.activate();
    h.app.tools.select = tool;
    h.app.activeTool = tool;
    h.app.enterGroup(outer.id);
    h.app.enterGroup(inner.id);

    // Dimmed outer geometry outside the inner group must still exit the active group.
    const outerOnly = projectToScreen(V(35, 0, 35), h.app.view.camera, h.app.vp);
    h.app.mouse.x = outerOnly.x;
    h.app.mouse.y = outerOnly.y;
    rayFromClient(outerOnly.x, outerOnly.y, h.app.view.camera, h.app.vp, h.app.ray);
    tool.onPointerDown(h.app);
    tool.onPointerUp(h.app, { shiftKey: false } as PointerEvent);
    expect(h.app.scene.activeContextPath).toEqual([0, outer.id]);
    expect(h.app.scene.activeGroup.id).toBe(outer.id);

    // Double-clicking a visible nested child from the viewport enters it from the outer context.
    const childCenter = projectToScreen(V(65, 5, 5), h.app.view.camera, h.app.vp);
    const childHit = h.app.pickSceneAt(childCenter.x, childCenter.y);
    expect(childHit.kind).toBe('child');
    expect(childHit.group?.id).toBe(visibleChild.id);
    (h.app as unknown as { onDoubleClick(e: MouseEvent): void }).onDoubleClick({
      clientX: childCenter.x,
      clientY: childCenter.y,
    } as MouseEvent);
    expect(h.app.scene.activeContextPath).toEqual([0, outer.id, visibleChild.id]);
    expect(h.app.scene.activeGroup.id).toBe(visibleChild.id);
    expect(h.app.selectedGroupId).toBeNull();
  });

  it('keeps edited nested child geometry, shared definitions and scale after save, reopen and FBX export', async () => {
    const scene = new Scene();
    const leafDef = scene.createDefinition('Leaf', true, new Model());
    addCubeMesh(leafDef.mesh, 4);
    const leafSeed = scene.addComponentInstance(scene.root, leafDef.defId)!;
    const bodySeed = scene.makeComponent(
      scene.root,
      { faces: [], looseEdges: [], childIds: [leafSeed.id] },
      { name: 'Body' },
    )!;
    const assemblySeed = scene.makeComponent(
      scene.root,
      { faces: [], looseEdges: [], childIds: [bodySeed.id] },
      { name: 'Assembly' },
    )!;
    const building = scene.makeGroup(
      scene.root,
      { faces: [], looseEdges: [], childIds: [assemblySeed.id] },
      { name: 'Building' },
    )!;
    building.localTransform = new Matrix4()
      .makeTranslation(12, -8, 3)
      .multiply(new Matrix4().makeRotationZ(0.3))
      .multiply(new Matrix4().makeScale(2, 1.5, 0.5));
    const assemblyA = building.children[0];
    const assemblyB = scene.addComponentInstance(scene.root, assemblyA.defId, {
      name: 'Assembly B',
      localTransform: new Matrix4()
        .makeTranslation(60, 4, 0)
        .multiply(new Matrix4().makeRotationZ(-0.4))
        .multiply(new Matrix4().makeScale(0.75, 2, 1.25)),
    })!;
    assemblyA.name = 'Assembly A';
    const bodyA = assemblyA.children[0];
    const bodyB = assemblyB.children[0];
    const leafA = bodyA.children[0];
    const leafB = bodyB.children[0];
    bodyA.name = 'Body A';
    bodyB.name = 'Body B';
    leafA.name = 'Leaf A';
    leafB.name = 'Leaf B';
    assemblyA.localTransform = new Matrix4()
      .makeTranslation(-4, 2, 10)
      .multiply(new Matrix4().makeRotationY(0.25))
      .multiply(new Matrix4().makeScale(1.25, 0.8, 2));
    bodyA.localTransform = new Matrix4()
      .makeTranslation(0, 0, 20)
      .multiply(new Matrix4().makeRotationX(-0.2))
      .multiply(new Matrix4().makeScale(0.5, 1.5, 1));
    bodyB.localTransform = new Matrix4()
      .makeTranslation(5, -3, 11)
      .multiply(new Matrix4().makeRotationY(-0.35))
      .multiply(new Matrix4().makeScale(1.2, 0.6, 0.8));
    leafA.localTransform = new Matrix4()
      .makeTranslation(3, 4, 5)
      .multiply(new Matrix4().makeRotationZ(0.5))
      .multiply(new Matrix4().makeScale(2, 3, 1.5));
    leafB.localTransform = new Matrix4()
      .makeTranslation(-2, 1, 7)
      .multiply(new Matrix4().makeRotationX(0.3))
      .multiply(new Matrix4().makeScale(1.5, 2, 0.5));
    const ids = {
      building: building.id,
      assemblyA: assemblyA.id,
      assemblyB: assemblyB.id,
      bodyA: bodyA.id,
      bodyB: bodyB.id,
      leafA: leafA.id,
      leafB: leafB.id,
    };
    const h = makeAppHarness(scene);
    h.app.enterGroup(ids.building);
    h.app.enterGroup(ids.assemblyA);
    h.app.enterGroup(ids.bodyA);
    h.app.enterGroup(ids.leafA);
    expect(h.app.scene.activeGroup.id).toBe(ids.leafA);
    const top = [...h.app.model.faces.values()].find(
      (face) => h.app.model.faceNormal(face).z > 0.99,
    )!;
    expect(h.app.commit('Push/Pull', (model) => pushPull(model, top.id, 6))).toBe(true);
    while (h.app.scene.activeContextPath.length > 1) h.app.exitActiveContext();

    const editedScene = h.app.scene;
    const editedLeafA = editedScene.findGroup(ids.leafA)!;
    const editedLeafB = editedScene.findGroup(ids.leafB)!;
    expect(editedLeafB.defId).toBe(editedLeafA.defId);
    expect(editedLeafB.mesh).toBe(editedLeafA.mesh);
    expect(Math.max(...[...editedLeafA.mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(10, 6);

    const beforeSave = editedScene.serialize();
    const beforeBounds = visibleNodeBounds(editedScene.root)!;
    const leafABounds = nodeWorldBounds(editedLeafA);
    const leafBBounds = nodeWorldBounds(editedLeafB);
    const maxZ = (mesh: GroupNode['mesh']) =>
      Math.max(...[...mesh.vertices.values()].map((v) => v.z));
    const expectBoxesClose = (actual: Box3, expected: Box3) => {
      expect(actual.min.x).toBeCloseTo(expected.min.x, 3);
      expect(actual.min.y).toBeCloseTo(expected.min.y, 3);
      expect(actual.min.z).toBeCloseTo(expected.min.z, 3);
      expect(actual.max.x).toBeCloseTo(expected.max.x, 3);
      expect(actual.max.y).toBeCloseTo(expected.max.y, 3);
      expect(actual.max.z).toBeCloseTo(expected.max.z, 3);
    };
    const exportBounds = (bounds: { min: Vector3; max: Vector3 }, units: ExportUnit) => {
      const conversion = exportConversionMatrix(units);
      const box = new Box3();
      for (const x of [bounds.min.x, bounds.max.x]) {
        for (const y of [bounds.min.y, bounds.max.y]) {
          for (const z of [bounds.min.z, bounds.max.z]) {
            box.expandByPoint(new Vector3(x, y, z).applyMatrix4(conversion));
          }
        }
      }
      return box;
    };
    const findLoaded = (root: Object3D, name: string): Object3D | null => {
      let found: Object3D | null = null;
      root.traverse((node) => {
        const nodeName = (node.userData.originalName as string | undefined) ?? node.name;
        if (nodeName === name) found = node;
      });
      return found;
    };
    const ancestorNames = (node: Object3D): string[] => {
      const names: string[] = [];
      for (let current = node.parent; current; current = current.parent) {
        names.push((current.userData.originalName as string | undefined) ?? current.name);
      }
      return names;
    };

    const blobs: Blob[] = [];
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob);
      return `blob:test-${blobs.length}`;
    });
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    try {
      (h.app as unknown as { projectName: string }).projectName = 'Nested Check';
      await h.app.saveProjectFile();
      expect(blobs).toHaveLength(1);
      const savedText = await blobs[0].text();
      expect(parseProjectFile(savedText).scene.serialize()).toBe(beforeSave);

      await h.app.openProjectFile(fakeTextFile('Nested Check.modelmax.json', savedText));
      expect(h.app.scene.serialize()).toBe(beforeSave);
      const reloaded = h.app.scene;
      const rBuilding = reloaded.findGroup(ids.building)!;
      const rAssemblyA = reloaded.findGroup(ids.assemblyA)!;
      const rAssemblyB = reloaded.findGroup(ids.assemblyB)!;
      const rBodyA = reloaded.findGroup(ids.bodyA)!;
      const rBodyB = reloaded.findGroup(ids.bodyB)!;
      const rLeafA = reloaded.findGroup(ids.leafA)!;
      const rLeafB = reloaded.findGroup(ids.leafB)!;
      expect(rAssemblyA.parent).toBe(rBuilding);
      expect(rAssemblyB.defId).toBe(rAssemblyA.defId);
      expect(rAssemblyB.mesh).toBe(rAssemblyA.mesh);
      expect(rBodyB.defId).toBe(rBodyA.defId);
      expect(rBodyB.mesh).toBe(rBodyA.mesh);
      expect(rLeafB.defId).toBe(rLeafA.defId);
      expect(rLeafB.mesh).toBe(rLeafA.mesh);
      expect(maxZ(rLeafA.mesh)).toBeCloseTo(10, 6);
      expect(maxZ(rLeafB.mesh)).toBeCloseTo(10, 6);
      expect(rLeafA.localTransform.elements).toEqual(leafA.localTransform.elements);
      expect(rAssemblyB.localTransform.elements).toEqual(assemblyB.localTransform.elements);
      const afterBounds = visibleNodeBounds(reloaded.root)!;
      expectBoxesClose(new Box3(afterBounds.min, afterBounds.max), new Box3(beforeBounds.min, beforeBounds.max));
      const reloadedLeafABounds = nodeWorldBounds(rLeafA);
      const reloadedLeafBBounds = nodeWorldBounds(rLeafB);
      expectBoxesClose(
        new Box3(reloadedLeafABounds.min, reloadedLeafABounds.max),
        new Box3(leafABounds.min, leafABounds.max),
      );
      expectBoxesClose(
        new Box3(reloadedLeafBBounds.min, reloadedLeafBBounds.max),
        new Box3(leafBBounds.min, leafBBounds.max),
      );

      const actions = h.app as unknown as {
        openExportDialog(): void;
        confirmExportDialog(): Promise<void>;
      };
      for (const units of ['in', 'cm'] as ExportUnit[]) {
        actions.openExportDialog();
        h.exportNameInput.value = 'Nested Check';
        h.exportScopeInput.value = 'all';
        h.exportFormatInput.value = 'fbx';
        h.exportUnitsInput.value = units;
        h.exportIncludeHiddenInput.checked = false;
        await actions.confirmExportDialog();
        expect(h.hintEl.textContent).toContain('Exported Nested Check.fbx.');
        const buffer = await blobs[blobs.length - 1].arrayBuffer();
        const loaded = new FBXLoader().parse(buffer, '') as Object3D;
        loaded.updateMatrixWorld(true);
        expect(loaded.userData.unitScaleFactor).toBeCloseTo(
          EXPORT_UNITS[units].fbxUnitScaleFactor,
          5,
        );
        const loadedLeafA = findLoaded(loaded, 'Leaf A');
        const loadedLeafB = findLoaded(loaded, 'Leaf B');
        expect(loadedLeafA).not.toBeNull();
        expect(loadedLeafB).not.toBeNull();
        expectBoxesClose(new Box3().setFromObject(loaded), exportBounds(beforeBounds, units));
        expectBoxesClose(
          new Box3().setFromObject(loadedLeafA!),
          exportBounds(leafABounds, units),
        );
        expectBoxesClose(
          new Box3().setFromObject(loadedLeafB!),
          exportBounds(leafBBounds, units),
        );
        expect(ancestorNames(loadedLeafA!)).toEqual(
          expect.arrayContaining(['Assembly A', 'Body A', 'Building']),
        );
        expect(ancestorNames(loadedLeafB!)).toEqual(
          expect.arrayContaining(['Assembly B', 'Body B']),
        );
      }
    } finally {
      createSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('shows, hides, and places the view-only scale figure', () => {
    const h = makeAppHarness(new Scene());
    expect(h.figure().visible).toBe(false);
    expect(h.scaleFigureBtn.classList.contains('active')).toBe(false);

    h.app.toggleScaleFigure();
    expect(h.figure().visible).toBe(true);
    expect(h.scaleFigureBtn.classList.contains('active')).toBe(true);
    h.app.toggleScaleFigure();
    expect(h.figure().visible).toBe(false);
    expect(h.scaleFigureBtn.classList.contains('active')).toBe(false);

    h.app.toggleScaleFigure();
    h.app.activeWorld.makeTranslation(10, 20, 30);
    let snapPoint = V(2, 3, 0);
    (h.app as unknown as { snap: () => unknown }).snap = () => ({
      point: snapPoint.clone(),
      kind: 'face',
      label: 'On Face',
      faceId: null,
      normal: null,
      screen: { x: 0, y: 0 },
    });

    h.app.toggleScaleFigurePlacement();
    expect(h.app.activeTool.id).toBe('scaleFigure');
    expect(h.placeFigureBtn.classList.contains('active')).toBe(true);
    h.app.activeTool.onMove(h.app);
    expect(h.figure().position.x).toBeCloseTo(12, 6);
    expect(h.figure().position.y).toBeCloseTo(23, 6);
    expect(h.figure().position.z).toBeCloseTo(30, 6);

    snapPoint = V(5, 6, 1);
    h.app.activeTool.onPointerDown(h.app, { button: 0 } as PointerEvent);
    expect(h.figure().position.x).toBeCloseTo(15, 6);
    expect(h.figure().position.y).toBeCloseTo(26, 6);
    expect(h.figure().position.z).toBeCloseTo(31, 6);
    expect(h.app.activeTool.id).toBe('select');
    expect(h.placeFigureBtn.classList.contains('active')).toBe(false);
    expect(h.app.scene.root.mesh.faces.size).toBe(0);
    expect(h.app.scene.root.children).toHaveLength(0);
  });

  it('restores the scale figure position when placement is cancelled', () => {
    const h = makeAppHarness(new Scene());
    h.app.toggleScaleFigure();
    h.app.setScaleFigurePosition(V(1, 2, 3));
    let snapPoint = V(40, 50, 0);
    (h.app as unknown as { snap: () => unknown }).snap = () => ({
      point: snapPoint.clone(),
      kind: 'ground',
      label: 'On Ground',
      faceId: null,
      normal: null,
      screen: { x: 0, y: 0 },
    });

    h.app.toggleScaleFigurePlacement();
    h.app.activeTool.onMove(h.app);
    expect(h.figure().position.x).toBeCloseTo(40, 6);
    h.app.activeTool.onCancel?.(h.app);
    expect(h.figure().position.x).toBeCloseTo(1, 6);
    expect(h.figure().position.y).toBeCloseTo(2, 6);
    expect(h.figure().position.z).toBeCloseTo(3, 6);
    expect(h.app.activeTool.id).toBe('select');

    h.app.toggleScaleFigurePlacement();
    snapPoint = V(0, 0, 0);
    (h.app as unknown as { snap: () => unknown }).snap = () => null;
    h.app.activeTool.onPointerDown(h.app, { button: 0 } as PointerEvent);
    expect(h.app.activeTool.id).toBe('scaleFigure');
    expect(h.figure().position.x).toBeCloseTo(1, 6);
  });

  it('shows a hidden scale figure when placement starts and cancels cleanly when hidden', () => {
    const h = makeAppHarness(new Scene());
    h.app.toggleScaleFigurePlacement();
    expect(h.figure().visible).toBe(true);
    expect(h.app.activeTool.id).toBe('scaleFigure');

    h.app.toggleScaleFigure();
    expect(h.figure().visible).toBe(false);
    expect(h.scaleFigureBtn.classList.contains('active')).toBe(false);
    expect(h.app.activeTool.id).toBe('select');
    expect(h.placeFigureBtn.classList.contains('active')).toBe(false);
  });
});

type SettingsApi = {
  openSettingsDialog(): void;
  closeSettingsDialog(): void;
  onSettingsSystemChange(): void;
  onSettingsGridUnitChange(): void;
  onSettingsTileUnitChange(): void;
  applySettingsDialog(): void;
  readWindowParamsFromPanel(): WindowParams;
  importDialogHost(): ImportDialogHost;
};

interface SettingsHarness extends AppHarness {
  raw: Record<string, any>;
  api: SettingsApi;
  storage: Map<string, string>;
  settingsDialog: FakeElement;
  settingsUnitsInput: FakeElement;
  settingsGridValueInput: FakeElement;
  settingsGridUnitInput: FakeElement;
  settingsTileWidthInput: FakeElement;
  settingsTileHeightInput: FakeElement;
  settingsTileUnitInput: FakeElement;
  settingsErrorEl: FakeElement;
  gridSpacingBtn: FakeElement;
  windowUnitLabels: FakeElement[];
  windowNumericInputs: Record<string, FakeElement>;
  windowToggleInputs: Record<string, FakeElement>;
  setGridSpacing: ReturnType<typeof vi.fn>;
  updatePalette: ReturnType<typeof vi.fn>;
}

function makeSettingsHarness(scene: Scene, initialStorage: Record<string, string> = {}): SettingsHarness {
  const base = makeAppHarness(scene);
  const raw = base.app as unknown as Record<string, any>;
  const storage = new Map<string, string>(Object.entries(initialStorage));
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => {
      storage.set(key, String(value));
    },
    removeItem: (key: string) => {
      storage.delete(key);
    },
  });
  const make = (tag: string) => new FakeElement(tag);
  const settingsDialog = make('div');
  settingsDialog.classList.add('hidden');
  const settingsUnitsInput = make('select');
  settingsUnitsInput.value = 'imperial';
  const settingsGridValueInput = make('input');
  const settingsGridUnitInput = make('select');
  const settingsTileWidthInput = make('input');
  const settingsTileHeightInput = make('input');
  const settingsTileUnitInput = make('select');
  const settingsErrorEl = make('span');
  const gridSpacingBtn = make('button');
  gridSpacingBtn.textContent = "1'";
  const windowUnitLabels = Array.from({ length: 8 }, () => make('span'));
  const windowNumericInputs = Object.fromEntries(
    WINDOW_NUMERIC_KEYS.map((key) => [key, make('input')]),
  ) as Record<string, FakeElement>;
  const windowToggleInputs = Object.fromEntries(
    WINDOW_TOGGLE_KEYS.map((key) => [key, make('input')]),
  ) as Record<string, FakeElement>;
  const setGridSpacing = vi.fn();
  (raw.view as { setGridSpacing?: (step: number) => void }).setGridSpacing = setGridSpacing;
  const updatePalette = vi.fn();
  Object.assign(raw, {
    settingsDialog,
    settingsUnitsInput,
    settingsGridValueInput,
    settingsGridUnitInput,
    settingsTileWidthInput,
    settingsTileHeightInput,
    settingsTileUnitInput,
    settingsErrorEl,
    gridSpacingBtn,
    windowUnitLabels,
    windowNumericInputs,
    windowToggleInputs,
    gridSpacing: 12,
    unitSystem: 'imperial',
    defaultTileWidth: 24,
    defaultTileHeight: 24,
    settingsGridUnit: 'ft',
    settingsTileUnit: 'in',
    imagePlaneWidth: 48,
    updateTexturePaletteUI: updatePalette,
  });
  return {
    ...base,
    raw,
    api: base.app as unknown as SettingsApi,
    storage,
    settingsDialog,
    settingsUnitsInput,
    settingsGridValueInput,
    settingsGridUnitInput,
    settingsTileWidthInput,
    settingsTileHeightInput,
    settingsTileUnitInput,
    settingsErrorEl,
    gridSpacingBtn,
    windowUnitLabels,
    windowNumericInputs,
    windowToggleInputs,
    setGridSpacing,
    updatePalette,
  };
}

describe('App settings dialog', () => {
  it('applies unit, grid, and texture defaults, converts metric values, and saves them', () => {
    const h = makeSettingsHarness(new Scene());
    h.api.openSettingsDialog();
    expect(h.settingsDialog.classList.contains('hidden')).toBe(false);
    expect(h.settingsUnitsInput.value).toBe('imperial');
    expect(h.settingsGridValueInput.value).toBe('1');
    expect(h.settingsGridUnitInput.value).toBe('ft');
    expect(h.settingsTileWidthInput.value).toBe('24');
    expect(h.settingsTileHeightInput.value).toBe('24');
    expect(h.settingsTileUnitInput.value).toBe('in');

    h.settingsUnitsInput.value = 'metric';
    h.api.onSettingsSystemChange();
    expect(h.settingsGridValueInput.value).toBe('30.48');
    expect(h.settingsGridUnitInput.value).toBe('cm');
    expect(h.settingsGridUnitInput.children.map((option) => option.value)).toEqual(['m', 'cm']);
    expect(h.settingsTileWidthInput.value).toBe('60.96');
    expect(h.settingsTileHeightInput.value).toBe('60.96');
    expect(h.settingsTileUnitInput.value).toBe('cm');
    expect(h.settingsTileUnitInput.children.map((option) => option.value)).toEqual(['cm', 'm']);

    h.settingsGridUnitInput.value = 'm';
    h.api.onSettingsGridUnitChange();
    expect(h.settingsGridValueInput.value).toBe('0.3048');
    h.settingsTileUnitInput.value = 'm';
    h.api.onSettingsTileUnitChange();
    expect(h.settingsTileWidthInput.value).toBe('0.6096');

    h.settingsGridValueInput.value = '1';
    h.settingsTileWidthInput.value = '0.6';
    h.settingsTileHeightInput.value = '0.4';
    h.api.applySettingsDialog();

    expect(h.app.unitSystem).toBe('metric');
    expect(h.app.gridStep).toBeCloseTo(39.37007874, 6);
    expect(h.app.defaultTileWidth).toBeCloseTo(23.62204724, 6);
    expect(h.app.defaultTileHeight).toBeCloseTo(15.7480315, 6);
    expect(h.gridSpacingBtn.textContent).toBe('1 m');
    expect(h.setGridSpacing).toHaveBeenCalledTimes(1);
    expect(h.setGridSpacing.mock.calls[0][0]).toBeCloseTo(39.37007874, 6);
    expect(h.settingsDialog.classList.contains('hidden')).toBe(true);
    expect(h.settingsErrorEl.textContent).toBe('');
    expect(h.hintEl.textContent).toBe('Settings saved.');
    expect(h.updatePalette).toHaveBeenCalled();
    expect(h.storage.get('modelmax3d.unitSystem')).toBe('metric');
    expect(Number(h.storage.get('modelmax3d.gridSpacing'))).toBeCloseTo(39.37007874, 6);
    expect(Number(h.storage.get('modelmax3d.defaultTileWidth'))).toBeCloseTo(23.62204724, 6);
    expect(Number(h.storage.get('modelmax3d.defaultTileHeight'))).toBeCloseTo(15.7480315, 6);
  });

  it('keeps the current settings when the dialog is cancelled', () => {
    const h = makeSettingsHarness(new Scene());
    h.api.openSettingsDialog();
    h.settingsUnitsInput.value = 'metric';
    h.api.onSettingsSystemChange();
    h.settingsGridValueInput.value = '5';
    h.settingsTileWidthInput.value = '99';
    h.settingsTileHeightInput.value = '88';

    h.api.closeSettingsDialog();

    expect(h.settingsDialog.classList.contains('hidden')).toBe(true);
    expect(h.app.unitSystem).toBe('imperial');
    expect(h.app.gridStep).toBe(12);
    expect(h.app.defaultTileWidth).toBe(24);
    expect(h.app.defaultTileHeight).toBe(24);
    expect(h.gridSpacingBtn.textContent).toBe("1'");
    expect(h.setGridSpacing).not.toHaveBeenCalled();
    expect(h.storage.size).toBe(0);

    h.api.openSettingsDialog();
    expect(h.settingsUnitsInput.value).toBe('imperial');
    expect(h.settingsGridUnitInput.value).toBe('ft');
    expect(h.settingsGridValueInput.value).toBe('1');
    expect(h.settingsTileUnitInput.value).toBe('in');
    expect(h.settingsTileWidthInput.value).toBe('24');
    expect(h.settingsTileHeightInput.value).toBe('24');
  });

  it('converts active window fields to centimeters and reads them back as inches', () => {
    const h = makeSettingsHarness(new Scene());
    const params: WindowParams = {
      ...DEFAULT_WINDOW_PARAMS,
      frame_width: 30,
      frame_depth: 12,
      frame_offset: -6,
      rows: 3,
      cols: 2,
      include_sash: true,
      cut_wall_opening: false,
      cut_through_wall: true,
    };
    h.raw.activeTool = { id: 'window', measurementLabel: null, hint: 'Window' };
    h.raw.tools = {
      ...(h.raw.tools as Record<string, unknown>),
      window: { currentParams: params },
    };
    h.api.openSettingsDialog();
    h.settingsUnitsInput.value = 'metric';
    h.api.onSettingsSystemChange();
    h.api.applySettingsDialog();

    expect(h.app.unitSystem).toBe('metric');
    expect(h.windowUnitLabels.map((label) => label.textContent)).toEqual(Array(8).fill('cm'));
    expect(h.windowNumericInputs.frame_width.value).toBe('76.2');
    expect(h.windowNumericInputs.frame_depth.value).toBe('30.48');
    expect(h.windowNumericInputs.frame_offset.value).toBe('-15.24');
    expect(h.windowNumericInputs.rows.value).toBe('3');
    expect(h.windowNumericInputs.cols.value).toBe('2');
    expect(h.windowNumericInputs.glass_inset_z.value).toBe('0');
    expect(h.windowToggleInputs.include_sash.checked).toBe(true);
    expect(h.windowToggleInputs.cut_wall_opening.checked).toBe(false);
    expect(h.windowToggleInputs.cut_through_wall.checked).toBe(true);

    h.windowNumericInputs.frame_width.value = '100';
    h.windowNumericInputs.frame_depth.value = '25.4';
    h.windowNumericInputs.frame_offset.value = '-10';
    h.windowNumericInputs.rows.value = '4';
    h.windowToggleInputs.include_sash.checked = false;
    const read = h.api.readWindowParamsFromPanel();
    expect(read.frame_width).toBeCloseTo(100 / 2.54, 6);
    expect(read.frame_depth).toBeCloseTo(10, 6);
    expect(read.frame_offset).toBeCloseTo(-10 / 2.54, 6);
    expect(read.rows).toBe(4);
    expect(read.cols).toBe(2);
    expect(read.include_sash).toBe(false);
    expect(read.cut_wall_opening).toBe(false);
    expect(read.cut_through_wall).toBe(true);
  });

  it('uses the saved metric texture tile defaults for new texture imports', () => {
    const h = makeSettingsHarness(new Scene());
    h.api.openSettingsDialog();
    h.settingsUnitsInput.value = 'metric';
    h.api.onSettingsSystemChange();
    h.settingsGridUnitInput.value = 'm';
    h.api.onSettingsGridUnitChange();
    h.settingsGridValueInput.value = '1';
    h.settingsTileUnitInput.value = 'm';
    h.api.onSettingsTileUnitChange();
    h.settingsTileWidthInput.value = '0.6';
    h.settingsTileHeightInput.value = '0.4';
    h.api.applySettingsDialog();

    const importDialog = new FakeElement('div');
    importDialog.classList.add('hidden');
    const importFilesInput = new FakeElement('input');
    const importSetsEl = new FakeElement('div');
    const importErrorEl = new FakeElement('span');
    importFilesInput.files = [
      Object.assign(new Blob(['base'], { type: 'image/png' }), { name: 'Brick_BaseColor.png' }),
      Object.assign(new Blob(['normal'], { type: 'image/png' }), { name: 'Brick_Normal.png' }),
    ];
    Object.assign(h.raw, {
      importDialog,
      importFilesInput,
      importSetsEl,
      importErrorEl,
      importDialogState: { files: [], set: null },
      activeCategory: 'Textures',
    });
    const host = h.api.importDialogHost();
    expect(host.unitSystem).toBe('metric');
    expect(host.defaultTileWidth).toBeCloseTo(23.62204724, 6);
    expect(host.defaultTileHeight).toBeCloseTo(15.7480315, 6);

    const persist = vi.fn();
    host.persistTextureEntry = persist;
    host.ensureCustomCategory = (raw) => raw.trim();
    host.updateTexturePaletteUI = vi.fn();
    host.rebuild = vi.fn();
    host.setTexturePanelOpen = vi.fn();
    host.setActiveMaterialId = vi.fn();
    host.setActiveCategory = vi.fn();
    previewImportDialogFiles(host);

    const imported = host.state.set!;
    expect(imported).not.toBeNull();
    expect(imported.unit).toBe('cm');
    expect(imported.tileWidth).toBeCloseTo(23.62204724, 6);
    expect(imported.tileHeight).toBeCloseTo(15.7480315, 6);
    expect(imported.lockTile).toBe(false);
    const card = importSetsEl.children[0];
    expect(descendText(card)).toContain('Width (cm)');
    expect(descendText(card)).toContain('Height (cm)');
    const tileRow = card.children.find((child) => child.className === 'import-tile-row')!;
    const widthInput = tileRow.children[0].children[1];
    const heightInput = tileRow.children[1].children[1];
    const unitSelect = tileRow.children[2].children[0];
    expect(widthInput.value).toBe('60');
    expect(heightInput.value).toBe('40');
    expect(unitSelect.value).toBe('cm');
    expect(unitSelect.children.map((option) => option.value)).toEqual(['cm', 'm']);

    const palette = new TexturePalette();
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    const urlSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:import-defaults');
    try {
      host.palette = palette;
      confirmImportDialogChanges(host);
      expect(persist).toHaveBeenCalledTimes(1);
      const entry = [...palette.entries.values()].find((item) => item.kind === 'texture');
      expect(entry?.kind).toBe('texture');
      if (entry?.kind === 'texture') {
        expect(entry.tileWidth).toBeCloseTo(23.62204724, 6);
        expect(entry.tileHeight).toBeCloseTo(15.7480315, 6);
        expect(entry.lockTile).toBe(false);
        expect(entry.name).toBe('Brick');
      }
    } finally {
      palette.dispose();
      loadSpy.mockRestore();
      urlSpy.mockRestore();
    }
  });
});

describe('Texture import category dropdown', () => {
  it('shows saved categories before typing, filters them, and accepts a new name', () => {
    const h = makeAppHarness(new Scene());
    Object.assign(h.app as unknown as Record<string, unknown>, {
      customCategories: ['Brick', 'Walls'],
      importDialogState: { files: [], set: null },
      activeCategory: 'Textures',
    });
    const host = (h.app as unknown as { importDialogHost(): ImportDialogHost }).importDialogHost();
    const importSetsEl = new FakeElement('div');
    const importErrorEl = new FakeElement('span');
    const importFilesInput = new FakeElement('input');
    importFilesInput.files = [
      Object.assign(new Blob(['base'], { type: 'image/png' }), { name: 'Stone_BaseColor.png' }),
    ];
    host.importSetsEl = importSetsEl as unknown as HTMLElement;
    host.importErrorEl = importErrorEl as unknown as HTMLElement;
    host.importFilesInput = importFilesInput as unknown as HTMLInputElement;
    previewImportDialogFiles(host);

    const card = importSetsEl.children[0];
    const categoryInput = findByClass(card, 'import-category-input')!;
    const categoryMenu = findByClass(card, 'import-category-menu')!;
    expect(categoryMenu.classList.contains('hidden')).toBe(true);

    categoryInput.dispatch('focus');
    expect(categoryMenu.classList.contains('hidden')).toBe(false);
    expect(categoryMenu.children.map((child) => child.textContent)).toEqual([
      'Textures',
      'Brick',
      'Walls',
    ]);

    categoryInput.value = 'Br';
    categoryInput.dispatch('input');
    expect(host.state.set!.category).toBe('Br');
    expect(categoryMenu.children.map((child) => child.textContent)).toEqual(['Brick']);

    categoryInput.dispatch('focus');
    categoryMenu.children.find((child) => child.textContent === 'Brick')!.click();
    expect(categoryInput.value).toBe('Brick');
    expect(host.state.set!.category).toBe('Brick');
    expect(categoryMenu.classList.contains('hidden')).toBe(true);

    categoryInput.value = 'Concrete';
    categoryInput.dispatch('input');
    expect(host.state.set!.category).toBe('Concrete');
    expect(categoryMenu.classList.contains('hidden')).toBe(true);
  });
});

describe('Texture import single set', () => {
  it('keeps extra files in one set and lets each map field choose any file', () => {
    const h = makeAppHarness(new Scene());
    Object.assign(h.app as unknown as Record<string, unknown>, {
      importDialogState: { files: [], set: null },
      activeCategory: 'Textures',
    });
    const host = (h.app as unknown as { importDialogHost(): ImportDialogHost }).importDialogHost();
    const importDialog = new FakeElement('div');
    const importSetsEl = new FakeElement('div');
    const importErrorEl = new FakeElement('span');
    const importFilesInput = new FakeElement('input');
    importFilesInput.files = [
      'Brick_BaseColor.png',
      'Brick_Normal.png',
      'Brick_Roughness.png',
      'Brick_Metalness.png',
      'Brick_AO.png',
      'Brick_Height.png',
      'Brick_Opacity.png',
      'Stone_Albedo.png',
    ].map((name) => Object.assign(new Blob([name], { type: 'image/png' }), { name }));
    host.importDialog = importDialog as unknown as HTMLElement;
    host.importSetsEl = importSetsEl as unknown as HTMLElement;
    host.importErrorEl = importErrorEl as unknown as HTMLElement;
    host.importFilesInput = importFilesInput as unknown as HTMLInputElement;
    previewImportDialogFiles(host);

    expect(host.state.set).not.toBeNull();
    expect(host.state.set!.maps).toEqual({
      baseColor: 0,
      normal: 1,
      roughness: 2,
      metalness: 3,
      ao: 4,
      height: 5,
    });
    expect(importSetsEl.children).toHaveLength(1);
    const mapsGrid = findByClass(importSetsEl.children[0], 'import-maps')!;
    expect(mapsGrid.children).toHaveLength(6);
    const baseColorSelect = mapsGrid.children[0].children[0];
    expect(baseColorSelect.children.map((option) => option.textContent)).toEqual([
      'None',
      'Brick_BaseColor.png',
      'Brick_Normal.png',
      'Brick_Roughness.png',
      'Brick_Metalness.png',
      'Brick_AO.png',
      'Brick_Height.png',
      'Brick_Opacity.png',
      'Stone_Albedo.png',
    ]);

    const palette = new TexturePalette();
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    const urlSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:import-single');
    try {
      host.palette = palette;
      host.persistTextureEntry = vi.fn();
      host.ensureCustomCategory = (raw) => raw.trim();
      host.updateTexturePaletteUI = vi.fn();
      host.rebuild = vi.fn();
      host.setTexturePanelOpen = vi.fn();
      host.setActiveMaterialId = vi.fn();
      host.setActiveCategory = vi.fn();
      confirmImportDialogChanges(host);
      const entries = [...palette.entries.values()].filter((entry) => entry.kind === 'texture');
      expect(entries).toHaveLength(1);
      const entry = entries[0];
      if (entry?.kind === 'texture') {
        expect(entry.files.baseColor).toBe(host.state.files[0]);
        expect(entry.files.normal).toBe(host.state.files[1]);
        expect(entry.files.height).toBe(host.state.files[5]);
        expect(entry.urls.ao).toBe('blob:import-single');
      }
    } finally {
      palette.dispose();
      loadSpy.mockRestore();
      urlSpy.mockRestore();
    }
  });
});

describe('Alignment inference tool coverage', () => {
  it('uses the alignment snap system for placement and transform tools', () => {
    const h = makeAppHarness(new Scene());
    const raw = h.app as unknown as Record<string, unknown>;
    const active = (): boolean => (raw.inferenceToolActive as () => boolean).call(h.app);
    raw.activeTool = { id: 'select' };
    expect(active()).toBe(false);
    for (const id of [
      'line',
      'box',
      'circle',
      'arc',
      'move',
      'rotate',
      'scale',
      'array',
      'pushpull',
      'tape',
      'scaleFigure',
      'image',
      'paste',
    ]) {
      raw.activeTool = { id };
      expect(active()).toBe(true);
    }
  });
});

describe('Modal dialog keyboard guard', () => {
  it('blocks tool shortcuts, grid toggling, and undo while a dialog is open', () => {
    const scene = new Scene();
    const h = makeAppHarness(scene);
    const importDialog = new FakeElement('div');
    Object.assign(h.app as unknown as Record<string, unknown>, { importDialog });
    const undoSpy = vi.spyOn(h.app, 'undo');
    const gridSpy = vi.spyOn(h.app, 'setGridSnap').mockImplementation(() => {});
    const beforeTool = h.app.activeTool.id;

    expect(pressKey(h, 'r')).toBe(false);
    expect(pressKey(h, 'g')).toBe(false);
    expect(pressKey(h, ' ')).toBe(false);
    expect(pressKey(h, 'z', { ctrlKey: true })).toBe(false);
    expect(h.app.activeTool.id).toBe(beforeTool);
    expect(h.app.gridSnap).toBe(false);
    expect(gridSpy).not.toHaveBeenCalled();
    expect(undoSpy).not.toHaveBeenCalled();

    importDialog.classList.add('hidden');
    pressKey(h, 'g');
    expect(gridSpy).toHaveBeenCalledWith(true);
  });

  it('focuses the file input when the texture import dialog opens', () => {
    const importDialog = new FakeElement('div');
    importDialog.classList.add('hidden');
    const importFilesInput = new FakeElement('input');
    const focus = vi.fn();
    (importFilesInput as unknown as { focus: () => void }).focus = focus;
    const importSetsEl = new FakeElement('div');
    const importErrorEl = new FakeElement('span');
    const host: ImportDialogHost = {
      importDialog: importDialog as unknown as HTMLElement,
      importFilesInput: importFilesInput as unknown as HTMLInputElement,
      importSetsEl: importSetsEl as unknown as HTMLElement,
      importErrorEl: importErrorEl as unknown as HTMLElement,
      palette: new TexturePalette(),
      unitSystem: 'imperial',
      defaultTileWidth: 24,
      defaultTileHeight: 24,
      state: { files: [], set: null },
      activeCategory: 'Textures',
      setActiveCategory() {},
      setActiveMaterialId() {},
      ensureCustomCategory: (raw) => raw,
      persistTextureEntry() {},
      categories: () => ['Textures'],
      updateTexturePaletteUI() {},
      rebuild() {},
      setTexturePanelOpen() {},
    };

    showImportDialog(host);

    expect(importDialog.classList.contains('hidden')).toBe(false);
    expect(focus).toHaveBeenCalledTimes(1);
  });
});

describe('Fill action', () => {
  function sideGapScene(): { scene: Scene; edges: [number, number][] } {
    const scene = new Scene();
    addCubeMesh(scene.root.mesh, 10);
    const model = scene.root.mesh;
    const face = [...model.faces.values()].find(
      (candidate) => model.faceNormal(candidate).dot(V(1, 0, 0)) > 0.99,
    )!;
    const loop = face.loops[0];
    const edges = loop.map(
      (id, i) => [id, loop[(i + 1) % loop.length]] as [number, number],
    );
    model.removeFace(face.id);
    model.prune();
    return { scene, edges };
  }

  it('fills selected edges with D, selects the new face, and undoes in one step', () => {
    const { scene, edges } = sideGapScene();
    const h = makeAppHarness(scene);
    h.app.selection = { faces: [], edges };

    expect(pressKey(h, 'd')).toBe(true);

    expect(h.app.model.faces.size).toBe(6);
    expect(h.app.selection.faces).toHaveLength(1);
    expect(h.app.selection.edges).toEqual([]);
    const filled = h.app.model.faces.get(h.app.selection.faces[0])!;
    expect(h.app.model.faceNormal(filled).dot(V(1, 0, 0))).toBeCloseTo(1, 6);
    expect(h.undoBtn.disabled).toBe(false);

    h.app.undo();
    expect(h.app.model.faces.size).toBe(5);
    expect(h.undoBtn.disabled).toBe(true);
  });

  it('fills separate loops in the active group and undoes all new faces in one step', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Inside');
    const edges: [number, number][] = [];
    for (const offset of [0, 20]) {
      const ids = [
        V(offset, 0, 0),
        V(offset + 10, 0, 0),
        V(offset + 10, 10, 0),
        V(offset, 10, 0),
      ].map((point) => group.mesh.addVertex(point));
      for (let i = 0; i < ids.length; i++) {
        const edge: [number, number] = [ids[i], ids[(i + 1) % ids.length]];
        group.mesh.looseEdges.push(edge);
        edges.push(edge);
      }
    }
    const h = makeAppHarness(scene);
    h.app.enterGroup(group.id);
    h.app.selection = { faces: [], edges };

    expect(pressKey(h, 'd')).toBe(true);

    expect(h.app.model).toBe(h.app.scene.findGroup(group.id)!.mesh);
    expect(h.app.scene.root.mesh.faces.size).toBe(0);
    expect(h.app.model.faces.size).toBe(2);
    expect(h.app.model.looseEdges).toEqual([]);
    expect(h.app.selection.faces).toHaveLength(2);

    h.app.undo();
    expect(h.app.scene.root.mesh.faces.size).toBe(0);
    const undone = h.app.scene.findGroup(group.id)!;
    expect(undone.mesh.faces.size).toBe(0);
    expect(undone.mesh.looseEdges).toHaveLength(8);
  });

  it('keeps the scene unchanged and shows a message when fill is invalid', () => {
    const scene = new Scene();
    addCubeMesh(scene.root.mesh, 10);
    const model = scene.root.mesh;
    const face = [...model.faces.values()].find(
      (candidate) => model.faceNormal(candidate).dot(V(0, 0, 1)) > 0.99,
    )!;
    const loop = face.loops[0];
    const openEdges = loop
      .slice(0, 3)
      .map((id, i) => [id, loop[(i + 1) % loop.length]] as [number, number]);
    const h = makeAppHarness(scene);
    h.app.selection = { faces: [], edges: openEdges };

    expect(pressKey(h, 'd')).toBe(true);

    expect(h.app.model.faces.size).toBe(6);
    expect(h.app.selection.edges).toEqual(openEdges);
    expect(h.hintEl.textContent).toContain('closed edge loops');
  });

  it('rejects filling over a hidden coplanar face', () => {
    const scene = new Scene();
    addCubeMesh(scene.root.mesh, 10);
    const model = scene.root.mesh;
    const top = [...model.faces.values()].find(
      (candidate) => model.faceNormal(candidate).dot(V(0, 0, 1)) > 0.99,
    )!;
    const loop = top.loops[0];
    const edges = loop.map(
      (id, i) => [id, loop[(i + 1) % loop.length]] as [number, number],
    );
    scene.root.hiddenFaces.add(top.id);
    const h = makeAppHarness(scene);
    h.app.selection = { faces: [], edges };

    expect(pressKey(h, 'd')).toBe(true);

    expect(h.app.model.faces.size).toBe(6);
    expect(h.app.selection.edges).toEqual(edges);
    expect(h.hintEl.textContent).toContain('overlap an existing face');
  });

  it('does not fill in a locked group', () => {
    const { scene, edges } = sideGapScene();
    scene.root.isLocked = true;
    const h = makeAppHarness(scene);
    h.app.selection = { faces: [], edges };

    expect(h.app.fillSelection()).toBe(false);

    expect(h.app.model.faces.size).toBe(5);
    expect(h.hintEl.textContent).toContain('locked');
  });
});
