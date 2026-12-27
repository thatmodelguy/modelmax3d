import { Box3, Matrix4, PerspectiveCamera, Ray, Vector3 } from 'three';
import {
  flipAround,
  flipFace,
  flipRawGeometry,
  orientClosedSolidsOutward,
  visibleBackFaceIds,
} from './core/flip';
import { History } from './core/history';
import { FILL_ERROR_MESSAGES, fillFromEdges, type FillFailure } from './core/fill';
import {
  base64ToBytes,
  parseProjectFile,
  type ProjectColorData,
  type ProjectTextureData,
} from './core/projectFile';
import type {
  SkpImportMaterial,
  SkpImportProgress,
  SkpImportStats,
  SkpImportWorkerDone,
  SkpImportWorkerMessage,
  SkpImportWorkerRequest,
} from './core/skpImportTypes';
import {
  inferSnap,
  projectToScreen,
  rayFromClient,
  type SnapKind,
  type SnapResult,
  type Viewport,
} from './core/infer';
import {
  HOVER_ANCHOR_MS,
  InferenceState,
  acceptsAlignmentSnap,
  findAlignmentSnap,
  type AlignmentLineInput,
  type AnchorKind,
  type AxisDirections,
  type HoverObservation,
  type InferenceAnchor,
} from './core/inference';
import { ModelIndex, pointOnFace, raycastFaces } from './core/indexing';
import {
  ARC_MAX_SEGMENTS,
  ARC_MIN_SEGMENTS,
  ARC_SEGMENTS,
  clampArcSegments,
} from './core/arc';
import {
  CIRCLE_MAX_SEGMENTS,
  CIRCLE_MIN_SEGMENTS,
  CIRCLE_SEGMENTS,
  clampCircleSegments,
} from './core/ops';
import { intersectFaceSets } from './core/intersect';
import { assignAutoPaintedUvs } from './core/uvUnwrap';
import {
  faceUvCenter,
  initialUvTransform,
  rotateUvTransform,
} from './core/meshGeometry';
import { Model, clampSmoothness, edgeKey, type Face } from './core/model';
import { childGroupInRect } from './core/selection';
import {
  GroupNode,
  Scene,
  arrayCopyCount,
  arrayCopyLocalTransform,
  autoMergeCoplanar,
  boxCorners,
  buildGroupPreview,
  faceMaterial,
  mergeModelInto,
  splitEdgesAtVertices,
  validGlueMode,
  visibleNodeBounds,
  type ArrayModifier,
  type MakeContainerOptions,
  type SceneNode,
} from './core/scene';
import { toolShortcutFor } from './core/shortcuts';
import {
  filterHiddenEdgesFromIndex,
  hiddenSceneItemCount,
  hideNodeGeometry,
  unhideAllScene,
  visibleMeshForNode,
} from './core/visibility';
import {
  clampGridSpacing,
  defaultGridUnit,
  formatDisplayLength,
  formatInches,
  formatLength,
  fromDisplayLength,
  gridUnitsForSystem,
  isUnitSystem,
  lengthUnitFactor,
  lengthUnitLabel,
  lengthUnitSuffix,
  MAX_GRID_SPACING,
  MIN_GRID_SPACING,
  type LengthUnit,
  type UnitSystem,
} from './core/units';
import {
  DEFAULT_IMAGE_WIDTH,
  IMAGE_PLANE_CATEGORY,
  IMAGE_PLANE_PREFIX,
  buildImagePlaneModel,
  clampImageWidth,
  imagePlaneCorners,
  imagePlaneNormal,
  imagePlaneSize,
  isImagePlaneOrientation,
  type ImagePlaneOrientation,
} from './core/imagePlane';
import { FALLBACK_TEXT_FONTS, queryLocalFontFamilies } from './core/textFonts';
import { buildTextModelFromRaster, rasterizeTextForGeometry } from './core/textRaster';
import {
  WINDOW_MATERIALS,
  WINDOW_NUMERIC_KEYS,
  WINDOW_TOGGLE_KEYS,
  resetCopiedWindows,
  type WindowNumericKey,
  type WindowParams,
  type WindowToggleKey,
} from './core/window';
import {
  aroundMatrix,
  resolvePivot,
  type AxisName,
  type PivotMode,
  type RotateAxis,
  type ScaleAxes,
} from './core/transform';
import { ArcTool } from './tools/arc';
import { ArrayTool } from './tools/array';
import { BevelTool } from './tools/bevel';
import { BoxTool } from './tools/box';
import { CircleTool } from './tools/circle';
import { EraserTool } from './tools/eraser';
import { FlipTool } from './tools/flip';
import { FollowTool } from './tools/follow';
import { HideTool } from './tools/hide';
import { ImageTool } from './tools/image';
import { LineTool } from './tools/line';
import { MoveTool } from './tools/move';
import { OffsetTool } from './tools/offset';
import { PaintTool } from './tools/paint';
import { PasteTool } from './tools/paste';
import { PushPullTool } from './tools/pushpull';
import { RotateTool } from './tools/rotate';
import { ScaleFigureTool } from './tools/scaleFigure';
import { ScaleTool } from './tools/scale';
import { SelectTool } from './tools/select';
import { TapeMeasureTool } from './tools/tape';
import { TextTool } from './tools/text';
import { TextureTool } from './tools/texture';
import type { Tool } from './tools/types';
import { WindowTool } from './tools/window';
import { deleteStoredTexture, loadStoredTextures, saveStoredTexture } from './view/textureStore';
import {
  BASIC_COLORS,
  TEXTURE_MAP_KEYS,
  TEXTURE_MAP_LABELS,
  TexturePalette,
  type TextureEntry,
  type TextureFiles,
  type TextureMapKey,
  type TextureUrls,
} from './view/textures';
import {
  clampZoomSpeed,
  DEFAULT_CAMERA_FAR,
  DEFAULT_CAMERA_MAX_DISTANCE,
  DEFAULT_CAMERA_POSITION,
  MAX_ZOOM_SPEED,
  MIN_CAMERA_DISTANCE,
  MIN_ZOOM_SPEED,
  View,
  emptySelection,
  type RenderNode,
  type SelectionView,
  type ViewTheme,
} from './view/view';
import { renderGroupsPanel } from './app/groupsPanel';
import { renderTexturePalette, ALL_CATEGORY, COLORS_CATEGORY, DEFAULT_TEXTURE_CATEGORY } from './app/texturePanel';
import {
  downloadFile,
  projectBaseName,
  projectFileChunks,
  projectFileName,
} from './app/projectFiles';
import {
  RECENT_PROJECTS_KEY,
  addRecentProject,
  parseRecentProjects,
  recentProjectLabel,
  removeRecentProject,
} from './app/recentProjects';
import {
  getDesktopBridge,
  type DesktopBridge,
  type DesktopMenuAction,
  type DesktopSaveResult,
} from './app/desktopBridge';
import {
  closeImportDialog as hideImportDialog,
  confirmImportDialog as confirmImportDialogChanges,
  openImportDialog as showImportDialog,
  previewImportFiles as previewImportDialogFiles,
  type ImportDialogHost,
  type ImportDialogState,
} from './app/importDialog';
import {
  closeExportDialog as hideExportDialog,
  confirmExportDialog as confirmExportDialogAction,
  openExportDialog as showExportDialog,
  type ExportDialogHost,
} from './app/exportDialog';
import {
  applyTileUnitInput,
  clampTileSize,
  defaultTileUnitForSystem,
  formatTileSize,
  fromDisplayTileSize,
  tileUnitLabel,
  tileUnitSuffix,
  tileUnitsForSystem,
  type TileUnit,
} from './app/textureUnits';

const THEME_KEY = 'modelmax3d.theme';
const GRID_SNAP_KEY = 'modelmax3d.gridSnap';
const GRID_UNIT_KEY = 'modelmax3d.gridUnit';
const UNIT_SYSTEM_KEY = 'modelmax3d.unitSystem';
const GRID_SPACING_KEY = 'modelmax3d.gridSpacing';
const DEFAULT_TILE_WIDTH_KEY = 'modelmax3d.defaultTileWidth';
const DEFAULT_TILE_HEIGHT_KEY = 'modelmax3d.defaultTileHeight';
const WINDOW_LENGTH_KEYS = new Set<WindowNumericKey>([
  'frame_width',
  'frame_depth',
  'frame_offset',
  'sash_width',
  'sash_depth',
  'muntin_width',
  'muntin_depth',
  'glass_inset_z',
]);
const LINE_CHAIN_KEY = 'modelmax3d.lineChain';
const BEVEL_ANGLE_KEY = 'modelmax3d.bevelAngle';
const BEVEL_ROUND_KEY = 'modelmax3d.bevelRound';
const BEVEL_SEGMENTS_KEY = 'modelmax3d.bevelSegments';
const PAINT_ROTATION_KEY = 'modelmax3d.paintRotation';
const CIRCLE_SEGMENTS_KEY = 'modelmax3d.circleSegments';
const ARC_SEGMENTS_KEY = 'modelmax3d.arcSegments';
const ZOOM_SPEED_KEY = 'modelmax3d.zoomSpeed';
const ROTATE_AXIS_KEY = 'modelmax3d.rotateAxis';
const PIVOT_MODE_KEY = 'modelmax3d.pivotMode';
const SCALE_AXES_KEY = 'modelmax3d.scaleAxes';
const TEXTURE_CATEGORIES_KEY = 'modelmax3d.textureCategories';
const RESERVED_CATEGORIES = new Set([
  ALL_CATEGORY.toLowerCase(),
  COLORS_CATEGORY.toLowerCase(),
  DEFAULT_TEXTURE_CATEGORY.toLowerCase(),
]);

function cleanCategoryName(raw: string): string {
  return raw.trim().replace(/\s+/g, ' ');
}

function imageMimeTypeFromName(name: string): string {
  const ext = name.toLowerCase().split('.').pop() ?? '';
  if (ext === 'jpg' || ext === 'jpeg') return 'image/jpeg';
  if (ext === 'gif') return 'image/gif';
  if (ext === 'webp') return 'image/webp';
  return 'image/png';
}

function readStored(key: string): string | null {
  const desktop = getDesktopBridge();
  if (desktop) {
    try {
      return desktop.getSetting(key);
    } catch {
      return null;
    }
  }
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStored(key: string, value: string): void {
  const desktop = getDesktopBridge();
  if (desktop) {
    try {
      desktop.setSetting(key, value);
    } catch {
      // Settings are saved in Documents; keep the session value if saving fails.
    }
    return;
  }
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage may be unavailable; the setting still works for this session.
  }
}

function loadTheme(): ViewTheme {
  return readStored(THEME_KEY) === 'dark' ? 'dark' : 'light';
}

function loadBoolean(key: string, fallback: boolean): boolean {
  const raw = readStored(key);
  return raw === null ? fallback : raw === 'true';
}

function loadNumber(key: string, fallback: number, min: number, max: number, round = false): number {
  const raw = readStored(key);
  if (raw === null) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value)) return fallback;
  const clamped = Math.max(min, Math.min(max, value));
  return round ? Math.round(clamped) : clamped;
}

function loadLineChain(): boolean {
  return loadBoolean(LINE_CHAIN_KEY, true);
}

function loadBevelAngle(): number {
  return loadNumber(BEVEL_ANGLE_KEY, 45, 1, 179);
}

function loadPaintRotation(): number {
  return loadNumber(PAINT_ROTATION_KEY, 0, -360, 360);
}

function normalizeRadians(angle: number): number {
  const twoPi = Math.PI * 2;
  let value = angle % twoPi;
  if (value > Math.PI) value -= twoPi;
  if (value <= -Math.PI) value += twoPi;
  return value;
}

function sameRadians(a: number, b: number): boolean {
  return Math.abs(normalizeRadians(a - b)) < 1e-9;
}

function loadBevelRound(): boolean {
  return loadBoolean(BEVEL_ROUND_KEY, false);
}

function loadBevelSegments(): number {
  return loadNumber(BEVEL_SEGMENTS_KEY, 6, 2, 32, true);
}

function loadSegments(key: string, fallback: number, min: number, max: number): number {
  return loadNumber(key, fallback, min, max, true);
}

function loadZoomSpeed(): number {
  return loadNumber(ZOOM_SPEED_KEY, 1, MIN_ZOOM_SPEED, MAX_ZOOM_SPEED);
}

function loadRotateAxis(): RotateAxis {
  const raw = readStored(ROTATE_AXIS_KEY);
  return raw === 'x' || raw === 'y' || raw === 'z' ? raw : 'auto';
}

function loadPivotMode(): PivotMode {
  const raw = readStored(PIVOT_MODE_KEY);
  return raw === 'origin' || raw === 'point' ? raw : 'selection';
}

function loadScaleAxes(): ScaleAxes {
  const raw = readStored(SCALE_AXES_KEY);
  if (!raw) return { x: true, y: true, z: true };
  try {
    const parsed = JSON.parse(raw) as Partial<ScaleAxes>;
    return { x: parsed.x !== false, y: parsed.y !== false, z: parsed.z !== false };
  } catch {
    return { x: true, y: true, z: true };
  }
}

function loadUnitSystem(): UnitSystem {
  const raw = readStored(UNIT_SYSTEM_KEY);
  return isUnitSystem(raw) ? raw : 'imperial';
}

function loadGridSpacing(): number {
  const raw = readStored(GRID_SPACING_KEY);
  if (raw !== null) {
    const value = Number(raw);
    if (Number.isFinite(value) && value > 0) return clampGridSpacing(value);
  }
  // Older versions stored only a feet/inches grid choice.
  return readStored(GRID_UNIT_KEY) === 'inches' ? 1 : 12;
}

function loadDefaultTileSize(key: string): number {
  return clampTileSize(loadNumber(key, 24, 0.1, 10000), 24);
}

function formatGridSpacingShort(inches: number, system: UnitSystem): string {
  if (system === 'metric') {
    const cm = inches * 2.54;
    if (cm >= 100) return `${formatDisplayLength(inches, 'm', 4)} m`;
    return `${formatDisplayLength(inches, 'cm', 2)} cm`;
  }
  return formatLength(inches, 2, 'imperial');
}

function populateUnitSelect(
  select: HTMLSelectElement,
  units: readonly LengthUnit[],
  labelFor: (unit: LengthUnit) => string,
  value: LengthUnit,
): void {
  const previous = select.value;
  select.replaceChildren();
  for (const unit of units) {
    const option = document.createElement('option');
    option.value = unit;
    option.textContent = labelFor(unit);
    select.appendChild(option);
  }
  select.value = units.includes(value) ? value : units.includes(previous as LengthUnit) ? previous : units[0];
}

function applyGridUnitInput(input: HTMLInputElement, unit: LengthUnit): void {
  const factor = lengthUnitFactor(unit);
  input.min = String(Number((MIN_GRID_SPACING / factor).toFixed(4)));
  input.max = String(Number((MAX_GRID_SPACING / factor).toFixed(4)));
  input.step = 'any';
}

function loadCustomCategories(): string[] {
  const raw = readStored(TEXTURE_CATEGORIES_KEY);
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    const result: string[] = [];
    for (const item of parsed) {
      if (typeof item !== 'string') continue;
      const name = cleanCategoryName(item);
      if (!name) continue;
      const lower = name.toLowerCase();
      if (RESERVED_CATEGORIES.has(lower)) continue;
      if (result.some((existing) => existing.toLowerCase() === lower)) continue;
      result.push(name);
    }
    return result;
  } catch {
    return [];
  }
}

function formatWindowValue(value: number): string {
  return String(Number(value.toFixed(6)));
}

const SNAP_COLORS: Record<SnapKind, string> = {
  origin: '#7c3aed',
  endpoint: '#16a34a',
  midpoint: '#0891b2',
  center: '#db2777',
  edge: '#d97706',
  face: '#2563eb',
  ground: '#64748b',
  grid: '#0d9488',
  axis: '#ef4444',
  intersection: '#f97316',
};

const INFERENCE_TOOL_IDS = new Set([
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
]);

interface MeshClipboard {
  kind: 'mesh';
  model: Model;
  world: Matrix4;
}

interface GroupClipboard {
  kind: 'group';
  scene: Scene;
  nodeIds: number[];
}

type ClipboardData = MeshClipboard | GroupClipboard;

interface PendingImage {
  name: string;
  file: File | Blob;
  url: string;
  naturalWidth: number;
  naturalHeight: number;
}

interface ImagePlaneOptions {
  orientation: ImagePlaneOrientation;
  width: number;
  opacity: number;
  cutout: boolean;
}

function readImageDimensions(url: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    if (typeof Image === 'undefined') {
      reject(new Error('Image loading is not available.'));
      return;
    }
    const image = new Image();
    image.onload = () => {
      const width = image.naturalWidth || image.width;
      const height = image.naturalHeight || image.height;
      if (width > 0 && height > 0) resolve({ width, height });
      else reject(new Error('The image has no size.'));
    };
    image.onerror = () => reject(new Error('The image could not be loaded.'));
    image.src = url;
  });
}

export class App {
  scene = new Scene();
  index: ModelIndex;
  snapIndex: ModelIndex;
  pickIndex: ModelIndex;
  activePickIndex: ModelIndex;
  readonly localCamera = new PerspectiveCamera(45, 1, MIN_CAMERA_DISTANCE, DEFAULT_CAMERA_FAR);
  readonly activeWorld = new Matrix4();
  readonly activeInverse = new Matrix4();
  selectedGroupId: number | null = null;
  selectedGroupIds: number[] = [];
  private pickFaceMap = new Map<number, { groupId: number; localFaceId: number }>();
  private activePickFaceMap = new Map<number, { groupId: number; localFaceId: number }>();
  private snapFaceMap = new Map<number, { groupId: number; localFaceId: number }>();
  private clipboard: ClipboardData | null = null;
  private pasteReturnTool: string | null = null;
  private pastePreviewKey = '';
  readonly palette = new TexturePalette();
  readonly view: View;
  activeMaterialId: string | null = null;
  readonly history = new History();
  readonly tools: Record<string, Tool>;
  activeTool: Tool;
  selection: SelectionView = emptySelection();
  readonly ray = new Ray();
  readonly inference = new InferenceState();
  private inferenceTimer: number | null = null;
  mouse = { x: 0, y: 0 };
  gridSnap = loadBoolean(GRID_SNAP_KEY, false);
  unitSystem: UnitSystem = loadUnitSystem();
  gridSpacing: number = loadGridSpacing();
  defaultTileWidth: number = loadDefaultTileSize(DEFAULT_TILE_WIDTH_KEY);
  defaultTileHeight: number = loadDefaultTileSize(DEFAULT_TILE_HEIGHT_KEY);
  theme: ViewTheme = loadTheme();
  lineChain = loadLineChain();
  bevelAngle = loadBevelAngle();
  paintRotation = loadPaintRotation();
  bevelRound = loadBevelRound();
  bevelSegments = loadBevelSegments();
  circleSegments = loadSegments(
    CIRCLE_SEGMENTS_KEY,
    CIRCLE_SEGMENTS,
    CIRCLE_MIN_SEGMENTS,
    CIRCLE_MAX_SEGMENTS,
  );
  arcSegments = loadSegments(ARC_SEGMENTS_KEY, ARC_SEGMENTS, ARC_MIN_SEGMENTS, ARC_MAX_SEGMENTS);
  rotateAxis: RotateAxis = loadRotateAxis();
  pivotMode: PivotMode = loadPivotMode();
  pivotPoint: Vector3 | null = null;
  /** Temporary pivot marker shown by the active tool, such as a clicked rotation pivot. */
  private toolPivot: Vector3 | null = null;
  pickingPivot = false;
  scaleAxes: ScaleAxes = loadScaleAxes();
  scaleFigureVisible = false;
  readonly scaleFigurePosition = new Vector3();
  private scaleFigureStart: Vector3 | null = null;
  private scaleFigureReturnTool: string | null = null;
  private pendingImage: PendingImage | null = null;

  private readonly snapDot: HTMLElement;
  private readonly snapLabel: HTMLElement;
  private readonly measureTip: HTMLElement;
  private readonly modifierBadge: HTMLElement;
  private readonly selectBox: HTMLElement;
  private readonly hintEl: HTMLElement;
  private readonly measureBox: HTMLElement;
  private readonly measureLabel: HTMLElement;
  private readonly measureInput: HTMLInputElement;
  private readonly undoBtn: HTMLButtonElement;
  private readonly redoBtn: HTMLButtonElement;
  private readonly gridSnapBtn: HTMLButtonElement;
  private readonly gridSpacingBtn: HTMLButtonElement;
  private readonly themeBtn: HTMLButtonElement;
  private readonly settingsBtn: HTMLButtonElement;
  private readonly settingsDialog: HTMLElement;
  private readonly settingsUnitsInput: HTMLSelectElement;
  private readonly settingsGridValueInput: HTMLInputElement;
  private readonly settingsGridUnitInput: HTMLSelectElement;
  private readonly settingsTileWidthInput: HTMLInputElement;
  private readonly settingsTileHeightInput: HTMLInputElement;
  private readonly settingsTileUnitInput: HTMLSelectElement;
  private readonly settingsErrorEl: HTMLElement;
  private settingsGridUnit: LengthUnit = 'ft';
  private settingsTileUnit: TileUnit = 'in';
  private readonly windowUnitLabels: HTMLElement[];
  private readonly scaleFigureBtn: HTMLButtonElement;
  private readonly placeFigureBtn: HTMLButtonElement;
  private readonly toolbarEl: HTMLElement | null;
  private readonly statusbarEl: HTMLElement | null;
  private readonly axisWidget: HTMLElement | null;
  private overlayObserver: ResizeObserver | null = null;
  private readonly axisButtons: HTMLButtonElement[];
  private readonly axisButtonByAxis = new Map<string, HTMLButtonElement>();
  private readonly axisLines: Record<'x' | 'y' | 'z', SVGLineElement>;
  private readonly lineOptionsEl: HTMLElement;
  private readonly lineChainInput: HTMLInputElement;
  private readonly bevelOptionsEl: HTMLElement;
  private readonly bevelAngleInput: HTMLInputElement;
  private readonly bevelRoundInput: HTMLInputElement;
  private readonly bevelSegmentsInput: HTMLInputElement;
  private readonly bevelSegmentsField: HTMLElement;
  private readonly circleOptionsEl: HTMLElement;
  private readonly circleSegmentsInput: HTMLInputElement;
  private readonly arcOptionsEl: HTMLElement;
  private readonly arcSegmentsInput: HTMLInputElement;
  private readonly zoomSpeedInput: HTMLInputElement;
  private readonly zoomSpeedValue: HTMLElement;
  private readonly hideOptionsEl: HTMLElement;
  private readonly hideCountEl: HTMLElement;
  private readonly unhideAllBtn: HTMLButtonElement;
  private readonly selectOptionsEl: HTMLElement;
  private readonly flipOptionsEl: HTMLElement;
  private readonly flipAllBackBtn: HTMLButtonElement;
  private readonly orientOutwardBtn: HTMLButtonElement;
  private readonly shadeFlatBtn: HTMLButtonElement;
  private readonly shadeSmoothBtn: HTMLButtonElement;
  private readonly shadeSmoothnessInput: HTMLInputElement;
  private readonly shadeSmoothnessValue: HTMLElement;
  private readonly fillBtn: HTMLButtonElement;
  private readonly rotateOptionsEl: HTMLElement;
  private readonly rotateAxisInput: HTMLSelectElement;
  private readonly arrayOptionsEl: HTMLElement;
  private readonly arrayCountInput: HTMLInputElement;
  private readonly applyArrayBtn: HTMLButtonElement;
  private readonly windowPanel: HTMLElement;
  private readonly windowTargetEl: HTMLElement;
  private readonly windowNumericInputs: Record<WindowNumericKey, HTMLInputElement>;
  private readonly windowToggleInputs: Record<WindowToggleKey, HTMLInputElement>;
  private readonly contextMenuEl: HTMLElement;
  private readonly contextFlipSubmenuEl: HTMLElement;
  private readonly contextIntersectBtn: HTMLButtonElement;
  private readonly contextTexturePositionBtn: HTMLButtonElement;
  private readonly contextTextureRotateBtn: HTMLButtonElement;
  private readonly contextTextureResetBtn: HTMLButtonElement;
  private contextFaceId: number | null = null;
  private readonly scaleOptionsEl: HTMLElement;
  private readonly pivotInputs: HTMLSelectElement[];
  private readonly pivotPickButtons: HTMLButtonElement[];
  private readonly scaleAxisInputs: Record<AxisName, HTMLInputElement>;
  private readonly toolButtons: HTMLButtonElement[];
  private readonly texturePanel: HTMLElement;
  private readonly textureCategoriesEl: HTMLElement;
  private readonly textureList: HTMLElement;
  private readonly texturePanelBtn: HTMLButtonElement;
  private readonly groupsPanel: HTMLElement;
  private readonly groupListEl: HTMLElement;
  private readonly groupsPanelBtn: HTMLButtonElement;
  private readonly groupByColorBtn: HTMLButtonElement;
  private readonly componentLibraryEl: HTMLElement;
  private readonly groupContextLabel: HTMLElement;
  private readonly exitGroupBtn: HTMLButtonElement;
  private readonly componentDialog: HTMLElement;
  private readonly componentNameInput: HTMLInputElement;
  private readonly componentOriginInputs: HTMLInputElement[];
  private readonly componentAxisInputs: HTMLInputElement[][];
  private readonly componentGlueInput: HTMLSelectElement;
  private readonly componentCutsInput: HTMLInputElement;
  private readonly componentErrorEl: HTMLElement;
  private readonly replaceDialog: HTMLElement;
  private readonly replaceDefinitionSelect: HTMLSelectElement;
  private readonly replaceErrorEl: HTMLElement;
  private replaceTargetIds: number[] = [];
  private readonly paintOptionsEl: HTMLElement;
  private readonly paintTextureLabel: HTMLElement;
  private readonly paintRotationInput: HTMLInputElement;
  private readonly paintRotate90Btn: HTMLButtonElement;
  private readonly importImageBtn: HTMLButtonElement;
  private readonly imageFileInput: HTMLInputElement;
  private readonly imageOptionsEl: HTMLElement;
  private readonly imageOrientationInput: HTMLSelectElement;
  private readonly imageWidthField: HTMLElement;
  private readonly imageWidthInput: HTMLInputElement;
  private readonly imageWidthUnitEl: HTMLElement;
  private imagePlaneWidth = DEFAULT_IMAGE_WIDTH;
  private readonly imageOpacityInput: HTMLInputElement;
  private readonly imageOpacityValueEl: HTMLElement;
  private readonly imageCutoutInput: HTMLInputElement;
  private readonly textDialog: HTMLElement;
  private readonly textValueInput: HTMLInputElement;
  private readonly textFontInput: HTMLSelectElement;
  private readonly textFontFileInput: HTMLInputElement;
  private readonly textFontStatusEl: HTMLElement;
  private readonly textHeightInput: HTMLInputElement;
  private readonly textHeightUnitEl: HTMLElement;
  private readonly textStyleInput: HTMLSelectElement;
  private readonly textDepthField: HTMLElement;
  private readonly textDepthInput: HTMLInputElement;
  private readonly textDepthUnitEl: HTMLElement;
  private readonly textErrorEl: HTMLElement;
  private textFontFamily = 'Arial';
  private textFonts: string[] = [...FALLBACK_TEXT_FONTS];
  private loadedTextFonts: string[] = [];
  private textFontListStatus = '';
  private textFontsLoaded = false;
  private textFontsLoading = false;
  private textHeight = 12;
  private textDepth = 2;
  private textReturnTool: string | null = null;
  private readonly newProjectBtn: HTMLButtonElement;
  private readonly openProjectBtn: HTMLButtonElement;
  private recentProjects: string[] = parseRecentProjects(readStored(RECENT_PROJECTS_KEY));
  private readonly openProjectInput: HTMLInputElement;
  private readonly saveProjectBtn: HTMLButtonElement;
  private readonly exportBtn: HTMLButtonElement;
  private readonly exportDialog: HTMLElement;
  private readonly exportNameInput: HTMLInputElement;
  private readonly exportScopeInput: HTMLSelectElement;
  private readonly exportFormatInput: HTMLSelectElement;
  private readonly exportUnitsInput: HTMLSelectElement;
  private readonly exportTextureFormatInput: HTMLSelectElement;
  private readonly exportIncludeHiddenInput: HTMLInputElement;
  private readonly exportErrorEl: HTMLElement;
  private projectName = 'model';
  private currentProjectPath: string | null = null;
  private desktop: DesktopBridge | null = null;
  private unsavedChanges = false;
  private savedSceneState: string | undefined;
  /** Serialized state of the current scene, cleared when the scene changes directly. */
  private sceneState: string | undefined;
  private readonly importSkpBtn: HTMLButtonElement;
  private readonly skpFileInput: HTMLInputElement;
  private readonly importProgressEl: HTMLElement;
  private readonly importProgressTitleEl: HTMLElement;
  private readonly importProgressPercentEl: HTMLElement;
  private readonly importProgressTrackEl: HTMLElement;
  private readonly importProgressFillEl: HTMLElement;
  private readonly importProgressDetailEl: HTMLElement;
  private skpImporting = false;
  private readonly importDialog: HTMLElement;
  private readonly importFilesInput: HTMLInputElement;
  private readonly importSetsEl: HTMLElement;
  private readonly importErrorEl: HTMLElement;
  private readonly editDialog: HTMLElement;
  private readonly editTitleEl: HTMLElement;
  private readonly editNameInput: HTMLInputElement;
  private readonly editWidthInput: HTMLInputElement;
  private readonly editHeightInput: HTMLInputElement;
  private readonly editWidthLabel: HTMLElement;
  private readonly editHeightLabel: HTMLElement;
  private readonly editUnitInput: HTMLSelectElement;
  private readonly editLockInput: HTMLInputElement;
  private readonly editCategoryInput: HTMLInputElement;
  private readonly editCategoryOptions: HTMLDataListElement;
  private readonly editMapsEl: HTMLElement;
  private readonly categoryDialog: HTMLElement;
  private readonly categoryNameInput: HTMLInputElement;
  private readonly categoryErrorEl: HTMLElement;
  private readonly categoryListEl: HTMLElement;
  private customCategories: string[] = loadCustomCategories();
  private activeCategory = ALL_CATEGORY;
  private readonly importDialogState: ImportDialogState = { files: [], set: null };
  private editingTextureId: string | null = null;
  private editTileUnit: TileUnit = 'in';
  private pendingMapFiles = new Map<TextureMapKey, File>();
  private pendingRemovedMaps = new Set<TextureMapKey>();
  private shadeDrag: { before: string } | null = null;
  private paintStroke: { before: string; rotation: number } | null = null;
  private readonly paintStrokeFaces = new Set<number>();
  private groupPickMode = false;
  private flashTimer: number | null = null;

  get model(): Model {
    return this.scene.activeGroup.mesh;
  }

  get inference_anchors(): readonly InferenceAnchor[] {
    return this.inference.anchors;
  }

  get hover_target() {
    return this.inference.hover;
  }

  constructor() {
    this.desktop = getDesktopBridge();
    if (this.desktop) document.body.classList.add('desktop-app');
    this.view = new View(document.getElementById('viewport')!, this.palette);
    this.view.pickOrbitPoint = (x, y) => this.pickOrbitPointAt(x, y);
    this.index = new ModelIndex(this.scene.root.mesh);
    this.snapIndex = this.index;
    this.pickIndex = this.index;
    this.activePickIndex = this.index;
    this.localCamera.up.set(0, 0, 1);

    this.snapDot = document.getElementById('snapDot')!;
    this.snapLabel = document.getElementById('snapLabel')!;
    this.measureTip = document.getElementById('measureTip')!;
    this.modifierBadge = document.getElementById('modifierBadge')!;
    this.selectBox = document.getElementById('selectBox')!;
    this.hintEl = document.getElementById('statusHint')!;
    this.measureBox = document.getElementById('measureBox')!;
    this.measureLabel = document.getElementById('measureLabel')!;
    this.measureInput = document.getElementById('measureInput') as HTMLInputElement;
    this.undoBtn = document.getElementById('undoBtn') as HTMLButtonElement;
    this.redoBtn = document.getElementById('redoBtn') as HTMLButtonElement;
    this.gridSnapBtn = document.getElementById('gridSnapBtn') as HTMLButtonElement;
    this.gridSpacingBtn = document.getElementById('gridSpacingBtn') as HTMLButtonElement;
    this.themeBtn = document.getElementById('themeBtn') as HTMLButtonElement;
    this.settingsBtn = document.getElementById('settingsBtn') as HTMLButtonElement;
    this.settingsDialog = document.getElementById('settingsDialog')!;
    this.settingsUnitsInput = document.getElementById('settingsUnits') as HTMLSelectElement;
    this.settingsGridValueInput = document.getElementById('settingsGridValue') as HTMLInputElement;
    this.settingsGridUnitInput = document.getElementById('settingsGridUnit') as HTMLSelectElement;
    this.settingsTileWidthInput = document.getElementById('settingsTileWidth') as HTMLInputElement;
    this.settingsTileHeightInput = document.getElementById('settingsTileHeight') as HTMLInputElement;
    this.settingsTileUnitInput = document.getElementById('settingsTileUnit') as HTMLSelectElement;
    this.settingsErrorEl = document.getElementById('settingsError')!;
    this.windowUnitLabels = [
      ...document.querySelectorAll<HTMLElement>('#windowPanel .window-unit'),
    ];
    this.scaleFigureBtn = document.getElementById('scaleFigureBtn') as HTMLButtonElement;
    this.placeFigureBtn = document.getElementById('placeFigureBtn') as HTMLButtonElement;
    this.toolbarEl = document.getElementById('toolbar');
    this.statusbarEl = document.getElementById('statusbar');
    this.axisWidget = document.getElementById('axisWidget');
    this.axisButtons = [...document.querySelectorAll<HTMLButtonElement>('#axisWidget button[data-axis]')];
    for (const btn of this.axisButtons) this.axisButtonByAxis.set(btn.dataset.axis ?? '', btn);
    this.axisLines = {
      x: document.querySelector<SVGLineElement>('#axisWidget line[data-axis-line="x"]')!,
      y: document.querySelector<SVGLineElement>('#axisWidget line[data-axis-line="y"]')!,
      z: document.querySelector<SVGLineElement>('#axisWidget line[data-axis-line="z"]')!,
    };
    this.lineOptionsEl = document.getElementById('lineOptions')!;
    this.lineChainInput = document.getElementById('lineChain') as HTMLInputElement;
    this.bevelOptionsEl = document.getElementById('bevelOptions')!;
    this.bevelAngleInput = document.getElementById('bevelAngle') as HTMLInputElement;
    this.bevelRoundInput = document.getElementById('bevelRound') as HTMLInputElement;
    this.bevelSegmentsInput = document.getElementById('bevelSegments') as HTMLInputElement;
    this.bevelSegmentsField = document.getElementById('bevelSegmentsField')!;
    this.circleOptionsEl = document.getElementById('circleOptions')!;
    this.circleSegmentsInput = document.getElementById('circleSegments') as HTMLInputElement;
    this.arcOptionsEl = document.getElementById('arcOptions')!;
    this.arcSegmentsInput = document.getElementById('arcSegments') as HTMLInputElement;
    this.zoomSpeedInput = document.getElementById('zoomSpeed') as HTMLInputElement;
    this.zoomSpeedValue = document.getElementById('zoomSpeedValue')!;
    this.hideOptionsEl = document.getElementById('hideOptions')!;
    this.hideCountEl = document.getElementById('hideCount')!;
    this.unhideAllBtn = document.getElementById('unhideAllBtn') as HTMLButtonElement;
    this.selectOptionsEl = document.getElementById('selectOptions')!;
    this.flipOptionsEl = document.getElementById('flipOptions')!;
    this.flipAllBackBtn = document.getElementById('flipAllBackBtn') as HTMLButtonElement;
    this.orientOutwardBtn = document.getElementById('orientOutwardBtn') as HTMLButtonElement;
    this.shadeFlatBtn = document.getElementById('shadeFlatBtn') as HTMLButtonElement;
    this.shadeSmoothBtn = document.getElementById('shadeSmoothBtn') as HTMLButtonElement;
    this.shadeSmoothnessInput = document.getElementById('shadeSmoothness') as HTMLInputElement;
    this.shadeSmoothnessValue = document.getElementById('shadeSmoothnessValue')!;
    this.fillBtn = document.getElementById('fillBtn') as HTMLButtonElement;
    this.rotateOptionsEl = document.getElementById('rotateOptions')!;
    this.rotateAxisInput = document.getElementById('rotateAxis') as HTMLSelectElement;
    this.arrayOptionsEl = document.getElementById('arrayOptions')!;
    this.arrayCountInput = document.getElementById('arrayCount') as HTMLInputElement;
    this.applyArrayBtn = document.getElementById('applyArrayBtn') as HTMLButtonElement;
    this.windowPanel = document.getElementById('windowPanel')!;
    this.windowTargetEl = document.getElementById('windowTarget')!;
    const windowInputIds: Record<WindowNumericKey, string> = {
      frame_width: 'windowFrameWidth',
      frame_depth: 'windowFrameDepth',
      frame_offset: 'windowFrameOffset',
      sash_width: 'windowSashWidth',
      sash_depth: 'windowSashDepth',
      rows: 'windowRows',
      cols: 'windowCols',
      muntin_width: 'windowMuntinWidth',
      muntin_depth: 'windowMuntinDepth',
      glass_inset_z: 'windowGlassInset',
    };
    this.windowNumericInputs = Object.fromEntries(
      WINDOW_NUMERIC_KEYS.map((key) => [
        key,
        document.getElementById(windowInputIds[key]) as HTMLInputElement,
      ]),
    ) as Record<WindowNumericKey, HTMLInputElement>;
    const windowToggleIds: Record<WindowToggleKey, string> = {
      include_sash: 'windowIncludeSash',
      cut_wall_opening: 'windowCutOpening',
      cut_through_wall: 'windowCutThrough',
    };
    this.windowToggleInputs = Object.fromEntries(
      WINDOW_TOGGLE_KEYS.map((key) => [
        key,
        document.getElementById(windowToggleIds[key]) as HTMLInputElement,
      ]),
    ) as Record<WindowToggleKey, HTMLInputElement>;
    this.contextMenuEl = document.getElementById('contextMenu')!;
    this.contextFlipSubmenuEl = document.getElementById('contextFlipSubmenu')!;
    this.contextIntersectBtn = document.getElementById(
      'contextIntersectBtn',
    ) as HTMLButtonElement;
    this.contextTexturePositionBtn = document.getElementById(
      'contextTexturePositionBtn',
    ) as HTMLButtonElement;
    this.contextTextureRotateBtn = document.getElementById(
      'contextTextureRotateBtn',
    ) as HTMLButtonElement;
    this.contextTextureResetBtn = document.getElementById(
      'contextTextureResetBtn',
    ) as HTMLButtonElement;
    this.scaleOptionsEl = document.getElementById('scaleOptions')!;
    this.pivotInputs = [
      document.getElementById('rotatePivot') as HTMLSelectElement,
      document.getElementById('scalePivot') as HTMLSelectElement,
    ];
    this.pivotPickButtons = [
      document.getElementById('rotatePickPivot') as HTMLButtonElement,
      document.getElementById('scalePickPivot') as HTMLButtonElement,
    ];
    this.scaleAxisInputs = {
      x: document.getElementById('scaleAxisX') as HTMLInputElement,
      y: document.getElementById('scaleAxisY') as HTMLInputElement,
      z: document.getElementById('scaleAxisZ') as HTMLInputElement,
    };
    this.toolButtons = [...document.querySelectorAll<HTMLButtonElement>('#toolButtons button')];
    this.texturePanel = document.getElementById('texturePanel')!;
    this.textureCategoriesEl = document.getElementById('textureCategories')!;
    this.textureList = document.getElementById('textureList')!;
    this.texturePanelBtn = document.getElementById('texturePanelBtn') as HTMLButtonElement;
    this.groupsPanel = document.getElementById('groupsPanel')!;
    this.groupListEl = document.getElementById('groupList')!;
    this.groupsPanelBtn = document.getElementById('groupsPanelBtn') as HTMLButtonElement;
    this.groupByColorBtn = document.getElementById('groupByColorBtn') as HTMLButtonElement;
    this.componentLibraryEl = document.getElementById('componentLibrary')!;
    this.groupContextLabel = document.getElementById('groupContextLabel')!;
    this.exitGroupBtn = document.getElementById('exitGroupBtn') as HTMLButtonElement;
    this.componentDialog = document.getElementById('componentDialog')!;
    this.componentNameInput = document.getElementById('componentName') as HTMLInputElement;
    this.componentOriginInputs = [
      document.getElementById('componentOriginX') as HTMLInputElement,
      document.getElementById('componentOriginY') as HTMLInputElement,
      document.getElementById('componentOriginZ') as HTMLInputElement,
    ];
    this.componentAxisInputs = [
      [
        document.getElementById('componentAxisXX') as HTMLInputElement,
        document.getElementById('componentAxisXY') as HTMLInputElement,
        document.getElementById('componentAxisXZ') as HTMLInputElement,
      ],
      [
        document.getElementById('componentAxisYX') as HTMLInputElement,
        document.getElementById('componentAxisYY') as HTMLInputElement,
        document.getElementById('componentAxisYZ') as HTMLInputElement,
      ],
      [
        document.getElementById('componentAxisZX') as HTMLInputElement,
        document.getElementById('componentAxisZY') as HTMLInputElement,
        document.getElementById('componentAxisZZ') as HTMLInputElement,
      ],
    ];
    this.componentGlueInput = document.getElementById('componentGlue') as HTMLSelectElement;
    this.componentCutsInput = document.getElementById('componentCuts') as HTMLInputElement;
    this.componentErrorEl = document.getElementById('componentError')!;
    this.replaceDialog = document.getElementById('replaceDialog')!;
    this.replaceDefinitionSelect = document.getElementById(
      'replaceDefinitionSelect',
    ) as HTMLSelectElement;
    this.replaceErrorEl = document.getElementById('replaceError')!;
    this.paintOptionsEl = document.getElementById('paintOptions')!;
    this.paintTextureLabel = document.getElementById('paintTextureLabel')!;
    this.paintRotationInput = document.getElementById('paintRotation') as HTMLInputElement;
    this.paintRotate90Btn = document.getElementById('paintRotate90Btn') as HTMLButtonElement;
    this.importImageBtn = document.getElementById('importImageBtn') as HTMLButtonElement;
    this.imageFileInput = document.getElementById('imageFileInput') as HTMLInputElement;
    this.imageOptionsEl = document.getElementById('imageOptions')!;
    this.imageOrientationInput = document.getElementById('imageOrientation') as HTMLSelectElement;
    this.imageWidthField = document.getElementById('imageWidthField')!;
    this.imageWidthInput = document.getElementById('imageWidth') as HTMLInputElement;
    this.imageWidthUnitEl = document.getElementById('imageWidthUnit')!;
    this.imagePlaneWidth = DEFAULT_IMAGE_WIDTH;
    this.imageOpacityInput = document.getElementById('imageOpacity') as HTMLInputElement;
    this.imageOpacityValueEl = document.getElementById('imageOpacityValue')!;
    this.imageCutoutInput = document.getElementById('imageCutout') as HTMLInputElement;
    this.textDialog = document.getElementById('textDialog')!;
    this.textValueInput = document.getElementById('textValue') as HTMLInputElement;
    this.textFontInput = document.getElementById('textFont') as HTMLSelectElement;
    this.textFontFileInput = document.getElementById('textFontFile') as HTMLInputElement;
    this.textFontStatusEl = document.getElementById('textFontStatus')!;
    this.textHeightInput = document.getElementById('textHeight') as HTMLInputElement;
    this.textHeightUnitEl = document.getElementById('textHeightUnit')!;
    this.textStyleInput = document.getElementById('textStyle') as HTMLSelectElement;
    this.textDepthField = document.getElementById('textDepthField')!;
    this.textDepthInput = document.getElementById('textDepth') as HTMLInputElement;
    this.textDepthUnitEl = document.getElementById('textDepthUnit')!;
    this.textErrorEl = document.getElementById('textError')!;
    this.newProjectBtn = document.getElementById('newProjectBtn') as HTMLButtonElement;
    this.openProjectBtn = document.getElementById('openProjectBtn') as HTMLButtonElement;
    this.openProjectInput = document.getElementById('openProjectInput') as HTMLInputElement;
    this.saveProjectBtn = document.getElementById('saveProjectBtn') as HTMLButtonElement;
    this.exportBtn = document.getElementById('exportBtn') as HTMLButtonElement;
    this.exportDialog = document.getElementById('exportDialog')!;
    this.exportNameInput = document.getElementById('exportName') as HTMLInputElement;
    this.exportScopeInput = document.getElementById('exportScope') as HTMLSelectElement;
    this.exportFormatInput = document.getElementById('exportFormat') as HTMLSelectElement;
    this.exportUnitsInput = document.getElementById('exportUnits') as HTMLSelectElement;
    this.exportTextureFormatInput = document.getElementById(
      'exportTextureFormat',
    ) as HTMLSelectElement;
    this.exportIncludeHiddenInput = document.getElementById('exportIncludeHidden') as HTMLInputElement;
    this.exportErrorEl = document.getElementById('exportError')!;
    this.importSkpBtn = document.getElementById('importSkpBtn') as HTMLButtonElement;
    this.skpFileInput = document.getElementById('skpFileInput') as HTMLInputElement;
    this.importProgressEl = document.getElementById('importProgress')!;
    this.importProgressTitleEl = document.getElementById('importProgressTitle')!;
    this.importProgressPercentEl = document.getElementById('importProgressPercent')!;
    this.importProgressTrackEl = document.getElementById('importProgressTrack')!;
    this.importProgressFillEl = document.getElementById('importProgressFill')!;
    this.importProgressDetailEl = document.getElementById('importProgressDetail')!;
    this.importDialog = document.getElementById('importDialog')!;
    this.importFilesInput = document.getElementById('textureImportFiles') as HTMLInputElement;
    this.importSetsEl = document.getElementById('importSets')!;
    this.importErrorEl = document.getElementById('importError')!;
    this.editDialog = document.getElementById('textureEditDialog')!;
    this.editTitleEl = document.getElementById('textureEditTitle')!;
    this.editNameInput = document.getElementById('textureEditName') as HTMLInputElement;
    this.editWidthInput = document.getElementById('textureEditWidth') as HTMLInputElement;
    this.editHeightInput = document.getElementById('textureEditHeight') as HTMLInputElement;
    this.editWidthLabel = document.getElementById('textureEditWidthLabel')!;
    this.editHeightLabel = document.getElementById('textureEditHeightLabel')!;
    this.editUnitInput = document.getElementById('textureEditUnit') as HTMLSelectElement;
    this.editLockInput = document.getElementById('textureEditLock') as HTMLInputElement;
    this.editCategoryInput = document.getElementById('textureEditCategory') as HTMLInputElement;
    this.editCategoryOptions = document.getElementById('textureCategoryOptions') as HTMLDataListElement;
    this.editMapsEl = document.getElementById('textureEditMaps')!;
    this.categoryDialog = document.getElementById('categoryDialog')!;
    this.categoryNameInput = document.getElementById('categoryName') as HTMLInputElement;
    this.categoryErrorEl = document.getElementById('categoryError')!;
    this.categoryListEl = document.getElementById('categoryList')!;

    this.lineChainInput.checked = this.lineChain;
    this.bevelAngleInput.value = String(this.bevelAngle);
    this.paintRotationInput.value = String(this.paintRotation);
    this.bevelRoundInput.checked = this.bevelRound;
    this.bevelSegmentsInput.value = String(this.bevelSegments);
    this.circleSegmentsInput.value = String(this.circleSegments);
    this.arcSegmentsInput.value = String(this.arcSegments);
    this.setZoomSpeed(loadZoomSpeed(), false);
    this.rotateAxisInput.value = this.rotateAxis;
    for (const axis of ['x', 'y', 'z'] as const) this.scaleAxisInputs[axis].checked = this.scaleAxes[axis];

    this.tools = {
      select: new SelectTool(),
      line: new LineTool(),
      box: new BoxTool(),
      circle: new CircleTool(),
      arc: new ArcTool(),
      offset: new OffsetTool(),
      eraser: new EraserTool(),
      hide: new HideTool(),
      flip: new FlipTool(),
      follow: new FollowTool(),
      pushpull: new PushPullTool(),
      bevel: new BevelTool(),
      move: new MoveTool(),
      array: new ArrayTool(),
      rotate: new RotateTool(),
      scale: new ScaleTool(),
      paint: new PaintTool(),
      image: new ImageTool(),
      text: new TextTool(),
      texture: new TextureTool(),
      paste: new PasteTool(),
      scaleFigure: new ScaleFigureTool(),
      tape: new TapeMeasureTool(),
      window: new WindowTool(),
    };
    this.activeTool = this.tools.select;

    // Pointer input on the 3D view.
    const canvas = this.view.canvas;
    canvas.addEventListener('pointermove', (e) => {
      this.mouse.x = e.clientX;
      this.mouse.y = e.clientY;
      this.updateModifierBadgePosition();
      this.updateRay();
      if (this.pickingPivot) {
        this.showSnap(this.snap());
        return;
      }
      if (this.groupPickMode) {
        const hit = raycastFaces(this.index, this.ray);
        this.view.setHoverFace(this.index, hit ? hit.faceId : null);
        return;
      }
      if (this.inferenceToolActive() && !this.activeTool.isDragging?.()) {
        this.observeInferenceHover(this.inferBaseSnap(this.mouse.x, this.mouse.y));
      }
      this.activeTool.onMove(this, e);
    });
    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      this.mouse.x = e.clientX;
      this.mouse.y = e.clientY;
      this.updateModifierBadgePosition();
      this.updateRay();
      if (this.groupPickMode) {
        const hit = raycastFaces(this.index, this.ray);
        if (hit) this.createGroupByMaterial(hit.faceId);
        else this.flash('Click a face to group by its color or texture.');
        return;
      }
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // Pointer capture is optional.
      }
      if (this.pickingPivot) {
        const snap = this.snap();
        if (!snap) {
          this.flash('Click a point in the view to set the pivot.');
          return;
        }
        this.setPivotPoint(snap.point);
        return;
      }
      if (this.scene.activeContextPath.length > 1) {
        const hit = this.pickSceneAt(e.clientX, e.clientY);
        if (hit.kind === 'outside' || (hit.kind === 'none' && this.isOutsideActiveGroupAt(e.clientX, e.clientY))) {
          // Let Select start a drag box outside the group; a plain click still exits on release.
          if (this.activeTool.id !== 'select') {
            this.activeTool.onCancel?.(this);
            this.exitActiveContext();
            return;
          }
        }
      }
      if (this.scene.activeGroup.isLocked) {
        this.flash('This group is locked. Unlock it in the Groups panel.');
        return;
      }
      this.activeTool.onPointerDown(this, e);
    });
    canvas.addEventListener('pointerup', (e) => {
      if (e.button !== 0) return;
      this.mouse.x = e.clientX;
      this.mouse.y = e.clientY;
      this.updateRay();
      try {
        if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      } catch {
        // Pointer capture is optional.
      }
      if (!this.pickingPivot) this.activeTool.onPointerUp?.(this, e);
    });
    canvas.addEventListener('pointercancel', () => {
      this.clearInference();
      if (this.pickingPivot) this.cancelPivotPick();
      else this.activeTool.onCancel?.(this);
    });
    canvas.addEventListener('pointerleave', () => {
      this.inference.observe(null, performance.now());
      this.cancelInferenceTimer();
      this.hideSnap();
      this.hideTip();
      this.view.setPreviewPolygon(null);
    });
    canvas.addEventListener('dblclick', (e) => this.onDoubleClick(e));
    canvas.addEventListener('contextmenu', (e) => this.onContextMenu(e));
    this.bindContextMenuItems();
    document.addEventListener(
      'pointerdown',
      (e) => {
        if (
          this.contextMenuEl &&
          !this.contextMenuEl.classList.contains('hidden') &&
          !this.contextMenuEl.contains(e.target as Node)
        ) {
          this.hideContextMenu();
        }
      },
      true,
    );

    // Toolbar.
    for (const btn of this.toolButtons) {
      btn.addEventListener('click', () => {
        if (btn.dataset.tool === 'text') this.openTextDialog();
        else if (btn.dataset.tool === 'image') this.selectImageTool();
        else this.setTool(btn.dataset.tool!);
        btn.blur();
      });
    }
    this.texturePanelBtn.addEventListener('click', () => {
      this.setTexturePanelOpen(this.texturePanel.classList.contains('hidden'));
      this.texturePanelBtn.blur();
    });
    document.getElementById('texturePanelClose')!.addEventListener('click', () => this.setTexturePanelOpen(false));
    this.groupsPanelBtn.addEventListener('click', () => {
      this.setGroupsPanelOpen(this.groupsPanel.classList.contains('hidden'));
      this.groupsPanelBtn.blur();
    });
    document.getElementById('groupsPanelClose')!.addEventListener('click', () => this.setGroupsPanelOpen(false));
    document.getElementById('newGroupBtn')!.addEventListener('click', () => this.createGroupFromSelection());
    document.getElementById('newComponentBtn')!.addEventListener('click', () => this.openComponentDialog());
    this.bindGroupActionButtons();
    document.getElementById('componentDialogClose')!.addEventListener('click', () => this.closeComponentDialog());
    document.getElementById('componentCancel')!.addEventListener('click', () => this.closeComponentDialog());
    document.getElementById('componentConfirm')!.addEventListener('click', () => this.saveComponentDialog());
    this.exitGroupBtn.addEventListener('click', () => {
      this.exitActiveContext();
      this.exitGroupBtn.blur();
    });
    this.groupByColorBtn.addEventListener('click', () => {
      if (this.groupPickMode) this.cancelGroupByMaterialPick();
      else this.startGroupByMaterialPick();
      this.groupByColorBtn.blur();
    });
    document.getElementById('addTextureBtn')!.addEventListener('click', () => this.openImportDialog());
    document.getElementById('newCategoryBtn')!.addEventListener('click', () => this.openCategoryDialog());
    document.getElementById('categoryClose')!.addEventListener('click', () => this.closeCategoryDialog());
    document.getElementById('categoryCancel')!.addEventListener('click', () => this.closeCategoryDialog());
    document.getElementById('categoryCreate')!.addEventListener('click', () => this.saveCategoryDialog());
    this.categoryNameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        this.saveCategoryDialog();
      }
    });
    const paintPaletteBtn = document.getElementById('paintPaletteBtn') as HTMLButtonElement;
    paintPaletteBtn.addEventListener('click', () => {
      this.setTexturePanelOpen(true);
      paintPaletteBtn.blur();
    });
    this.paintRotationInput.addEventListener('input', () => {
      const raw = this.paintRotationInput.value.trim();
      if (raw === '') return;
      const value = Number(raw);
      if (Number.isFinite(value)) this.setPaintRotation(value, false);
    });
    this.paintRotationInput.addEventListener('change', () => {
      const raw = this.paintRotationInput.value.trim();
      const value = Number(raw);
      if (raw !== '' && Number.isFinite(value)) {
        this.setPaintRotation(value, true);
      } else {
        this.paintRotationInput.value = String(Number(this.paintRotation.toFixed(4)));
      }
    });
    this.paintRotate90Btn.addEventListener('click', () => {
      const wrapped = (((this.paintRotation + 90) % 360) + 360) % 360;
      this.setPaintRotation(wrapped, true);
      this.paintRotate90Btn.blur();
    });
    document.getElementById('importClose')!.addEventListener('click', () => this.closeImportDialog());
    document.getElementById('importCancel')!.addEventListener('click', () => this.closeImportDialog());
    document.getElementById('importConfirm')!.addEventListener('click', () => this.confirmImportDialog());
    this.importFilesInput.addEventListener('change', () => this.previewImportFiles());
    this.newProjectBtn.addEventListener('click', () => {
      this.newProject();
      this.newProjectBtn.blur();
    });
    this.openProjectBtn.addEventListener('click', () => {
      if (this.desktop) {
        void this.openProjectFromDesktop();
      } else {
        this.openProjectInput.value = '';
        this.openProjectInput.click();
      }
      this.openProjectBtn.blur();
    });
    this.openProjectInput.addEventListener('change', () => {
      const file = this.openProjectInput.files?.[0];
      this.openProjectInput.value = '';
      if (file) void this.openProjectFile(file);
    });
    this.saveProjectBtn.addEventListener('click', () => {
      void this.saveProjectFile();
      this.saveProjectBtn.blur();
    });
    this.exportBtn.addEventListener('click', () => {
      this.openExportDialog();
      this.exportBtn.blur();
    });
    document.getElementById('exportClose')!.addEventListener('click', () => this.closeExportDialog());
    document.getElementById('exportCancel')!.addEventListener('click', () => this.closeExportDialog());
    document.getElementById('exportConfirm')!.addEventListener('click', () => {
      void this.confirmExportDialog();
    });
    this.importSkpBtn.addEventListener('click', () => {
      void this.openSkpPicker();
      this.importSkpBtn.blur();
    });
    this.skpFileInput.addEventListener('change', () => {
      const file = this.skpFileInput.files?.[0];
      this.skpFileInput.value = '';
      if (file) void this.importSkpFile(file);
    });
    this.importImageBtn.addEventListener('click', () => {
      void this.openImagePicker();
      this.importImageBtn.blur();
    });
    this.imageFileInput.addEventListener('change', () => {
      const file = this.imageFileInput.files?.[0];
      this.imageFileInput.value = '';
      if (file) void this.startImageImport(file);
    });
    this.imageOrientationInput.addEventListener('change', () => this.updateImagePreview());
    this.imageWidthInput.addEventListener('input', () => {
      const value = this.imageWidthInput.valueAsNumber;
      if (Number.isFinite(value)) {
        const unit: LengthUnit = this.unitSystem === 'metric' ? 'cm' : 'in';
        this.imagePlaneWidth = clampImageWidth(fromDisplayLength(value, unit), this.imagePlaneWidth);
      }
      this.updateImagePreview();
    });
    this.imageOpacityInput.addEventListener('input', () => this.updateImageOpacityLabel());
    document.getElementById('textClose')!.addEventListener('click', () => this.closeTextDialog());
    document.getElementById('textCancel')!.addEventListener('click', () => this.closeTextDialog());
    document.getElementById('textConfirm')!.addEventListener('click', () => this.confirmTextDialog());
    this.textDialog.addEventListener('keydown', (e) => {
      const target = e.target as HTMLInputElement | null;
      if (e.key === 'Enter' && target?.tagName === 'INPUT' && target.type !== 'file') {
        e.preventDefault();
        e.stopPropagation();
        this.confirmTextDialog();
      }
    });
    this.textFontInput.addEventListener('change', () => {
      this.textFontFamily = this.textFontInput.value || 'Arial';
    });
    document.getElementById('textLoadFontBtn')!.addEventListener('click', () => {
      this.textFontFileInput.value = '';
      this.textFontFileInput.click();
    });
    this.textFontFileInput.addEventListener('change', () => {
      const file = this.textFontFileInput.files?.[0];
      this.textFontFileInput.value = '';
      if (file) void this.loadTextFontFile(file);
    });
    this.textStyleInput.addEventListener('change', () => {
      this.textDepthField.classList.toggle('hidden', this.textStyleInput.value !== '3d');
    });
    document.getElementById('textureEditClose')!.addEventListener('click', () => this.closeTextureEdit());
    document.getElementById('textureEditCancel')!.addEventListener('click', () => this.closeTextureEdit());
    document.getElementById('textureEditSave')!.addEventListener('click', () => this.saveTextureEdit());
    this.editWidthInput.addEventListener('input', () => {
      if (this.editLockInput.checked) this.editHeightInput.value = this.editWidthInput.value;
    });
    this.editHeightInput.addEventListener('input', () => {
      if (this.editLockInput.checked) this.editWidthInput.value = this.editHeightInput.value;
    });
    this.editLockInput.addEventListener('change', () => {
      if (this.editLockInput.checked) this.editHeightInput.value = this.editWidthInput.value;
    });
    this.editUnitInput.addEventListener('change', () => {
      const unit = tileUnitsForSystem(this.unitSystem).find((item) => item === this.editUnitInput.value);
      if (unit) this.changeEditTileUnit(unit);
    });
    this.undoBtn.addEventListener('click', () => {
      this.undo();
      this.undoBtn.blur();
    });
    this.redoBtn.addEventListener('click', () => {
      this.redo();
      this.redoBtn.blur();
    });
    this.gridSnapBtn.addEventListener('click', () => {
      this.setGridSnap(!this.gridSnap);
      this.gridSnapBtn.blur();
    });
    this.gridSpacingBtn.addEventListener('click', () => {
      this.openSettingsDialog();
      this.gridSpacingBtn.blur();
    });
    this.settingsBtn.addEventListener('click', () => {
      this.openSettingsDialog();
      this.settingsBtn.blur();
    });
    document.getElementById('settingsClose')!.addEventListener('click', () => this.closeSettingsDialog());
    document.getElementById('settingsCancel')!.addEventListener('click', () => this.closeSettingsDialog());
    document.getElementById('settingsApply')!.addEventListener('click', () => this.applySettingsDialog());
    this.settingsUnitsInput.addEventListener('change', () => this.onSettingsSystemChange());
    this.settingsGridUnitInput.addEventListener('change', () => this.onSettingsGridUnitChange());
    this.settingsTileUnitInput.addEventListener('change', () => this.onSettingsTileUnitChange());
    const syncZoomSpeed = () => {
      const percent = this.zoomSpeedInput.valueAsNumber;
      if (!Number.isFinite(percent)) return;
      this.setZoomSpeed(percent / 100, true);
    };
    this.zoomSpeedInput.addEventListener('input', syncZoomSpeed);
    this.zoomSpeedInput.addEventListener('change', () => {
      syncZoomSpeed();
      this.zoomSpeedInput.blur();
    });
    this.themeBtn.addEventListener('click', () => {
      this.setTheme(this.theme === 'light' ? 'dark' : 'light');
      this.themeBtn.blur();
    });
    this.scaleFigureBtn.addEventListener('click', () => {
      this.toggleScaleFigure();
      this.scaleFigureBtn.blur();
    });
    this.placeFigureBtn.addEventListener('click', () => {
      this.toggleScaleFigurePlacement();
      this.placeFigureBtn.blur();
    });
    for (const btn of this.axisButtons) {
      btn.addEventListener('click', () => {
        this.setCameraAxis(btn.dataset.axis ?? '');
        btn.blur();
      });
    }
    this.view.controls.addEventListener('change', () => {
      this.syncLocalCamera();
      this.updateAxisWidget();
    });
    this.lineChainInput.addEventListener('change', () => {
      this.lineChain = this.lineChainInput.checked;
      writeStored(LINE_CHAIN_KEY, String(this.lineChain));
      this.lineChainInput.blur();
    });
    const syncBevel = () => {
      const angle = this.bevelAngleInput.valueAsNumber;
      if (Number.isFinite(angle)) this.bevelAngle = Math.max(1, Math.min(179, angle));
      const segments = this.bevelSegmentsInput.valueAsNumber;
      if (Number.isFinite(segments)) this.bevelSegments = Math.max(2, Math.min(32, Math.round(segments)));
      this.bevelRound = this.bevelRoundInput.checked;
      writeStored(BEVEL_ANGLE_KEY, String(this.bevelAngle));
      writeStored(BEVEL_ROUND_KEY, String(this.bevelRound));
      writeStored(BEVEL_SEGMENTS_KEY, String(this.bevelSegments));
      this.updateToolOptionsUI();
      if (this.activeTool.id === 'bevel') this.activeTool.onMove?.(this);
    };
    this.bevelAngleInput.addEventListener('input', syncBevel);
    this.bevelSegmentsInput.addEventListener('input', syncBevel);
    this.bevelRoundInput.addEventListener('change', syncBevel);
    this.bindSegmentsInput(
      this.circleSegmentsInput,
      CIRCLE_SEGMENTS_KEY,
      clampCircleSegments,
      'circle',
    );
    this.bindSegmentsInput(this.arcSegmentsInput, ARC_SEGMENTS_KEY, clampArcSegments, 'arc');
    this.unhideAllBtn.addEventListener('click', () => {
      this.unhideAll();
      this.unhideAllBtn.blur();
    });
    this.flipAllBackBtn.addEventListener('click', () => {
      this.flipAllBackFaces();
      this.flipAllBackBtn.blur();
    });
    this.orientOutwardBtn.addEventListener('click', () => {
      this.orientOutward();
      this.orientOutwardBtn.blur();
    });
    this.shadeFlatBtn.addEventListener('click', () => {
      this.setFaceShading(false);
      this.shadeFlatBtn.blur();
    });
    this.shadeSmoothBtn.addEventListener('click', () => {
      this.setFaceShading(true);
      this.shadeSmoothBtn.blur();
    });
    this.fillBtn.addEventListener('click', () => {
      this.fillSelection();
      this.fillBtn.blur();
    });
    this.shadeSmoothnessInput.addEventListener('input', () => {
      const value = this.shadeSmoothnessInput.valueAsNumber;
      if (Number.isFinite(value)) this.previewFaceSmoothness(clampSmoothness(value / 100));
    });
    this.shadeSmoothnessInput.addEventListener('change', () => this.finishFaceSmoothness());
    this.shadeSmoothnessInput.addEventListener('blur', () => this.finishFaceSmoothness());
    this.rotateAxisInput.addEventListener('change', () => {
      const value = this.rotateAxisInput.value;
      this.rotateAxis = value === 'x' || value === 'y' || value === 'z' ? value : 'auto';
      writeStored(ROTATE_AXIS_KEY, this.rotateAxis);
      if (this.activeTool.id === 'rotate') this.activeTool.onCancel?.(this);
    });
    const onPivotSelect = (e: Event) => {
      const value = (e.target as HTMLSelectElement).value;
      if (value === 'selection' || value === 'origin' || value === 'point') this.setPivotMode(value);
    };
    for (const input of this.pivotInputs) input.addEventListener('change', onPivotSelect);
    for (const btn of this.pivotPickButtons) {
      btn.addEventListener('click', () => {
        this.togglePivotPick();
        btn.blur();
      });
    }
    const syncScaleAxes = () => {
      this.scaleAxes = {
        x: this.scaleAxisInputs.x.checked,
        y: this.scaleAxisInputs.y.checked,
        z: this.scaleAxisInputs.z.checked,
      };
      writeStored(SCALE_AXES_KEY, JSON.stringify(this.scaleAxes));
      if (this.activeTool.id === 'scale') this.activeTool.onCancel?.(this);
    };
    for (const input of Object.values(this.scaleAxisInputs)) {
      input.addEventListener('change', syncScaleAxes);
    }
    this.arrayCountInput.addEventListener('change', () => {
      const value = this.arrayCountInput.valueAsNumber;
      if (Number.isFinite(value)) {
        (this.tools.array as ArrayTool).setCount(this, value);
      }
      this.updateToolOptionsUI();
    });
    this.applyArrayBtn.addEventListener('click', () => {
      this.applyArray();
      this.applyArrayBtn.blur();
    });
    for (const input of [
      ...Object.values(this.windowNumericInputs),
      ...Object.values(this.windowToggleInputs),
    ]) {
      input.addEventListener('input', () => this.updateWindowParamsFromPanel(false));
      input.addEventListener('change', () => this.updateWindowParamsFromPanel(true));
    }
    document.getElementById('windowConfirm')!.addEventListener('click', () =>
      this.confirmWindowPreview(),
    );
    document.getElementById('windowCancel')!.addEventListener('click', () =>
      this.cancelWindowPreview(),
    );
    document.getElementById('windowPanelClose')!.addEventListener('click', () =>
      this.cancelWindowPreview(),
    );

    // Measurement box.
    this.measureInput.addEventListener('keydown', (e) => {
      if (e.key === 'Control' || e.key === 'Alt' || e.key === 'Meta') {
        // Modifier keys still reach the tool while the measurement box is focused.
        this.activeTool.onKeyDown?.(this, e);
        return;
      }
      e.stopPropagation();
      if (e.key === 'Enter') {
        e.preventDefault();
        this.submitMeasurement();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        this.activeTool.onInput?.(this, '');
        this.measureInput.value = '';
        this.measureInput.blur();
      }
    });
    this.measureInput.addEventListener('input', () => {
      this.activeTool.onInput?.(this, this.measureInput.value);
    });
    this.measureInput.addEventListener('blur', () => {
      this.activeTool.onInput?.(this, '');
    });

    window.addEventListener('keydown', (e) => this.onKeyDown(e));
    if (this.desktop) {
      this.desktop.onMenuAction?.((action, filePath) =>
        this.handleDesktopMenuAction(action, filePath),
      );
      this.desktop.onSaveBeforeClose(() => this.saveProjectFile());
    } else {
      window.addEventListener('beforeunload', (event) => this.handleBeforeUnload(event));
    }
    window.addEventListener(
      'wheel',
      (e) => {
        if (this.activeTool.onWheel?.(this, e)) {
          e.preventDefault();
          e.stopImmediatePropagation();
          e.stopPropagation();
        }
      },
      { passive: false, capture: true },
    );
    window.addEventListener('keyup', (e) => {
      if (this.openModalDialog() || this.isTextEntryTarget(e.target)) return;
      this.activeTool.onKeyUp?.(this, e);
    });
    window.addEventListener('blur', () => {
      this.finishFaceSmoothness();
      this.hideContextMenu();
      this.clearInference();
      this.activeTool.onBlur?.(this);
    });
    window.addEventListener('resize', () => {
      this.view.resize();
      this.updateAxisWidget();
      this.syncOverlayLayout();
      this.rebuild();
    });

    this.rebuild();
    this.setTool('select');
    this.setGridSnap(this.gridSnap);
    this.setGridSpacing(this.gridSpacing);
    this.setTheme(this.theme);
    this.refreshUnitDependentUI();
    this.setScaleFigureVisible(false);
    this.addBuiltinColors();
    this.markProjectClean();
    this.updateHistoryButtons();
    this.updateAxisWidget();
    this.updateTexturePaletteUI();
    this.updateGroupsUI();
    this.syncOverlayLayout();
    if (typeof ResizeObserver !== 'undefined' && this.toolbarEl && this.axisWidget) {
      this.overlayObserver = new ResizeObserver(() => this.syncOverlayLayout());
      this.overlayObserver.observe(this.toolbarEl);
      this.overlayObserver.observe(this.axisWidget);
      this.overlayObserver.observe(this.texturePanel);
      if (this.statusbarEl) this.overlayObserver.observe(this.statusbarEl);
    }
    void this.loadSavedTextures();
  }

  get vp(): Viewport {
    const r = this.view.canvas.getBoundingClientRect();
    return {
      camera: this.localCamera,
      left: r.left,
      top: r.top,
      width: r.width,
      height: r.height,
    };
  }

  private updateRay(): void {
    rayFromClient(this.mouse.x, this.mouse.y, this.localCamera, this.vp, this.ray);
  }

  /** Turn grid snapping on or off. */
  setGridSnap(on: boolean): void {
    this.gridSnap = on;
    this.gridSnapBtn.classList.toggle('active', on);
    this.gridSnapBtn.setAttribute('aria-pressed', String(on));
    writeStored(GRID_SNAP_KEY, String(on));
  }

  /** Grid spacing in model inches. */
  get gridStep(): number {
    return this.gridSpacing;
  }

  /** Set the distance between grid lines and Snap Grid steps. */
  setGridSpacing(inches: number): void {
    const value = clampGridSpacing(inches);
    this.gridSpacing = value;
    this.view.setGridSpacing?.(value);
    this.updateGridSpacingLabel();
    writeStored(GRID_SPACING_KEY, String(value));
  }

  /** Switch display and input units without changing the model geometry. */
  setUnitSystem(system: UnitSystem): void {
    this.unitSystem = system;
    writeStored(UNIT_SYSTEM_KEY, system);
    this.refreshUnitDependentUI();
  }

  /** Set the starting tile width and height in inches for new textures. */
  setDefaultTileSize(width: number, height: number): void {
    this.defaultTileWidth = clampTileSize(width, this.defaultTileWidth);
    this.defaultTileHeight = clampTileSize(height, this.defaultTileHeight);
    writeStored(DEFAULT_TILE_WIDTH_KEY, String(this.defaultTileWidth));
    writeStored(DEFAULT_TILE_HEIGHT_KEY, String(this.defaultTileHeight));
  }

  private updateGridSpacingLabel(): void {
    if (!this.gridSpacingBtn) return;
    this.gridSpacingBtn.textContent = formatGridSpacingShort(this.gridSpacing, this.unitSystem);
    this.gridSpacingBtn.title = `Grid spacing: ${formatGridSpacingShort(this.gridSpacing, this.unitSystem)}. Click to change in Settings.`;
  }

  private refreshUnitDependentUI(): void {
    this.updateGridSpacingLabel();
    this.updateImageWidthUI();
    this.updateWindowUnits();
    this.updateMeasurePlaceholder();
    this.updateTexturePaletteUI();
  }

  private updateMeasurePlaceholder(): void {
    const tool = this.activeTool;
    if (!tool?.measurementLabel || !this.measureInput) return;
    this.measureInput.placeholder =
      this.unitSystem === 'metric' && tool.metricPlaceholder
        ? tool.metricPlaceholder
        : tool.placeholder ?? '';
  }

  private updateImageWidthUI(): void {
    if (!this.imageWidthInput) return;
    const unit: LengthUnit = this.unitSystem === 'metric' ? 'cm' : 'in';
    if (this.imageWidthUnitEl) this.imageWidthUnitEl.textContent = lengthUnitSuffix(unit);
    this.imageWidthInput.value = formatDisplayLength(this.imagePlaneWidth, unit, 4);
    this.imageWidthInput.min = formatDisplayLength(1, unit, 4);
    this.imageWidthInput.max = String(Math.round(fromDisplayLength(10000, unit)));
    this.imageWidthInput.step = 'any';
    const unitName = unit === 'cm' ? 'centimeters' : 'inches';
    if (this.imageWidthField) {
      this.imageWidthField.title = `Image plane width in ${unitName}; height follows the image aspect ratio`;
    }
    this.imageWidthInput.setAttribute('aria-label', `Image plane width in ${unitName}`);
  }

  private updateWindowUnits(): void {
    const unit: LengthUnit = this.unitSystem === 'metric' ? 'cm' : 'in';
    for (const label of this.windowUnitLabels) label.textContent = lengthUnitSuffix(unit);
    if (this.activeTool?.id === 'window') {
      const tool = this.tools.window as WindowTool;
      if (tool?.currentParams) this.syncWindowPanelValues(tool.currentParams);
    }
  }

  private windowLengthUnit(): LengthUnit {
    return this.unitSystem === 'metric' ? 'cm' : 'in';
  }

  private openSettingsDialog(): void {
    if (!this.settingsDialog) return;
    this.settingsErrorEl.textContent = '';
    const system = this.unitSystem;
    this.settingsUnitsInput.value = system;
    this.settingsGridUnit = defaultGridUnit(this.gridSpacing, system);
    this.settingsTileUnit = defaultTileUnitForSystem(system);
    populateUnitSelect(
      this.settingsGridUnitInput,
      gridUnitsForSystem(system),
      lengthUnitLabel,
      this.settingsGridUnit,
    );
    this.settingsGridUnit = this.settingsGridUnitInput.value as LengthUnit;
    populateUnitSelect(
      this.settingsTileUnitInput,
      tileUnitsForSystem(system),
      tileUnitLabel,
      this.settingsTileUnit,
    );
    this.settingsTileUnit = this.settingsTileUnitInput.value as TileUnit;
    this.syncSettingsInputs(this.gridSpacing, this.defaultTileWidth, this.defaultTileHeight);
    this.settingsDialog.classList.remove('hidden');
    this.settingsGridValueInput.focus?.();
    this.settingsGridValueInput.select?.();
  }

  private closeSettingsDialog(): void {
    this.settingsDialog?.classList.add('hidden');
    if (this.settingsErrorEl) this.settingsErrorEl.textContent = '';
  }

  private currentSettingsSystem(): UnitSystem {
    return this.settingsUnitsInput.value === 'metric' ? 'metric' : 'imperial';
  }

  private syncSettingsInputs(gridInches: number, tileWidth: number, tileHeight: number): void {
    applyGridUnitInput(this.settingsGridValueInput, this.settingsGridUnit);
    this.settingsGridValueInput.value = formatDisplayLength(gridInches, this.settingsGridUnit, 4);
    applyTileUnitInput(this.settingsTileWidthInput, this.settingsTileUnit);
    applyTileUnitInput(this.settingsTileHeightInput, this.settingsTileUnit);
    this.settingsTileWidthInput.value = formatTileSize(tileWidth, this.settingsTileUnit);
    this.settingsTileHeightInput.value = formatTileSize(tileHeight, this.settingsTileUnit);
  }

  private readSettingsGridInches(): number {
    const value = this.settingsGridValueInput.valueAsNumber;
    return Number.isFinite(value) ? fromDisplayLength(value, this.settingsGridUnit) : Number.NaN;
  }

  private readSettingsTileInches(input: HTMLInputElement): number {
    const value = input.valueAsNumber;
    return Number.isFinite(value) ? fromDisplayLength(value, this.settingsTileUnit) : Number.NaN;
  }

  private onSettingsSystemChange(): void {
    const next = this.currentSettingsSystem();
    const gridInches = this.readSettingsGridInches();
    const tileWidth = this.readSettingsTileInches(this.settingsTileWidthInput);
    const tileHeight = this.readSettingsTileInches(this.settingsTileHeightInput);
    const safeGrid = Number.isFinite(gridInches) && gridInches > 0 ? gridInches : this.gridSpacing;
    const safeWidth = Number.isFinite(tileWidth) && tileWidth > 0 ? tileWidth : this.defaultTileWidth;
    const safeHeight = Number.isFinite(tileHeight) && tileHeight > 0 ? tileHeight : this.defaultTileHeight;
    this.settingsGridUnit = defaultGridUnit(safeGrid, next);
    this.settingsTileUnit = defaultTileUnitForSystem(next);
    populateUnitSelect(
      this.settingsGridUnitInput,
      gridUnitsForSystem(next),
      lengthUnitLabel,
      this.settingsGridUnit,
    );
    this.settingsGridUnit = this.settingsGridUnitInput.value as LengthUnit;
    populateUnitSelect(
      this.settingsTileUnitInput,
      tileUnitsForSystem(next),
      tileUnitLabel,
      this.settingsTileUnit,
    );
    this.settingsTileUnit = this.settingsTileUnitInput.value as TileUnit;
    this.syncSettingsInputs(safeGrid, safeWidth, safeHeight);
    this.settingsErrorEl.textContent = '';
  }

  private onSettingsGridUnitChange(): void {
    const unit = gridUnitsForSystem(this.currentSettingsSystem()).find(
      (item) => item === this.settingsGridUnitInput.value,
    );
    if (!unit) return;
    const gridInches = this.readSettingsGridInches();
    this.settingsGridUnit = unit;
    applyGridUnitInput(this.settingsGridValueInput, unit);
    if (Number.isFinite(gridInches) && gridInches > 0) {
      this.settingsGridValueInput.value = formatDisplayLength(gridInches, unit, 4);
    }
  }

  private onSettingsTileUnitChange(): void {
    const unit = tileUnitsForSystem(this.currentSettingsSystem()).find(
      (item) => item === this.settingsTileUnitInput.value,
    );
    if (!unit) return;
    const width = this.readSettingsTileInches(this.settingsTileWidthInput);
    const height = this.readSettingsTileInches(this.settingsTileHeightInput);
    this.settingsTileUnit = unit;
    applyTileUnitInput(this.settingsTileWidthInput, unit);
    applyTileUnitInput(this.settingsTileHeightInput, unit);
    if (Number.isFinite(width) && width > 0) {
      this.settingsTileWidthInput.value = formatTileSize(width, unit);
    }
    if (Number.isFinite(height) && height > 0) {
      this.settingsTileHeightInput.value = formatTileSize(height, unit);
    }
  }

  private applySettingsDialog(): void {
    const system = this.currentSettingsSystem();
    const gridInches = this.readSettingsGridInches();
    if (!Number.isFinite(gridInches) || gridInches <= 0) {
      this.settingsErrorEl.textContent = 'Enter a grid spacing greater than zero.';
      return;
    }
    const widthInches = this.readSettingsTileInches(this.settingsTileWidthInput);
    const heightInches = this.readSettingsTileInches(this.settingsTileHeightInput);
    if (
      !Number.isFinite(widthInches) ||
      widthInches <= 0 ||
      !Number.isFinite(heightInches) ||
      heightInches <= 0
    ) {
      this.settingsErrorEl.textContent = 'Enter a texture width and height greater than zero.';
      return;
    }
    this.setUnitSystem(system);
    this.setGridSpacing(gridInches);
    this.setDefaultTileSize(widthInches, heightInches);
    this.closeSettingsDialog();
    this.flash('Settings saved.');
  }

  /** Show or hide the view-only 6 ft scale figure. */
  setScaleFigureVisible(visible: boolean): void {
    this.scaleFigureVisible = visible;
    this.view.setScaleFigureVisible(visible);
    if (visible) this.view.setScaleFigurePosition(this.scaleFigurePosition);
    this.scaleFigureBtn.classList.toggle('active', visible);
    this.scaleFigureBtn.setAttribute('aria-pressed', String(visible));
  }

  toggleScaleFigure(): void {
    if (this.scaleFigureVisible) {
      if (this.activeTool.id === 'scaleFigure') this.cancelScaleFigurePlacement();
      this.setScaleFigureVisible(false);
      this.showHint(this.activeTool.hint);
      return;
    }
    this.setScaleFigureVisible(true);
    this.showHint('Scale figure shown. Use Place Figure to move it.');
  }

  /** Move the figure so its feet stand at a world-space point. */
  setScaleFigurePosition(position: Vector3): void {
    this.scaleFigurePosition.copy(position);
    this.view.setScaleFigurePosition(position);
  }

  /** Preview the figure at a point in the active context. */
  previewScaleFigureAt(localPoint: Vector3): void {
    this.setScaleFigurePosition(localPoint.clone().applyMatrix4(this.activeWorld));
  }

  /** Start moving the figure, or cancel placement when it is already active. */
  toggleScaleFigurePlacement(): void {
    if (this.activeTool.id === 'scaleFigure') {
      this.cancelScaleFigurePlacement();
      return;
    }
    const previous = this.activeTool.id;
    this.scaleFigureReturnTool = previous === 'paste' ? 'select' : previous;
    this.scaleFigureStart = this.scaleFigurePosition.clone();
    if (!this.scaleFigureVisible) this.setScaleFigureVisible(true);
    this.setTool('scaleFigure');
  }

  /** Move the figure to the clicked point and return to the previous tool. */
  commitScaleFigurePlacement(localPoint: Vector3): void {
    this.previewScaleFigureAt(localPoint);
    const previous = this.scaleFigureReturnTool;
    this.scaleFigureStart = null;
    this.scaleFigureReturnTool = null;
    this.finishScaleFigurePlacement(previous);
  }

  /** Restore the figure's previous position and return to the previous tool. */
  cancelScaleFigurePlacement(): void {
    if (this.activeTool.id !== 'scaleFigure') return;
    if (this.scaleFigureStart) this.setScaleFigurePosition(this.scaleFigureStart);
    this.scaleFigureStart = null;
    const previous = this.scaleFigureReturnTool;
    this.scaleFigureReturnTool = null;
    this.finishScaleFigurePlacement(previous);
  }

  private finishScaleFigurePlacement(previous: string | null): void {
    this.setTool(previous && this.tools[previous] ? previous : 'select');
  }

  /** Switch between the light and dark themes. */
  setTheme(theme: ViewTheme): void {
    this.theme = theme;
    document.body.classList.toggle('dark', theme === 'dark');
    this.themeBtn.classList.toggle('active', theme === 'dark');
    this.themeBtn.setAttribute('aria-pressed', String(theme === 'dark'));
    this.view.setTheme(theme);
    writeStored(THEME_KEY, theme);
  }

  /** Wait for the browser to paint the current progress state. */
  private waitForPaint(): Promise<void> {
    if (typeof window.requestAnimationFrame !== 'function') return Promise.resolve();
    return new Promise((resolve) => {
      let done = false;
      const finish = (): void => {
        if (done) return;
        done = true;
        resolve();
      };
      window.requestAnimationFrame(finish);
      // Keep imports moving if the tab is in the background and frames are paused.
      window.setTimeout(finish, 50);
    });
  }

  private renderImportProgress(fraction: number | null, detail: string): void {
    this.importProgressDetailEl.textContent = detail;
    if (fraction === null) {
      this.importProgressTrackEl.classList.add('indeterminate');
      this.importProgressTrackEl.setAttribute('aria-valuetext', 'Working');
      this.importProgressFillEl.style.width = '';
      this.importProgressPercentEl.textContent = '';
      return;
    }
    const percent = Math.max(0, Math.min(100, Math.round(fraction * 100)));
    this.importProgressTrackEl.classList.remove('indeterminate');
    this.importProgressTrackEl.setAttribute('aria-valuenow', String(percent));
    this.importProgressTrackEl.setAttribute('aria-valuetext', `${percent}%`);
    this.importProgressFillEl.style.width = `${percent}%`;
    this.importProgressPercentEl.textContent = `${percent}%`;
  }

  private showImportProgress(label: string): void {
    this.importProgressTitleEl.textContent = `Importing ${label}`;
    this.importProgressEl.classList.remove('hidden');
    this.renderImportProgress(null, 'Reading file...');
  }

  private hideImportProgress(): void {
    this.importProgressEl.classList.add('hidden');
  }

  private updateImportProgress(progress: SkpImportProgress): void {
    let overall: number | null = null;
    if (progress.phase === 'parsing') {
      if (progress.fraction !== null) overall = 0.05 + progress.fraction * 0.65;
    } else if (progress.fraction !== null) {
      overall = 0.7 + progress.fraction * 0.28;
    }
    this.renderImportProgress(overall, progress.message);
  }

  private importSkpInWorker(
    buffer: ArrayBuffer,
    onProgress: (progress: SkpImportProgress) => void,
  ): Promise<SkpImportWorkerDone> {
    return new Promise((resolve, reject) => {
      let worker: Worker;
      try {
        worker = new Worker(new URL('./workers/skpImport.worker.ts', import.meta.url), {
          type: 'module',
        });
      } catch (error) {
        reject(error);
        return;
      }
      let settled = false;
      const finish = (action: () => void): void => {
        if (settled) return;
        settled = true;
        worker.onmessage = null;
        worker.onerror = null;
        worker.terminate();
        action();
      };
      worker.onmessage = (event: MessageEvent<SkpImportWorkerMessage>) => {
        const message = event.data;
        if (!message || typeof message !== 'object') return;
        if (message.type === 'progress') {
          onProgress(message.progress);
          return;
        }
        if (message.type === 'done') {
          finish(() => resolve(message));
          return;
        }
        if (message.type === 'error') {
          finish(() => reject(new Error(message.message)));
        }
      };
      worker.onerror = (event) => {
        event.preventDefault();
        const detail = event.message || 'The background import failed.';
        finish(() => reject(new Error(detail)));
      };
      const request: SkpImportWorkerRequest = { type: 'import', buffer };
      try {
        worker.postMessage(request, [buffer]);
      } catch (error) {
        finish(() => reject(error));
      }
    });
  }

  /** Replace the current project with a SketchUp model. */
  async importSkpFile(file: File): Promise<void> {
    const label = file.name || 'SketchUp model';
    if (this.skpImporting) {
      this.flash('A SketchUp import is already running.');
      return;
    }
    if (!this.confirmReplaceCurrent(`Replace the current model with ${label}? This cannot be undone.`)) {
      return;
    }
    if (file.size === 0) {
      this.flash(`Could not import ${label}: The file is empty.`);
      return;
    }
    this.skpImporting = true;
    this.importSkpBtn.disabled = true;
    this.showImportProgress(label);
    try {
      await this.waitForPaint();
      const buffer = await file.arrayBuffer();
      const done = await this.importSkpInWorker(buffer, (progress) =>
        this.updateImportProgress(progress),
      );
      this.renderImportProgress(0.98, 'Preparing the scene...');
      await this.waitForPaint();
      const scene = Scene.deserialize(done.serializedScene);
      this.applySkpMaterials(done.materials ?? []);
      this.replaceSceneFromImport(scene, done.stats, label);
    } catch (error) {
      const detail =
        error instanceof Error && error.message
          ? error.message
          : 'The file could not be read.';
      const short = detail.length > 140 ? `${detail.slice(0, 140)}...` : detail;
      this.flash(`Could not import ${label}: ${short}`);
    } finally {
      this.skpImporting = false;
      this.importSkpBtn.disabled = false;
      this.hideImportProgress();
    }
  }

  private hasSceneContent(): boolean {
    const root = this.scene.root;
    return (
      root.children.length > 0 ||
      root.mesh.faces.size > 0 ||
      root.mesh.looseEdges.length > 0
    );
  }

  get hasUnsavedChanges(): boolean {
    return this.unsavedChanges === true;
  }

  /** Browser hook: ask before leaving or reloading when the project has unsaved edits. */
  handleBeforeUnload(event: BeforeUnloadEvent): void {
    if (!this.hasUnsavedChanges) return;
    event.preventDefault();
    event.returnValue = '';
  }

  private confirmReplaceCurrent(message: string): boolean {
    if (!this.hasSceneContent() || typeof window.confirm !== 'function') return true;
    return window.confirm(message);
  }

  private setUnsavedChanges(dirty: boolean): void {
    this.unsavedChanges = dirty;
    this.desktop?.setDirty?.(dirty);
  }

  private snapshotScene(): string {
    if (this.sceneState === undefined) this.sceneState = this.scene.serialize();
    return this.sceneState;
  }

  private markProjectClean(): void {
    this.savedSceneState = this.snapshotScene();
    this.setUnsavedChanges(false);
  }

  private updateUnsavedChanges(before?: string, current?: string): void {
    if (this.savedSceneState === undefined && before !== undefined) {
      this.savedSceneState = before;
    }
    this.setUnsavedChanges(
      this.savedSceneState === undefined || (current ?? this.snapshotScene()) !== this.savedSceneState,
    );
  }

  private addBuiltinColors(): void {
    for (const color of BASIC_COLORS) {
      this.palette.addColor({ kind: 'color', ...color });
    }
    for (const material of WINDOW_MATERIALS) {
      this.palette.addColor({ kind: 'color', ...material });
    }
  }

  /** Clear project colors; keep the saved texture library. */
  private resetProjectPalette(): void {
    for (const entry of [...this.palette.entries.values()]) {
      if (entry.kind === 'color') this.removePaletteEntry(entry.id);
    }
    this.addBuiltinColors();
    this.activeMaterialId = null;
    this.updateTexturePaletteUI();
  }

  /** Remove a palette entry and release its material, textures, and image URLs. */
  private removePaletteEntry(id: string): void {
    const existing = this.palette.entries.get(id);
    if (!existing) return;
    if (existing.kind === 'texture') {
      for (const url of Object.values(existing.urls)) {
        if (url) URL.revokeObjectURL(url);
      }
    }
    this.palette.remove(id);
    if (this.activeMaterialId === id) this.activeMaterialId = null;
  }

  /** Add imported SketchUp colors and texture images to the palette. */
  private applySkpMaterials(materials: readonly SkpImportMaterial[]): boolean {
    type Prepared =
      | { kind: 'color'; id: string; name: string; color: string; opacity: number }
      | {
          kind: 'texture';
          id: string;
          name: string;
          file: File | Blob;
          url: string;
          tileWidth: number;
          tileHeight: number;
          opacity: number;
          tint?: string;
        };
    const prepared: Prepared[] = [];
    const createdUrls: string[] = [];
    try {
      for (const material of materials) {
        if (!material?.id) continue;
        const name = material.name?.trim() || 'Material';
        if (
          material.kind === 'texture' &&
          material.image &&
          material.image.byteLength > 0 &&
          material.mimeType
        ) {
          const bytes = material.image;
          const buffer =
            bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
              ? (bytes.buffer as ArrayBuffer)
              : (bytes.buffer.slice(
                  bytes.byteOffset,
                  bytes.byteOffset + bytes.byteLength,
                ) as ArrayBuffer);
          const type = material.mimeType;
          const filename = material.filename || name;
          const file =
            typeof File !== 'undefined'
              ? new File([buffer], filename, { type })
              : new Blob([buffer], { type });
          const url = URL.createObjectURL(file);
          createdUrls.push(url);
          prepared.push({
            kind: 'texture',
            id: material.id,
            name,
            file,
            url,
            tileWidth: clampTileSize(material.tileWidth, 24),
            tileHeight: clampTileSize(material.tileHeight, 24),
            opacity: material.opacity,
            tint: material.tint,
          });
        } else {
          prepared.push({
            kind: 'color',
            id: material.id,
            name,
            color: /^#[0-9a-fA-F]{6}$/.test(material.color) ? material.color : '#cccccc',
            opacity: material.opacity,
          });
        }
      }
    } catch (error) {
      for (const url of createdUrls) URL.revokeObjectURL(url);
      throw error;
    }
    let changed = false;
    for (const entry of [...this.palette.entries.values()]) {
      if (!entry.id.startsWith('skp-material-')) continue;
      if (entry.kind === 'texture') void deleteStoredTexture(entry.id);
      this.removePaletteEntry(entry.id);
      changed = true;
    }
    for (const item of prepared) {
      if (item.kind === 'texture') {
        const entry = this.palette.addTexture({
          kind: 'texture',
          id: item.id,
          name: item.name,
          category: DEFAULT_TEXTURE_CATEGORY,
          tileWidth: item.tileWidth,
          tileHeight: item.tileHeight,
          lockTile: false,
          urls: { baseColor: item.url },
          files: { baseColor: item.file },
          opacity: item.opacity,
          tint: item.tint,
        });
        this.persistTextureEntry(entry);
      } else {
        this.palette.addColor({
          kind: 'color',
          id: item.id,
          name: item.name,
          color: item.color,
          opacity: item.opacity,
        });
      }
      changed = true;
    }
    if (changed) this.updateTexturePaletteUI();
    return changed;
  }

  /** Apply a parsed SketchUp model and reset per-project editing state. */
  private replaceSceneFromImport(scene: Scene, stats: SkpImportStats, label: string): void {
    const groups = `${stats.groupCount} ${stats.groupCount === 1 ? 'group' : 'groups'}`;
    const components = `${stats.componentCount} ${stats.componentCount === 1 ? 'component' : 'components'}`;
    const materials =
      stats.materialCount > 0
        ? `, ${stats.materialCount} ${stats.materialCount === 1 ? 'material' : 'materials'}${
            stats.textureCount > 0
              ? ` (${stats.textureCount} ${stats.textureCount === 1 ? 'texture' : 'textures'})`
              : ''
          }`
        : '';
    this.projectName = projectBaseName(label);
    this.currentProjectPath = null;
    this.applyScene(
      scene,
      `Imported ${label}: ${stats.faceCount} faces, ${groups}, ${components}${materials}.`,
    );
  }

  /** Replace the current scene and reset per-project editing state. */
  private applyScene(scene: Scene, hint: string): void {
    this.setTool('select');
    this.scene = scene;
    this.sceneState = undefined;
    this.ensureSceneAutoUvs(scene);
    this.markProjectClean();
    this.history.clear();
    this.clipboard = null;
    this.pasteReturnTool = null;
    this.pastePreviewKey = '';
    this.selection = emptySelection();
    this.selectedGroupId = null;
    this.selectedGroupIds = [];
    this.resetTransientViewState();
    this.rebuild();
    this.updateHistoryButtons();
    this.frameImportedScene();
    this.showHint(hint);
  }

  /** Save the scene and palette textures to a JSON project file. */
  async saveProjectFile(saveAs = false): Promise<boolean> {
    try {
      const filename = projectFileName(this.projectName);
      const existingPath = this.currentProjectPath ?? null;
      const desktop = this.desktop;
      if (desktop?.saveProjectBegin && desktop.saveProjectWrite && desktop.saveProjectFinish) {
        this.showHint('Saving…');
        const started = await desktop.saveProjectBegin({
          suggestedName: filename,
          existingPath,
          saveAs,
        });
        if (!started) {
          this.showHint('Save cancelled.');
          return false;
        }
        let saved: DesktopSaveResult | null;
        try {
          for await (const chunk of projectFileChunks(this.scene, this.projectName, this.palette)) {
            await desktop.saveProjectWrite(started.id, chunk);
          }
          saved = await desktop.saveProjectFinish(started.id);
        } catch (error) {
          try {
            await desktop.saveProjectCancel?.(started.id);
          } catch {
            // The save session is already closed.
          }
          throw error;
        }
        if (!saved) {
          this.showHint('Save cancelled.');
          return false;
        }
        this.finishDesktopSave(saved.path, filename);
        return true;
      }

      const parts: string[] = [];
      for await (const chunk of projectFileChunks(this.scene, this.projectName, this.palette)) {
        parts.push(chunk);
      }
      const blob = new Blob(parts, { type: 'application/json' });
      if (desktop) {
        const saved = await desktop.saveProject({
          text: await blob.text(),
          suggestedName: filename,
          existingPath,
          saveAs,
        });
        if (!saved) {
          this.showHint('Save cancelled.');
          return false;
        }
        this.finishDesktopSave(saved.path, filename);
        return true;
      }
      downloadFile(filename, blob);
      this.markProjectClean();
      this.showHint(`Saved ${filename}.`);
      return true;
    } catch (error) {
      const detail = error instanceof Error && error.message ? error.message : 'The file could not be saved.';
      this.flash(`Could not save the project: ${detail}`);
      return false;
    }
  }

  private finishDesktopSave(savedPath: string, fallbackName: string): void {
    this.currentProjectPath = savedPath;
    this.addRecentProject(savedPath);
    const savedName = projectBaseName(savedPath);
    if (savedName) this.projectName = savedName;
    this.markProjectClean();
    this.showHint(`Saved ${savedPath.split(/[\\/]/).pop() || fallbackName}.`);
  }

  /** Decode all project texture files before changing the live palette. */
  private prepareProjectTextures(textures: ProjectTextureData[]): Array<{
    texture: ProjectTextureData;
    files: TextureFiles;
    urls: TextureUrls;
  }> {
    const prepared: Array<{ texture: ProjectTextureData; files: TextureFiles; urls: TextureUrls }> = [];
    const revokeAll = (): void => {
      for (const item of prepared) {
        for (const url of Object.values(item.urls)) if (url) URL.revokeObjectURL(url);
      }
    };
    try {
      for (const texture of textures) {
        const files: Partial<Record<TextureMapKey, Blob>> = {};
        for (const key of TEXTURE_MAP_KEYS) {
          const stored = texture.files[key];
          if (!stored) continue;
          let bytes: Uint8Array;
          try {
            bytes = base64ToBytes(stored.data);
          } catch {
            throw new Error('The project file texture data is damaged.');
          }
          const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
          files[key] = new Blob([buffer], { type: stored.type });
        }
        if (!files.baseColor) continue;
        const urls = {} as TextureUrls;
        try {
          for (const key of TEXTURE_MAP_KEYS) {
            const file = files[key];
            if (file) urls[key] = URL.createObjectURL(file);
          }
        } catch (error) {
          for (const url of Object.values(urls)) if (url) URL.revokeObjectURL(url);
          throw error;
        }
        prepared.push({ texture, files: files as TextureFiles, urls });
      }
    } catch (error) {
      revokeAll();
      throw error;
    }
    return prepared;
  }

  /**
   * Restore project colors and any embedded textures from older project files.
   * Textures that live in the program library stay in the palette.
   */
  private restoreProjectPalette(
    colors: ProjectColorData[],
    textures: Array<{ texture: ProjectTextureData; files: TextureFiles; urls: TextureUrls }>,
  ): void {
    let changed = false;
    for (const color of colors) {
      if (!color?.id) continue;
      const existing = this.palette.entries.get(color.id);
      if (
        existing?.kind === 'color' &&
        existing.name === color.name &&
        existing.color.toLowerCase() === color.color.toLowerCase() &&
        (existing.opacity ?? 1) === (color.opacity ?? 1)
      ) {
        continue;
      }
      if (existing) this.removePaletteEntry(color.id);
      this.palette.addColor({
        kind: 'color',
        id: color.id,
        name: color.name,
        color: color.color,
        opacity: color.opacity,
      });
      changed = true;
    }
    for (const item of textures) {
      const { texture } = item;
      if (this.palette.entries.has(texture.id)) this.removePaletteEntry(texture.id);
      const category = this.ensureCustomCategory(texture.category ?? DEFAULT_TEXTURE_CATEGORY);
      const entry = this.palette.addTexture({
        kind: 'texture',
        id: texture.id,
        name: texture.name,
        category,
        tileWidth: texture.tileWidth,
        tileHeight: texture.tileHeight,
        lockTile: texture.lockTile,
        urls: item.urls,
        files: item.files,
        opacity: texture.opacity,
        tint: texture.tint,
        doubleSided: texture.doubleSided,
        cutout: texture.cutout,
      });
      this.persistTextureEntry(entry);
      changed = true;
    }
    if (changed) this.updateTexturePaletteUI();
  }

  /** Run a command chosen from the desktop application menu. */
  private handleDesktopMenuAction(action: DesktopMenuAction, filePath?: string): void {
    switch (action) {
      case 'new':
        this.newProject();
        return;
      case 'open':
        void this.openProjectFromDesktop();
        return;
      case 'open-recent':
        if (filePath) void this.openRecentProject(filePath);
        return;
      case 'save':
        void this.saveProjectFile();
        return;
      case 'save-as':
        void this.saveProjectFile(true);
        return;
      case 'export':
        this.openExportDialog();
        return;
      case 'import-image':
        void this.openImagePicker();
        return;
      case 'import-skp':
        void this.openSkpPicker();
        return;
      case 'settings':
        this.openSettingsDialog();
        return;
    }
  }

  /** Start a new empty project after confirming that the current model can be lost. */
  newProject(): void {
    if (!this.confirmReplaceCurrent('Start a new project? The current model will be lost. This cannot be undone.')) {
      return;
    }
    this.projectName = 'model';
    this.currentProjectPath = null;
    this.resetProjectPalette();
    this.applyScene(new Scene(), 'Started a new project.');
  }

  /** Open a saved JSON project file with the browser file picker and replace the current scene. */
  async openProjectFile(file: File): Promise<void> {
    const label = file.name || 'project';
    if (!this.confirmReplaceCurrent(`Replace the current model with ${label}? This cannot be undone.`)) {
      return;
    }
    try {
      const text = await file.text();
      await this.openProjectText(text, label, null);
    } catch (error) {
      this.showOpenProjectError(label, error);
    }
  }

  private async openProjectFromDesktop(): Promise<void> {
    if (!this.desktop) return;
    try {
      const picked = await this.desktop.openProject();
      if (!picked) return;
      const label = picked.path.split(/[\\/]/).pop() || picked.path || 'project';
      if (!this.confirmReplaceCurrent(`Replace the current model with ${label}? This cannot be undone.`)) {
        return;
      }
      await this.openProjectText(picked.text, label, picked.path);
    } catch (error) {
      this.showOpenProjectError('project', error);
    }
  }

  private async openProjectText(
    text: string,
    label: string,
    nativePath: string | null,
  ): Promise<void> {
    let cleanupUrls: string[] = [];
    try {
      const parsed = parseProjectFile(text);
      const preparedTextures = this.prepareProjectTextures(parsed.textures);
      cleanupUrls = preparedTextures.flatMap((item) =>
        Object.values(item.urls).filter((url): url is string => typeof url === 'string'),
      );
      this.restoreProjectPalette(parsed.colors, preparedTextures);
      cleanupUrls = [];
      this.projectName = projectBaseName(parsed.name || label);
      this.currentProjectPath = nativePath;
      this.applyScene(parsed.scene, `Opened ${label}.`);
      if (nativePath) this.addRecentProject(nativePath);
    } catch (error) {
      for (const url of cleanupUrls) URL.revokeObjectURL(url);
      cleanupUrls = [];
      this.showOpenProjectError(label, error);
    }
  }

  private addRecentProject(filePath: string): void {
    const next = addRecentProject(this.recentProjects, filePath);
    const unchanged =
      next.length === this.recentProjects.length &&
      next.every((item, index) => item === this.recentProjects[index]);
    if (unchanged) return;
    this.recentProjects = next;
    writeStored(RECENT_PROJECTS_KEY, JSON.stringify(this.recentProjects));
  }

  private removeRecentProject(filePath: string): void {
    const next = removeRecentProject(this.recentProjects, filePath);
    if (next.length === this.recentProjects.length) return;
    this.recentProjects = next;
    writeStored(RECENT_PROJECTS_KEY, JSON.stringify(this.recentProjects));
  }

  private async openRecentProject(filePath: string): Promise<void> {
    if (!this.desktop) return;
    const label = recentProjectLabel(filePath);
    try {
      const opened = await this.desktop.openProjectPath(filePath);
      if (!opened) {
        this.removeRecentProject(filePath);
        return;
      }
      if (!this.confirmReplaceCurrent(`Replace the current model with ${label}? This cannot be undone.`)) {
        return;
      }
      await this.openProjectText(opened.text, label, opened.path);
    } catch (error) {
      this.removeRecentProject(filePath);
      this.showOpenProjectError(label, error);
    }
  }

  private showOpenProjectError(label: string, error: unknown): void {
    const detail = error instanceof Error && error.message ? error.message : 'The file could not be read.';
    const short = detail.length > 140 ? `${detail.slice(0, 140)}...` : detail;
    this.flash(`Could not open ${label}: ${short}`);
  }

  private openExportDialog(): void {
    showExportDialog(this.exportDialogHost());
  }

  private closeExportDialog(): void {
    hideExportDialog(this.exportDialogHost());
  }

  private async confirmExportDialog(): Promise<void> {
    await confirmExportDialogAction(this.exportDialogHost());
  }

  private exportDialogHost(): ExportDialogHost {
    return {
      scene: this.scene,
      palette: this.palette,
      desktop: this.desktop,
      projectName: this.projectName,
      selectedFaceIds: this.selection.faces,
      exportDialog: this.exportDialog,
      exportNameInput: this.exportNameInput,
      exportScopeInput: this.exportScopeInput,
      exportFormatInput: this.exportFormatInput,
      exportUnitsInput: this.exportUnitsInput,
      exportTextureFormatInput: this.exportTextureFormatInput,
      exportIncludeHiddenInput: this.exportIncludeHiddenInput,
      exportHelpEl: document.getElementById('exportHelp') as HTMLElement,
      exportErrorEl: this.exportErrorEl,
      currentSelectedGroupIds: () => this.currentSelectedGroupIds(),
      hasSceneContent: this.hasSceneContent(),
      flash: (text) => this.flash(text),
      showHint: (text) => this.showHint(text),
    };
  }

  /** Store a wheel zoom speed and update the slider, label, and view. */
  private setZoomSpeed(speed: number, save: boolean): void {
    const clamped = clampZoomSpeed(speed);
    this.view.zoomSpeed = clamped;
    const percent = Math.round(clamped * 100);
    this.zoomSpeedInput.value = String(percent);
    this.zoomSpeedValue.textContent = `${percent}%`;
    if (save) writeStored(ZOOM_SPEED_KEY, String(clamped));
  }

  /** Set the camera view and its distance limits. */
  private applyCameraView(
    position: Vector3,
    target: Vector3,
    far: number,
    maxDistance: number,
  ): void {
    const camera = this.view.camera;
    camera.near = MIN_CAMERA_DISTANCE;
    camera.far = far;
    camera.zoom = 1;
    camera.up.set(0, 0, 1);
    camera.updateProjectionMatrix();
    const controls = this.view.controls;
    controls.minDistance = MIN_CAMERA_DISTANCE;
    controls.maxDistance = maxDistance;
    controls.target.copy(target);
    camera.position.copy(position);
    camera.lookAt(controls.target);
    controls.update();
    this.syncLocalCamera();
    this.updateAxisWidget();
  }

  /** Frame the camera around the visible geometry, or reset an empty scene. */
  private frameImportedScene(): void {
    const bounds = visibleNodeBounds(this.scene.root);
    if (!bounds) {
      this.applyCameraView(
        new Vector3(...DEFAULT_CAMERA_POSITION),
        new Vector3(),
        DEFAULT_CAMERA_FAR,
        DEFAULT_CAMERA_MAX_DISTANCE,
      );
      return;
    }
    const center = bounds.getCenter(new Vector3());
    const size = bounds.getSize(new Vector3());
    const radius = Math.max(size.length() * 0.5, 12);
    const fov = (this.view.camera.fov * Math.PI) / 180;
    const distance = Math.max((radius / Math.sin(fov / 2)) * 1.05, 30);
    const position = center.clone().addScaledVector(new Vector3(1, -1, 1).normalize(), distance);
    this.applyCameraView(
      position,
      center,
      Math.max(DEFAULT_CAMERA_FAR, distance * 20),
      Math.max(DEFAULT_CAMERA_MAX_DISTANCE, distance * 4),
    );
  }

  /** Point the camera at the current target from one of the six axis directions. */
  setCameraAxis(axis: string): void {
    this.view.setCameraAxis(axis);
    this.syncLocalCamera();
    this.updateAxisWidget();
  }

  /** Rotate the axis widget to match the current camera view. */
  private updateAxisWidget(): void {
    const svgCenter = 56;
    const svgRadius = 42;
    const size = this.axisWidget?.clientWidth || 112;
    const center = size / 2;
    const radius = size * (42 / 112);
    const inv = this.view.camera.quaternion.clone().invert();
    const axes: Array<{ key: 'x' | 'y' | 'z'; vec: Vector3 }> = [
      { key: 'x', vec: new Vector3(1, 0, 0) },
      { key: 'y', vec: new Vector3(0, 1, 0) },
      { key: 'z', vec: new Vector3(0, 0, 1) },
    ];
    for (const { key, vec } of axes) {
      const pos = vec.clone().applyQuaternion(inv);
      const neg = pos.clone().multiplyScalar(-1);
      const line = this.axisLines[key];
      line.setAttribute('x1', String(svgCenter + neg.x * svgRadius));
      line.setAttribute('y1', String(svgCenter - neg.y * svgRadius));
      line.setAttribute('x2', String(svgCenter + pos.x * svgRadius));
      line.setAttribute('y2', String(svgCenter - pos.y * svgRadius));
      const posBtn = this.axisButtonByAxis.get(`+${key}`);
      const negBtn = this.axisButtonByAxis.get(`-${key}`);
      if (posBtn) this.placeAxisButton(posBtn, pos, center, radius);
      if (negBtn) this.placeAxisButton(negBtn, neg, center, radius);
    }
  }

  private placeAxisButton(btn: HTMLButtonElement, p: Vector3, center: number, radius: number): void {
    btn.style.left = `${center + p.x * radius}px`;
    btn.style.top = `${center - p.y * radius}px`;
    btn.style.zIndex = String(Math.round((p.z + 1) * 100));
  }

  private inferBaseSnap(clientX: number, clientY: number): SnapResult | null {
    return inferSnap(this.snapIndex.model, this.snapIndex, this.localCamera, this.vp, clientX, clientY, {
      gridSnap: this.gridSnap,
      gridStep: this.gridSpacing,
    });
  }

  private inferenceToolActive(): boolean {
    return !!this.activeTool && INFERENCE_TOOL_IDS.has(this.activeTool.id);
  }

  private localAxesInWorld(): AxisDirections | null {
    if (this.scene.activeGroup === this.scene.root) return null;
    const e = this.activeWorld.elements;
    const x = new Vector3(e[0], e[1], e[2]);
    const y = new Vector3(e[4], e[5], e[6]);
    const z = new Vector3(e[8], e[9], e[10]);
    if (x.lengthSq() < 1e-12 || y.lengthSq() < 1e-12 || z.lengthSq() < 1e-12) return null;
    return {
      x: x.normalize(),
      y: y.normalize(),
      z: z.normalize(),
    };
  }

  private hoverObservationFor(base: SnapResult | null): HoverObservation | null {
    if (!base) return null;
    if (base.kind !== 'endpoint' && base.kind !== 'midpoint' && base.kind !== 'intersection') {
      return null;
    }
    return {
      point: base.point.clone().applyMatrix4(this.activeWorld),
      kind: base.kind as AnchorKind,
      localAxes: this.localAxesInWorld(),
      edgeDirection: base.edgeDirection
        ? base.edgeDirection.clone().transformDirection(this.activeWorld).normalize()
        : null,
    };
  }

  private observeInferenceHover(base: SnapResult | null): void {
    if (!this.inferenceToolActive()) return;
    const result = this.inference.observe(this.hoverObservationFor(base), performance.now());
    if (result === 'started') this.scheduleInferenceWake();
    else if (result === 'cleared') this.cancelInferenceTimer();
  }

  private cancelInferenceTimer(): void {
    if (this.inferenceTimer !== null) {
      window.clearTimeout(this.inferenceTimer);
      this.inferenceTimer = null;
    }
  }

  private scheduleInferenceWake(delay = HOVER_ANCHOR_MS): void {
    this.cancelInferenceTimer();
    this.inferenceTimer = window.setTimeout(() => {
      this.inferenceTimer = null;
      if (!this.inferenceToolActive()) {
        this.clearInference();
        return;
      }
      if (this.pollInferenceWake()) {
        this.activeTool.onMove(this);
        return;
      }
      const hover = this.inference.hover;
      if (hover) {
        const remaining = HOVER_ANCHOR_MS - (performance.now() - hover.startedAt);
        if (remaining > 0) this.scheduleInferenceWake(remaining);
      }
    }, Math.max(0, delay));
  }

  private pollInferenceWake(): boolean {
    if (!this.inferenceToolActive()) return false;
    const added = this.inference.poll(performance.now());
    if (!added) return false;
    this.cancelInferenceTimer();
    this.view.setInferenceAnchors(this.inference.anchors.map((anchor) => anchor.point));
    return true;
  }

  /** Clear locked anchors, pending hover timers and inference overlays. */
  clearInference(): void {
    this.cancelInferenceTimer();
    this.inference.clear();
    this.view.setInferenceAnchors(null);
    this.view.setInferenceGuides(null);
  }

  private anchorLineInput(anchor: InferenceAnchor): AlignmentLineInput {
    const point = anchor.point.clone().applyMatrix4(this.activeInverse);
    const worldAxes: AxisDirections = {
      x: new Vector3(1, 0, 0).transformDirection(this.activeInverse).normalize(),
      y: new Vector3(0, 1, 0).transformDirection(this.activeInverse).normalize(),
      z: new Vector3(0, 0, 1).transformDirection(this.activeInverse).normalize(),
    };
    const localAxes: AxisDirections | null = anchor.localAxes
      ? {
          x: anchor.localAxes.x.clone().transformDirection(this.activeInverse).normalize(),
          y: anchor.localAxes.y.clone().transformDirection(this.activeInverse).normalize(),
          z: anchor.localAxes.z.clone().transformDirection(this.activeInverse).normalize(),
        }
      : null;
    const edgeDirection = anchor.edgeDirection
      ? anchor.edgeDirection.clone().transformDirection(this.activeInverse).normalize()
      : null;
    return { point, worldAxes, localAxes, edgeDirection };
  }

  /** Alignment snap result in active-local space for the current cursor ray. */
  inferAlignmentSnap(faceId: number | null = null, normal: Vector3 | null = null): SnapResult | null {
    if (!this.inferenceToolActive() || this.inference.anchors.length === 0) return null;
    const inputs = this.inference.anchors.map((anchor) => this.anchorLineInput(anchor));
    const match = findAlignmentSnap(inputs, this.localCamera, this.vp, this.ray, this.mouse.x, this.mouse.y);
    if (!match) return null;
    const screen = projectToScreen(match.point, this.localCamera, this.vp);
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
  }

  /** Snap the cursor to key points, alignment guides, faces, ground or grid. */
  snap(clientX = this.mouse.x, clientY = this.mouse.y): SnapResult | null {
    const base = this.inferBaseSnap(clientX, clientY);
    if (!this.inferenceToolActive()) return base;
    this.observeInferenceHover(base);
    this.pollInferenceWake();
    let result = base;
    let aligned = this.inferAlignmentSnap(base?.faceId ?? null, base?.normal ?? null);
    if (aligned && base?.faceId != null) {
      const face = this.snapIndex.faces.get(base.faceId);
      if (!face || !pointOnFace(face, aligned.point)) aligned = null;
    }
    if (acceptsAlignmentSnap(aligned, base?.kind ?? null, this.gridSnap)) {
      result = aligned;
    }
    if (result && !result.inference) {
      const worldPoint = result.point.clone().applyMatrix4(this.activeWorld);
      if (this.inference.anchors.some((anchor) => anchor.point.distanceTo(worldPoint) < 1e-3)) {
        result = { ...result, label: 'From Point' };
      }
    }
    return result;
  }

  /* ----------------------------- Overlays ----------------------------- */

  showSnap(snap: SnapResult | null): void {
    if (!snap) {
      this.hideSnap();
      return;
    }
    this.snapDot.classList.remove('hidden');
    this.snapLabel.classList.remove('hidden');
    this.snapDot.style.left = `${snap.screen.x}px`;
    this.snapDot.style.top = `${snap.screen.y}px`;
    this.snapDot.style.setProperty('--snap-color', snap.inference?.color ?? SNAP_COLORS[snap.kind]);
    this.snapLabel.style.left = `${snap.screen.x}px`;
    this.snapLabel.style.top = `${snap.screen.y}px`;
    this.snapLabel.textContent = snap.label;
    if (snap.inference && snap.inference.guides.length > 0) {
      this.view.setInferenceGuides(
        snap.inference.guides.map((guide) => ({
          from: guide.from.clone().applyMatrix4(this.activeWorld),
          to: guide.to.clone().applyMatrix4(this.activeWorld),
          color: guide.color,
        })),
      );
    } else {
      this.view.setInferenceGuides(null);
    }
  }

  hideSnap(): void {
    this.snapDot.classList.add('hidden');
    this.snapLabel.classList.add('hidden');
    this.view.setInferenceGuides(null);
  }

  /** Rubber-band rectangle for Select tool drag selection. */
  showSelectBox(x0: number, y0: number, x1: number, y1: number, crossing: boolean): void {
    this.selectBox.classList.remove('hidden');
    this.selectBox.classList.toggle('crossing', crossing);
    this.selectBox.style.left = `${Math.min(x0, x1)}px`;
    this.selectBox.style.top = `${Math.min(y0, y1)}px`;
    this.selectBox.style.width = `${Math.abs(x1 - x0)}px`;
    this.selectBox.style.height = `${Math.abs(y1 - y0)}px`;
  }

  hideSelectBox(): void {
    this.selectBox.classList.add('hidden');
  }

  showTipAt(text: string, x: number, y: number): void {
    this.measureTip.classList.remove('hidden');
    this.measureTip.textContent = text;
    this.measureTip.style.left = `${x}px`;
    this.measureTip.style.top = `${y}px`;
  }

  showTip(text: string): void {
    this.showTipAt(text, this.mouse.x, this.mouse.y);
  }

  setTexturePanelOpen(open: boolean): void {
    this.texturePanel.classList.toggle('hidden', !open);
    document.body.classList.toggle('texture-panel-open', open);
    this.texturePanelBtn.classList.toggle('active', open);
    this.texturePanelBtn.setAttribute('aria-pressed', String(open));
    this.syncOverlayLayout();
  }

  setGroupsPanelOpen(open: boolean): void {
    this.groupsPanel.classList.toggle('hidden', !open);
    document.body.classList.toggle('groups-panel-open', open);
    this.groupsPanelBtn.classList.toggle('active', open);
    this.groupsPanelBtn.setAttribute('aria-pressed', String(open));
    this.syncOverlayLayout();
  }

  showWindowPanel(params: WindowParams, width: number, height: number, editing = false): void {
    this.syncWindowPanelValues(params);
    this.windowTargetEl.textContent = editing
      ? `Editing window: ${formatInches(width, 2, this.unitSystem)} × ${formatInches(height, 2, this.unitSystem)}`
      : `Rectangular face: ${formatInches(width, 2, this.unitSystem)} × ${formatInches(height, 2, this.unitSystem)}`;
    this.windowPanel.classList.remove('hidden');
    this.syncOverlayLayout();
  }

  hideWindowPanel(): void {
    this.windowPanel.classList.add('hidden');
    this.syncOverlayLayout();
  }

  syncWindowPanelValues(params: WindowParams): void {
    const unit = this.windowLengthUnit();
    for (const key of WINDOW_NUMERIC_KEYS) {
      this.windowNumericInputs[key].value = WINDOW_LENGTH_KEYS.has(key)
        ? formatDisplayLength(params[key], unit, 4)
        : formatWindowValue(params[key]);
    }
    for (const key of WINDOW_TOGGLE_KEYS) {
      this.windowToggleInputs[key].checked = params[key];
    }
  }

  private readWindowParamsFromPanel(): WindowParams {
    const current = (this.tools.window as WindowTool).currentParams;
    const unit = this.windowLengthUnit();
    const numberValue = (key: WindowNumericKey): number => {
      const input = this.windowNumericInputs[key];
      const raw = input.value.trim();
      if (!raw) return current[key];
      const value = Number(raw);
      if (!Number.isFinite(value)) return current[key];
      return WINDOW_LENGTH_KEYS.has(key) ? fromDisplayLength(value, unit) : value;
    };
    return {
      frame_width: numberValue('frame_width'),
      frame_depth: numberValue('frame_depth'),
      frame_offset: numberValue('frame_offset'),
      include_sash: this.windowToggleInputs.include_sash.checked,
      sash_width: numberValue('sash_width'),
      sash_depth: numberValue('sash_depth'),
      rows: numberValue('rows'),
      cols: numberValue('cols'),
      muntin_width: numberValue('muntin_width'),
      muntin_depth: numberValue('muntin_depth'),
      glass_inset_z: numberValue('glass_inset_z'),
      cut_wall_opening: this.windowToggleInputs.cut_wall_opening.checked,
      cut_through_wall: this.windowToggleInputs.cut_through_wall.checked,
    };
  }

  private updateWindowParamsFromPanel(syncDisplay: boolean): void {
    if (this.activeTool.id !== 'window') return;
    (this.tools.window as WindowTool).setParams(
      this,
      this.readWindowParamsFromPanel(),
      syncDisplay,
    );
  }

  private confirmWindowPreview(): void {
    if (this.activeTool.id !== 'window') return;
    const nodeId = (this.tools.window as WindowTool).commit(this);
    if (nodeId === null) {
      this.flash('Could not create or update the window.');
      return;
    }
    this.setTool('select');
    this.selectGroupNode(nodeId);
  }

  private cancelWindowPreview(): void {
    if (this.activeTool.id === 'window') {
      (this.tools.window as WindowTool).cancelPreview(this);
    }
  }

  /** Keep overlays clear of the toolbar, axis widget, status bar, and bottom panels. */
  private syncOverlayLayout(): void {
    if (!this.toolbarEl || !this.axisWidget) return;
    const toolbar = this.toolbarEl.getBoundingClientRect();
    if (toolbar.height <= 0 || window.innerWidth <= 0) return;
    const axis = this.axisWidget.getBoundingClientRect();
    let topLimit = Math.max(toolbar.bottom, axis.bottom);
    for (const el of this.toolbarEl.querySelectorAll<HTMLElement>('.tool-options')) {
      if (el.classList.contains('hidden')) continue;
      const rect = el.getBoundingClientRect();
      if (rect.height > 0) topLimit = Math.max(topLimit, rect.bottom);
    }
    const top = Math.ceil(topLimit + 8);
    const root = document.documentElement.style;
    root.setProperty('--toolbar-bottom', `${Math.round(toolbar.bottom)}px`);
    root.setProperty('--groups-top', `${top}px`);
    const texturePanel = this.texturePanel.getBoundingClientRect();
    const panelHeight = this.texturePanel.classList.contains('hidden') ? 0 : Math.ceil(texturePanel.height);
    root.setProperty('--texture-panel-height', `${panelHeight}px`);
    const bottomLimit = panelHeight > 0 ? texturePanel.top - 8 : window.innerHeight - 12;
    root.setProperty('--groups-max-height', `${Math.max(40, Math.floor(bottomLimit - top))}px`);
  }

  private selectedChildGroupIds(): number[] {
    const active = this.scene.activeGroup;
    const ids = this.selectedGroupIds.length > 0
      ? this.selectedGroupIds
      : this.selectedGroupId !== null
        ? [this.selectedGroupId]
        : [];
    return ids.filter((id) => this.scene.findGroup(id)?.parent === active);
  }

  /** Create a group from selected faces, edges and selected child groups. */
  createGroupFromSelection(options: MakeContainerOptions = {}): void {
    this.createContainerFromSelection(false, options);
  }

  /** Create a reusable component from selected faces, edges and selected child groups. */
  createComponentFromSelection(options: MakeContainerOptions = {}): void {
    this.createContainerFromSelection(true, options);
  }

  private createContainerFromSelection(isComponent: boolean, options: MakeContainerOptions): void {
    const active = this.scene.activeGroup;
    if (active.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    const childIds = this.selectedChildGroupIds();
    if (this.selection.faces.length === 0 && this.selection.edges.length === 0 && childIds.length === 0) {
      this.flash('Select faces, edges or a group first.');
      return;
    }
    const request = { faces: [...this.selection.faces], looseEdges: [...this.selection.edges], childIds };
    let nodeId: number | null = null;
    const changed = this.commitScene(isComponent ? 'Make Component' : 'Make Group', (scene) => {
      const node = isComponent
        ? scene.makeComponent(scene.activeGroup, request, options)
        : scene.makeGroup(scene.activeGroup, request, options);
      if (node) nodeId = node.id;
    });
    if (changed && nodeId !== null) this.selectGroupNode(nodeId);
  }

  /** Start picking a face to group all faces with the same color or texture. */
  startGroupByMaterialPick(): void {
    if (this.pickingPivot) this.cancelPivotPick();
    this.groupPickMode = true;
    this.groupByColorBtn.classList.add('active');
    this.groupByColorBtn.setAttribute('aria-pressed', 'true');
    this.view.canvas.style.cursor = 'crosshair';
    this.view.setHoverFace(this.index, null);
    this.showHint('Click a face to group all faces with the same color or texture. Esc cancels.');
  }

  cancelGroupByMaterialPick(): void {
    if (!this.groupPickMode) return;
    this.groupPickMode = false;
    this.groupByColorBtn.classList.remove('active');
    this.groupByColorBtn.setAttribute('aria-pressed', 'false');
    this.view.canvas.style.cursor = '';
    this.view.setHoverFace(this.index, null);
    this.showHint(this.activeTool.hint);
  }

  private createGroupByMaterial(faceId: number): void {
    const active = this.scene.activeGroup;
    const face = active.mesh.faces.get(faceId);
    if (!face) return;
    const materialId = faceMaterial(face, active);
    const entry = materialId ? this.palette.entries.get(materialId) : null;
    const baseName = entry ? entry.name : 'Default';
    let groupId: number | null = null;
    const changed = this.commitScene('Group by Color', (scene) => {
      const context = scene.activeGroup;
      const matching = [...context.mesh.faces.values()]
        .filter((f) => faceMaterial(f, context) === materialId)
        .map((f) => f.id);
      const group = scene.makeGroup(context, { faces: matching, looseEdges: [], childIds: [] });
      if (!group) return;
      let name = baseName;
      let suffix = 2;
      const names = new Set<string>();
      const collect = (node: GroupNode): void => {
        for (const child of node.children) {
          names.add(child.name);
          collect(child);
        }
      };
      collect(scene.root);
      while (names.has(name)) name = `${baseName} ${suffix++}`;
      group.name = name;
      groupId = group.id;
    });
    this.cancelGroupByMaterialPick();
    if (changed && groupId !== null) this.selectGroupNode(groupId);
  }

  /** Select a group or component instance and make its parent the active context. */
  selectGroupNode(id: number, additive = false): void {
    let group = this.scene.findGroup(id);
    if (!group || group === this.scene.root) return;
    if (!group.visible) this.setGroupVisible(id, true);
    group = this.scene.findGroup(id);
    if (!group || !group.parent) return;
    const active = this.scene.activeGroup;
    if (additive && group.parent === active) {
      if (this.selectedGroupIds.includes(id)) {
        this.selectedGroupIds = this.selectedGroupIds.filter((selectedId) => selectedId !== id);
      } else {
        if (this.selectedGroupId !== null && !this.selectedGroupIds.includes(this.selectedGroupId)) {
          this.selectedGroupIds.push(this.selectedGroupId);
        }
        this.selectedGroupIds.push(id);
      }
      this.selectedGroupId =
        this.selectedGroupIds.length > 0
          ? this.selectedGroupIds[this.selectedGroupIds.length - 1]
          : null;
      this.selection = emptySelection();
      this.rebuild();
      return;
    }
    const nextPath = this.scene.pathTo(group.parent);
    if (
      nextPath.length !== this.scene.activeContextPath.length ||
      nextPath.some((value, index) => value !== this.scene.activeContextPath[index])
    ) {
      this.cancelWindowPreview();
    }
    this.scene.activeContextPath = nextPath;
    this.sceneState = undefined;
    this.selectedGroupId = id;
    this.selectedGroupIds = [id];
    this.selection = emptySelection();
    this.rebuild();
    if (this.activeTool.id === 'window') (this.activeTool as WindowTool).beginFromSelection(this);
  }

  get selectedGroup(): GroupNode | null {
    return this.selectedGroupId === null ? null : this.scene.findGroup(this.selectedGroupId);
  }

  /** Push a direct child group onto the active context path. */
  enterGroup(id: number): void {
    const group = this.scene.findGroup(id);
    if (!group || group === this.scene.root) return;
    this.clearInference();
    if (group.parent !== this.scene.activeGroup) return;
    if (group.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    if (!group.visible) this.setGroupVisible(id, true);
    this.cancelWindowPreview();
    this.scene.activeContextPath.push(id);
    this.sceneState = undefined;
    this.selectedGroupId = null;
    this.selectedGroupIds = [];
    this.selection = emptySelection();
    this.rebuild();
    this.showHint(
      `${group.definition.isComponent ? 'Editing component' : 'Editing group'}. Click outside or press Esc to exit.`,
    );
  }

  /** Enter a group from the panel, switching to its parent context first if needed. */
  enterGroupFromPanel(id: number): void {
    const group = this.scene.findGroup(id);
    if (!group || group === this.scene.root || !group.parent) return;
    if (group.parent !== this.scene.activeGroup) this.selectGroupNode(id);
    this.enterGroup(id);
  }

  /** Pop the active context path back to the parent group. */
  exitActiveContext(): void {
    if (!this.scene.exitGroup()) return;
    this.cancelWindowPreview();
    this.clearInference();
    this.selectedGroupId = null;
    this.selectedGroupIds = [];
    this.selection = emptySelection();
    this.rebuild();
    this.showHint(this.activeTool.hint);
  }

  renameGroup(id: number, rawName: string): void {
    const name = rawName.trim();
    const group = this.scene.findGroup(id);
    if (!group || !name || group.name === name) return;
    const wasSelected = this.selectedGroupId === id;
    this.commitScene('Rename Group', (scene) => {
      const target = scene.findGroup(id);
      if (!target) return;
      target.name = name;
      if (!target.definition.isComponent) target.definition.name = name;
    });
    if (wasSelected) this.selectGroupNode(id);
  }

  /** Explode a group or component instance into its parent mesh and run the auto-merge pass. */
  ungroupGroup(id: number): void {
    const existing = this.scene.findGroup(id);
    if (!existing || id === 0 || !existing.parent) return;
    if (existing.isLocked) {
      this.flash('This group is locked. Unlock it before exploding it.');
      return;
    }
    const label = existing.definition.isComponent ? 'Explode Component' : 'Explode Group';
    this.commitScene(label, (scene) => {
      const group = scene.findGroup(id);
      if (!group || !group.parent) return;
      const parent = group.parent;
      scene.explodeGroup(group);
      if (scene.activeContextPath.includes(id)) {
        scene.activeContextPath = scene.pathTo(parent);
      }
    });
  }

  setGroupVisible(id: number, visible: boolean): void {
    const group = this.scene.findGroup(id);
    if (!group || group === this.scene.root || group.visible === visible) return;
    const wasSelected = this.selectedGroupId === id;
    const changed = this.commitScene(visible ? 'Show Group' : 'Hide Group', (scene) => {
      const target = scene.findGroup(id);
      if (!target || !target.parent) return;
      target.visible = visible;
      if (!visible && scene.activeContextPath.includes(id)) {
        scene.activeContextPath = scene.pathTo(target.parent);
      }
    });
    if (changed && visible && wasSelected) this.selectGroupNode(id);
  }

  toggleGroupLock(id: number): void {
    const group = this.scene.findGroup(id);
    if (!group || group === this.scene.root) return;
    const wasSelected = this.selectedGroupId === id;
    this.commitScene(group.isLocked ? 'Unlock Group' : 'Lock Group', (scene) => {
      const target = scene.findGroup(id);
      if (!target || !target.parent) return;
      target.isLocked = !target.isLocked;
      if (target.isLocked && scene.activeContextPath.includes(id)) {
        scene.activeContextPath = scene.pathTo(target.parent);
      }
    });
    if (wasSelected) this.selectGroupNode(id);
  }

  /** Turn one or more selected groups into reusable component definitions. */
  convertSelectedGroupToComponent(ids?: number[]): void {
    const targetIds = ids ?? this.currentSelectedGroupIds();
    if (targetIds.length === 0) {
      this.flash('Select a group first.');
      return;
    }
    const changed = this.commitScene('Make Component', (scene) => {
      for (const id of targetIds) scene.convertGroupToComponent(id);
    });
    if (changed) this.reselectGroups(targetIds);
  }

  /** Clone shared definitions for selected instances so they detach from unselected ones. */
  makeUniqueSelected(ids?: number[]): void {
    const targetIds = ids ?? this.currentSelectedGroupIds();
    if (targetIds.length === 0) {
      this.flash('Select a group or component first.');
      return;
    }
    const changed = this.commitScene('Make Unique', (scene) => {
      scene.makeUnique(targetIds);
    });
    if (changed) {
      this.reselectGroups(targetIds);
      this.flash('Selected instances now use a new linked definition.');
    }
  }

  /** Swap selected instances to another definition and keep their transforms. */
  replaceSelectedComponent(defId: string, ids?: number[]): void {
    const targetIds = ids ?? this.currentSelectedGroupIds();
    if (targetIds.length === 0) {
      this.flash('Select a component instance first.');
      return;
    }
    if (!this.scene.definitions.has(defId)) {
      this.flash('Choose a component definition first.');
      return;
    }
    const changed = this.commitScene('Replace Component', (scene) => {
      scene.replaceComponent(targetIds, defId);
    });
    if (changed) this.reselectGroups(targetIds);
  }

  /** Delete definitions that no node or template uses. */
  purgeUnusedDefinitions(): void {
    let count = 0;
    this.commitScene('Purge Unused', (scene) => {
      count = scene.purgeUnusedDefinitions().length;
    });
    this.flash(count > 0 ? `Purged ${count} unused definitions.` : 'No unused definitions.');
    this.updateGroupsUI();
  }

  /**
   * Place a new instance of a definition in the active context. A target face
   * (or a single selected face) makes glued instances align to and sit on it.
   */
  placeComponent(
    defId: string,
    target?:
      | number
      | {
          faceId?: number;
          targetFaceId?: number;
          point?: Vector3;
          targetPoint?: Vector3;
        },
  ): number | null {
    const definition = this.scene.definitions.get(defId);
    if (!definition) return null;
    const active = this.scene.activeGroup;
    if (active.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return null;
    }
    const explicitFace = typeof target === 'number'
      ? target
      : target?.faceId ?? target?.targetFaceId;
    const targetFaceId = explicitFace ??
      (this.selection.faces.length === 1 && this.model.faces.has(this.selection.faces[0])
        ? this.selection.faces[0]
        : undefined);
    const targetPoint = typeof target === 'number'
      ? undefined
      : target?.point ?? target?.targetPoint;
    let placedId: number | null = null;
    const changed = this.commitScene('Place Component', (scene) => {
      const node = scene.addComponentInstance(scene.activeGroup, defId, {
        targetFaceId,
        targetPoint,
      });
      if (node) placedId = node.id;
    });
    if (changed && placedId !== null) {
      this.selectGroupNode(placedId);
      return placedId;
    }
    return null;
  }

  private currentSelectedGroupIds(): number[] {
    const ids = this.selectedGroupIds.length > 0
      ? [...this.selectedGroupIds]
      : this.selectedGroupId !== null
        ? [this.selectedGroupId]
        : [];
    return ids.filter((id) => {
      const node = this.scene.findGroup(id);
      return !!node && node !== this.scene.root;
    });
  }

  private reselectGroups(ids: number[]): void {
    const valid = ids.filter((id) => {
      const node = this.scene.findGroup(id);
      return !!node && node !== this.scene.root;
    });
    if (valid.length === 0) {
      this.selectedGroupId = null;
      this.selectedGroupIds = [];
      this.rebuild();
      return;
    }
    const primary = this.scene.findGroup(valid[valid.length - 1])!;
    if (primary.parent) {
      this.scene.activeContextPath = this.scene.pathTo(primary.parent);
      this.sceneState = undefined;
    }
    this.selectedGroupId = primary.id;
    this.selectedGroupIds = valid;
    this.selection = emptySelection();
    this.rebuild();
  }

  /** Paint every face in a group and its child groups as one undo step. */
  paintGroup(groupId: number, materialId: string | null): void {
    this.paintGroups([groupId], materialId);
  }

  /** Paint all selected groups, including their child groups, in one undo step. */
  paintGroups(groupIds: readonly number[], materialId: string | null): void {
    const paintable: number[] = [];
    let locked = false;
    for (const groupId of new Set(groupIds)) {
      const group = this.scene.findGroup(groupId);
      if (!group || group === this.scene.root) continue;
      if (group.isLocked) {
        locked = true;
        continue;
      }
      paintable.push(groupId);
    }
    if (paintable.length === 0) {
      if (locked) this.flash('This group is locked.');
      return;
    }
    const keepSelection = {
      faces: [...this.selection.faces],
      edges: this.selection.edges.map(([a, b]) => [a, b] as [number, number]),
    };
    const keepGroupId = this.selectedGroupId;
    const keepGroupIds = [...this.selectedGroupIds];
    const paintRotation = this.isTextureMaterial(materialId) ? this.paintRotationRadians() : 0;
    // Plain groups own their mesh, so paint their faces directly. Component
    // instances share one mesh with sibling instances, so only set the
    // per-instance default material and keep the shared faces unchanged.
    const paintTree = (node: GroupNode, sharedMesh: boolean): void => {
      if (node.isLocked) {
        locked = true;
        return;
      }
      node.defaultMaterial = materialId;
      const shared = sharedMesh || node.definition.isComponent;
      if (!shared) {
        for (const face of node.mesh.faces.values()) {
          face.materialId = materialId;
          this.setFacePaintRotation(face, paintRotation);
        }
      }
      for (const child of node.children) paintTree(child, shared);
    };
    const changed = this.commitScene(
      materialId === null ? 'Clear Group Material' : 'Paint Group',
      (scene) => {
        for (const groupId of paintable) {
          const target = scene.findGroup(groupId);
          if (target) paintTree(target, false);
        }
        this.ensureSceneAutoUvs(scene);
      },
    );
    if (locked) this.flash('This group is locked.');
    if (!changed) return;
    this.selection = keepSelection;
    this.selectedGroupId = keepGroupId;
    this.selectedGroupIds = keepGroupIds;
    this.rebuild();
  }

  private openComponentDialog(): void {
    const active = this.scene.activeGroup;
    if (active.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    if (
      this.selection.faces.length === 0 &&
      this.selection.edges.length === 0 &&
      this.selectedChildGroupIds().length === 0
    ) {
      this.flash('Select faces, edges or a group first.');
      return;
    }
    this.componentNameInput.value = '';
    for (const input of this.componentOriginInputs) input.value = '';
    const defaults = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    for (let row = 0; row < 3; row++) {
      for (let col = 0; col < 3; col++) {
        this.componentAxisInputs[row][col].value = String(defaults[row][col]);
      }
    }
    this.componentGlueInput.value = 'none';
    this.componentCutsInput.checked = false;
    this.componentErrorEl.textContent = '';
    this.componentDialog.classList.remove('hidden');
    this.componentNameInput.focus();
  }

  private closeComponentDialog(): void {
    this.componentDialog.classList.add('hidden');
  }

  private saveComponentDialog(): void {
    const rawOrigin = this.componentOriginInputs.map((input) => input.value.trim());
    let origin: Vector3 | undefined;
    if (rawOrigin.some((value) => value !== '')) {
      const values = this.componentOriginInputs.map((input) =>
        input.value.trim() === '' ? 0 : input.valueAsNumber,
      );
      if (!values.every((value) => Number.isFinite(value))) {
        this.componentErrorEl.textContent = 'Enter valid origin numbers.';
        return;
      }
      origin = new Vector3(values[0], values[1], values[2]);
    }
    const axes = this.componentAxisInputs.map((row) =>
      row.map((input) => (input.value.trim() === '' ? Number.NaN : input.valueAsNumber)),
    );
    if (!axes.flat().every((value) => Number.isFinite(value))) {
      this.componentErrorEl.textContent = 'Enter valid axis numbers.';
      return;
    }
    const axisX = new Vector3(axes[0][0], axes[0][1], axes[0][2]);
    const axisY = new Vector3(axes[1][0], axes[1][1], axes[1][2]);
    const axisZ = new Vector3(axes[2][0], axes[2][1], axes[2][2]);
    if (axisX.lengthSq() < 1e-12 || axisY.lengthSq() < 1e-12 || axisZ.lengthSq() < 1e-12) {
      this.componentErrorEl.textContent = 'Each axis must point in a direction.';
      return;
    }
    if (Math.abs(new Matrix4().makeBasis(axisX, axisY, axisZ).determinant()) < 1e-9) {
      this.componentErrorEl.textContent = 'Axes must not be parallel.';
      return;
    }
    this.componentErrorEl.textContent = '';
    const name = this.componentNameInput.value.trim() || undefined;
    const glueMode = validGlueMode(this.componentGlueInput.value);
    const cutsOpening = this.componentCutsInput.checked;
    this.closeComponentDialog();
    this.createComponentFromSelection({
      name,
      origin,
      axes: { x: axisX, y: axisY, z: axisZ },
      glueMode,
      cutsOpening,
    });
  }

  private openReplaceDialog(ids?: number[]): void {
    const targetIds = ids ?? this.currentSelectedGroupIds();
    if (targetIds.length === 0) {
      this.flash('Select a component instance first.');
      return;
    }
    const definitions = [...this.scene.definitions.values()].filter((def) => def.isComponent);
    if (definitions.length === 0) {
      this.flash('No component definitions yet.');
      return;
    }
    this.replaceTargetIds = targetIds;
    this.replaceDefinitionSelect.replaceChildren();
    const selectedNode = this.scene.findGroup(targetIds[0]);
    for (const def of definitions) {
      const option = document.createElement('option');
      option.value = def.defId;
      option.textContent = `${def.name} (${this.scene.definitionUsageCount(def.defId)} placed)`;
      this.replaceDefinitionSelect.appendChild(option);
    }
    const alternative = definitions.find((def) => def.defId !== selectedNode?.defId);
    if (alternative) this.replaceDefinitionSelect.value = alternative.defId;
    this.replaceErrorEl.textContent = '';
    this.replaceDialog.classList.remove('hidden');
  }

  private closeReplaceDialog(): void {
    this.replaceDialog.classList.add('hidden');
    this.replaceTargetIds = [];
  }

  private confirmReplaceDialog(): void {
    const defId = this.replaceDefinitionSelect.value;
    if (!defId) {
      this.replaceErrorEl.textContent = 'Choose a component definition.';
      return;
    }
    const ids = [...this.replaceTargetIds];
    this.closeReplaceDialog();
    this.replaceSelectedComponent(defId, ids);
  }

  /** Rebuild the recursive group tree and component library in the Groups panel. */
  updateGroupsUI(): void {
    renderGroupsPanel({
      scene: this.scene,
      groupContextLabel: this.groupContextLabel,
      exitGroupBtn: this.exitGroupBtn,
      componentLibraryEl: this.componentLibraryEl,
      groupListEl: this.groupListEl,
      selectedGroupId: this.selectedGroupId,
      selectedGroupIds: this.selectedGroupIds,
      placeComponent: (defId) => this.placeComponent(defId),
      setGroupVisible: (id, visible) => this.setGroupVisible(id, visible),
      selectGroupNode: (id, additive) => this.selectGroupNode(id, additive),
      enterGroupFromPanel: (id) => this.enterGroupFromPanel(id),
      toggleGroupLock: (id) => this.toggleGroupLock(id),
      currentSelectedGroupIds: () => this.currentSelectedGroupIds(),
      makeUniqueSelected: (ids) => this.makeUniqueSelected(ids),
      openReplaceDialog: (ids) => this.openReplaceDialog(ids),
      convertSelectedGroupToComponent: (ids) => this.convertSelectedGroupToComponent(ids),
      applyArray: (ids) => this.applyArray(ids),
      ungroupGroup: (id) => this.ungroupGroup(id),
      renameGroup: (id, rawName) => this.renameGroup(id, rawName),
      updateGroupsUI: () => this.updateGroupsUI(),
    });
  }

  private saveCustomCategories(): void {
    writeStored(TEXTURE_CATEGORIES_KEY, JSON.stringify(this.customCategories));
  }

  private categoryNameError(raw: string, ignore?: string): string | null {
    const name = cleanCategoryName(raw);
    if (!name) return 'Enter a category name.';
    if (RESERVED_CATEGORIES.has(name.toLowerCase())) return 'That name is used by a built-in category.';
    if (
      this.customCategories.some(
        (category) => category !== ignore && category.toLowerCase() === name.toLowerCase(),
      )
    ) {
      return 'That category already exists.';
    }
    return null;
  }

  private ensureCustomCategory(raw: string): string {
    const name = cleanCategoryName(raw);
    if (!name) return DEFAULT_TEXTURE_CATEGORY;
    const lower = name.toLowerCase();
    if (RESERVED_CATEGORIES.has(lower)) return DEFAULT_TEXTURE_CATEGORY;
    const existing = this.customCategories.find((category) => category.toLowerCase() === lower);
    if (existing) return existing;
    this.customCategories.push(name);
    this.saveCustomCategories();
    return name;
  }

  private textureCategories(): string[] {
    return [DEFAULT_TEXTURE_CATEGORY, ...this.customCategories];
  }

  private updateCategoryOptions(): void {
    this.editCategoryOptions.replaceChildren();
    for (const category of this.textureCategories()) {
      const option = document.createElement('option');
      option.value = category;
      this.editCategoryOptions.appendChild(option);
    }
  }

  private persistTextureEntry(entry: TextureEntry): void {
    void saveStoredTexture({
      id: entry.id,
      name: entry.name,
      category: entry.category,
      tileWidth: entry.tileWidth,
      tileHeight: entry.tileHeight,
      lockTile: entry.lockTile,
      opacity: entry.opacity,
      tint: entry.tint,
      doubleSided: entry.doubleSided,
      cutout: entry.cutout,
      files: entry.files,
    });
  }

  private renderCategoryList(): void {
    this.categoryListEl.replaceChildren();
    if (this.customCategories.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'category-empty';
      empty.textContent = 'No custom categories yet. Add one above.';
      this.categoryListEl.appendChild(empty);
      return;
    }
    for (const category of this.customCategories) {
      const row = document.createElement('div');
      row.className = 'category-row';
      const input = document.createElement('input');
      input.type = 'text';
      input.value = category;
      input.autocomplete = 'off';
      input.setAttribute('aria-label', `Rename ${category}`);
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          this.renameCategory(category, input.value);
        }
      });
      const rename = document.createElement('button');
      rename.type = 'button';
      rename.textContent = 'Rename';
      rename.addEventListener('click', () => this.renameCategory(category, input.value));
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'danger';
      del.textContent = 'Delete';
      del.title = `Delete ${category} and move its textures to ${DEFAULT_TEXTURE_CATEGORY}`;
      del.addEventListener('click', () => this.deleteCategory(category));
      row.append(input, rename, del);
      this.categoryListEl.appendChild(row);
    }
  }

  private openCategoryDialog(): void {
    this.categoryNameInput.value = '';
    this.categoryErrorEl.textContent = '';
    this.renderCategoryList();
    this.categoryDialog.classList.remove('hidden');
    this.categoryNameInput.focus();
  }

  private closeCategoryDialog(): void {
    this.categoryDialog.classList.add('hidden');
  }

  private saveCategoryDialog(): void {
    const error = this.categoryNameError(this.categoryNameInput.value);
    if (error) {
      this.categoryErrorEl.textContent = error;
      return;
    }
    const name = cleanCategoryName(this.categoryNameInput.value);
    this.customCategories.push(name);
    this.saveCustomCategories();
    this.activeCategory = name;
    this.categoryNameInput.value = '';
    this.categoryErrorEl.textContent = '';
    this.updateTexturePaletteUI();
    this.renderCategoryList();
  }

  private renameCategory(oldName: string, rawName: string): void {
    const name = cleanCategoryName(rawName);
    if (name === oldName) {
      this.categoryErrorEl.textContent = '';
      return;
    }
    const error = this.categoryNameError(rawName, oldName);
    if (error) {
      this.categoryErrorEl.textContent = error;
      return;
    }
    const index = this.customCategories.indexOf(oldName);
    if (index === -1) return;
    this.customCategories[index] = name;
    this.saveCustomCategories();
    for (const entry of this.palette.entries.values()) {
      if (entry.kind !== 'texture' || entry.category !== oldName) continue;
      this.palette.updateTexture(entry.id, entry.name, entry.tileWidth, entry.tileHeight, entry.lockTile, name);
      this.persistTextureEntry(entry);
    }
    if (this.activeCategory === oldName) this.activeCategory = name;
    this.categoryErrorEl.textContent = '';
    this.updateTexturePaletteUI();
    this.renderCategoryList();
  }

  private deleteCategory(name: string): void {
    const index = this.customCategories.indexOf(name);
    if (index === -1) return;
    this.customCategories.splice(index, 1);
    this.saveCustomCategories();
    for (const entry of this.palette.entries.values()) {
      if (entry.kind !== 'texture' || entry.category !== name) continue;
      this.palette.updateTexture(
        entry.id,
        entry.name,
        entry.tileWidth,
        entry.tileHeight,
        entry.lockTile,
        DEFAULT_TEXTURE_CATEGORY,
      );
      this.persistTextureEntry(entry);
    }
    if (this.activeCategory === name) this.activeCategory = DEFAULT_TEXTURE_CATEGORY;
    this.categoryErrorEl.textContent = '';
    this.updateTexturePaletteUI();
    this.renderCategoryList();
  }

  private updateTexturePaletteUI(): void {
    renderTexturePalette({
      palette: this.palette,
      unitSystem: this.unitSystem,
      customCategories: this.customCategories,
      activeCategory: this.activeCategory,
      activeMaterialId: this.activeMaterialId,
      textureCategoriesEl: this.textureCategoriesEl,
      textureList: this.textureList,
      setActiveCategory: (category) => {
        this.activeCategory = category;
      },
      selectMaterial: (id) => {
        this.activeMaterialId = id;
        this.updateTexturePaletteUI();
        this.updateToolOptionsUI();
      },
      openTextureEdit: (id) => this.openTextureEdit(id),
      removeTexture: (id) => this.removeTexture(id),
      updateCategoryOptions: () => this.updateCategoryOptions(),
      refresh: () => this.updateTexturePaletteUI(),
    });
  }

  private async loadSavedTextures(): Promise<void> {
    const saved = await loadStoredTextures();
    let changed = false;
    for (const item of saved) {
      if (this.palette.entries.has(item.id) || !item.files?.baseColor) continue;
      const urls = {} as TextureUrls;
      for (const key of TEXTURE_MAP_KEYS) {
        const file = item.files[key];
        if (file) urls[key] = URL.createObjectURL(file);
      }
      if (!urls.baseColor) continue;
      const storedCategory = typeof item.category === 'string' ? item.category : DEFAULT_TEXTURE_CATEGORY;
      const category = this.ensureCustomCategory(storedCategory);
      const tileWidth = clampTileSize(item.tileWidth, 24);
      const tileHeight = item.lockTile ? tileWidth : clampTileSize(item.tileHeight, 24);
      this.palette.addTexture({
        kind: 'texture',
        id: item.id,
        name: item.name,
        category,
        tileWidth,
        tileHeight,
        lockTile: item.lockTile,
        urls,
        files: item.files,
        opacity: item.opacity,
        tint: item.tint,
        doubleSided: item.doubleSided,
        cutout: item.cutout,
      });
      changed = true;
    }
    if (changed) {
      this.updateTexturePaletteUI();
      this.rebuild();
    }
  }

  private openImportDialog(): void {
    showImportDialog(this.importDialogHost());
  }

  private closeImportDialog(): void {
    hideImportDialog(this.importDialogHost());
  }

  private previewImportFiles(): void {
    previewImportDialogFiles(this.importDialogHost());
  }

  private confirmImportDialog(): void {
    confirmImportDialogChanges(this.importDialogHost());
  }

  private importDialogHost(): ImportDialogHost {
    return {
      importDialog: this.importDialog,
      importFilesInput: this.importFilesInput,
      importSetsEl: this.importSetsEl,
      importErrorEl: this.importErrorEl,
      palette: this.palette,
      unitSystem: this.unitSystem,
      defaultTileWidth: this.defaultTileWidth,
      defaultTileHeight: this.defaultTileHeight,
      state: this.importDialogState,
      activeCategory: this.activeCategory,
      setActiveCategory: (category) => {
        this.activeCategory = category;
      },
      setActiveMaterialId: (id) => {
        this.activeMaterialId = id;
      },
      ensureCustomCategory: (raw) => this.ensureCustomCategory(raw),
      persistTextureEntry: (entry) => this.persistTextureEntry(entry),
      categories: () => this.textureCategories(),
      updateTexturePaletteUI: () => this.updateTexturePaletteUI(),
      rebuild: () => this.rebuild(),
      setTexturePanelOpen: (open) => this.setTexturePanelOpen(open),
    };
  }

  private renderEditMaps(entry: TextureEntry): void {
    this.editMapsEl.replaceChildren();
    for (const key of TEXTURE_MAP_KEYS) {
      const row = document.createElement('div');
      row.className = 'edit-map';
      const top = document.createElement('div');
      top.className = 'edit-map-top';
      const label = document.createElement('span');
      label.className = 'edit-map-label';
      label.textContent = TEXTURE_MAP_LABELS[key];
      const actions = document.createElement('div');
      actions.className = 'edit-map-actions';
      const pending = this.pendingMapFiles.get(key);
      const removed = this.pendingRemovedMaps.has(key);
      const hasExisting = !!entry.urls[key];
      const hasCurrent = (hasExisting || !!pending) && !removed;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'edit-map-btn';
      button.textContent = hasCurrent ? 'Replace' : 'Add';
      button.setAttribute('aria-label', `${hasCurrent ? 'Replace' : 'Add'} ${TEXTURE_MAP_LABELS[key]} image`);
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = 'image/*';
      input.className = 'edit-map-input';
      input.addEventListener('change', () => {
        const file = input.files?.[0];
        if (!file) return;
        this.pendingRemovedMaps.delete(key);
        this.pendingMapFiles.set(key, file);
        this.renderEditMaps(entry);
      });
      button.addEventListener('click', () => input.click());
      actions.appendChild(button);
      if (key !== 'baseColor' && hasCurrent) {
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'edit-map-btn danger';
        remove.textContent = 'Remove';
        remove.setAttribute('aria-label', `Remove ${TEXTURE_MAP_LABELS[key]} image`);
        remove.addEventListener('click', () => {
          this.pendingMapFiles.delete(key);
          if (hasExisting) this.pendingRemovedMaps.add(key);
          this.renderEditMaps(entry);
        });
        actions.appendChild(remove);
      }
      top.append(label, actions);
      const fileEl = document.createElement('span');
      fileEl.className = `edit-map-file${pending ? ' pending' : removed ? ' removed' : ''}`;
      const currentFile = entry.files[key];
      const currentName = currentFile && 'name' in currentFile && typeof currentFile.name === 'string'
        ? currentFile.name
        : hasExisting
          ? 'Current image'
          : 'None';
      const displayName = pending ? `${pending.name} (new)` : removed ? 'Will be removed' : currentName;
      fileEl.textContent = displayName;
      fileEl.title = displayName;
      row.append(top, fileEl, input);
      this.editMapsEl.appendChild(row);
    }
  }

  private updateEditTileUnitUI(): void {
    this.editUnitInput.value = this.editTileUnit;
    const suffix = tileUnitSuffix(this.editTileUnit);
    this.editWidthLabel.textContent = `Width (${suffix})`;
    this.editHeightLabel.textContent = `Height (${suffix})`;
    applyTileUnitInput(this.editWidthInput, this.editTileUnit);
    applyTileUnitInput(this.editHeightInput, this.editTileUnit);
  }

  private populateEditUnitOptions(): void {
    populateUnitSelect(
      this.editUnitInput,
      tileUnitsForSystem(this.unitSystem),
      tileUnitLabel,
      this.editTileUnit,
    );
    this.editTileUnit = this.editUnitInput.value as TileUnit;
  }

  private changeEditTileUnit(unit: TileUnit): void {
    if (unit === this.editTileUnit) return;
    const oldUnit = this.editTileUnit;
    const width = fromDisplayTileSize(this.editWidthInput.valueAsNumber, oldUnit);
    const height = fromDisplayTileSize(this.editHeightInput.valueAsNumber, oldUnit);
    this.editTileUnit = unit;
    if (Number.isFinite(width) && width > 0) {
      this.editWidthInput.value = formatTileSize(clampTileSize(width, 24), unit);
    }
    if (Number.isFinite(height) && height > 0) {
      this.editHeightInput.value = formatTileSize(clampTileSize(height, 24), unit);
    }
    this.updateEditTileUnitUI();
  }

  private openTextureEdit(id: string): void {
    const entry = this.palette.entries.get(id);
    if (!entry || entry.kind !== 'texture') return;
    this.editingTextureId = id;
    this.pendingMapFiles.clear();
    this.pendingRemovedMaps.clear();
    this.editTitleEl.textContent = `Edit Texture: ${entry.name}`;
    this.editNameInput.value = entry.name;
    this.editTileUnit = defaultTileUnitForSystem(this.unitSystem);
    this.populateEditUnitOptions();
    this.editWidthInput.value = formatTileSize(entry.tileWidth, this.editTileUnit);
    this.editHeightInput.value = formatTileSize(entry.tileHeight, this.editTileUnit);
    this.updateEditTileUnitUI();
    this.editLockInput.checked = entry.lockTile;
    this.editCategoryInput.value = entry.category;
    this.updateCategoryOptions();
    this.renderEditMaps(entry);
    this.editDialog.classList.remove('hidden');
  }

  private closeTextureEdit(): void {
    this.editDialog.classList.add('hidden');
    this.editingTextureId = null;
    this.pendingMapFiles.clear();
    this.pendingRemovedMaps.clear();
    this.editMapsEl.replaceChildren();
  }

  private saveTextureEdit(): void {
    const id = this.editingTextureId;
    if (!id) return;
    const entry = this.palette.entries.get(id);
    if (!entry || entry.kind !== 'texture') {
      this.closeTextureEdit();
      return;
    }
    const name = this.editNameInput.value.trim() || entry.name;
    const lockTile = this.editLockInput.checked;
    const tileWidth = clampTileSize(
      fromDisplayTileSize(this.editWidthInput.valueAsNumber, this.editTileUnit),
      entry.tileWidth,
    );
    const tileHeight = lockTile
      ? tileWidth
      : clampTileSize(
          fromDisplayTileSize(this.editHeightInput.valueAsNumber, this.editTileUnit),
          entry.tileHeight,
        );
    const category = this.ensureCustomCategory(this.editCategoryInput.value);
    this.palette.updateTexture(id, name, tileWidth, tileHeight, lockTile, category);
    for (const key of this.pendingRemovedMaps) {
      const oldUrl = entry.urls[key];
      if (this.palette.removeTextureMap(id, key) && oldUrl) {
        URL.revokeObjectURL(oldUrl);
      }
    }
    for (const [key, file] of this.pendingMapFiles) {
      const oldUrl = entry.urls[key];
      const newUrl = URL.createObjectURL(file);
      if (this.palette.replaceTextureMap(id, key, newUrl, file)) {
        if (oldUrl && oldUrl !== newUrl) URL.revokeObjectURL(oldUrl);
      } else {
        URL.revokeObjectURL(newUrl);
      }
    }
    this.persistTextureEntry(entry);
    this.closeTextureEdit();
    this.updateTexturePaletteUI();
    this.rebuild();
  }

  private removeTexture(id: string): void {
    const entry = this.palette.entries.get(id);
    if (!entry || entry.kind !== 'texture') return;
    for (const url of Object.values(entry.urls)) {
      if (url) URL.revokeObjectURL(url);
    }
    void deleteStoredTexture(id);
    this.palette.remove(id);
    if (this.activeMaterialId === id) this.activeMaterialId = null;
    const changed = this.commitScene('Remove Texture', (scene) => {
      const clearMesh = (mesh: Model): void => {
        for (const face of mesh.faces.values()) if (face.materialId === id) face.materialId = null;
      };
      clearMesh(scene.root.mesh);
      for (const def of scene.definitions.values()) clearMesh(def.mesh);
      const clearNodes = (nodes: Iterable<SceneNode>): void => {
        for (const node of nodes) {
          if (node.defaultMaterial === id) node.defaultMaterial = null;
          clearNodes(node.children);
        }
      };
      clearNodes(scene.root.children);
      for (const def of scene.definitions.values()) clearNodes(def.children);
    });
    if (!changed) this.rebuild();
    this.updateTexturePaletteUI();
  }

  hideTip(): void {
    this.measureTip.classList.add('hidden');
  }

  /** Show a small symbol beside the cursor for an active modifier. */
  showModifierBadge(symbol: string): void {
    this.modifierBadge.textContent = symbol;
    this.modifierBadge.classList.remove('hidden');
    this.updateModifierBadgePosition();
  }

  hideModifierBadge(): void {
    this.modifierBadge.classList.add('hidden');
  }

  private updateModifierBadgePosition(): void {
    this.modifierBadge.style.left = `${this.mouse.x}px`;
    this.modifierBadge.style.top = `${this.mouse.y}px`;
  }

  /* ------------------------------ Model ------------------------------- */

  /**
   * Apply a change to the active group's mesh. The whole scene is snapshotted
   * so undo/redo restores groups, transforms and the active context too.
   */
  commit(_label: string, fn: (m: Model) => void): boolean {
    this.endPaintStroke();
    const before = this.snapshotScene();
    const next = this.scene.clone();
    const activeId = this.scene.activeGroup.id;
    const active = next.findGroup(activeId) ?? next.root;
    fn(active.mesh);
    active.mesh.prune();
    const current = next.serialize();
    if (current === before) return false;
    return this.applySceneChange(next, before, current);
  }

  /** Apply a change to a copy of the whole scene (groups, transforms, visibility). */
  commitScene(_label: string, fn: (scene: Scene) => void): boolean {
    this.endPaintStroke();
    const before = this.snapshotScene();
    const next = this.scene.clone();
    fn(next);
    const current = next.serialize();
    if (current === before) return false;
    return this.applySceneChange(next, before, current);
  }

  private applySceneChange(next: Scene, before: string, current?: string): boolean {
    this.scene = next;
    const currentState = current ?? next.serialize();
    this.sceneState = currentState;
    this.updateUnsavedChanges(before, currentState);
    this.history.record(before);
    this.clearInference();
    this.selection = emptySelection();
    this.selectedGroupId = null;
    this.selectedGroupIds = [];
    this.rebuild();
    this.updateHistoryButtons();
    return true;
  }

  /** Texture angle in radians for the next paint stroke. */
  private paintRotationRadians(): number {
    const degrees = Number.isFinite(this.paintRotation) ? this.paintRotation : 0;
    return (degrees * Math.PI) / 180;
  }

  private isTextureMaterial(materialId: string | null): boolean {
    return materialId !== null && this.palette.entries.get(materialId)?.kind === 'texture';
  }

  /** Store or clear the paint-bucket angle used by a face's auto UVs. */
  private setFacePaintRotation(face: Face, radians: number): void {
    // Manual and imported projected textures keep their own transform.
    if (face.uvProjected === true || (face.uvTransform && face.uvAuto !== true)) {
      delete face.uvAutoRotation;
      return;
    }
    if (Number.isFinite(radians) && Math.abs(normalizeRadians(radians)) > 1e-9) {
      face.uvAutoRotation = radians;
    } else {
      delete face.uvAutoRotation;
    }
  }

  private setPaintRotation(rawDegrees: number, normalizeInput: boolean): void {
    if (!Number.isFinite(rawDegrees)) return;
    const clamped = Math.max(-360, Math.min(360, rawDegrees));
    this.paintRotation = clamped === 0 ? 0 : clamped;
    writeStored(PAINT_ROTATION_KEY, String(this.paintRotation));
    if (normalizeInput && this.paintRotationInput) {
      this.paintRotationInput.value = String(Number(this.paintRotation.toFixed(4)));
    }
  }

  /** Paint one face. All faces painted during one drag share one undo step. */
  paintFace(faceId: number, materialId: string | null): void {
    this.paintFaces([faceId], materialId);
  }

  /** Paint several faces in one step. All faces painted during one drag share one undo step. */
  paintFaces(faceIds: readonly number[], materialId: string | null): void {
    let changed = false;
    const texture = this.isTextureMaterial(materialId);
    const strokeRotation =
      this.paintStroke && Number.isFinite(this.paintStroke.rotation)
        ? this.paintStroke.rotation
        : this.paintRotationRadians();
    const desiredRotation = texture ? normalizeRadians(strokeRotation) : 0;
    for (const faceId of new Set(faceIds)) {
      const face = this.model.faces.get(faceId);
      if (!face) continue;
      const materialChanged = face.materialId !== materialId;
      const manual = face.uvProjected === true || (!!face.uvTransform && face.uvAuto !== true);
      const rotationChanged =
        !manual && !sameRadians(normalizeRadians(face.uvAutoRotation ?? 0), desiredRotation);
      if (!materialChanged && !rotationChanged) continue;
      if (!this.paintStroke) {
        this.paintStroke = { before: this.snapshotScene(), rotation: this.paintRotationRadians() };
        this.paintStrokeFaces.clear();
      }
      const faceRotation = texture ? normalizeRadians(this.paintStroke.rotation) : 0;
      face.materialId = materialId;
      this.setFacePaintRotation(face, faceRotation);
      this.paintStrokeFaces.add(faceId);
      changed = true;
    }
    if (!changed) return;
    this.sceneState = undefined;
    this.setUnsavedChanges(true);
    this.rebuild();
  }

  /** Record one undo step when a paint drag ends. */
  endPaintStroke(): void {
    const stroke = this.paintStroke;
    const faces = new Set(this.paintStrokeFaces);
    this.paintStroke = null;
    this.paintStrokeFaces.clear();
    if (!stroke) return;
    if (faces.size > 0 && this.ensureAutoUvs(this.model, this.scene.activeGroup, faces)) {
      this.rebuild();
    }
    const current = this.scene.serialize();
    this.sceneState = current;
    if (current !== stroke.before) {
      this.history.record(stroke.before);
      this.updateHistoryButtons();
    }
    this.updateUnsavedChanges(stroke.before, current);
  }

  private textureMaterialIds(): Set<string> {
    const ids = new Set<string>();
    for (const entry of this.palette.entries.values()) {
      if (entry.kind === 'texture') ids.add(entry.id);
    }
    return ids;
  }

  private ensureAutoUvs(
    model: Model,
    node: GroupNode,
    onlyFaces?: ReadonlySet<number>,
    textureIds: ReadonlySet<string> = this.textureMaterialIds(),
  ): boolean {
    if (textureIds.size === 0 || model.faces.size === 0) return false;
    const index = new ModelIndex(model);
    const changed = assignAutoPaintedUvs(model, index, {
      materialOf: (face) => faceMaterial(face, node),
      textureMaterialIds: textureIds,
      onlyFaces,
    });
    return changed.length > 0;
  }

  private ensureSceneAutoUvs(scene: Scene, onlyFaces?: ReadonlySet<number>): boolean {
    const textureIds = this.textureMaterialIds();
    if (textureIds.size === 0) return false;
    let changed = false;
    const visit = (node: GroupNode): void => {
      if (this.ensureAutoUvs(node.mesh, node, onlyFaces, textureIds)) changed = true;
      for (const child of node.children) visit(child);
    };
    visit(scene.root);
    return changed;
  }

  /** Add a model's geometry transformed into target, optionally mapping pick faces. */
  private addToCombinedModel(
    target: Model,
    source: Model,
    transform: Matrix4,
    faceMap: Map<number, { groupId: number; localFaceId: number }> | null,
    groupId: number,
  ): Map<number, number> {
    const map = new Map<number, number>();
    for (const v of source.vertices.values()) {
      const p = new Vector3(v.x, v.y, v.z).applyMatrix4(transform);
      map.set(v.id, target.addVertex({ x: p.x, y: p.y, z: p.z }));
    }
    for (const face of source.faces.values()) {
      const loops = face.loops.map((loop) => loop.map((id) => map.get(id)!));
      const newId = target.addFace(loops, face.smooth, face.smoothness, face.materialId);
      if (faceMap) {
        faceMap.set(newId, { groupId, localFaceId: face.id });
      }
    }
    for (const [a, b] of source.looseEdges) {
      target.addLooseEdge(map.get(a)!, map.get(b)!);
    }
    return map;
  }

  /** Local face id in the active mesh for a snap-index face, or null if it is in another group. */
  activeFaceIdForSnap(faceId: number): number | null {
    const info = this.snapFaceMap.get(faceId);
    if (!info || info.groupId !== this.scene.activeGroup.id) return null;
    return this.model.faces.has(info.localFaceId) ? info.localFaceId : null;
  }

  private buildSceneCaches(
    activeVisible: { model: Model; hiddenEdgeKeys: Set<string> },
    activeIndex: ModelIndex,
  ): RenderNode[] {
    const nodes: RenderNode[] = [];
    const active = this.scene.activeGroup;
    const materialsFor = (node: GroupNode, model: Model): Map<number, string | null> | null => {
      let hasPaletteMaterial = false;
      for (const face of model.faces.values()) {
        const id = faceMaterial(face, node);
        if (id !== null && this.palette.entries.has(id)) {
          hasPaletteMaterial = true;
          break;
        }
      }
      if (!hasPaletteMaterial) return null;
      const materials = new Map<number, string | null>();
      for (const face of model.faces.values()) {
        materials.set(face.id, faceMaterial(face, node));
      }
      return materials;
    };

    this.pickFaceMap.clear();
    this.activePickFaceMap.clear();
    this.snapFaceMap.clear();

    // A lone root group has the same geometry for drawing, picking and snapping.
    // Reuse the active index instead of copying and indexing the mesh three times.
    const root = this.scene.root;
    const rootTransform = root.localTransform.elements;
    const rootIsIdentity =
      rootTransform[0] === 1 && rootTransform[1] === 0 && rootTransform[2] === 0 && rootTransform[3] === 0 &&
      rootTransform[4] === 0 && rootTransform[5] === 1 && rootTransform[6] === 0 && rootTransform[7] === 0 &&
      rootTransform[8] === 0 && rootTransform[9] === 0 && rootTransform[10] === 1 && rootTransform[11] === 0 &&
      rootTransform[12] === 0 && rootTransform[13] === 0 && rootTransform[14] === 0 && rootTransform[15] === 1;
    if (
      active === root &&
      active.visible &&
      active.children.length === 0 &&
      arrayCopyCount(active) === 1 &&
      active.hiddenFaces.size === 0 &&
      active.hiddenEdges.size === 0 &&
      rootIsIdentity
    ) {
      for (const faceId of activeIndex.faces.keys()) {
        const info = { groupId: active.id, localFaceId: faceId };
        this.pickFaceMap.set(faceId, info);
        this.snapFaceMap.set(faceId, info);
      }
      this.pickIndex = activeIndex;
      this.activePickIndex = activeIndex;
      this.snapIndex = activeIndex;
      return [
        {
          index: activeIndex,
          transform: new Matrix4(),
          materials: materialsFor(active, activeVisible.model),
          dimmed: false,
        },
      ];
    }

    const inActiveSubtree = new Set<number>();
    const markSubtree = (node: GroupNode): void => {
      inActiveSubtree.add(node.id);
      for (const child of node.children) markSubtree(child);
    };
    if (active !== root) markSubtree(active);
    const restrictPickToActive = active !== root;

    const pickModel = new Model();
    const activePickModel = new Model();
    const snapModel = new Model();
    const snapHiddenEdges = new Set<string>();

    const renderData = new Map<
      number,
      {
        index: ModelIndex;
        materials: Map<number, string | null> | null;
        model: Model;
        hiddenEdgeKeys: Set<string>;
      }
    >();
    renderData.set(active.id, {
      index: activeIndex,
      materials: materialsFor(active, activeVisible.model),
      model: activeVisible.model,
      hiddenEdgeKeys: activeVisible.hiddenEdgeKeys,
    });
    const dataFor = (node: GroupNode) => {
      let data = renderData.get(node.id);
      if (!data) {
        const visible = visibleMeshForNode(node);
        const index = new ModelIndex(visible.model);
        filterHiddenEdgesFromIndex(index, visible.hiddenEdgeKeys);
        data = {
          index,
          materials: materialsFor(node, visible.model),
          model: visible.model,
          hiddenEdgeKeys: visible.hiddenEdgeKeys,
        };
        renderData.set(node.id, data);
      }
      return data;
    };
    const visit = (node: GroupNode, parentWorld: Matrix4): void => {
      if (!node.visible) return;
      const { index, materials, model, hiddenEdgeKeys } = dataFor(node);
      const dimmed = active !== root && !inActiveSubtree.has(node.id);
      const count = arrayCopyCount(node);
      for (let i = 0; i < count; i++) {
        const local = arrayCopyLocalTransform(node, i);
        const world = parentWorld.clone().multiply(local);
        nodes.push({ index, transform: world, materials, dimmed });
        this.addToCombinedModel(pickModel, model, world, this.pickFaceMap, node.id);
        if (restrictPickToActive && inActiveSubtree.has(node.id)) {
          this.addToCombinedModel(activePickModel, model, world, this.activePickFaceMap, node.id);
        }
        const snapTransform = this.activeInverse.clone().multiply(world);
        const snapMap = this.addToCombinedModel(
          snapModel,
          model,
          snapTransform,
          this.snapFaceMap,
          node.id,
        );
        for (const key of hiddenEdgeKeys) {
          const [a, b] = key.split('-').map(Number);
          const ta = snapMap.get(a);
          const tb = snapMap.get(b);
          if (ta !== undefined && tb !== undefined) snapHiddenEdges.add(edgeKey(ta, tb));
        }
        for (const child of node.children) visit(child, world);
      }
    };
    visit(root, new Matrix4());
    this.pickIndex = new ModelIndex(pickModel);
    this.activePickIndex = restrictPickToActive ? new ModelIndex(activePickModel) : this.pickIndex;
    this.snapIndex = new ModelIndex(snapModel);
    filterHiddenEdgesFromIndex(this.snapIndex, snapHiddenEdges);
    return nodes;
  }

  private syncLocalCamera(): void {
    const camera = this.view.camera;
    camera.updateMatrixWorld();
    this.view.updateDepthRange?.();
    const local = this.localCamera;
    local.fov = camera.fov;
    local.aspect = camera.aspect;
    local.near = camera.near;
    local.far = camera.far;
    local.zoom = camera.zoom;
    local.up.copy(camera.up);
    local.projectionMatrix.copy(camera.projectionMatrix);
    local.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    local.matrixAutoUpdate = false;
    local.matrixWorldAutoUpdate = false;
    local.matrixWorld.copy(this.activeInverse).multiply(camera.matrixWorld);
    local.matrix.copy(local.matrixWorld);
    local.matrixWorldInverse.copy(local.matrixWorld).invert();
  }

  rebuild(): void {
    const active = this.scene.activeGroup;
    this.activeWorld.copy(active.worldTransform());
    this.activeInverse.copy(this.activeWorld).invert();
    this.syncLocalCamera();
    const activeVisible = visibleMeshForNode(active);
    this.index = new ModelIndex(activeVisible.model);
    filterHiddenEdgesFromIndex(this.index, activeVisible.hiddenEdgeKeys);
    const nodes = this.buildSceneCaches(activeVisible, this.index);
    this.view.setActiveTransform(this.activeWorld);
    this.view.updateScene(nodes);
    this.view.setSelection(this.index, this.selection);
    this.updateGroupBox();
    this.updatePivotMarker();
    this.updateToolOptionsUI();
    this.updateGroupsUI();
  }

  setSelection(sel: SelectionView): void {
    this.selection = sel;
    this.selectedGroupId = null;
    this.selectedGroupIds = [];
    this.view.setSelection(this.index, sel);
    this.view.setGroupBox(null);
    this.updatePivotMarker();
    this.updateToolOptionsUI();
    this.updateGroupsUI();
  }

  /** Flip every red back face that is visible from the current view. */
  flipAllBackFaces(): void {
    const ids = visibleBackFaceIds(this.index, this.localCamera);
    if (ids.length === 0) {
      this.flash('No back faces are visible.');
      return;
    }
    this.commit('Flip Back Faces', (m) => {
      for (const id of ids) flipFace(m, id);
    });
  }

  /** Make every face of each closed solid point outward, including hidden faces. */
  orientOutward(): void {
    const changed = this.commit('Orient Outward', (m) => {
      orientClosedSolidsOutward(m);
    });
    if (!changed) this.flash('No closed solids need repair.');
  }

  /** Fill selected closed edge loops with flat faces in one undo step. */
  fillSelection(): boolean {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    const edges = this.selection.edges.map(([a, b]): [number, number] => [a, b]);
    if (edges.length === 0) {
      this.flash(FILL_ERROR_MESSAGES['no-edges']);
      return false;
    }
    const viewDir = this.localCamera.getWorldDirection(new Vector3());
    const newFaceIds: number[] = [];
    let failure: FillFailure | null = null;
    const changed = this.commit('Fill', (m) => {
      const result = fillFromEdges(m, edges, viewDir);
      if (result.error) {
        failure = result.error;
        return;
      }
      newFaceIds.push(...result.faceIds);
    });
    if (!changed) {
      this.flash(FILL_ERROR_MESSAGES[failure ?? 'not-closed']);
      return false;
    }
    if (newFaceIds.length > 0) this.setSelection({ faces: newFaceIds, edges: [] });
    return true;
  }

  /** True when the current selection of faces, edges, or child groups can be hidden. */
  hasHideSelection(): boolean {
    return (
      this.selection.faces.length > 0 ||
      this.selection.edges.length > 0 ||
      this.selectedChildGroupIds().length > 0
    );
  }

  /** Hide selected faces, edges, and child groups in one undo step. */
  hideSelection(): boolean {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    const faces = [...this.selection.faces];
    const edges = this.selection.edges.map(([a, b]): [number, number] => [a, b]);
    const groupIds = this.selectedChildGroupIds();
    if (faces.length === 0 && edges.length === 0 && groupIds.length === 0) return false;
    return this.commitScene('Hide', (scene) => {
      if (faces.length > 0 || edges.length > 0) {
        hideNodeGeometry(scene.activeGroup, faces, edges);
      }
      for (const id of groupIds) {
        const node = scene.findGroup(id);
        if (node && node !== scene.root) node.visible = false;
      }
    });
  }

  /** Hide faces or edges in the active mesh. */
  hideActiveGeometry(
    faces: readonly number[],
    edges: readonly [number, number][],
  ): boolean {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    if (faces.length === 0 && edges.length === 0) return false;
    return this.commitScene('Hide Geometry', (scene) => {
      hideNodeGeometry(scene.activeGroup, faces, edges);
    });
  }

  /** Show every hidden group, face, and edge. */
  unhideAll(): boolean {
    if (hiddenSceneItemCount(this.scene) === 0) {
      this.flash('Nothing is hidden.');
      return false;
    }
    const changed = this.commitScene('Unhide All', (scene) => {
      unhideAllScene(scene);
    });
    if (changed) this.showHint(this.activeTool.hint);
    return changed;
  }

  /** Make the selected faces smooth or flat shaded. */
  setFaceShading(smooth: boolean): void {
    const faces = [...this.selection.faces];
    if (faces.length === 0) {
      this.flash('Select one or more faces first.');
      return;
    }
    const keep = this.selection;
    const changed = this.commit('Shade', (m) => {
      for (const id of faces) {
        const face = m.faces.get(id);
        if (face) face.smooth = smooth;
      }
    });
    if (changed) this.setSelection(keep);
    this.updateToolOptionsUI();
  }

  /** Smooth faces in the current selection. */
  private selectedSmoothFaces(): Face[] {
    return this.selection.faces
      .map((id) => this.model.faces.get(id))
      .filter((face): face is Face => face?.smooth === true);
  }

  /** Live update of the selected smooth faces while the Smoothness slider moves. */
  private previewFaceSmoothness(value: number): void {
    const faces = this.selectedSmoothFaces();
    if (faces.length === 0) {
      this.updateToolOptionsUI();
      return;
    }
    this.view.setSelectionPreview(true);
    if (!this.shadeDrag) this.shadeDrag = { before: this.snapshotScene() };
    const active = this.scene.activeGroup;
    const next = active.mesh.clone();
    for (const face of faces) {
      const copy = next.faces.get(face.id);
      if (copy) copy.smoothness = value;
    }
    active.mesh = next;
    this.sceneState = undefined;
    this.setUnsavedChanges(true);
    this.rebuild();
  }

  /** Record one undo step when a Smoothness slider drag ends. */
  private finishFaceSmoothness(): void {
    this.view.setSelectionPreview(false);
    const drag = this.shadeDrag;
    this.shadeDrag = null;
    if (!drag) return;
    const current = this.scene.serialize();
    this.sceneState = current;
    if (current !== drag.before) {
      this.history.record(drag.before);
      this.updateHistoryButtons();
    }
    this.updateUnsavedChanges(drag.before, current);
  }

  /** Bounding box of a group in the active context's local coordinates. */
  groupBoundsInActive(group: GroupNode): { min: Vector3; max: Vector3; center: Vector3; size: Vector3 } | null {
    const box = group.localBounds();
    if (!box) return null;
    const transform = this.activeInverse.clone().multiply(group.worldTransform());
    const min = new Vector3(Infinity, Infinity, Infinity);
    const max = new Vector3(-Infinity, -Infinity, -Infinity);
    for (const corner of boxCorners(box)) {
      corner.applyMatrix4(transform);
      min.min(corner);
      max.max(corner);
    }
    return {
      min,
      max,
      center: min.clone().add(max).multiplyScalar(0.5),
      size: max.clone().sub(min),
    };
  }

  /** Pivot point in active-context local space for the current face or group selection. */
  resolveCurrentPivot(): Vector3 | null {
    const group = this.selectedGroup;
    if (group) {
      if (this.pivotMode === 'origin') return new Vector3();
      if (this.pivotMode === 'point') return this.pivotPoint ? this.pivotPoint.clone() : null;
      return this.groupBoundsInActive(group)?.center ?? null;
    }
    return resolvePivot(this.model, this.selection, this.pivotMode, this.pivotPoint);
  }

  private updateGroupBox(): void {
    const group = this.selectedGroup;
    if (group) this.drawGroupBox(group);
    else this.view.setGroupBox(null);
  }

  private drawGroupBox(group: GroupNode): void {
    const box = group.localBounds();
    if (!box) {
      this.view.setGroupBox(null);
      return;
    }
    const world = group.worldTransform();
    const corners = boxCorners(box).map((corner) => corner.applyMatrix4(world));
    const edges = [
      [0, 1], [2, 3], [4, 5], [6, 7],
      [0, 2], [1, 3], [4, 6], [5, 7],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const positions: number[] = [];
    for (const [a, b] of edges) {
      positions.push(corners[a].x, corners[a].y, corners[a].z, corners[b].x, corners[b].y, corners[b].z);
    }
    this.view.setGroupBox(new Float32Array(positions));
  }

  /** Show a hover box for one group, or restore the selected group box. */
  previewGroupBox(group: GroupNode | null): void {
    if (group) this.drawGroupBox(group);
    else this.updateGroupBox();
  }

  /** Show a temporary pivot marker for the active tool, or restore the normal one with null. */
  setToolPivot(point: Vector3 | null): void {
    this.toolPivot = point ? point.clone() : null;
    this.updatePivotMarker();
  }

  private updatePivotMarker(): void {
    const active = this.activeTool.id === 'rotate' || this.activeTool.id === 'scale';
    if (!active || this.pickingPivot) {
      this.view.setPivot(null);
      return;
    }
    this.view.setPivot(this.toolPivot ?? this.resolveCurrentPivot());
  }

  /** World point on the model under the cursor, used as the orbit pivot. */
  private pickOrbitPointAt(clientX: number, clientY: number): Vector3 | null {
    this.view.camera.updateMatrixWorld();
    const ray = rayFromClient(clientX, clientY, this.view.camera, this.vp);
    const active = this.scene.activeGroup;
    const hit =
      (active !== this.scene.root ? raycastFaces(this.activePickIndex, ray) : null) ??
      raycastFaces(this.pickIndex, ray);
    return hit ? hit.point.clone() : null;
  }

  /** Classify what the world ray hits relative to the active context. */
  pickSceneAt(
    clientX: number,
    clientY: number,
  ): { kind: 'child' | 'active' | 'outside' | 'none'; group?: GroupNode } {
    this.view.camera.updateMatrixWorld();
    const ray = rayFromClient(clientX, clientY, this.view.camera, this.vp);
    const active = this.scene.activeGroup;
    const pickNode = (
      index: ModelIndex,
      faces: ReadonlyMap<number, { groupId: number }>,
    ): GroupNode | null => {
      const hit = raycastFaces(index, ray);
      const info = hit ? faces.get(hit.faceId) : undefined;
      return info ? this.scene.findGroup(info.groupId) ?? null : null;
    };
    // Prefer active-subtree hits so dimmed outer geometry does not block picking inside.
    const node =
      (active !== this.scene.root
        ? pickNode(this.activePickIndex, this.activePickFaceMap)
        : null) ?? pickNode(this.pickIndex, this.pickFaceMap);
    if (!node) return { kind: 'none' };
    if (node === active) return { kind: 'active' };
    let child = node;
    while (child.parent && child.parent !== active) child = child.parent;
    return child.parent === active
      ? { kind: 'child', group: child }
      : { kind: 'outside' };
  }

  /** Top-level child group of the active context under the cursor, if any. */
  pickChildGroup(clientX: number, clientY: number): GroupNode | null {
    const hit = this.pickSceneAt(clientX, clientY);
    return hit.kind === 'child' && hit.group ? hit.group : null;
  }

  /** Top-level child group of the active context fully inside the screen rectangle. */
  childGroupInSelectionRect(ax: number, ay: number, bx: number, by: number): GroupNode | null {
    return childGroupInRect(
      this.scene.activeGroup.children,
      this.activeInverse,
      this.localCamera,
      this.vp,
      ax,
      ay,
      bx,
      by,
    );
  }

  /** True when the pointer is outside the screen bounds of the active group. */
  isOutsideActiveGroupAt(clientX: number, clientY: number): boolean {
    const group = this.scene.activeGroup;
    if (group === this.scene.root) return false;
    const box = group.localBounds();
    if (!box) return true;
    const world = group.worldTransform();
    const rect = this.view.canvas.getBoundingClientRect();
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const corner of boxCorners(box)) {
      const p = corner.applyMatrix4(world).project(this.view.camera);
      const x = rect.left + (p.x * 0.5 + 0.5) * rect.width;
      const y = rect.top + (-p.y * 0.5 + 0.5) * rect.height;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    return clientX < minX || clientX > maxX || clientY < minY || clientY > maxY;
  }

  private onDoubleClick(e: MouseEvent): void {
    this.mouse.x = e.clientX;
    this.mouse.y = e.clientY;
    const hit = this.pickSceneAt(e.clientX, e.clientY);
    if (hit.kind === 'child' && hit.group) {
      this.enterGroup(hit.group.id);
    }
  }

  /** Apply an active-context-local transform in front of a group's local transform. */
  private transformGroup(groupId: number, label: string, transform: Matrix4): boolean {
    const group = this.scene.findGroup(groupId);
    if (!group || group.isLocked) return false;
    const changed = this.commitScene(label, (scene) => {
      const target = scene.findGroup(groupId);
      if (!target || target.isLocked) return;
      target.localTransform = transform.clone().multiply(target.localTransform);
    });
    if (changed) this.reselectGroup(groupId);
    return changed;
  }

  private hasFlipSelection(): boolean {
    return (
      this.currentSelectedGroupIds().length > 0 ||
      this.selection.faces.length > 0 ||
      this.selection.edges.length > 0
    );
  }

  private intersectionSelectionCounts(): { rawFaces: number[]; groups: GroupNode[] } {
    const rawFaces = [...new Set(this.selection.faces)].filter((id) => this.model.faces.has(id));
    const groups: GroupNode[] = [];
    for (const id of new Set(this.selectedChildGroupIds())) {
      const group = this.scene.findGroup(id);
      if (group && group !== this.scene.root && group.mesh.faces.size > 0) groups.push(group);
    }
    return { rawFaces, groups };
  }

  private hasIntersectSelection(): boolean {
    const { rawFaces, groups } = this.intersectionSelectionCounts();
    return rawFaces.length + groups.length >= 2;
  }

  /** Split selected faces where they cross. Selected groups merge into the active mesh first. */
  intersectSelection(): boolean {
    this.hideContextMenu();
    const active = this.scene.activeGroup;
    if (active.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    const { rawFaces, groups } = this.intersectionSelectionCounts();
    if (rawFaces.length + groups.length < 2) {
      this.flash('Select two or more faces or groups first.');
      return false;
    }
    if (groups.some((group) => group.isLocked)) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    const activeId = active.id;
    const groupIds = groups.map((group) => group.id);
    this.endPaintStroke();
    const before = this.snapshotScene();
    const next = this.scene.clone();
    const nextActive = next.findGroup(activeId) ?? next.root;
    const pieces: number[][] = rawFaces.map((id) => [id]);
    for (const groupId of groupIds) {
      const group = next.findGroup(groupId);
      if (!group || !group.parent) continue;
      const parentMesh = group.parent.mesh;
      const existing = new Set(parentMesh.faces.keys());
      if (!next.explodeGroup(group, { autoMerge: false })) continue;
      const added = [...parentMesh.faces.keys()].filter((id) => !existing.has(id));
      if (added.length > 0) pieces.push(added);
    }
    if (pieces.length < 2) {
      this.flash('Select two or more faces or groups first.');
      return false;
    }
    if (!intersectFaceSets(nextActive.mesh, pieces)) {
      this.flash('No intersecting faces found.');
      return false;
    }
    this.applySceneChange(next, before);
    this.flash('Intersected faces.');
    return true;
  }

  private textureFaceAt(faceId: number): TextureEntry | null {
    const face = this.model.faces.get(faceId);
    if (!face) return null;
    const materialId = faceMaterial(face, this.scene.activeGroup);
    if (!materialId) return null;
    const entry = this.palette.entries.get(materialId);
    return entry && entry.kind === 'texture' ? entry : null;
  }

  private beginTexturePosition(faceId: number): void {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    if (!this.textureFaceAt(faceId)) {
      this.flash('Right-click a face with a texture to position it.');
      return;
    }
    const returnTool = this.activeTool.id === 'texture' ? 'select' : this.activeTool.id;
    this.setTool('texture');
    const began = (this.tools.texture as TextureTool).begin(this, faceId, returnTool);
    if (!began) this.setTool(returnTool);
  }

  /** Rotate a face's texture around the center of the face. */
  rotateFaceTexture(faceId: number, angle: number): boolean {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    if (!this.textureFaceAt(faceId)) return false;
    return this.commit('Rotate Texture', (model) => {
      const face = model.faces.get(faceId);
      if (!face) return;
      const normal = model.faceNormal(face);
      if (normal.lengthSq() < 1e-12) return;
      const transform = initialUvTransform(face, normal);
      const center = faceUvCenter(model, face, normal);
      face.uvTransform = rotateUvTransform(transform, angle, center.x, center.y);
      face.uvAuto = false;
      delete face.uvAutoRotation;
    });
  }

  /** Restore a face's texture to its default size, position and rotation. */
  resetFaceTexture(faceId: number): boolean {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    if (!this.textureFaceAt(faceId)) return false;
    return this.commit('Reset Texture', (model) => {
      const face = model.faces.get(faceId);
      if (!face) return;
      delete face.uvTransform;
      delete face.uvProjected;
      delete face.uvAuto;
      delete face.uvAutoRotation;
      this.ensureAutoUvs(model, this.scene.activeGroup, new Set([faceId]));
    });
  }

  private onContextMenu(e: MouseEvent): void {
    e.preventDefault();
    this.mouse.x = e.clientX;
    this.mouse.y = e.clientY;
    this.updateRay();
    if (this.activeTool.id === 'texture') {
      this.hideContextMenu();
      return;
    }
    if (!this.hasFlipSelection()) {
      const hit = this.pickSceneAt(e.clientX, e.clientY);
      if (hit.kind === 'child' && hit.group && !hit.group.isLocked) {
        this.selectGroupNode(hit.group.id);
      }
    }
    const hasFlip = this.hasFlipSelection();
    let textureFaceId: number | null = null;
    if (!this.scene.activeGroup.isLocked) {
      const hit = this.pickSceneAt(e.clientX, e.clientY);
      if (hit.kind === 'active') {
        const faceHit = raycastFaces(this.index, this.ray);
        if (faceHit && this.textureFaceAt(faceHit.faceId)) textureFaceId = faceHit.faceId;
      }
    }
    this.contextFaceId = textureFaceId;
    this.contextFlipSubmenuEl.parentElement?.classList.toggle('hidden', !hasFlip);
    this.contextIntersectBtn.classList.toggle('hidden', !this.hasIntersectSelection());
    this.contextTexturePositionBtn.classList.toggle('hidden', textureFaceId === null);
    this.contextTextureRotateBtn.classList.toggle('hidden', textureFaceId === null);
    this.contextTextureResetBtn.classList.toggle('hidden', textureFaceId === null);
    if (!hasFlip && textureFaceId === null) {
      this.hideContextMenu();
      return;
    }
    const margin = 4;
    const viewportWidth = window.innerWidth || 800;
    const viewportHeight = window.innerHeight || 600;
    this.contextMenuEl.classList.remove('hidden');
    const width = this.contextMenuEl.offsetWidth || 160;
    const height = this.contextMenuEl.offsetHeight || 38;
    const maxLeft = Math.max(margin, viewportWidth - width - margin);
    const maxTop = Math.max(margin, viewportHeight - height - margin);
    this.contextMenuEl.style.left = `${Math.min(Math.max(margin, e.clientX), maxLeft)}px`;
    this.contextMenuEl.style.top = `${Math.min(Math.max(margin, e.clientY), maxTop)}px`;
    this.positionContextSubmenu(margin, viewportWidth, viewportHeight);
  }

  private positionContextSubmenu(
    margin: number,
    viewportWidth: number,
    viewportHeight: number,
  ): void {
    const submenu = this.contextFlipSubmenuEl;
    const group = submenu.parentElement;
    if (!group) return;
    submenu.style.left = '';
    submenu.style.top = '';
    const menuRect = this.contextMenuEl.getBoundingClientRect();
    const groupRect = group.getBoundingClientRect();
    const submenuRect = submenu.getBoundingClientRect();
    const submenuWidth = submenuRect.width || submenu.offsetWidth || 150;
    const submenuHeight = submenuRect.height || submenu.offsetHeight || 93;
    const maxSubLeft = Math.max(margin, viewportWidth - margin - submenuWidth);
    const subLeft =
      submenuRect.left + submenuWidth <= viewportWidth - margin
        ? submenuRect.left
        : Math.min(Math.max(margin, menuRect.left - submenuWidth - 2), maxSubLeft);
    const maxSubTop = Math.max(margin, viewportHeight - margin - submenuHeight);
    const subTop = Math.min(Math.max(margin, submenuRect.top), maxSubTop);
    submenu.style.left = `${subLeft - groupRect.left}px`;
    submenu.style.top = `${subTop - groupRect.top}px`;
  }

  private bindGroupActionButtons(): void {
    document.getElementById('purgeUnusedBtn')!.addEventListener('click', () => this.purgeUnusedDefinitions());
    document.getElementById('makeUniqueSelectedBtn')!.addEventListener('click', () => this.makeUniqueSelected());
    document.getElementById('replaceSelectedBtn')!.addEventListener('click', () => this.openReplaceDialog());
    document.getElementById('replaceDialogClose')!.addEventListener('click', () => this.closeReplaceDialog());
    document.getElementById('replaceCancel')!.addEventListener('click', () => this.closeReplaceDialog());
    document.getElementById('replaceConfirm')!.addEventListener('click', () => this.confirmReplaceDialog());
  }

  private bindContextMenuItems(): void {
    for (const btn of this.contextFlipSubmenuEl.querySelectorAll<HTMLButtonElement>('[data-flip-axis]')) {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const axis = btn.dataset.flipAxis;
        this.hideContextMenu();
        if (axis === 'x' || axis === 'y' || axis === 'z') this.flipSelection(axis);
        btn.blur();
      });
    }
    this.contextIntersectBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.hideContextMenu();
      this.contextIntersectBtn.blur();
      this.intersectSelection();
    });
    this.bindContextTextureAction(this.contextTexturePositionBtn, (faceId) =>
      this.beginTexturePosition(faceId),
    );
    this.bindContextTextureAction(this.contextTextureRotateBtn, (faceId) =>
      this.rotateFaceTexture(faceId, Math.PI / 2),
    );
    this.bindContextTextureAction(this.contextTextureResetBtn, (faceId) =>
      this.resetFaceTexture(faceId),
    );
  }

  private bindContextTextureAction(
    btn: HTMLButtonElement,
    run: (faceId: number) => void,
  ): void {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const faceId = this.contextFaceId;
      this.hideContextMenu();
      btn.blur();
      if (faceId !== null) run(faceId);
    });
  }

  private hideContextMenu(): void {
    this.contextMenuEl.classList.add('hidden');
  }

  /** Mirror the current group/component or raw geometry selection in place. */
  flipSelection(axis: AxisName): boolean {
    this.hideContextMenu();
    const ids = this.currentSelectedGroupIds();
    if (ids.length > 0) {
      if (ids.some((id) => this.scene.findGroup(id)?.isLocked)) {
        this.flash('This group is locked. Unlock it in the Groups panel.');
        return false;
      }
      const label = axis === 'x' ? 'Red Axis' : axis === 'y' ? 'Green Axis' : 'Blue Axis';
      const changed = this.commitScene(`Flip Along ${label}`, (scene) => {
        const nodes = ids
          .map((id) => scene.findGroup(id))
          .filter((node): node is GroupNode => !!node && node !== scene.root);
        if (nodes.length === 0) return;
        if (nodes.length === 1) {
          const node = nodes[0];
          const box = node.localBounds();
          if (!box) return;
          const center = box.getCenter(new Vector3());
          node.localTransform = node.localTransform.clone().multiply(flipAround(center, axis));
          return;
        }
        const active = scene.activeGroup;
        const activeInverse = active.worldTransform().invert();
        const min = new Vector3(Infinity, Infinity, Infinity);
        const max = new Vector3(-Infinity, -Infinity, -Infinity);
        let any = false;
        for (const node of nodes) {
          const box = node.localBounds();
          if (!box) continue;
          const toActive = activeInverse.clone().multiply(node.worldTransform());
          for (const corner of boxCorners(box)) {
            corner.applyMatrix4(toActive);
            min.min(corner);
            max.max(corner);
            any = true;
          }
        }
        if (!any) return;
        const center = min.clone().add(max).multiplyScalar(0.5);
        const flip = flipAround(center, axis);
        for (const node of nodes) {
          const parent = node.parent ?? active;
          const parentInActive = activeInverse.clone().multiply(parent.worldTransform());
          const localFlip = parentInActive.clone().invert().multiply(flip).multiply(parentInActive);
          node.localTransform = localFlip.multiply(node.localTransform);
        }
      });
      if (changed) this.reselectGroups(ids);
      return changed;
    }
    const selection = {
      faces: [...this.selection.faces],
      edges: this.selection.edges.map(([a, b]) => [a, b] as [number, number]),
    };
    if (selection.faces.length === 0 && selection.edges.length === 0) {
      this.flash('Select a group, component, face or edge first.');
      return false;
    }
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    const changed = this.commit('Flip Along Axis', (m) => {
      flipRawGeometry(m, selection, axis);
    });
    if (changed) this.setSelection(selection);
    return changed;
  }

  /** Prevent camera zoom while an array drag owns the mouse wheel. */
  setCameraZoomLock(locked: boolean): void {
    if (this.view.controls) this.view.controls.enableZoom = !locked;
  }

  /** Store or clear one node's non-destructive array modifier. */
  setArrayModifier(groupId: number, modifier: ArrayModifier | null): boolean {
    const changed = this.commitScene(modifier?.enabled ? 'Array' : 'Clear Array', (scene) => {
      const target = scene.findGroup(groupId);
      if (!target || target.isLocked || target === scene.root) return;
      if (modifier) {
        target.array_modifier = {
          enabled: modifier.enabled === true,
          count: Math.max(2, Math.round(modifier.count)),
          end_offset: new Vector3(
            modifier.end_offset.x || 0,
            modifier.end_offset.y || 0,
            modifier.end_offset.z || 0,
          ),
        };
      } else {
        delete target.array_modifier;
      }
    });
    if (changed) this.reselectGroup(groupId);
    return changed;
  }

  /** Turn array copies into real sibling nodes. Components share def_id; groups clone it. */
  applyArray(ids?: number | number[]): boolean {
    const targetIds =
      ids === undefined
        ? this.currentSelectedGroupIds()
        : Array.isArray(ids)
          ? ids
          : [ids];
    const withArray = targetIds.filter(
      (id) => this.scene.findGroup(id)?.array_modifier !== undefined,
    );
    if (withArray.length === 0) {
      this.flash('Select a group or component with an array first.');
      return false;
    }
    const changed = this.commitScene('Apply Array', (scene) => {
      scene.applyArray(withArray);
    });
    if (changed) {
      this.reselectGroups(withArray);
      this.flash('Array applied.');
    }
    return changed;
  }

  /** Move a selected group in active-context local space. */
  moveGroup(groupId: number, offset: Vector3): boolean {
    if (offset.lengthSq() < 1e-12) return false;
    return this.transformGroup(
      groupId,
      'Move Group',
      new Matrix4().makeTranslation(offset.x, offset.y, offset.z),
    );
  }

  /** Duplicate a selected group at an offset and select the copy. */
  copyGroupAtOffset(groupId: number, offset: Vector3): boolean {
    if (offset.lengthSq() < 1e-12) return false;
    let copyId: number | null = null;
    const changed = this.commitScene('Copy Move Group', (scene) => {
      const source = scene.findGroup(groupId);
      if (!source || source === scene.root || !source.parent || source.isLocked) return;
      const copy = scene.duplicateNode(groupId);
      if (!copy) return;
      resetCopiedWindows(copy);
      copy.localTransform = new Matrix4()
        .makeTranslation(offset.x, offset.y, offset.z)
        .multiply(copy.localTransform);
      copyId = copy.id;
    });
    if (changed && copyId !== null) this.reselectGroup(copyId);
    return changed;
  }

  /** Rotate a selected group around a pivot in active-context local space. */
  rotateGroup(groupId: number, pivot: Vector3, axis: Vector3, angleRad: number): boolean {
    if (Math.abs(angleRad) < 1e-9 || axis.lengthSq() < 1e-12) return false;
    const rotation = new Matrix4().makeRotationAxis(axis.clone().normalize(), angleRad);
    return this.transformGroup(groupId, 'Rotate Group', aroundMatrix(pivot, rotation));
  }

  /** Scale a selected group around a pivot in active-context local space. */
  scaleGroup(groupId: number, pivot: Vector3, factors: { x: number; y: number; z: number }): boolean {
    if (
      !Number.isFinite(factors.x) ||
      !Number.isFinite(factors.y) ||
      !Number.isFinite(factors.z) ||
      factors.x === 0 ||
      factors.y === 0 ||
      factors.z === 0
    ) {
      return false;
    }
    if (Math.abs(factors.x - 1) < 1e-9 && Math.abs(factors.y - 1) < 1e-9 && Math.abs(factors.z - 1) < 1e-9) {
      return false;
    }
    const scale = new Matrix4().makeScale(factors.x, factors.y, factors.z);
    return this.transformGroup(groupId, 'Scale Group', aroundMatrix(pivot, scale));
  }

  private reselectGroup(groupId: number): void {
    if (!this.scene.findGroup(groupId)) return;
    this.selectedGroupId = groupId;
    this.selectedGroupIds = [groupId];
    this.selection = emptySelection();
    this.rebuild();
  }

  /** Copy or cut the selected faces/edges or selected groups. */
  copySelection(cut = false): void {
    const groupIds = this.currentSelectedGroupIds();
    if (groupIds.length > 0) {
      const groups = groupIds
        .map((id) => this.scene.findGroup(id))
        .filter((group): group is GroupNode => !!group);
      if (groups.some((group) => group.isLocked)) {
        this.flash('This group is locked.');
        return;
      }
      this.clipboard = {
        kind: 'group',
        scene: this.scene.clone(),
        nodeIds: groups.map((group) => group.id),
      };
      if (cut) {
        const label = groups.length > 1 ? 'Cut Groups' : 'Cut Group';
        this.commitScene(label, (scene) => {
          for (const group of groups) {
            const target = scene.findGroup(group.id);
            if (!target || !target.parent) continue;
            const parent = target.parent;
            parent.removeChild(target);
            if (scene.activeContextPath.includes(group.id)) {
              scene.activeContextPath = scene.pathTo(parent);
            }
          }
        });
      }
      return;
    }
    const faces = new Set(this.selection.faces.filter((id) => this.model.faces.has(id)));
    const edgeSet = new Set(this.selection.edges.map(([a, b]) => edgeKey(a, b)));
    const loose = this.model.looseEdges.filter(([a, b]) => edgeSet.has(edgeKey(a, b)));
    if (faces.size === 0 && loose.length === 0) {
      this.flash('Select faces, edges or a group first.');
      return;
    }
    const source = new Model();
    const map = new Map<number, number>();
    const mapVertex = (id: number): number => {
      const existing = map.get(id);
      if (existing !== undefined) return existing;
      const v = this.model.vertices.get(id);
      const nid = source.addVertex(v ? { x: v.x, y: v.y, z: v.z } : { x: 0, y: 0, z: 0 });
      map.set(id, nid);
      return nid;
    };
    for (const faceId of faces) {
      const face = this.model.faces.get(faceId)!;
      source.addFace(face.loops.map((loop) => loop.map(mapVertex)), face.smooth, face.smoothness, face.materialId);
    }
    for (const [a, b] of loose) source.addLooseEdge(mapVertex(a), mapVertex(b));
    source.prune();
    this.clipboard = { kind: 'mesh', model: source, world: this.scene.activeGroup.worldTransform() };
    if (cut) {
      this.commit('Cut', (m) => {
        for (const id of faces) m.removeFace(id);
        m.looseEdges = m.looseEdges.filter(([a, b]) => !edgeSet.has(edgeKey(a, b)));
      });
    }
  }

  /** Paste clipboard geometry in place, converting coordinates into the active context. */
  pasteInPlace(): void {
    const clip = this.clipboard;
    if (!clip) {
      this.flash('Nothing to paste. Copy or cut faces, edges or a group first.');
      return;
    }
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    this.pasteClipboard(clip, null);
  }

  /** Start a paste placement preview that follows the cursor until clicked or cancelled. */
  beginPastePlacement(): void {
    const clip = this.clipboard;
    if (!clip) {
      this.flash('Nothing to paste. Copy or cut faces, edges or a group first.');
      return;
    }
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    if (this.activeTool.id === 'paste') {
      this.pastePreviewKey = '';
      this.updatePastePreview();
      return;
    }
    this.pasteReturnTool = this.activeTool.id;
    this.setTool('paste');
    this.updateRay();
    this.updatePastePreview();
  }

  cancelPastePlacement(): void {
    this.finishPastePlacement();
  }

  private finishPastePlacement(): void {
    const previous = this.pasteReturnTool ?? 'select';
    if (this.activeTool.id === 'paste') this.setTool(previous);
    else this.pasteReturnTool = null;
  }

  clearPastePreview(): void {
    this.pastePreviewKey = '';
    this.view.setGhost(null);
    this.hideTip();
  }

  /* -------------------------- Reference images -------------------------- */

  /** Open the SketchUp file picker for a new import. */
  private async openSkpPicker(): Promise<void> {
    const desktop = this.desktop;
    if (desktop?.openSkpFile) {
      try {
        const picked = await desktop.openSkpFile();
        if (!picked) return;
        const buffer = new ArrayBuffer(picked.data.byteLength);
        new Uint8Array(buffer).set(picked.data);
        const file = new File([buffer], picked.name || 'SketchUp model');
        await this.importSkpFile(file);
      } catch (error) {
        const detail =
          error instanceof Error && error.message ? error.message : 'The file could not be read.';
        this.flash(`Could not import SketchUp model: ${detail}`);
      }
      return;
    }
    this.skpFileInput.value = '';
    this.skpFileInput.click();
  }

  /** Open the image file picker for a new reference plane. */
  async openImagePicker(): Promise<void> {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    const desktop = this.desktop;
    if (desktop?.openImageFile) {
      try {
        const picked = await desktop.openImageFile();
        if (!picked) return;
        const buffer = new ArrayBuffer(picked.data.byteLength);
        new Uint8Array(buffer).set(picked.data);
        const name = picked.name || 'Image';
        const file = new File([buffer], name, { type: imageMimeTypeFromName(name) });
        await this.startImageImport(file);
      } catch (error) {
        const detail =
          error instanceof Error && error.message ? error.message : 'The image could not be read.';
        this.flash(`Could not import image: ${detail}`);
      }
      return;
    }
    if (!this.imageFileInput) return;
    this.imageFileInput.value = '';
    this.imageFileInput.click();
  }

  /** Start placing the pending image, or pick a new image when none is pending. */
  selectImageTool(): void {
    if (this.activeTool.id === 'image' && this.pendingImage) {
      this.showHint(
        'Move over the model or ground to position the image plane. Click to place it. Use the options bar to change the plane. Esc cancels.',
      );
      this.updateImagePreview();
      return;
    }
    void this.openImagePicker();
  }

  /** Read an image file and start the placement preview. */
  async startImageImport(file: File | Blob): Promise<boolean> {
    if (!file || !file.type || !file.type.startsWith('image/')) {
      this.flash('Choose an image file (PNG, JPG, GIF or WebP).');
      return false;
    }
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    let url = '';
    try {
      url = URL.createObjectURL(file);
      const size = await readImageDimensions(url);
      if (this.pendingImage) URL.revokeObjectURL(this.pendingImage.url);
      const fileName =
        'name' in file && typeof file.name === 'string' && file.name.trim()
          ? file.name.trim()
          : 'Image';
      this.pendingImage = {
        name: fileName,
        file,
        url,
        naturalWidth: size.width,
        naturalHeight: size.height,
      };
      if (this.activeTool.id !== 'image') this.setTool('image');
      this.updateImageOpacityLabel();
      this.updateImagePreview();
      this.showHint(
        `Place "${fileName}": move over the model or ground and click. Use the options bar to change the plane. Esc cancels.`,
      );
      return true;
    } catch {
      if (url) URL.revokeObjectURL(url);
      this.flash('Could not load that image.');
      return false;
    }
  }

  /** Discard a pending image that has not been placed. */
  private clearPendingImage(): void {
    if (!this.pendingImage) return;
    URL.revokeObjectURL(this.pendingImage.url);
    this.pendingImage = null;
  }

  /** Remove the image plane outline from the view. */
  clearImagePreview(): void {
    this.view.setPreviewPolygon(null);
    this.hideTip();
  }

  private imagePlaneOptions(): ImagePlaneOptions {
    const rawOrientation = this.imageOrientationInput?.value ?? '';
    const orientation: ImagePlaneOrientation = isImagePlaneOrientation(rawOrientation)
      ? rawOrientation
      : 'vertical-xz';
    const width = clampImageWidth(this.imagePlaneWidth, DEFAULT_IMAGE_WIDTH);
    const percent = this.imageOpacityInput?.valueAsNumber;
    const opacity = Number.isFinite(percent)
      ? Math.max(0.1, Math.min(1, (percent as number) / 100))
      : 1;
    return {
      orientation,
      width,
      opacity,
      cutout: this.imageCutoutInput?.checked === true,
    };
  }

  updateImageOpacityLabel(): void {
    if (!this.imageOpacityValueEl) return;
    const percent = this.imageOpacityInput?.valueAsNumber;
    this.imageOpacityValueEl.textContent = `${Number.isFinite(percent) ? Math.round(percent as number) : 100}%`;
  }

  /** Show the image plane outline and snap marker under the cursor. */
  updateImagePreview(): void {
    if (this.activeTool.id !== 'image') return;
    const pending = this.pendingImage;
    if (!pending || this.scene.activeGroup.isLocked) {
      this.hideSnap();
      this.clearImagePreview();
      return;
    }
    const snap = this.snap();
    if (!snap) {
      this.hideSnap();
      this.clearImagePreview();
      return;
    }
    this.showSnap(snap);
    const options = this.imagePlaneOptions();
    const normal = imagePlaneNormal(options.orientation, snap.normal);
    const { width, height } = imagePlaneSize(
      pending.naturalWidth,
      pending.naturalHeight,
      options.width,
    );
    this.view.setPreviewPolygon(imagePlaneCorners(snap.point, width, height, normal));
    this.showTip(
      `${formatInches(width, 2, this.unitSystem)} × ${formatInches(height, 2, this.unitSystem)}`,
    );
  }

  /** Place the pending image plane at the current snap point. */
  commitImageAtCursor(): void {
    if (this.activeTool.id !== 'image') return;
    const pending = this.pendingImage;
    if (!pending) {
      this.flash('Choose an image to import.');
      return;
    }
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    const snap = this.snap();
    if (!snap) {
      this.flash('Click the model or ground to place the image.');
      return;
    }
    const options = this.imagePlaneOptions();
    const normal = imagePlaneNormal(options.orientation, snap.normal);
    const { width, height } = imagePlaneSize(
      pending.naturalWidth,
      pending.naturalHeight,
      options.width,
    );
    const baseName = pending.name.replace(/\.[^.]+$/, '').trim() || 'Image';
    const groupName = `Image: ${baseName}`;
    const materialId = `${IMAGE_PLANE_PREFIX}${Date.now().toString(36)}-${Math.random()
      .toString(36)
      .slice(2, 8)}`;
    const category = this.ensureCustomCategory(IMAGE_PLANE_CATEGORY);
    const entry = this.palette.addTexture({
      kind: 'texture',
      id: materialId,
      name: baseName,
      category,
      tileWidth: width,
      tileHeight: height,
      lockTile: false,
      urls: { baseColor: pending.url },
      files: { baseColor: pending.file },
      opacity: options.opacity,
      doubleSided: true,
      cutout: options.cutout,
    });
    this.persistTextureEntry(entry);
    const center = snap.point.clone();
    let placedId: number | null = null;
    const changed = this.commitScene('Import Image', (scene) => {
      const node = scene.addGroup(scene.activeGroup, groupName);
      node.definition.mesh = buildImagePlaneModel({
        materialId,
        width,
        height,
        normal,
      });
      node.localTransform = new Matrix4().makeTranslation(center.x, center.y, center.z);
      placedId = node.id;
    });
    if (!changed || placedId === null) {
      this.removePaletteEntry(materialId);
      this.pendingImage = null;
      this.clearImagePreview();
      this.hideSnap();
      if (this.activeTool.id === 'image') this.setTool('select');
      this.flash('Could not place the image.');
      return;
    }
    // The palette entry now owns the image URL.
    this.pendingImage = null;
    this.updateTexturePaletteUI();
    const nodeId = placedId as number;
    this.setTool('select');
    this.selectGroupNode(nodeId);
    this.showHint(
      `Imported "${baseName}" as a reference image plane. Move, rotate or scale the group, or Explode it in Groups to cut it.`,
    );
  }

  /** Cancel image placement, release its preview URL and return to Select. */
  cancelImagePlacement(): void {
    this.clearImagePreview();
    this.hideSnap();
    this.clearPendingImage();
    if (this.activeTool.id === 'image') this.setTool('select');
  }

  /* ------------------------------ Text ------------------------------- */

  /** Open the text dialog and load fonts from this computer when available. */
  openTextDialog(): void {
    if (!this.textDialog) return;
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    if (this.activeTool.id !== 'text') {
      this.textReturnTool = this.activeTool.id;
      this.setTool('text');
    }
    this.textErrorEl.textContent = '';
    const unit: LengthUnit = this.unitSystem === 'metric' ? 'cm' : 'in';
    const suffix = lengthUnitSuffix(unit);
    this.textHeightUnitEl.textContent = suffix;
    this.textDepthUnitEl.textContent = suffix;
    this.textHeightInput.value = formatDisplayLength(this.textHeight, unit, 4);
    this.textDepthInput.value = formatDisplayLength(this.textDepth, unit, 4);
    this.textDepthField.classList.toggle('hidden', this.textStyleInput.value !== '3d');
    this.textDialog.classList.remove('hidden');
    this.textFontStatusEl.textContent = this.textFontListStatus;
    this.populateTextFontOptions();
    if (!this.textFontsLoaded) void this.loadTextFonts();
    this.textValueInput.focus();
    this.textValueInput.select();
  }

  /** Close the text dialog and return to the tool that was active before it opened. */
  closeTextDialog(restoreTool = true): void {
    if (!this.textDialog) return;
    this.textDialog.classList.add('hidden');
    this.textErrorEl.textContent = '';
    this.textFontFileInput.value = '';
    const previous = this.textReturnTool;
    this.textReturnTool = null;
    if (!restoreTool) return;
    if (this.activeTool.id === 'text') {
      const target = previous && previous !== 'text' && this.tools[previous] ? previous : 'select';
      this.setTool(target);
    }
  }

  private populateTextFontOptions(): void {
    const select = this.textFontInput;
    if (!select) return;
    const families = new Set<string>(this.textFonts.length > 0 ? this.textFonts : FALLBACK_TEXT_FONTS);
    for (const family of this.loadedTextFonts) families.add(family);
    families.add(this.textFontFamily || 'Arial');
    const sorted = [...families].sort((a, b) => a.localeCompare(b, undefined, { sensitivity: 'base' }));
    if (typeof document.createElement === 'function') {
      select.replaceChildren();
      for (const family of sorted) {
        const option = document.createElement('option');
        option.value = family;
        option.textContent = family;
        select.appendChild(option);
      }
    }
    select.value = this.textFontFamily || 'Arial';
  }

  private setTextFontListStatus(message: string): void {
    this.textFontListStatus = message;
    this.textFontStatusEl.textContent = message;
  }

  private async loadTextFonts(): Promise<void> {
    if (this.textFontsLoading) return;
    this.textFontsLoading = true;
    this.setTextFontListStatus('Loading fonts from this computer...');
    try {
      const request = queryLocalFontFamilies();
      if (!request) {
        this.textFonts = [...FALLBACK_TEXT_FONTS];
        this.textFontsLoaded = true;
        this.setTextFontListStatus(
          'Font list is not available here. Showing common fonts; use Load Font File to add a font from this computer.',
        );
        return;
      }
      const families = await request;
      this.textFonts = families.length > 0 ? families : [...FALLBACK_TEXT_FONTS];
      this.textFontsLoaded = true;
      this.setTextFontListStatus(
        families.length > 0
          ? `${families.length} fonts found on this computer.`
          : 'No fonts were found. Showing common fonts; use Load Font File to add one.',
      );
    } catch {
      this.textFonts = [...FALLBACK_TEXT_FONTS];
      this.textFontsLoaded = false;
      this.setTextFontListStatus(
        'Could not list all fonts. Showing common fonts; use Load Font File to add one from this computer.',
      );
    } finally {
      this.textFontsLoading = false;
      this.populateTextFontOptions();
    }
  }

  private async loadTextFontFile(file: File): Promise<void> {
    this.textErrorEl.textContent = '';
    if (typeof FontFace === 'undefined' || !document.fonts) {
      this.textErrorEl.textContent = 'Font file loading is not available here.';
      return;
    }
    const baseName = file.name.replace(/\.[^.]+$/, '').trim() || 'Custom Font';
    const used = new Set(
      [...this.textFonts, ...this.loadedTextFonts, this.textFontFamily].map((name) =>
        name.toLocaleLowerCase(),
      ),
    );
    let family = baseName;
    let suffix = 2;
    while (used.has(family.toLocaleLowerCase())) {
      family = `${baseName} (${suffix++})`;
    }
    try {
      const data = await file.arrayBuffer();
      const face = new FontFace(family, data);
      await face.load();
      document.fonts.add(face);
      this.loadedTextFonts.push(family);
      this.textFontFamily = family;
      this.populateTextFontOptions();
      this.textFontInput.value = family;
      this.textFontStatusEl.textContent = `Loaded font "${family}".`;
    } catch {
      this.textErrorEl.textContent =
        'Could not load that font file. Choose a TTF, OTF, WOFF, or WOFF2 font.';
    }
  }

  private confirmTextDialog(): void {
    if (!this.textDialog || this.textDialog.classList.contains('hidden')) return;
    this.textErrorEl.textContent = '';
    const text = this.textValueInput.value.replace(/\r\n?/g, '\n').trim();
    if (!text) {
      this.textErrorEl.textContent = 'Type the text to create.';
      this.textValueInput.focus();
      return;
    }
    if (this.scene.activeGroup.isLocked) {
      this.textErrorEl.textContent = 'This group is locked. Unlock it in the Groups panel.';
      return;
    }
    const unit: LengthUnit = this.unitSystem === 'metric' ? 'cm' : 'in';
    const height = fromDisplayLength(this.textHeightInput.valueAsNumber, unit);
    if (!Number.isFinite(height) || height <= 0) {
      this.textErrorEl.textContent = 'Enter a height greater than zero.';
      this.textHeightInput.focus();
      return;
    }
    const mode = this.textStyleInput.value === '3d' ? '3d' : 'flat';
    let depth = 0;
    if (mode === '3d') {
      depth = fromDisplayLength(this.textDepthInput.valueAsNumber, unit);
      if (!Number.isFinite(depth) || depth <= 0) {
        this.textErrorEl.textContent = 'Enter a depth greater than zero.';
        this.textDepthInput.focus();
        return;
      }
    }
    const fontFamily = (this.textFontInput.value || this.textFontFamily || 'Arial').trim();
    const raster = rasterizeTextForGeometry(text, fontFamily);
    if (!raster) {
      this.textErrorEl.textContent = 'Could not create outlines for that text.';
      return;
    }
    const model = buildTextModelFromRaster(raster, { height, mode, depth });
    if (model.faces.size === 0) {
      this.textErrorEl.textContent = 'Could not create geometry for that text.';
      return;
    }
    const compact = text.replace(/\s+/g, ' ');
    const baseName = compact.length > 32 ? `${compact.slice(0, 32)}...` : compact;
    const groupName = `Text: ${baseName}`;
    let placedId: number | null = null;
    const changed = this.commitScene('Create Text', (scene) => {
      const node = scene.addGroup(scene.activeGroup, groupName);
      node.definition.mesh = model;
      node.localTransform = new Matrix4();
      placedId = node.id;
    });
    if (!changed || placedId === null) {
      this.textErrorEl.textContent = 'Could not create the text.';
      return;
    }
    this.textFontFamily = fontFamily;
    this.textHeight = height;
    if (mode === '3d') this.textDepth = depth;
    this.closeTextDialog(false);
    this.setTool('select');
    this.selectGroupNode(placedId);
    this.showHint(`Created "${groupName}" as an editable group. Use Move, Rotate, or Scale to place it.`);
  }

  updatePastePreview(): void {
    const clip = this.clipboard;
    if (!clip || this.activeTool.id !== 'paste') return;
    const snap = this.snap();
    if (!snap) {
      this.hideSnap();
      this.clearPastePreview();
      return;
    }
    this.showSnap(snap);
    const key = `${snap.point.x.toFixed(4)}|${snap.point.y.toFixed(4)}|${snap.point.z.toFixed(4)}|${this.scene.activeGroup.id}`;
    if (key === this.pastePreviewKey) return;
    const model = this.buildPastePreview(clip, snap.point);
    const index =
      model.faces.size > 0 || model.looseEdges.length > 0 ? new ModelIndex(model) : null;
    if (!index) {
      this.clearPastePreview();
      return;
    }
    this.pastePreviewKey = key;
    this.view.setGhost(index);
    this.showTip('Click to place');
  }

  commitPasteAtCursor(): boolean {
    const clip = this.clipboard;
    if (!clip) {
      this.finishPastePlacement();
      return false;
    }
    const snap = this.snap();
    if (!snap) {
      this.flash('Click a point in the view to place the pasted copy.');
      return false;
    }
    const changed = this.pasteClipboard(clip, snap.point);
    if (changed) this.finishPastePlacement();
    return changed;
  }

  private pasteDelta(clip: ClipboardData, point: Vector3, targetInverse: Matrix4): Vector3 {
    if (clip.kind === 'mesh') {
      const transform = targetInverse.clone().multiply(clip.world);
      const box = new Box3();
      for (const vertex of clip.model.vertices.values()) {
        box.expandByPoint(new Vector3(vertex.x, vertex.y, vertex.z).applyMatrix4(transform));
      }
      return box.isEmpty() ? new Vector3() : point.clone().sub(box.getCenter(new Vector3()));
    }
    const first = clip.nodeIds
      .map((id) => clip.scene.findGroup(id))
      .find((node): node is GroupNode => !!node);
    if (!first) return new Vector3();
    const anchor = new Vector3()
      .setFromMatrixPosition(first.worldTransform())
      .applyMatrix4(targetInverse);
    return point.clone().sub(anchor);
  }

  private buildPastePreview(clip: ClipboardData, point: Vector3): Model {
    const targetInverse = this.activeInverse.clone();
    const delta = this.pasteDelta(clip, point, targetInverse);
    const placement = new Matrix4().makeTranslation(delta.x, delta.y, delta.z);
    const preview = new Model();
    if (clip.kind === 'mesh') {
      const transform = placement.multiply(targetInverse).multiply(clip.world);
      mergeModelInto(preview, clip.model, transform);
    } else {
      for (const nodeId of clip.nodeIds) {
        const source = clip.scene.findGroup(nodeId);
        if (!source) continue;
        const local = placement.clone().multiply(targetInverse).multiply(source.worldTransform());
        mergeModelInto(preview, buildGroupPreview(source, local), new Matrix4());
      }
    }
    preview.prune();
    return preview;
  }

  private pasteClipboard(clip: ClipboardData, point: Vector3 | null): boolean {
    if (this.scene.activeGroup.isLocked) {
      this.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    const targetInverse = this.activeInverse.clone();
    const placement = point
      ? (() => {
          const delta = this.pasteDelta(clip, point, targetInverse);
          return new Matrix4().makeTranslation(delta.x, delta.y, delta.z);
        })()
      : null;
    if (clip.kind === 'mesh') {
      const base = targetInverse.clone().multiply(clip.world);
      const transform = placement ? placement.clone().multiply(base) : base;
      const pastedIds: number[] = [];
      const changed = this.commit(point ? 'Paste' : 'Paste in Place', (m) => {
        const ids = mergeModelInto(m, clip.model, transform);
        pastedIds.push(...ids);
        splitEdgesAtVertices(m);
        autoMergeCoplanar(m, ids);
      });
      if (changed) {
        const faces = pastedIds.filter((id) => this.model.faces.has(id));
        this.setSelection({ faces, edges: [] });
      }
      return changed;
    }
    const pastedIds: number[] = [];
    const changed = this.commitScene(point ? 'Paste' : 'Paste in Place', (scene) => {
      const target = scene.activeGroup;
      for (const nodeId of clip.nodeIds) {
        const source = clip.scene.findGroup(nodeId);
        if (!source) continue;
        const base = targetInverse.clone().multiply(source.worldTransform());
        const local = placement ? placement.clone().multiply(base) : base;
        if (source.definition.isComponent) {
          const def = scene.definitions.get(source.defId) ?? scene.importDefinition(source.definition);
          const node = scene.addComponentInstance(target, def.defId, {
            name: source.name,
            localTransform: local,
            defaultMaterial: source.defaultMaterial,
            isLocked: source.isLocked,
            visible: source.visible,
          });
          if (node) {
            resetCopiedWindows(node);
            pastedIds.push(node.id);
          }
        } else {
          const node = scene.cloneNodeSubtree(source, target, local);
          resetCopiedWindows(node);
          pastedIds.push(node.id);
        }
      }
    });
    if (changed && pastedIds.length > 0) this.reselectGroups(pastedIds);
    return changed;
  }

  private setPivotMode(mode: PivotMode): void {
    if (this.pivotMode !== mode) {
      this.activeTool.onCancel?.(this);
      this.view.setGhost(null);
      this.hideTip();
    }
    this.pivotMode = mode;
    writeStored(PIVOT_MODE_KEY, mode);
    this.pickingPivot = false;
    this.hideSnap();
    if (mode === 'point' && !this.pivotPoint) {
      this.startPivotPick();
      return;
    }
    this.showHint(this.activeTool.hint);
    this.updateToolOptionsUI();
    this.updatePivotMarker();
  }

  private startPivotPick(): void {
    if (this.activeTool.id !== 'rotate' && this.activeTool.id !== 'scale') return;
    this.activeTool.onCancel?.(this);
    this.pivotMode = 'point';
    this.pickingPivot = true;
    this.showHint('Click a point in the view to set the pivot. Esc cancels.');
    this.updateToolOptionsUI();
    this.updatePivotMarker();
  }

  private togglePivotPick(): void {
    if (this.pickingPivot) this.cancelPivotPick();
    else this.startPivotPick();
  }

  private cancelPivotPick(): void {
    if (!this.pickingPivot) return;
    this.pickingPivot = false;
    this.hideSnap();
    this.showHint(this.activeTool.hint);
    this.updateToolOptionsUI();
    this.updatePivotMarker();
  }

  private setPivotPoint(point: Vector3): void {
    this.pivotPoint = point.clone();
    this.pivotMode = 'point';
    this.pickingPivot = false;
    this.hideSnap();
    this.showHint(this.activeTool.hint);
    this.updateToolOptionsUI();
    this.updatePivotMarker();
  }

  undo(): void {
    this.activeTool.onCancel?.(this);
    const state = this.history.undo(this.snapshotScene());
    if (state === null) return;
    this.restore(state);
  }

  redo(): void {
    this.activeTool.onCancel?.(this);
    const state = this.history.redo(this.snapshotScene());
    if (state === null) return;
    this.restore(state);
  }

  private resetTransientViewState(): void {
    this.clearInference();
    this.shadeDrag = null;
    this.paintStroke = null;
    this.paintStrokeFaces.clear();
    this.view.setSelectionPreview(false);
    this.view.setGhost(null);
    this.view.clearTexturePreview();
    this.view.setPreviewLines(null);
    this.view.setPreviewPolygon(null);
    this.view.setGroupBox(null);
    this.hideSnap();
    this.hideTip();
    this.hideSelectBox();
  }

  private restore(state: string): void {
    this.resetTransientViewState();
    this.scene = Scene.deserialize(state);
    this.sceneState = undefined;
    this.setUnsavedChanges(this.savedSceneState !== undefined && state !== this.savedSceneState);
    this.selection = emptySelection();
    this.selectedGroupId = null;
    this.selectedGroupIds = [];
    this.rebuild();
    this.updateHistoryButtons();
  }

  private updateHistoryButtons(): void {
    this.undoBtn.disabled = !this.history.canUndo();
    this.redoBtn.disabled = !this.history.canRedo();
  }

  /* -------------------------------- UI -------------------------------- */

  setTool(id: string): void {
    const tool = this.tools[id];
    if (!tool) return;
    this.hideContextMenu();
    this.clearInference();
    if (this.groupPickMode) this.cancelGroupByMaterialPick();
    if (this.pickingPivot) {
      this.pickingPivot = false;
      this.hideSnap();
    }
    if (tool !== this.activeTool) {
      if (this.activeTool.id === 'scaleFigure') {
        if (this.scaleFigureStart) this.setScaleFigurePosition(this.scaleFigureStart);
        this.scaleFigureStart = null;
        this.scaleFigureReturnTool = null;
      }
      if (this.activeTool.id === 'paste' && tool.id !== 'paste') {
        this.pasteReturnTool = null;
        this.pastePreviewKey = '';
      }
      if (this.activeTool.id === 'image' && tool.id !== 'image') this.clearPendingImage();
      this.toolPivot = null;
      this.activeTool.deactivate?.(this);
      this.activeTool = tool;
      tool.activate?.(this);
    } else {
      tool.onCancel?.(this);
    }
    document.body.classList.toggle('tool-select', tool.id === 'select');
    for (const btn of this.toolButtons) {
      btn.classList.toggle('active', btn.dataset.tool === tool.id);
    }
    this.placeFigureBtn.classList.toggle('active', tool.id === 'scaleFigure');
    this.placeFigureBtn.setAttribute('aria-pressed', String(tool.id === 'scaleFigure'));
    this.view.setPreviewLines(null);
    this.view.setPreviewPolygon(null);
    this.view.setGhost(null);
    this.view.setHoverFace(this.index, null);
    this.view.setHoverEdge(this.index, null);
    this.hideSnap();
    this.hideTip();
    this.hideSelectBox();
    this.hideModifierBadge();
    this.measureInput.value = '';
    this.measureInput.blur();
    this.showHint(tool.hint);
    this.setTexturePanelOpen(tool.id === 'paint');
    if (tool.measurementLabel) {
      this.measureBox.classList.remove('disabled');
      this.measureLabel.textContent = tool.measurementLabel;
      this.updateMeasurePlaceholder();
    } else {
      this.measureBox.classList.add('disabled');
    }
    if (tool.id === 'window') (tool as WindowTool).beginFromSelection(this);
    this.updateToolOptionsUI();
    this.updatePivotMarker();
  }

  private bindSegmentsInput(
    input: HTMLInputElement,
    key: string,
    clamp: (segments: number) => number,
    toolId: 'circle' | 'arc',
  ): void {
    const field = toolId === 'circle' ? 'circleSegments' : 'arcSegments';
    const sync = (normalizeInput: boolean) => {
      const value = input.valueAsNumber;
      if (Number.isFinite(value)) this[field] = clamp(value);
      if (normalizeInput) input.value = String(this[field]);
      writeStored(key, String(this[field]));
      this.updateToolOptionsUI();
      if (this.activeTool.id === toolId) this.activeTool.onMove?.(this);
    };
    input.addEventListener('input', () => sync(false));
    input.addEventListener('change', () => sync(true));
  }

  private updateToolOptionsUI(): void {
    const bevelActive = this.activeTool.id === 'bevel';
    const circleActive = this.activeTool.id === 'circle';
    const arcActive = this.activeTool.id === 'arc';
    const lineActive = this.activeTool.id === 'line';
    const selectActive = this.activeTool.id === 'select';
    const hideActive = this.activeTool.id === 'hide';
    const flipActive = this.activeTool.id === 'flip';
    const rotateActive = this.activeTool.id === 'rotate';
    const arrayActive = this.activeTool.id === 'array';
    const scaleActive = this.activeTool.id === 'scale';
    const paintActive = this.activeTool.id === 'paint';
    const imageActive = this.activeTool.id === 'image';
    this.bevelOptionsEl.classList.toggle('hidden', !bevelActive);
    this.circleOptionsEl.classList.toggle('hidden', !circleActive);
    this.arcOptionsEl.classList.toggle('hidden', !arcActive);
    this.lineOptionsEl.classList.toggle('hidden', !lineActive);
    this.selectOptionsEl.classList.toggle('hidden', !selectActive);
    this.hideOptionsEl.classList.toggle('hidden', !hideActive);
    this.flipOptionsEl.classList.toggle('hidden', !flipActive);
    this.rotateOptionsEl.classList.toggle('hidden', !rotateActive);
    this.arrayOptionsEl.classList.toggle('hidden', !arrayActive);
    this.scaleOptionsEl.classList.toggle('hidden', !scaleActive);
    this.paintOptionsEl.classList.toggle('hidden', !paintActive);
    this.imageOptionsEl.classList.toggle('hidden', !imageActive);
    document.body.classList.toggle(
      'tool-options-open',
      bevelActive || circleActive || arcActive || lineActive || selectActive || hideActive || flipActive || rotateActive || arrayActive || scaleActive || paintActive || imageActive,
    );
    if (imageActive) this.updateImageOpacityLabel();
    if (hideActive) {
      const hidden = hiddenSceneItemCount(this.scene);
      this.hideCountEl.textContent = `Hidden: ${hidden}`;
      this.unhideAllBtn.disabled = hidden === 0;
    }
    if (arrayActive) {
      this.arrayCountInput.value = String((this.tools.array as ArrayTool).currentCount(this));
      this.applyArrayBtn.disabled = !this.currentSelectedGroupIds().some((id) =>
        this.scene.findGroup(id)?.array_modifier?.enabled,
      );
    }
    const selected = this.selection.faces;
    const smoothValues = this.selectedSmoothFaces().map((face) => face.smoothness);
    const smoothCount = smoothValues.length;
    this.shadeSmoothBtn.classList.toggle('active', selected.length > 0 && smoothCount === selected.length);
    this.shadeFlatBtn.classList.toggle('active', selected.length > 0 && smoothCount === 0);
    const hasSmooth = smoothCount > 0;
    this.shadeSmoothnessInput.disabled = !hasSmooth;
    const smoothPct = hasSmooth
      ? Math.round((smoothValues.reduce((a, b) => a + b, 0) / smoothValues.length) * 100)
      : 100;
    this.shadeSmoothnessInput.value = String(smoothPct);
    this.shadeSmoothnessValue.textContent = `${smoothPct}%`;
    this.fillBtn.disabled = this.selection.edges.length === 0;
    this.bevelAngleInput.disabled = this.bevelRound;
    this.bevelSegmentsField.classList.toggle('hidden', !this.bevelRound);
    const pointMode = this.pivotMode === 'point';
    for (const input of this.pivotInputs) input.value = this.pivotMode;
    for (const btn of this.pivotPickButtons) {
      btn.classList.toggle('hidden', !pointMode);
      btn.classList.toggle('active', this.pickingPivot);
      btn.textContent = this.pickingPivot ? 'Cancel Pick' : this.pivotPoint ? 'Move Pivot' : 'Pick Pivot';
    }
    if (bevelActive) this.measureLabel.textContent = this.bevelRound ? 'Radius' : 'Distance';
    const activeMaterial = this.activeMaterialId ? this.palette.entries.get(this.activeMaterialId) : null;
    this.paintTextureLabel.textContent = activeMaterial ? `Paint: ${activeMaterial.name}` : 'Paint: Default';
    if (paintActive && document.activeElement !== this.paintRotationInput) {
      this.paintRotationInput.value = String(Number(this.paintRotation.toFixed(4)));
    }
    this.syncOverlayLayout();
  }

  showHint(text: string): void {
    if (this.flashTimer !== null) {
      window.clearTimeout(this.flashTimer);
      this.flashTimer = null;
    }
    this.hintEl.classList.remove('error');
    this.hintEl.textContent = text;
  }

  /** Show a short error message in the status bar. */
  flash(text: string): void {
    if (this.flashTimer !== null) window.clearTimeout(this.flashTimer);
    this.hintEl.classList.add('error');
    this.hintEl.textContent = text;
    this.flashTimer = window.setTimeout(() => {
      this.flashTimer = null;
      this.hintEl.classList.remove('error');
      this.hintEl.textContent = this.activeTool.hint;
    }, 3000);
  }

  private submitMeasurement(): void {
    const text = this.measureInput.value;
    if (!this.activeTool.onSubmit) return;
    const keep = this.activeTool.onSubmit(this, text);
    if (keep) {
      this.measureInput.select();
    } else {
      this.measureInput.value = '';
      this.measureInput.blur();
    }
  }

  private openModalDialog(): HTMLElement | null {
    const dialogs = [
      this.importDialog,
      this.editDialog,
      this.categoryDialog,
      this.componentDialog,
      this.replaceDialog,
      this.settingsDialog,
      this.exportDialog,
      this.textDialog,
    ];
    for (const dialog of dialogs) {
      if (dialog && !dialog.classList.contains('hidden')) return dialog;
    }
    return null;
  }

  private trapModalFocus(e: KeyboardEvent, modal: HTMLElement): void {
    if (e.key !== 'Tab' || typeof modal.querySelectorAll !== 'function') return;
    const focusables = [
      ...modal.querySelectorAll<HTMLElement>(
        'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [href], [tabindex]:not([tabindex="-1"])',
      ),
    ].filter(
      (el) =>
        !el.classList.contains('hidden') &&
        (typeof el.getClientRects !== 'function' || el.getClientRects().length > 0),
    );
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    const active = typeof document !== 'undefined' ? document.activeElement : null;
    const inside = !!active && typeof modal.contains === 'function' && modal.contains(active);
    if (e.shiftKey) {
      if (!inside || active === first) {
        e.preventDefault();
        last.focus();
      }
    } else if (!inside || active === last) {
      e.preventDefault();
      first.focus();
    }
  }

  private isTextEntryTarget(target: EventTarget | null): boolean {
    if (typeof HTMLElement === 'undefined' || !(target instanceof HTMLElement)) return false;
    if (target.isContentEditable) return true;
    const tag = target.tagName;
    if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (tag !== 'INPUT') return false;
    const type = (target as HTMLInputElement).type.toLowerCase();
    return !['checkbox', 'radio', 'button', 'submit', 'reset', 'file', 'range', 'color'].includes(type);
  }

  private onKeyDown(e: KeyboardEvent): void {
    const modalDialog = this.openModalDialog();
    if (modalDialog) {
      if (modalDialog === this.textDialog && e.key === 'Escape') {
        e.preventDefault();
        this.closeTextDialog();
        return;
      }
      if (e.key === 'Tab') this.trapModalFocus(e, modalDialog);
      return;
    }
    if (e.target === this.measureInput) return;
    if (typeof HTMLElement !== 'undefined' && e.target instanceof HTMLElement) {
      if (e.target.closest('#windowPanel')) {
        if (e.key === 'Escape') {
          e.preventDefault();
          this.cancelWindowPreview();
        }
        return;
      }
      if (this.isTextEntryTarget(e.target)) return;
      if (e.target.closest('.tool-options')) return;
    }
    const key = e.key;
    const mod = e.ctrlKey || e.metaKey;
    if (key !== 'Control' && key !== 'Alt' && key !== 'Meta' && (mod || e.altKey)) {
      // A modifier with another key is a shortcut, not a modifier tap for the tool.
      this.activeTool.onModifierChord?.(this);
    }
    if (mod && key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) this.redo();
      else this.undo();
      return;
    }
    if (mod && key.toLowerCase() === 'y') {
      e.preventDefault();
      this.redo();
      return;
    }
    if (mod && key.toLowerCase() === 'c') {
      e.preventDefault();
      this.copySelection(false);
      return;
    }
    if (mod && key.toLowerCase() === 'x') {
      e.preventDefault();
      this.copySelection(true);
      return;
    }
    if (mod && key.toLowerCase() === 'v') {
      e.preventDefault();
      this.beginPastePlacement();
      return;
    }
    if (key === 'Control' || key === 'Alt' || key === 'Meta') {
      // Modifier keys can be used by the active tool (Push/Pull copy mode).
      if (this.activeTool.onKeyDown?.(this, e)) e.preventDefault();
      return;
    }
    if (mod || e.altKey) return;

    if (key === 'F6' || key === 'F5' || key === 'F4') {
      e.preventDefault();
      if (!e.repeat) this.flipSelection(key === 'F6' ? 'x' : key === 'F5' ? 'y' : 'z');
      return;
    }
    if (key === 'Escape') {
      if (this.contextMenuEl && !this.contextMenuEl.classList.contains('hidden')) {
        e.preventDefault();
        this.hideContextMenu();
        return;
      }
      if (this.activeTool.id === 'paste') {
        e.preventDefault();
        this.cancelPastePlacement();
        return;
      }
      if (this.activeTool.id === 'texture') {
        e.preventDefault();
        this.activeTool.onCancel?.(this);
        this.hideSnap();
        this.hideTip();
        return;
      }
      if (this.activeTool.id === 'image') {
        e.preventDefault();
        this.activeTool.onCancel?.(this);
        this.hideSnap();
        this.hideTip();
        return;
      }
      this.clearInference();
      if (this.groupPickMode) this.cancelGroupByMaterialPick();
      else if (this.pickingPivot) this.cancelPivotPick();
      else {
        this.activeTool.onCancel?.(this);
        if (this.scene.activeContextPath.length > 1) this.exitActiveContext();
      }
      this.hideSnap();
      this.hideTip();
      return;
    }
    if (this.activeTool.onKeyDown?.(this, e)) {
      e.preventDefault();
      return;
    }
    if (!e.shiftKey && key.toLowerCase() === 'd') {
      if (!e.repeat) this.fillSelection();
      e.preventDefault();
      return;
    }
    const shortcutTool = toolShortcutFor(key, e.shiftKey);
    if (shortcutTool) {
      if (key === ' ') e.preventDefault();
      if (shortcutTool === 'image') this.selectImageTool();
      else this.setTool(shortcutTool);
      return;
    }
    if (e.shiftKey) return;
    const k = key.toLowerCase();
    if (k === 'g') {
      if (!e.repeat) this.setGridSnap(!this.gridSnap);
      return;
    }
    if (this.activeTool.measurementLabel && /^[0-9.\-]$/.test(key)) {
      e.preventDefault();
      this.focusMeasurement(key);
    }
  }

  private focusMeasurement(initial: string): void {
    this.measureInput.value = initial;
    this.measureInput.focus();
    const n = this.measureInput.value.length;
    this.measureInput.setSelectionRange(n, n);
  }
}

