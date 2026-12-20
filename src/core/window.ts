import { Matrix4, Vector3 } from 'three';
import { arrange, pointInLoops, type Pt } from './arrange2d';
import { loopsArea2D, loopsToSegs, regionsInside } from './merge';
import {
  Model,
  WELD_EPS,
  collapseDuplicates,
  newellNormal,
  to2D,
  to3D,
  type Face,
} from './model';
import { addBox } from './ops';
import { Scene, splitEdgesAtVertices, type ComponentDefinition, type SceneNode } from './scene';

/** Model units are inches. Convert the meter-based defaults and limits. */
export const METERS_TO_INCHES = 39.37007874015748;
const m = (value: number): number => value * METERS_TO_INCHES;

export const WINDOW_FRAME_MATERIAL_ID = 'window-frame';
export const WINDOW_GLASS_MATERIAL_ID = 'window-glass';

export const WINDOW_MATERIALS: ReadonlyArray<{
  id: string;
  name: string;
  color: string;
  opacity?: number;
}> = [
  { id: WINDOW_FRAME_MATERIAL_ID, name: 'Window Frame', color: '#475569' },
  { id: WINDOW_GLASS_MATERIAL_ID, name: 'Window Glass', color: '#93c5fd', opacity: 0.35 },
];

export interface WindowParams {
  frame_width: number;
  frame_depth: number;
  frame_offset: number;
  include_sash: boolean;
  sash_width: number;
  sash_depth: number;
  rows: number;
  cols: number;
  muntin_width: number;
  muntin_depth: number;
  glass_thickness: number;
  glass_inset_z: number;
  cut_wall_opening: boolean;
  /** Also cut a matching hole in a thin parallel back wall face and add reveal faces. */
  cut_through_wall: boolean;
}

export const DEFAULT_WINDOW_PARAMS: WindowParams = {
  frame_width: m(0.06),
  frame_depth: m(0.12),
  frame_offset: m(-0.06),
  include_sash: true,
  sash_width: m(0.04),
  sash_depth: m(0.05),
  rows: 2,
  cols: 2,
  muntin_width: m(0.02),
  muntin_depth: m(0.025),
  glass_thickness: m(0.008),
  glass_inset_z: 0,
  cut_wall_opening: true,
  cut_through_wall: false,
};

export const WINDOW_NUMERIC_KEYS = [
  'frame_width',
  'frame_depth',
  'frame_offset',
  'sash_width',
  'sash_depth',
  'rows',
  'cols',
  'muntin_width',
  'muntin_depth',
  'glass_thickness',
  'glass_inset_z',
] as const;
export type WindowNumericKey = (typeof WINDOW_NUMERIC_KEYS)[number];

export const WINDOW_TOGGLE_KEYS = ['include_sash', 'cut_wall_opening', 'cut_through_wall'] as const;
export type WindowToggleKey = (typeof WINDOW_TOGGLE_KEYS)[number];

const MIN_PANE = m(0.01);
const MIN_FACE = 0.25;
const PLANE_TOL = 0.01;
/** Thickest wall (in inches) that the through-wall opening cut will bridge. */
export const MAX_THICK_WALL_DEPTH = 24;
const BACK_FACE_DOT = 0.999;

function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/** Clamp parameters so the frame, sash, panes and muntins always keep positive space. */
export function clampWindowParams(raw: Partial<WindowParams>, width: number, height: number): WindowParams {
  const safeW = Number.isFinite(width) && width >= MIN_FACE ? width : 48;
  const safeH = Number.isFinite(height) && height >= MIN_FACE ? height : 48;
  const minSide = Math.min(safeW, safeH);

  const maxFrame = Math.max(0.01, minSide / 2.2 - 1e-4);
  const frame_width = clamp(finite(raw.frame_width, DEFAULT_WINDOW_PARAMS.frame_width), 0.01, maxFrame);
  const innerW = startedWidth(safeW, frame_width);
  const innerH = startedWidth(safeH, frame_width);
  const maxSash = Math.max(0.01, Math.min(innerW, innerH) / 2.2 - 1e-4);
  const sash_width = clamp(finite(raw.sash_width, DEFAULT_WINDOW_PARAMS.sash_width), 0.01, maxSash);

  const include_sash =
    typeof raw.include_sash === 'boolean' ? raw.include_sash : DEFAULT_WINDOW_PARAMS.include_sash;
  const cut_wall_opening =
    typeof raw.cut_wall_opening === 'boolean'
      ? raw.cut_wall_opening
      : DEFAULT_WINDOW_PARAMS.cut_wall_opening;
  const cut_through_wall =
    typeof raw.cut_through_wall === 'boolean'
      ? raw.cut_through_wall
      : DEFAULT_WINDOW_PARAMS.cut_through_wall;

  const rows = clamp(Math.round(finite(raw.rows, DEFAULT_WINDOW_PARAMS.rows)), 1, 20);
  const cols = clamp(Math.round(finite(raw.cols, DEFAULT_WINDOW_PARAMS.cols)), 1, 20);

  const glassW = include_sash ? innerW - 2 * sash_width : innerW;
  const glassH = include_sash ? innerH - 2 * sash_width : innerH;
  let muntin_width = Math.max(0, finite(raw.muntin_width, DEFAULT_WINDOW_PARAMS.muntin_width));
  const maxFromCols = cols > 1 ? Math.max(0, (glassW - cols * MIN_PANE) / (cols - 1)) : Infinity;
  const maxFromRows = rows > 1 ? Math.max(0, (glassH - rows * MIN_PANE) / (rows - 1)) : Infinity;
  const maxMuntin = Math.min(maxFromCols, maxFromRows);
  muntin_width = Math.min(
    muntin_width,
    Number.isFinite(maxMuntin) ? maxMuntin : Math.min(glassW, glassH),
  );

  return {
    frame_width,
    frame_depth: clamp(finite(raw.frame_depth, DEFAULT_WINDOW_PARAMS.frame_depth), 0.01, 10000),
    frame_offset: clamp(finite(raw.frame_offset, DEFAULT_WINDOW_PARAMS.frame_offset), -10000, 10000),
    include_sash,
    sash_width,
    sash_depth: clamp(finite(raw.sash_depth, DEFAULT_WINDOW_PARAMS.sash_depth), 0.01, 10000),
    rows,
    cols,
    muntin_width: Math.max(0, muntin_width),
    muntin_depth: clamp(finite(raw.muntin_depth, DEFAULT_WINDOW_PARAMS.muntin_depth), 0.01, 10000),
    glass_thickness: clamp(
      finite(raw.glass_thickness, DEFAULT_WINDOW_PARAMS.glass_thickness),
      0.001,
      10000,
    ),
    glass_inset_z: clamp(finite(raw.glass_inset_z, DEFAULT_WINDOW_PARAMS.glass_inset_z), -10000, 10000),
    cut_wall_opening,
    cut_through_wall,
  };
}

function startedWidth(length: number, frameWidth: number): number {
  return Math.max(0.001, length - 2 * frameWidth);
}

export interface WindowBasis {
  origin: Vector3;
  /** Width axis along the bottom edge. */
  u: Vector3;
  /** Height axis into the face. */
  v: Vector3;
  /** Face normal. */
  n: Vector3;
  width: number;
  height: number;
  /** Definition-local coordinates to active-group coordinates. */
  transform: Matrix4;
}

export type WindowFaceResult =
  | { ok: true; basis: WindowBasis }
  | { ok: false; error: string };

function pointSegmentDistance(point: Vector3, a: Vector3, b: Vector3): number {
  const ab = b.clone().sub(a);
  const len2 = ab.lengthSq();
  if (len2 < 1e-12) return point.distanceTo(a);
  const t = clamp(point.clone().sub(a).dot(ab) / len2, 0, 1);
  return point.distanceTo(a.clone().addScaledVector(ab, t));
}

function cleanCornerLoop(points: Vector3[]): Vector3[] {
  let loop: Vector3[] = [];
  for (const point of points) {
    if (loop.length === 0 || loop[loop.length - 1].distanceTo(point) > WELD_EPS) loop.push(point);
  }
  while (loop.length > 1 && loop[0].distanceTo(loop[loop.length - 1]) <= WELD_EPS) loop.pop();
  let changed = true;
  while (changed && loop.length > 4) {
    changed = false;
    for (let i = 0; i < loop.length; i++) {
      const prev = loop[(i + loop.length - 1) % loop.length];
      const point = loop[i];
      const next = loop[(i + 1) % loop.length];
      const between = point.clone().sub(prev).dot(point.clone().sub(next)) <= 0;
      if (between && pointSegmentDistance(point, prev, next) <= WELD_EPS) {
        loop = loop.filter((_, index) => index !== i);
        changed = true;
        break;
      }
    }
  }
  return loop;
}

/** Find the rectangular face frame, or a short message when the face is not a planar rectangle. */
export function resolveWindowFace(model: Model, faceId: number): WindowFaceResult {
  const face = model.faces.get(faceId);
  if (!face || !face.loops[0]) return { ok: false, error: 'Click a rectangular face.' };
  if (face.loops.length > 1) return { ok: false, error: 'Select a rectangular face without holes.' };
  const rawPoints = face.loops[0].map((id) => model.position(id));
  const points = cleanCornerLoop(rawPoints);
  if (points.length !== 4) return { ok: false, error: 'Select a rectangular face.' };

  const normal = newellNormal(points);
  if (normal.lengthSq() < 1e-16) return { ok: false, error: 'Select a rectangular face.' };
  const n = normal.normalize();
  for (const point of rawPoints) {
    if (Math.abs(point.clone().sub(points[0]).dot(n)) > PLANE_TOL) {
      return { ok: false, error: 'Select a flat rectangular face.' };
    }
  }

  let edgeIndex = 0;
  let edgeScore = { midZ: Infinity, xAlign: -1 };
  for (let i = 0; i < 4; i++) {
    const a = points[i];
    const b = points[(i + 1) % 4];
    const midZ = (a.z + b.z) / 2;
    const delta = b.clone().sub(a);
    const length = delta.length();
    const xAlign = length > 1e-9 ? Math.abs(delta.x) / length : 0;
    const lower = midZ < edgeScore.midZ - 1e-6;
    const sameHeight = Math.abs(midZ - edgeScore.midZ) <= 1e-6;
    if (lower || (sameHeight && xAlign > edgeScore.xAlign + 1e-6)) {
      edgeIndex = i;
      edgeScore = { midZ, xAlign };
    }
  }

  const ordered = [0, 1, 2, 3].map((offset) => points[(edgeIndex + offset) % 4]);
  const p0 = ordered[0];
  const u = ordered[1].clone().sub(p0);
  const width = u.length();
  if (width < MIN_FACE) return { ok: false, error: 'The selected face is too small for a window.' };
  u.normalize();
  const v = new Vector3().crossVectors(n, u).normalize();
  if (v.lengthSq() < 1e-12) return { ok: false, error: 'Select a rectangular face.' };

  const coords = ordered.map((point) => {
    const delta = point.clone().sub(p0);
    return { x: delta.dot(u), y: delta.dot(v) };
  });
  const height = coords[3].y;
  if (height < MIN_FACE) return { ok: false, error: 'The selected face is too small for a window.' };
  const tol = Math.max(0.02, Math.max(width, height) * 0.002);
  const rectangular =
    Math.abs(coords[1].x - width) <= tol &&
    Math.abs(coords[1].y) <= tol &&
    Math.abs(coords[2].x - width) <= tol &&
    Math.abs(coords[2].y - height) <= tol &&
    Math.abs(coords[3].x) <= tol;
  if (!rectangular) return { ok: false, error: 'Select a rectangular face.' };

  return {
    ok: true,
    basis: {
      origin: p0.clone(),
      u,
      v,
      n,
      width,
      height,
      transform: new Matrix4().makeBasis(u, v, n).setPosition(p0),
    },
  };
}

export type WindowMaterialSlot = 'frame' | 'glass';

export interface WindowPart {
  slot: WindowMaterialSlot;
  u0: number;
  u1: number;
  v0: number;
  v1: number;
  z0: number;
  z1: number;
}

function addRing(
  parts: WindowPart[],
  u0: number,
  u1: number,
  v0: number,
  v1: number,
  border: number,
  z0: number,
  z1: number,
  slot: WindowMaterialSlot,
): void {
  parts.push(
    { slot, u0, u1, v0, v1: v0 + border, z0, z1 },
    { slot, u0, u1, v0: v1 - border, v1, z0, z1 },
    { slot, u0, u1: u0 + border, v0: v0 + border, v1: v1 - border, z0, z1 },
    { slot, u0: u1 - border, u1, v0: v0 + border, v1: v1 - border, z0, z1 },
  );
}

/** Build all axis-aligned part boxes in definition-local window coordinates. */
export function buildWindowParts(raw: Partial<WindowParams>, width: number, height: number): WindowPart[] {
  const params = clampWindowParams(raw, width, height);
  const parts: WindowPart[] = [];
  const zFrame0 = params.frame_offset;
  const zFrame1 = params.frame_offset + params.frame_depth;
  addRing(parts, 0, width, 0, height, params.frame_width, zFrame0, zFrame1, 'frame');

  const innerU0 = params.frame_width;
  const innerU1 = width - params.frame_width;
  const innerV0 = params.frame_width;
  const innerV1 = height - params.frame_width;
  const zCenter = params.frame_offset + params.frame_depth / 2;

  let glassU0 = innerU0;
  let glassU1 = innerU1;
  let glassV0 = innerV0;
  let glassV1 = innerV1;

  if (params.include_sash) {
    const zSash0 = zCenter - params.sash_depth / 2;
    const zSash1 = zCenter + params.sash_depth / 2;
    addRing(parts, innerU0, innerU1, innerV0, innerV1, params.sash_width, zSash0, zSash1, 'frame');
    glassU0 = innerU0 + params.sash_width;
    glassU1 = innerU1 - params.sash_width;
    glassV0 = innerV0 + params.sash_width;
    glassV1 = innerV1 - params.sash_width;
  }

  const glassW = glassU1 - glassU0;
  const glassH = glassV1 - glassV0;
  const muntinWidth = params.muntin_width;
  const paneW = (glassW - (params.cols - 1) * muntinWidth) / params.cols;
  const paneH = (glassH - (params.rows - 1) * muntinWidth) / params.rows;
  const zMuntin0 = zCenter - params.muntin_depth / 2;
  const zMuntin1 = zCenter + params.muntin_depth / 2;

  if (muntinWidth > 0) {
    for (let i = 1; i < params.cols; i++) {
      const ui = glassU0 + i * paneW + (i - 1) * muntinWidth;
      parts.push({
        slot: 'frame',
        u0: ui,
        u1: ui + muntinWidth,
        v0: glassV0,
        v1: glassV1,
        z0: zMuntin0,
        z1: zMuntin1,
      });
    }
    for (let r = 1; r < params.rows; r++) {
      const vj = glassV0 + r * paneH + (r - 1) * muntinWidth;
      for (let c = 0; c < params.cols; c++) {
        const columnStart = glassU0 + c * (paneW + muntinWidth);
        parts.push({
          slot: 'frame',
          u0: columnStart,
          u1: columnStart + paneW,
          v0: vj,
          v1: vj + muntinWidth,
          z0: zMuntin0,
          z1: zMuntin1,
        });
      }
    }
  }

  const zGlass = zCenter + params.glass_inset_z;
  const zGlass0 = zGlass - params.glass_thickness / 2;
  const zGlass1 = zGlass + params.glass_thickness / 2;
  for (let r = 0; r < params.rows; r++) {
    const v0 = glassV0 + r * (paneH + muntinWidth);
    for (let c = 0; c < params.cols; c++) {
      const u0 = glassU0 + c * (paneW + muntinWidth);
      parts.push({
        slot: 'glass',
        u0,
        u1: u0 + paneW,
        v0,
        v1: v0 + paneH,
        z0: zGlass0,
        z1: zGlass1,
      });
    }
  }
  return parts;
}

/** Build the window mesh in definition-local coordinates (X width, Y height, Z normal). */
export function buildWindowModel(raw: Partial<WindowParams>, width: number, height: number): Model {
  const model = new Model();
  const unitX = new Vector3(1, 0, 0);
  const unitY = new Vector3(0, 1, 0);
  const unitZ = new Vector3(0, 0, 1);
  for (const part of buildWindowParts(raw, width, height)) {
    const faceIds = addBox(
      model,
      new Vector3(part.u0, part.v0, part.z0),
      unitX,
      unitY,
      unitZ,
      part.u1 - part.u0,
      part.v1 - part.v0,
      part.z1 - part.z0,
    );
    const materialId = part.slot === 'glass' ? WINDOW_GLASS_MATERIAL_ID : WINDOW_FRAME_MATERIAL_ID;
    for (const faceId of faceIds) {
      const face = model.faces.get(faceId);
      if (face) face.materialId = materialId;
    }
  }
  return model;
}

export function windowDefinitionName(width: number, height: number): string {
  const format = (value: number): string => String(Number(value.toFixed(2)));
  return `Window_${format(width)}x${format(height)}`;
}

export interface WindowInsertResult {
  node: SceneNode;
  definition: ComponentDefinition;
  params: WindowParams;
  basis: WindowBasis;
}

interface BackWallCandidate {
  face: Face;
  thickness: number;
}

interface StoredPoint {
  x: number;
  y: number;
  z: number;
}

interface StoredFaceData {
  loops: StoredPoint[][];
  smooth: boolean;
  smoothness: number;
  materialId: string | null;
  uvTransform: number[] | null;
  uvProjected: boolean;
  uvAuto?: boolean;
}

interface StoredBackFaceData extends StoredFaceData {
  thickness: number;
  keptFaceIds: number[];
}

interface WindowWallCutState {
  front?: StoredFaceData;
  back?: StoredBackFaceData;
  revealFaceIds?: number[];
}

interface WindowNodeState {
  cut_wall_opening: boolean;
  cut_through_wall: boolean;
  wallCut?: WindowWallCutState;
}

interface PreviousWindowCut {
  state: WindowWallCutState;
  managed: boolean;
}

interface ThickWallCutResult {
  back: StoredBackFaceData;
  revealFaceIds: number[];
}

interface LegacyRevealInfo {
  faceIds: number[];
  thickness: number | null;
  materialId: string | null;
}

function storedFaceData(model: Model, face: Face): StoredFaceData {
  return {
    loops: face.loops.map((loop) =>
      loop.map((id) => {
        const point = model.position(id);
        return { x: point.x, y: point.y, z: point.z };
      }),
    ),
    smooth: face.smooth,
    smoothness: face.smoothness,
    materialId: face.materialId,
    uvTransform: face.uvTransform ? [...face.uvTransform] : null,
    uvProjected: face.uvProjected === true,
    uvAuto: face.uvAuto === true,
  };
}

function storedFrontFromBasis(basis: WindowBasis, materialId: string | null): StoredFaceData {
  return {
    loops: [
      footprintCorners(basis).map((point) => ({
        x: point.x,
        y: point.y,
        z: point.z,
      })),
    ],
    smooth: false,
    smoothness: 1,
    materialId,
    uvTransform: null,
    uvProjected: false,
  };
}

function asWallCutState(raw: unknown): WindowWallCutState | null {
  return raw && typeof raw === 'object' && !Array.isArray(raw)
    ? (raw as WindowWallCutState)
    : null;
}

function readWindowNodeState(node: SceneNode): WindowNodeState | null {
  const raw = node.metadata?.window;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  const wallCut = asWallCutState(record.wallCut);
  return {
    cut_wall_opening: record.cut_wall_opening === true,
    cut_through_wall: record.cut_through_wall === true,
    ...(wallCut ? { wallCut } : {}),
  };
}

function hasWallCut(state: WindowWallCutState): boolean {
  return !!state.front || !!state.back || (state.revealFaceIds?.length ?? 0) > 0;
}

function writeWindowNodeState(node: SceneNode, state: WindowNodeState): void {
  const metadata = { ...(node.metadata ?? {}) };
  metadata.window = {
    cut_wall_opening: state.cut_wall_opening,
    cut_through_wall: state.cut_through_wall,
    ...(state.wallCut && hasWallCut(state.wallCut) ? { wallCut: state.wallCut } : {}),
  };
  node.metadata = metadata;
}

/** Node metadata wins. Old definition-level cut data still loads as managed once. */
function readPreviousWindowCut(node: SceneNode): PreviousWindowCut {
  const windowState = readWindowNodeState(node);
  if (windowState) return { state: windowState.wallCut ?? {}, managed: true };
  const legacyState = asWallCutState(node.definition.metadata?.windowWallCut);
  if (legacyState) return { state: legacyState, managed: true };
  return { state: {}, managed: false };
}

function addStoredFace(model: Model, data: StoredFaceData): number | null {
  const loops = data.loops
    .map((loop) =>
      collapseDuplicates(
        loop.map((point) => {
          const position = new Vector3(point.x, point.y, point.z);
          return model.findVertexNear(position, WELD_EPS) ?? model.addVertex(position);
        }),
      ),
    )
    .filter((loop) => loop.length >= 3);
  if (loops.length === 0) return null;
  return model.addFace(
    loops,
    data.smooth === true,
    typeof data.smoothness === 'number' ? data.smoothness : 1,
    typeof data.materialId === 'string' ? data.materialId : null,
    Array.isArray(data.uvTransform) && data.uvTransform.length >= 9
      ? [...data.uvTransform]
      : null,
    data.uvProjected === true,
    data.uvAuto === true,
  );
}

function removeFacesById(model: Model, faceIds: readonly number[] | undefined): void {
  for (const id of faceIds ?? []) {
    if (model.faces.has(id)) model.removeFace(id);
  }
}

function footprintCorners(basis: WindowBasis): Vector3[] {
  const p0 = basis.origin.clone();
  const p1 = p0.clone().addScaledVector(basis.u, basis.width);
  const p2 = p1.clone().addScaledVector(basis.v, basis.height);
  const p3 = p0.clone().addScaledVector(basis.v, basis.height);
  return [p0, p1, p2, p3];
}

function findBackWallFace(
  model: Model,
  basis: WindowBasis,
  footprint: Pt[],
): BackWallCandidate | null {
  const n = basis.n;
  const footprintArea = basis.width * basis.height;
  const candidates: BackWallCandidate[] = [];
  for (const face of model.faces.values()) {
    if (!face.loops[0]) continue;
    if (model.faceNormal(face).dot(n) > -BACK_FACE_DOT) continue;
    let planeD: number | null = null;
    let planar = true;
    for (const loop of face.loops) {
      for (const id of loop) {
        const d = model.position(id).sub(basis.origin).dot(n);
        if (planeD === null) planeD = d;
        else if (Math.abs(d - planeD) > PLANE_TOL) {
          planar = false;
          break;
        }
      }
      if (!planar) break;
    }
    if (!planar || planeD === null) continue;
    const thickness = -planeD;
    if (thickness <= WELD_EPS || thickness > MAX_THICK_WALL_DEPTH + 1e-6) continue;
    const backLoops = face.loops.map((loop) =>
      loop.map((id) => {
        const p = to2D({ origin: basis.origin, normal: n, u: basis.u, v: basis.v }, model.position(id));
        return { x: p.x, y: p.y };
      }),
    );
    const result = arrange(backLoops, loopsToSegs([footprint]));
    const overlap = regionsInside(
      result.regions,
      (sample) => pointInLoops(sample, backLoops) && pointInLoops(sample, [footprint]),
    );
    let coveredArea = 0;
    for (const region of overlap) {
      coveredArea += loopsArea2D([region.outer, ...region.holes]);
    }
    if (Math.abs(coveredArea - footprintArea) > Math.max(1e-3, footprintArea * 1e-5)) continue;
    candidates.push({ face, thickness });
  }
  candidates.sort((a, b) => a.thickness - b.thickness);
  return candidates[0] ?? null;
}

function hasQuadFace(model: Model, ids: readonly number[]): boolean {
  const wanted = new Set(ids);
  if (wanted.size !== 4) return true;
  for (const face of model.faces.values()) {
    if (face.loops.length !== 1 || face.loops[0].length !== 4) continue;
    if (face.loops[0].every((id) => wanted.has(id))) return true;
  }
  return false;
}

function cutThickWallOpeningForBasis(
  model: Model,
  basis: WindowBasis,
  revealMaterialId: string | null,
): ThickWallCutResult | null {
  const corners = footprintCorners(basis);
  const footprint: Pt[] = [
    { x: 0, y: 0 },
    { x: basis.width, y: 0 },
    { x: basis.width, y: basis.height },
    { x: 0, y: basis.height },
  ];
  const candidate = findBackWallFace(model, basis, footprint);
  if (!candidate) return null;
  const { face: backFace, thickness } = candidate;
  const backData: StoredBackFaceData = {
    ...storedFaceData(model, backFace),
    thickness,
    keptFaceIds: [],
  };
  const n = basis.n;
  const backFrame = model.faceFrame(backFace);
  const backLoops = backFace.loops.map((loop) =>
    loop.map((id) => {
      const p = to2D(backFrame, model.position(id));
      return { x: p.x, y: p.y };
    }),
  );
  const backFootprint = corners.map((corner) => {
    const p = to2D(backFrame, corner.clone().addScaledVector(n, -thickness));
    return { x: p.x, y: p.y };
  });
  const arrangement = arrange(backLoops, loopsToSegs([backFootprint]));
  const kept = regionsInside(
    arrangement.regions,
    (sample) => pointInLoops(sample, backLoops) && !pointInLoops(sample, [backFootprint]),
  );

  const smooth = backFace.smooth;
  const smoothness = backFace.smoothness;
  const materialId = backFace.materialId;
  const uvTransform = backFace.uvTransform ? [...backFace.uvTransform] : null;
  const uvProjected = backFace.uvProjected === true;
  const uvAuto = backFace.uvAuto === true;
  model.removeFace(backFace.id);

  const vertexAt = (pt: Pt): number => {
    const point = to3D(backFrame, pt.x, pt.y);
    const existing = model.findVertexNear(point, WELD_EPS);
    return existing ?? model.addVertex(point);
  };
  for (const region of kept) {
    const loops = [region.outer, ...region.holes]
      .map((loop) => collapseDuplicates(loop.map((pt) => vertexAt({ x: pt.x, y: pt.y }))))
      .filter((loop) => loop.length >= 3);
    if (loops.length === 0) continue;
    const faceId = model.addFace(
      loops,
      smooth,
      smoothness,
      materialId,
      uvTransform ? [...uvTransform] : null,
      uvProjected,
      uvAuto,
    );
    backData.keptFaceIds.push(faceId);
  }

  const frontIds = corners.map((corner) => {
    const existing = model.findVertexNear(corner, WELD_EPS);
    return existing ?? model.addVertex(corner);
  });
  const backIds = corners.map((corner) => {
    const point = corner.clone().addScaledVector(n, -thickness);
    const existing = model.findVertexNear(point, WELD_EPS);
    if (existing !== null) return existing;
    const p = to2D(backFrame, point);
    return model.addVertex(to3D(backFrame, p.x, p.y));
  });
  const revealFaceIds: number[] = [];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    const loop = [frontIds[i], frontIds[j], backIds[j], backIds[i]];
    if (hasQuadFace(model, loop)) continue;
    revealFaceIds.push(model.addFace([loop], false, 1, revealMaterialId));
  }
  splitEdgesAtVertices(model);
  return { back: backData, revealFaceIds };
}

/**
 * Cut a matching opening in a parallel back wall face and bridge the four reveal faces.
 * Returns false without changing the model when no thin matching back face is found.
 */
export function cutThickWallOpening(
  model: Model,
  sourceFaceId: number,
  basis: WindowBasis,
): boolean {
  const sourceFace = model.faces.get(sourceFaceId);
  if (!sourceFace || !sourceFace.loops[0]) return false;
  return cutThickWallOpeningForBasis(model, basis, sourceFace.materialId) !== null;
}

/** Window parameters for one instance, or null for other components. */
export function windowParamsFromNode(node: SceneNode | null | undefined): Partial<WindowParams> | null {
  const raw = node?.definition?.metadata?.windowParams;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const params = { ...(raw as Partial<WindowParams>) };
  const windowState = node ? readWindowNodeState(node) : null;
  if (windowState) {
    params.cut_wall_opening = windowState.cut_wall_opening;
    params.cut_through_wall = windowState.cut_through_wall;
  }
  return params;
}

/** Give copied window instances fresh cut settings without the source wall's cut data. */
export function resetCopiedWindows(node: SceneNode): void {
  const visit = (current: SceneNode): void => {
    if (windowParamsFromNode(current)) {
      writeWindowNodeState(current, { cut_wall_opening: false, cut_through_wall: false });
    }
    for (const child of current.children) visit(child);
  };
  visit(node);
}

/** Recover the placement frame and original opening size of a placed window component. */
export function resolveWindowComponent(
  node: SceneNode,
): { basis: WindowBasis; width: number; height: number } | null {
  if (!windowParamsFromNode(node)) return null;
  const mesh = node.definition.mesh;
  if (!mesh || mesh.vertices.size === 0) return null;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const vertex of mesh.vertices.values()) {
    minX = Math.min(minX, vertex.x);
    maxX = Math.max(maxX, vertex.x);
    minY = Math.min(minY, vertex.y);
    maxY = Math.max(maxY, vertex.y);
  }
  const width = maxX - minX;
  const height = maxY - minY;
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null;
  const transform = node.localTransform;
  const origin = new Vector3().setFromMatrixPosition(transform);
  const u = new Vector3().setFromMatrixColumn(transform, 0);
  const v = new Vector3().setFromMatrixColumn(transform, 1);
  const n = new Vector3().setFromMatrixColumn(transform, 2);
  if (u.lengthSq() < 1e-12 || v.lengthSq() < 1e-12 || n.lengthSq() < 1e-12) return null;
  u.normalize();
  v.normalize();
  n.normalize();
  return {
    width,
    height,
    basis: {
      origin,
      u,
      v,
      n,
      width,
      height,
      transform: transform.clone(),
    },
  };
}

function findMatchingOpeningFace(model: Model, basis: WindowBasis): Face | null {
  const corners = footprintCorners(basis);
  const tol = 0.02;
  for (const face of model.faces.values()) {
    if (face.loops.length !== 1 || face.loops[0].length < 4) continue;
    if (model.faceNormal(face).dot(basis.n) < 0.999) continue;
    let cornersFound = 0;
    let boundaryOk = true;
    for (const id of face.loops[0]) {
      const point = model.position(id);
      if (Math.abs(point.clone().sub(basis.origin).dot(basis.n)) > tol) {
        boundaryOk = false;
        break;
      }
      const x = point.clone().sub(basis.origin).dot(basis.u);
      const y = point.clone().sub(basis.origin).dot(basis.v);
      const onBoundary =
        Math.min(Math.abs(x), Math.abs(x - basis.width), Math.abs(y), Math.abs(y - basis.height)) <= tol;
      if (
        !onBoundary ||
        x < -tol ||
        x > basis.width + tol ||
        y < -tol ||
        y > basis.height + tol
      ) {
        boundaryOk = false;
        break;
      }
    }
    if (!boundaryOk) continue;
    for (const corner of corners) {
      if (face.loops[0].some((id) => model.position(id).distanceTo(corner) <= tol)) cornersFound++;
    }
    if (cornersFound === 4) return face;
  }
  return null;
}

function restoreFrontWallFace(
  model: Model,
  basis: WindowBasis,
  stored: StoredFaceData | undefined,
  fallbackMaterialId: string | null,
): void {
  if (findMatchingOpeningFace(model, basis)) return;
  if (stored && addStoredFace(model, stored) !== null) return;
  const ids = footprintCorners(basis).map((corner) => {
    const existing = model.findVertexNear(corner, WELD_EPS);
    return existing ?? model.addVertex(corner);
  });
  model.addFace([ids], false, 1, fallbackMaterialId);
}

function restoreStoredBackFace(model: Model, back: StoredBackFaceData): void {
  removeFacesById(model, back.keptFaceIds);
  addStoredFace(model, back);
}

function detectLegacyRevealFaces(model: Model, basis: WindowBasis): LegacyRevealInfo {
  const tol = 0.02;
  const faceIds: number[] = [];
  let thickness: number | null = null;
  let materialId: string | null = null;
  let hasMaterialSample = false;
  for (const face of model.faces.values()) {
    if (face.loops.length !== 1 || face.loops[0].length !== 4) continue;
    if (Math.abs(model.faceNormal(face).dot(basis.n)) > 1e-4) continue;
    let valid = true;
    let hasFront = false;
    let hasBack = false;
    const corners = new Set<string>();
    for (const id of face.loops[0]) {
      const delta = model.position(id).sub(basis.origin);
      const d = delta.dot(basis.n);
      const x = delta.dot(basis.u);
      const y = delta.dot(basis.v);
      const nearX =
        Math.abs(x) <= tol ? 0 : Math.abs(x - basis.width) <= tol ? 1 : -1;
      const nearY =
        Math.abs(y) <= tol ? 0 : Math.abs(y - basis.height) <= tol ? 1 : -1;
      if (nearX < 0 || nearY < 0) {
        valid = false;
        break;
      }
      if (Math.abs(d) <= tol) {
        hasFront = true;
      } else {
        const t = -d;
        if (t <= WELD_EPS || t > MAX_THICK_WALL_DEPTH + 1e-6) {
          valid = false;
          break;
        }
        if (thickness === null) thickness = t;
        else if (Math.abs(t - thickness) > tol) {
          valid = false;
          break;
        }
        hasBack = true;
      }
      corners.add(`${nearX}-${nearY}`);
    }
    if (!valid || !hasFront || !hasBack || corners.size !== 2) continue;
    const [first, second] = [...corners].map((key) => key.split('-').map(Number));
    if (first[0] !== second[0] && first[1] !== second[1]) continue;
    if (!hasMaterialSample) {
      materialId = face.materialId;
      hasMaterialSample = true;
    }
    faceIds.push(face.id);
  }
  return { faceIds, thickness, materialId };
}

function fillLegacyBackHole(model: Model, basis: WindowBasis): boolean {
  const tol = 0.02;
  const n = basis.n;
  for (const face of model.faces.values()) {
    if (face.loops.length < 2 || !face.loops[0] || face.loops[0].length === 0) continue;
    if (model.faceNormal(face).dot(n) > -BACK_FACE_DOT) continue;
    const planeD = model.position(face.loops[0][0]).sub(basis.origin).dot(n);
    const thickness = -planeD;
    if (thickness <= WELD_EPS || thickness > MAX_THICK_WALL_DEPTH + 1e-6) continue;
    let planar = true;
    for (const loop of face.loops) {
      for (const id of loop) {
        const d = model.position(id).sub(basis.origin).dot(n);
        if (Math.abs(d - planeD) > PLANE_TOL) {
          planar = false;
          break;
        }
      }
      if (!planar) break;
    }
    if (!planar) continue;
    const corners = footprintCorners(basis).map((corner) =>
      corner.clone().addScaledVector(n, -thickness),
    );
    for (let index = 1; index < face.loops.length; index++) {
      const loop = face.loops[index];
      if (loop.length < 4) continue;
      let boundaryOk = true;
      for (const id of loop) {
        const delta = model.position(id).sub(basis.origin);
        const x = delta.dot(basis.u);
        const y = delta.dot(basis.v);
        const onBoundary =
          Math.min(
            Math.abs(x),
            Math.abs(x - basis.width),
            Math.abs(y),
            Math.abs(y - basis.height),
          ) <= tol;
        if (!onBoundary || x < -tol || x > basis.width + tol || y < -tol || y > basis.height + tol) {
          boundaryOk = false;
          break;
        }
      }
      if (!boundaryOk) continue;
      const foundCorners = corners.filter((corner) =>
        loop.some((id) => model.position(id).distanceTo(corner) <= tol),
      ).length;
      if (foundCorners === 4) {
        face.loops.splice(index, 1);
        return true;
      }
    }
  }
  return false;
}

function addFallbackBackFace(
  model: Model,
  basis: WindowBasis,
  thickness: number,
  materialId: string | null,
): void {
  const corners = footprintCorners(basis).map((corner) =>
    corner.clone().addScaledVector(basis.n, -thickness),
  );
  const ids = [corners[3], corners[2], corners[1], corners[0]].map((corner) => {
    const existing = model.findVertexNear(corner, WELD_EPS);
    return existing ?? model.addVertex(corner);
  });
  model.addFace([ids], false, 1, materialId);
}

function hasBackFaceCoveringOpening(
  model: Model,
  basis: WindowBasis,
  thickness: number,
): boolean {
  const n = basis.n;
  const center = basis.origin.clone()
    .addScaledVector(basis.u, basis.width / 2)
    .addScaledVector(basis.v, basis.height / 2)
    .addScaledVector(n, -thickness);
  for (const face of model.faces.values()) {
    if (!face.loops[0] || face.loops[0].length < 3) continue;
    if (model.faceNormal(face).dot(n) > -BACK_FACE_DOT) continue;
    let planar = true;
    for (const loop of face.loops) {
      for (const id of loop) {
        const d = model.position(id).sub(basis.origin).dot(n);
        if (Math.abs(-d - thickness) > PLANE_TOL) {
          planar = false;
          break;
        }
      }
      if (!planar) break;
    }
    if (!planar) continue;
    const frame = model.faceFrame(face);
    const loops = face.loops.map((loop) =>
      loop.map((id) => {
        const p = to2D(frame, model.position(id));
        return { x: p.x, y: p.y };
      }),
    );
    const sample = to2D(frame, center);
    if (pointInLoops(sample, loops)) return true;
  }
  return false;
}

function restoreLegacyThroughCut(model: Model, basis: WindowBasis, legacy: LegacyRevealInfo): void {
  if (legacy.faceIds.length === 0) return;
  removeFacesById(model, legacy.faceIds);
  if (fillLegacyBackHole(model, basis)) return;
  if (legacy.thickness === null) return;
  if (hasBackFaceCoveringOpening(model, basis, legacy.thickness)) return;
  addFallbackBackFace(model, basis, legacy.thickness, legacy.materialId);
}

function restorePreviousBack(
  model: Model,
  basis: WindowBasis,
  previous: WindowWallCutState,
  legacy: LegacyRevealInfo,
): void {
  if (previous.back) {
    removeFacesById(model, previous.revealFaceIds);
    restoreStoredBackFace(model, previous.back);
    return;
  }
  restoreLegacyThroughCut(model, basis, legacy);
}

function applyWindowWallCuts(
  model: Model,
  basis: WindowBasis,
  params: WindowParams,
  previousCut: PreviousWindowCut,
): WindowWallCutState {
  const { state: previous, managed } = previousCut;
  const legacy: LegacyRevealInfo = managed
    ? { faceIds: [], thickness: null, materialId: null }
    : detectLegacyRevealFaces(model, basis);
  const hasLegacyThrough = legacy.faceIds.length > 0;
  const previousRevealIds = previous.revealFaceIds ? [...previous.revealFaceIds] : [];

  if (!params.cut_wall_opening) {
    if (managed ? !!previous.front : true) {
      restoreFrontWallFace(
        model,
        basis,
        previous.front ?? (hasLegacyThrough
          ? storedFrontFromBasis(basis, legacy.materialId)
          : undefined),
        legacy.materialId,
      );
    }
    if (managed ? !!previous.back : hasLegacyThrough) {
      restorePreviousBack(model, basis, previous, legacy);
    }
    return {};
  }

  let frontStyle: StoredFaceData | undefined = previous.front;
  const frontFace = findMatchingOpeningFace(model, basis);
  if (frontFace) {
    frontStyle = storedFaceData(model, frontFace);
    model.removeFace(frontFace.id);
  } else if (!frontStyle && hasLegacyThrough) {
    frontStyle = storedFrontFromBasis(basis, legacy.materialId);
  }

  if (!params.cut_through_wall) {
    if (managed ? !!previous.back : hasLegacyThrough) {
      restorePreviousBack(model, basis, previous, legacy);
    }
    return frontStyle ? { front: frontStyle } : {};
  }

  if (previous.back) {
    return {
      ...(frontStyle ? { front: frontStyle } : {}),
      back: previous.back,
      revealFaceIds: previousRevealIds,
    };
  }

  // Re-cut a legacy through opening so the node gets full restore data.
  if (hasLegacyThrough) restoreLegacyThroughCut(model, basis, legacy);
  const cut = cutThickWallOpeningForBasis(model, basis, frontStyle?.materialId ?? legacy.materialId);
  if (cut) {
    return {
      ...(frontStyle ? { front: frontStyle } : {}),
      back: cut.back,
      revealFaceIds: cut.revealFaceIds,
    };
  }
  return frontStyle ? { front: frontStyle } : {};
}

export interface WindowUpdateResult {
  node: SceneNode;
  definition: ComponentDefinition;
  params: WindowParams;
  basis: WindowBasis;
}

/** Rebuild a placed window component from new parameters and reapply its wall opening cut. */
export function updateWindowComponent(
  scene: Scene,
  nodeId: number,
  rawParams: Partial<WindowParams>,
): WindowUpdateResult | null {
  const node = scene.findGroup(nodeId);
  if (!node || !node.parent || !windowParamsFromNode(node)) return null;
  const resolved = resolveWindowComponent(node);
  if (!resolved) return null;
  const { basis } = resolved;
  const params = clampWindowParams(rawParams, basis.width, basis.height);
  const definition = node.definition;
  const previousCut = readPreviousWindowCut(node);
  const baseMetadata = { ...(definition.metadata ?? {}) };
  delete baseMetadata.windowWallCut;
  definition.mesh = buildWindowModel(params, basis.width, basis.height);
  definition.isComponent = true;
  definition.cutsOpening = params.cut_wall_opening;
  const parent = node.parent;
  const nextCut = applyWindowWallCuts(parent.mesh, basis, params, previousCut);
  parent.mesh.prune();
  definition.metadata = { ...baseMetadata, windowParams: { ...params } };
  writeWindowNodeState(node, {
    cut_wall_opening: params.cut_wall_opening,
    cut_through_wall: params.cut_through_wall,
    ...(hasWallCut(nextCut) ? { wallCut: nextCut } : {}),
  });
  return { node, definition, params, basis };
}

/** Wrap a window component on a face and optionally delete that face as the wall opening. */
export function insertWindowComponent(
  scene: Scene,
  parent: SceneNode,
  faceId: number,
  rawParams: Partial<WindowParams>,
): WindowInsertResult | null {
  const resolved = resolveWindowFace(parent.mesh, faceId);
  if (!resolved.ok) return null;
  const { basis } = resolved;
  const params = clampWindowParams(rawParams, basis.width, basis.height);
  const mesh = buildWindowModel(params, basis.width, basis.height);
  const name = windowDefinitionName(basis.width, basis.height);
  const definition = scene.createDefinition(name, true, mesh, 'none', params.cut_wall_opening);
  definition.metadata = { windowParams: { ...params } };
  const node = scene.addComponentInstance(parent, definition.defId, {
    name,
    localTransform: basis.transform.clone(),
  });
  if (!node) return null;
  const wallCut: WindowWallCutState = {};
  if (params.cut_wall_opening) {
    const sourceFace = parent.mesh.faces.get(faceId);
    const revealMaterialId = sourceFace?.materialId ?? null;
    if (sourceFace) wallCut.front = storedFaceData(parent.mesh, sourceFace);
    if (params.cut_through_wall) {
      const cut = cutThickWallOpeningForBasis(parent.mesh, basis, revealMaterialId);
      if (cut) {
        wallCut.back = cut.back;
        wallCut.revealFaceIds = cut.revealFaceIds;
      }
    }
    parent.mesh.removeFace(faceId);
    parent.mesh.prune();
  }
  writeWindowNodeState(node, {
    cut_wall_opening: params.cut_wall_opening,
    cut_through_wall: params.cut_through_wall,
    ...(hasWallCut(wallCut) ? { wallCut } : {}),
  });
  return { node, definition, params, basis };
}
