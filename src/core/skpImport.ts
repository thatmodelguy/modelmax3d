import { Matrix4 } from 'three';
import {
  parseSkp,
  type Definition,
  type Instance,
  type Material,
  type ProgressInfo,
  type SkpModel,
} from 'openskp';
import { Model } from './model';
import { Scene, type ComponentDefinition, type SceneNode } from './scene';
import type { SkpImportMaterial, SkpImportProgress, SkpImportStats } from './skpImportTypes';

export type {
  SkpImportMaterial,
  SkpImportProgress,
  SkpImportStats,
} from './skpImportTypes';

export interface SkpImportResult extends SkpImportStats {
  scene: Scene;
  materials: SkpImportMaterial[];
}

export interface SkpImportOptions {
  onProgress?: (progress: SkpImportProgress) => void;
}

interface ImportContext {
  skp: SkpModel;
  scene: Scene;
  hiddenLayers: Set<string>;
  componentDefinitions: Map<number, ComponentDefinition>;
  componentBuilt: Set<number>;
  building: Set<string>;
  stats: SkpImportStats;
  onProgress?: (progress: SkpImportProgress) => void;
  processedFaces: number;
  totalFaces: number;
  materialBySlot: Map<number, SkpImportMaterial>;
  materials: SkpImportMaterial[];
}

const DEFAULT_TILE_SIZE = 24;

/** Convert SketchUp's 13-value row-major matrix into a three.js column-major matrix. */
export function skpInstanceMatrix(values: readonly number[] | null | undefined): Matrix4 {
  if (!values || values.length < 12 || values.some((value) => !Number.isFinite(value))) {
    return new Matrix4();
  }
  return new Matrix4().set(
    values[0], values[1], values[2], values[9],
    values[3], values[4], values[5], values[10],
    values[6], values[7], values[8], values[11],
    0, 0, 0, 1,
  );
}

function cleanLoop(ids: number[]): number[] {
  const out: number[] = [];
  for (const id of ids) {
    if (out.length === 0 || out[out.length - 1] !== id) out.push(id);
  }
  while (out.length > 1 && out[0] === out[out.length - 1]) out.pop();
  return out;
}

function clampTileSize(value: number, fallback: number): number {
  if (!Number.isFinite(value) || value <= 0) return fallback;
  return Math.max(0.1, Math.min(10000, value));
}

function rgbToHex(r: number, g: number, b: number): string {
  const channel = (value: number): string =>
    Math.max(0, Math.min(255, Math.round(Number.isFinite(value) ? value : 0)))
      .toString(16)
      .padStart(2, '0');
  return `#${channel(r)}${channel(g)}${channel(b)}`;
}

/** Detect image formats that a browser can display without a helper decoder. */
function sniffImageMime(bytes: Uint8Array): string | null {
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return 'image/png';
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'image/jpeg';
  }
  if (
    bytes.length >= 6 &&
    bytes[0] === 0x47 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x38
  ) {
    return 'image/gif';
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return 'image/webp';
  }
  if (bytes.length >= 2 && bytes[0] === 0x42 && bytes[1] === 0x4d) {
    return 'image/bmp';
  }
  return null;
}

function extensionForMime(mimeType: string): string {
  if (mimeType === 'image/png') return 'png';
  if (mimeType === 'image/jpeg') return 'jpg';
  if (mimeType === 'image/gif') return 'gif';
  if (mimeType === 'image/webp') return 'webp';
  if (mimeType === 'image/bmp') return 'bmp';
  return 'bin';
}

function textureFilename(raw: string | undefined, name: string, mimeType: string): string {
  const cleaned = (raw ?? '').split(/[\\/]/).pop()?.trim();
  if (cleaned) return cleaned;
  const safeName = name.replace(/[^\w.-]+/g, '_').replace(/^_+|_+$/g, '') || 'texture';
  return `${safeName}.${extensionForMime(mimeType)}`;
}

function materialOpacity(material: Material): number {
  const alphaRaw = Number(material.color?.a);
  const alpha = Number.isFinite(alphaRaw) ? Math.max(0, Math.min(1, alphaRaw / 255)) : 1;
  const transparencyRaw = Number(material.transparency);
  const transparency = Number.isFinite(transparencyRaw)
    ? Math.max(0, Math.min(1, transparencyRaw))
    : 1;
  return alpha * transparency;
}

function convertMaterial(material: Material, slotId: number): SkpImportMaterial {
  const name = material.name?.trim() || `Material ${slotId}`;
  const id = `skp-material-${slotId}`;
  const color = material.color
    ? rgbToHex(material.color.r, material.color.g, material.color.b)
    : '#cccccc';
  const opacity = materialOpacity(material);
  const texture = material.texture;
  if (texture?.data && texture.data.length > 0) {
    const mimeType = sniffImageMime(texture.data);
    if (mimeType) {
      const tileWidth = clampTileSize(texture.width, DEFAULT_TILE_SIZE);
      const tileHeight = clampTileSize(texture.height, tileWidth);
      const avg = texture.avgColor;
      const fallback =
        !material.colorized && avg && avg.length >= 3
          ? rgbToHex(avg[0], avg[1], avg[2])
          : color;
      const imported: SkpImportMaterial = {
        kind: 'texture',
        id,
        name,
        color: fallback,
        tileWidth,
        tileHeight,
        opacity,
        mimeType,
        filename: textureFilename(texture.filename, name, mimeType),
        image: new Uint8Array(texture.data),
      };
      if (material.colorized) {
        imported.tint = color;
        imported.colorizeType = material.colorizeType ?? 0;
        if (avg && avg.length >= 3) {
          imported.avgColor = [
            Math.max(0, Math.min(255, Math.round(avg[0] || 0))),
            Math.max(0, Math.min(255, Math.round(avg[1] || 0))),
            Math.max(0, Math.min(255, Math.round(avg[2] || 0))),
          ];
        }
      }
      return imported;
    }
  }
  return {
    kind: 'color',
    id,
    name,
    color,
    tileWidth: DEFAULT_TILE_SIZE,
    tileHeight: DEFAULT_TILE_SIZE,
    opacity,
  };
}

/** Collect the SketchUp materials and give each one a stable palette id. */
function importMaterials(ctx: ImportContext): void {
  for (const [slotId, material] of ctx.skp.materialsById ?? []) {
    if (!material || ctx.materialBySlot.has(slotId)) continue;
    const imported = convertMaterial(material, slotId);
    ctx.materialBySlot.set(slotId, imported);
    ctx.materials.push(imported);
  }
  let extra = 0;
  for (const material of ctx.skp.materials ?? []) {
    if (!material) continue;
    const slotId = typeof material.id === 'number' ? material.id : null;
    if (slotId !== null && ctx.materialBySlot.has(slotId)) continue;
    const paletteId = slotId !== null ? `skp-material-${slotId}` : `skp-material-extra-${++extra}`;
    if (ctx.materials.some((item) => item.id === paletteId)) continue;
    const imported =
      slotId !== null
        ? convertMaterial(material, slotId)
        : { ...convertMaterial(material, extra), id: paletteId };
    if (slotId !== null) ctx.materialBySlot.set(slotId, imported);
    ctx.materials.push(imported);
  }
  ctx.stats.materialCount = ctx.materials.length;
  ctx.stats.textureCount = ctx.materials.filter((item) => item.kind === 'texture').length;
}

/** Convert one SketchUp definition's local geometry into a Model. */
function convertDefinitionMesh(ctx: ImportContext, def: Definition): Model {
  const model = new Model();
  const vertexMap = new Map<number, number>();
  for (const vertex of def.vertices ?? []) {
    const id = model.addVertex({ x: vertex.x, y: vertex.y, z: vertex.z });
    vertexMap.set(vertex.id, id);
  }
  const edgeMap = new Map<number, (typeof def.edges)[number]>();
  for (const edge of def.edges ?? []) edgeMap.set(edge.id, edge);

  const usedEdges = new Set<number>();
  for (const face of def.faces ?? []) {
    ctx.processedFaces++;
    if (ctx.totalFaces > 0 && ctx.processedFaces % 500 === 0) {
      ctx.onProgress?.({
        phase: 'building',
        fraction: Math.min(1, ctx.processedFaces / ctx.totalFaces),
        message: `Building model (${ctx.processedFaces} of ${ctx.totalFaces} faces)`,
      });
    }
    if (face.hidden) continue;
    if (face.layer && ctx.hiddenLayers.has(face.layer)) continue;

    const loops: number[][] = [];
    const faceEdgeIds: number[] = [];
    let valid = true;
    for (const loop of face.loops) {
      if (loop.length < 3) {
        valid = false;
        break;
      }
      const ids: number[] = [];
      let firstStart: number | null = null;
      let nextStart: number | null = null;
      for (const coedge of loop) {
        const edge = edgeMap.get(coedge.edgeId);
        if (!edge) {
          valid = false;
          break;
        }
        const forward = coedge.orientation > 0;
        const start = forward ? edge.v1Id : edge.v2Id;
        const end = forward ? edge.v2Id : edge.v1Id;
        if (firstStart === null) firstStart = start;
        if (nextStart !== null && nextStart !== start) {
          valid = false;
          break;
        }
        nextStart = end;
        const mapped = vertexMap.get(start);
        if (mapped === undefined) {
          valid = false;
          break;
        }
        ids.push(mapped);
        faceEdgeIds.push(edge.id);
      }
      if (!valid) break;
      if (firstStart === null || nextStart !== firstStart) {
        valid = false;
        break;
      }
      const clean = cleanLoop(ids);
      if (clean.length < 3) {
        valid = false;
        break;
      }
      loops.push(clean);
    }
    if (!valid || loops.length === 0) continue;

    let smooth = false;
    for (const edgeId of faceEdgeIds) {
      usedEdges.add(edgeId);
      const edge = edgeMap.get(edgeId);
      if (edge && (edge.smooth || edge.soft)) smooth = true;
    }

    let imported: SkpImportMaterial | undefined;
    let useBack = false;
    if (face.materialId !== null && face.materialId !== undefined) {
      imported = ctx.materialBySlot.get(face.materialId);
    }
    if (!imported && face.backMaterialId !== null && face.backMaterialId !== undefined) {
      const backMaterial = ctx.materialBySlot.get(face.backMaterialId);
      if (backMaterial) {
        imported = backMaterial;
        useBack = true;
      }
    }
    const materialId = imported ? imported.id : null;
    const uvTransform = materialId
      ? (useBack ? face.uvTransformBack : face.uvTransform) ?? null
      : null;
    const uvProjected = materialId
      ? Boolean(useBack ? face.uvProjectedBack : face.uvProjected)
      : false;

    model.addFace(loops, smooth, 1, materialId, uvTransform, uvProjected);
    ctx.stats.faceCount++;
  }

  for (const edge of def.edges ?? []) {
    if (usedEdges.has(edge.id) || edge.hidden || edge.soft || edge.smooth) continue;
    if (edge.layer && ctx.hiddenLayers.has(edge.layer)) continue;
    const a = vertexMap.get(edge.v1Id);
    const b = vertexMap.get(edge.v2Id);
    if (a === undefined || b === undefined) continue;
    if (model.addLooseEdge(a, b)) ctx.stats.edgeCount++;
  }

  model.prune();
  return model;
}

function getOrCreateComponentDefinition(
  ctx: ImportContext,
  skpDef: Definition,
): ComponentDefinition {
  const existing = ctx.componentDefinitions.get(skpDef.id);
  if (existing) return existing;
  const name = skpDef.name?.trim() || `Component ${ctx.componentDefinitions.size + 1}`;
  const definition = ctx.scene.createDefinition(name, true, new Model());
  ctx.componentDefinitions.set(skpDef.id, definition);
  definition.mesh = convertDefinitionMesh(ctx, skpDef);
  return definition;
}

function instanceName(inst: Instance, def: Definition, isGroup: boolean): string {
  const own = inst.name?.trim();
  if (own) return own;
  const defName = def.name?.trim();
  if (defName) return defName;
  return isGroup ? 'Group' : 'Component';
}

function instanceMaterial(ctx: ImportContext, inst: Instance): string | null {
  if (inst.materialId === null || inst.materialId === undefined) return null;
  return ctx.materialBySlot.get(inst.materialId)?.id ?? null;
}

function buildChildInstances(
  ctx: ImportContext,
  parent: SceneNode,
  skpDef: Definition,
  key: string,
  depth: number,
): void {
  if (depth >= 64 || ctx.building.has(key)) return;
  ctx.building.add(key);
  try {
    for (const child of skpDef.instances ?? []) {
      buildInstance(ctx, parent, child, depth + 1);
    }
  } finally {
    ctx.building.delete(key);
  }
}

function buildInstance(
  ctx: ImportContext,
  parent: SceneNode,
  inst: Instance,
  depth: number,
): void {
  const skpDef = ctx.skp.definitions.get(inst.refIdx);
  if (!skpDef) return;
  const isGroup = skpDef.isGroup === true || inst.isGroup === true;
  const matrix = skpInstanceMatrix(inst.matrix);
  const name = instanceName(inst, skpDef, isGroup);
  const visible = !inst.hidden && !(inst.layer && ctx.hiddenLayers.has(inst.layer));
  const defaultMaterial = instanceMaterial(ctx, inst);

  if (isGroup) {
    const node = ctx.scene.addGroup(parent, name);
    node.localTransform.copy(matrix);
    node.visible = visible;
    node.defaultMaterial = defaultMaterial;
    node.mesh = convertDefinitionMesh(ctx, skpDef);
    buildChildInstances(ctx, node, skpDef, `g:${skpDef.id}`, depth);
    ctx.scene.syncDefinitionStructure(node);
    return;
  }

  const definition = getOrCreateComponentDefinition(ctx, skpDef);
  const node = ctx.scene.addComponentInstance(parent, definition.defId, {
    name,
    localTransform: matrix,
    visible,
  });
  if (!node) return;
  node.defaultMaterial = defaultMaterial;
  if (!ctx.componentBuilt.has(skpDef.id)) {
    ctx.componentBuilt.add(skpDef.id);
    buildChildInstances(ctx, node, skpDef, `c:${skpDef.id}`, depth);
    ctx.scene.syncDefinitionStructure(node);
  }
}

function parseProgress(info: ProgressInfo): SkpImportProgress {
  if (info.stage === 'tlv_walk') {
    const fraction = info.total > 0 ? Math.min(1, Math.max(0, info.current / info.total)) : null;
    return {
      phase: 'parsing',
      fraction,
      message: `Parsing file: ${info.current} of ${info.total} parts`,
    };
  }
  if (info.stage === 'legacy_defs') {
    return { phase: 'parsing', fraction: null, message: `Parsing components (${info.current})` };
  }
  if (info.stage === 'build_scene') {
    return { phase: 'parsing', fraction: null, message: `Preparing model (${info.current})` };
  }
  return { phase: 'parsing', fraction: null, message: 'Parsing SketchUp file...' };
}

/** Count faces in definitions that the root can reach, for conversion progress. */
function countReachableFaces(skp: SkpModel): number {
  const seen = new Set<number>();
  let total = skp.root.faces?.length ?? 0;
  const stack = [...(skp.root.instances ?? [])];
  while (stack.length > 0) {
    const inst = stack.pop()!;
    const def = skp.definitions.get(inst.refIdx);
    if (!def || seen.has(def.id)) continue;
    seen.add(def.id);
    total += def.faces?.length ?? 0;
    for (const child of def.instances ?? []) stack.push(child);
  }
  return total;
}

/**
 * Read a SketchUp .skp file and convert it into a Scene.
 *
 * SketchUp stores lengths in inches with Z up, which matches this app.
 * Groups stay independent groups, components keep shared definitions, and
 * nested instances and transforms are preserved. Face materials, instance
 * materials, texture images, tile sizes, opacity, and positioned texture maps
 * are converted to palette material descriptors and per-face material ids.
 */
export function importSkpToScene(
  buffer: ArrayBuffer | Uint8Array,
  options: SkpImportOptions = {},
): SkpImportResult {
  const onProgress = options.onProgress;
  onProgress?.({ phase: 'parsing', fraction: null, message: 'Parsing SketchUp file...' });
  const skp = parseSkp(buffer, {
    onProgress: (info) => onProgress?.(parseProgress(info)),
  });
  const totalFaces = countReachableFaces(skp);
  onProgress?.({
    phase: 'building',
    fraction: 0,
    message: totalFaces > 0 ? `Building model (0 of ${totalFaces} faces)` : 'Building model...',
  });
  const scene = new Scene();
  const stats: SkpImportStats = {
    version: skp.version,
    faceCount: 0,
    edgeCount: 0,
    groupCount: 0,
    componentCount: 0,
    materialCount: 0,
    textureCount: 0,
  };
  const ctx: ImportContext = {
    skp,
    scene,
    hiddenLayers: new Set(
      (skp.layers ?? []).filter((layer) => layer.hidden).map((layer) => layer.name),
    ),
    componentDefinitions: new Map(),
    componentBuilt: new Set(),
    building: new Set(),
    stats,
    onProgress,
    processedFaces: 0,
    totalFaces,
    materialBySlot: new Map(),
    materials: [],
  };
  importMaterials(ctx);

  scene.root.mesh = convertDefinitionMesh(ctx, skp.root);
  for (const instance of skp.root.instances ?? []) {
    buildInstance(ctx, scene.root, instance, 0);
  }

  const countPlaced = (node: SceneNode): void => {
    for (const child of node.children) {
      if (child.definition.isComponent) stats.componentCount++;
      else stats.groupCount++;
      countPlaced(child);
    }
  };
  countPlaced(scene.root);
  onProgress?.({ phase: 'building', fraction: 1, message: 'Building model complete.' });

  return { scene, ...stats, materials: ctx.materials };
}
