import { Euler, Matrix3, Matrix4, Quaternion, Vector3 } from 'three';
import { appendTriangleUvs, prepareFaceUv, triNormals, type FaceUvData } from './meshGeometry';
import { ModelIndex } from './indexing';
import {
  arrayCopyCount,
  arrayCopyLocalTransform,
  faceMaterial,
  type Scene,
  type SceneNode,
} from './scene';

export type ExportUnit = 'in' | 'cm' | 'm';
export type ExportFormat = 'obj' | 'fbx';

export interface ExportUnitInfo {
  factor: number;
  fbxUnitScaleFactor: number;
  label: string;
  note: string;
}

export const EXPORT_UNITS: Record<ExportUnit, ExportUnitInfo> = {
  in: { factor: 1, fbxUnitScaleFactor: 2.54, label: 'inches', note: '1 unit = 1 inch (2.54 cm)' },
  cm: { factor: 2.54, fbxUnitScaleFactor: 1, label: 'centimeters', note: '1 unit = 1 centimeter' },
  m: { factor: 0.0254, fbxUnitScaleFactor: 100, label: 'meters', note: '1 unit = 1 meter' },
};

/** Default face color from the viewport (#f4f1ea). */
export const DEFAULT_EXPORT_COLOR: [number, number, number] = [244 / 255, 241 / 255, 234 / 255];

export interface ExportTextureInfo {
  /** Suggested image filename without a path. */
  filename: string;
  /** Encoded image bytes. */
  bytes: Uint8Array;
  mimeType?: string;
  /** One texture tile in model inches. */
  tileWidth: number;
  tileHeight: number;
}

export type ExportTextureMapKey =
  | 'baseColor'
  | 'normal'
  | 'roughness'
  | 'metalness'
  | 'ao'
  | 'height';

export const EXPORT_TEXTURE_MAP_KEYS: readonly ExportTextureMapKey[] = [
  'baseColor',
  'normal',
  'roughness',
  'metalness',
  'ao',
  'height',
];

/** Suffix added to exported texture names so each map type is easy to identify. */
export const EXPORT_TEXTURE_MAP_SUFFIX: Record<ExportTextureMapKey, string> = {
  baseColor: 'color',
  normal: 'normal',
  roughness: 'roughness',
  metalness: 'metallic',
  ao: 'ambient_occlusion',
  height: 'height',
};

export interface ExportMaterialInfo {
  name: string;
  color: [number, number, number];
  /** Opacity from 0 to 1. Defaults to 1 (opaque). */
  opacity?: number;
  /** Base color texture image, when the material has one. */
  texture?: ExportTextureInfo | null;
  /** Optional material maps keyed by type. */
  maps?: Partial<Record<ExportTextureMapKey, ExportTextureInfo | null>>;
}

export type ExportMaterialSource = (materialId: string | null) => ExportMaterialInfo;

export function fallbackMaterialSource(materialId: string | null): ExportMaterialInfo {
  return { name: materialId ?? 'Default', color: DEFAULT_EXPORT_COLOR };
}

export interface ExportMaterial {
  name: string;
  color: [number, number, number];
  opacity: number;
  /** Base color texture image, when the material has one. */
  texture: ExportTextureInfo | null;
  /** Texture images for each material map that is present. */
  maps: Partial<Record<ExportTextureMapKey, ExportTextureInfo>>;
}

/** Geometry in node-local app space (Z up, inches) with per-corner normals. */
export interface ExportMeshData {
  /** Unique vertex positions, x y z triples. */
  positions: number[];
  /** Local vertex index for each triangle corner, 3 per triangle. */
  polygonVertexIndices: number[];
  /** Local normal for each triangle corner, x y z triples. */
  normals: number[];
  /** Local texture coordinate for each triangle corner, u v pairs. */
  uvs: number[];
  /** Index into ExportSceneData.materials for each triangle. */
  materialIndices: number[];
}

export interface ExportNode {
  name: string;
  path: string;
  /** Local transform in app space. */
  localTransform: Matrix4;
  mesh: ExportMeshData | null;
  children: ExportNode[];
}

export interface ExportSceneData {
  roots: ExportNode[];
  materials: ExportMaterial[];
}

export interface ExportOptions {
  units?: ExportUnit;
  /** MTL filename written in the OBJ mtllib line when textures exist. */
  mtlFileName?: string;
}

const ENCODER_AXIS = new Matrix4().makeRotationX(-Math.PI / 2);

/** Matrix from app space (Z up, inches) to export space (Y up, selected units). */
export function exportConversionMatrix(units: ExportUnit): Matrix4 {
  const factor = EXPORT_UNITS[units].factor;
  return new Matrix4().makeScale(factor, factor, factor).multiply(ENCODER_AXIS);
}

export interface FbxTransformValues {
  translation: [number, number, number];
  rotation: [number, number, number];
  scale: [number, number, number];
}

/**
 * Convert a local app transform to FBX local transform values in export units.
 * The result uses the FBX default rotation order (0 -> three Euler order ZYX).
 */
export function fbxTransformValues(localTransform: Matrix4, units: ExportUnit): FbxTransformValues {
  const conversion = exportConversionMatrix(units);
  const converted = conversion.clone().multiply(localTransform).multiply(conversion.clone().invert());
  const position = new Vector3();
  const quaternion = new Quaternion();
  const scale = new Vector3();
  converted.decompose(position, quaternion, scale);
  const euler = new Euler().setFromQuaternion(quaternion, 'ZYX');
  const deg = 180 / Math.PI;
  return {
    translation: [position.x, position.y, position.z],
    rotation: [euler.x * deg, euler.y * deg, euler.z * deg],
    scale: [scale.x, scale.y, scale.z],
  };
}

function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return '0';
  const rounded = Number(value.toFixed(8));
  return Object.is(rounded, -0) || rounded === 0 ? '0' : String(rounded);
}

/** Remove control characters so object and material names stay valid in export files. */
export function sanitizeExportName(raw: string, fallback: string): string {
  const cleaned = raw.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim();
  return cleaned || fallback;
}

function textureExtension(mimeType: string | undefined): string {
  switch ((mimeType ?? '').toLowerCase()) {
    case 'image/jpeg':
    case 'image/jpg':
      return 'jpg';
    case 'image/webp':
      return 'webp';
    case 'image/bmp':
      return 'bmp';
    case 'image/tga':
      return 'tga';
    case 'image/vnd-ms.dds':
    case 'image/dds':
      return 'dds';
    default:
      return 'png';
  }
}

/** Keep texture filenames simple so MTL and FBX readers resolve them everywhere. */
export function sanitizeTextureFileName(raw: string, fallback: string, mimeType?: string): string {
  const leaf = raw.split(/[\\/]/).pop() ?? '';
  const cleaned = leaf.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '');
  const base = cleaned || fallback.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '') || 'texture';
  if (/\.[A-Za-z0-9]+$/.test(base)) return base;
  return `${base}.${textureExtension(mimeType)}`;
}

function takeTextureName(
  info: ExportTextureInfo,
  fallback: string,
  usedTextureNames: Set<string>,
): ExportTextureInfo | null {
  if (info.bytes.byteLength === 0) return null;
  const texBase = sanitizeTextureFileName(info.filename, fallback, info.mimeType);
  const dot = texBase.lastIndexOf('.');
  const stem = dot > 0 ? texBase.slice(0, dot) : texBase;
  const ext = dot > 0 ? texBase.slice(dot) : '';
  let texName = texBase;
  let texSuffix = 2;
  while (usedTextureNames.has(texName.toLowerCase())) texName = `${stem}_${texSuffix++}${ext}`;
  usedTextureNames.add(texName.toLowerCase());
  return { ...info, filename: texName };
}

function createMaterialCollector(source: ExportMaterialSource): {
  list: ExportMaterial[];
  resolve(id: string | null): number;
} {
  const byKey = new Map<string, number>();
  const usedNames = new Set<string>();
  const usedTextureNames = new Set<string>();
  const list: ExportMaterial[] = [];
  return {
    list,
    resolve(id: string | null): number {
      const key = id ?? '';
      const existing = byKey.get(key);
      if (existing !== undefined) return existing;
      const info = source(id);
      const base = sanitizeExportName(info.name, id ? id : 'Default');
      let name = base;
      let suffix = 2;
      while (usedNames.has(name.toLowerCase())) name = `${base} ${suffix++}`;
      usedNames.add(name.toLowerCase());
      const maps: Partial<Record<ExportTextureMapKey, ExportTextureInfo>> = {};
      for (const mapKey of EXPORT_TEXTURE_MAP_KEYS) {
        const textureInfo =
          mapKey === 'baseColor'
            ? (info.texture ?? info.maps?.baseColor)
            : info.maps?.[mapKey];
        if (!textureInfo) continue;
        const stem = `${name}_${EXPORT_TEXTURE_MAP_SUFFIX[mapKey]}`;
        const ext = `.${textureExtension(textureInfo.mimeType)}`;
        const resolved = takeTextureName(
          { ...textureInfo, filename: `${stem}${ext}` },
          stem,
          usedTextureNames,
        );
        if (resolved) maps[mapKey] = resolved;
      }
      const rawOpacity = info.opacity;
      const opacity =
        typeof rawOpacity === 'number' && Number.isFinite(rawOpacity)
          ? Math.max(0, Math.min(1, rawOpacity))
          : 1;
      const index = list.length;
      list.push({ name, color: info.color, opacity, texture: maps.baseColor ?? null, maps });
      byKey.set(key, index);
      return index;
    },
  };
}

function buildMeshData(
  node: SceneNode,
  materials: ReturnType<typeof createMaterialCollector>,
  faceIds?: ReadonlySet<number>,
  includeHidden = false,
): ExportMeshData | null {
  const model = node.mesh;
  if (!model || model.faces.size === 0) return null;
  const index = new ModelIndex(model);
  if (index.tris.length === 0) return null;
  const normals = triNormals(index);
  const positions: number[] = [];
  const polygonVertexIndices: number[] = [];
  const exportedNormals: number[] = [];
  const uvs: number[] = [];
  const materialIndices: number[] = [];
  const vertexMap = new Map<number, number>();
  const uvCache: ({ data: FaceUvData; su: number; sv: number } | undefined)[] = new Array(
    index.faceList.length,
  );
  for (let i = 0; i < index.tris.length; i++) {
    const tri = index.tris[i];
    if (faceIds && !faceIds.has(tri.faceId)) continue;
    if (!includeHidden && node.hiddenFaces.has(tri.faceId)) continue;
    const face = model.faces.get(tri.faceId);
    if (!face) continue;
    const materialIndex = materials.resolve(faceMaterial(face, node));
    materialIndices.push(materialIndex);
    const texture = materials.list[materialIndex].texture;
    if (texture) {
      let cached = uvCache[tri.slot];
      if (!cached) {
        cached = {
          data: prepareFaceUv(index.faceList[tri.slot]),
          su: 1 / Math.max(texture.tileWidth, 1e-6),
          sv: 1 / Math.max(texture.tileHeight, 1e-6),
        };
        uvCache[tri.slot] = cached;
      }
      appendTriangleUvs(tri, cached.data, cached.su, cached.sv, uvs);
    } else {
      uvs.push(0, 0, 0, 0, 0, 0);
    }
    const ids = [tri.va, tri.vb, tri.vc];
    for (let corner = 0; corner < 3; corner++) {
      const vertexId = ids[corner];
      let exportedIndex = vertexMap.get(vertexId);
      if (exportedIndex === undefined) {
        const point = model.position(vertexId);
        exportedIndex = positions.length / 3;
        positions.push(point.x, point.y, point.z);
        vertexMap.set(vertexId, exportedIndex);
      }
      polygonVertexIndices.push(exportedIndex);
      const n = (i * 3 + corner) * 3;
      exportedNormals.push(normals[n], normals[n + 1], normals[n + 2]);
    }
  }
  if (polygonVertexIndices.length === 0) return null;
  return { positions, polygonVertexIndices, normals: exportedNormals, uvs, materialIndices };
}

function uniqueChildName(children: ExportNode[], base: string): string {
  const used = new Set(children.map((child) => child.name.toLowerCase()));
  let name = base;
  let suffix = 2;
  while (used.has(name.toLowerCase())) name = `${base} ${suffix++}`;
  return name;
}

/** True when the node and every ancestor are visible. */
function isEffectivelyVisible(node: SceneNode): boolean {
  let current: SceneNode | null = node;
  while (current) {
    if (!current.visible) return false;
    current = current.parent;
  }
  return true;
}

/** Every world placement of a node, including array copies on the node and its ancestors. */
function nodeWorldMatrices(node: SceneNode): Matrix4[] {
  const chain: SceneNode[] = [];
  let current: SceneNode | null = node;
  while (current) {
    chain.unshift(current);
    current = current.parent;
  }
  let worlds = [new Matrix4()];
  for (const item of chain) {
    const count = arrayCopyCount(item);
    const next: Matrix4[] = [];
    for (const world of worlds) {
      for (let i = 0; i < count; i++) {
        next.push(world.clone().multiply(arrayCopyLocalTransform(item, i)));
      }
    }
    worlds = next;
  }
  return worlds;
}

/** Selected groups or selected faces to export instead of the whole model. */
export interface ExportSelection {
  /** Selected group/component node ids. */
  groupIds?: readonly number[];
  /** Active group that owns the selected faces. */
  faceNodeId?: number;
  /** Selected face ids in the active group mesh. */
  faceIds?: readonly number[];
}

export interface BuildExportOptions {
  includeHidden?: boolean;
  materialSource?: ExportMaterialSource;
  selection?: ExportSelection;
}

/**
 * Collect visible groups and components as separate export nodes.
 * Nested groups keep their hierarchy; array modifiers become separate copies.
 * When options.selection is set, only the selected groups or faces are exported.
 */
export function buildExportScene(scene: Scene, options: BuildExportOptions = {}): ExportSceneData {
  const includeHidden = options.includeHidden === true;
  const materials = createMaterialCollector(options.materialSource ?? fallbackMaterialSource);
  const roots: ExportNode[] = [];

  const appendChildren = (out: ExportNode[], node: SceneNode, parentPath: string): void => {
    if (!includeHidden && !node.visible) return;
    const count = arrayCopyCount(node);
    const baseName = sanitizeExportName(node.name, 'Group');
    const mesh = buildMeshData(node, materials, undefined, includeHidden);
    for (let i = 0; i < count; i++) {
      const copyBase = count > 1 ? `${baseName} ${i + 1}` : baseName;
      const name = uniqueChildName(out, copyBase);
      const path = parentPath ? `${parentPath}/${name}` : name;
      const exported: ExportNode = {
        name,
        path,
        localTransform: arrayCopyLocalTransform(node, i),
        mesh,
        children: [],
      };
      out.push(exported);
      for (const child of node.children) appendChildren(exported.children, child, path);
    }
  };

  const appendPlacedNode = (node: SceneNode, mesh: ExportNode['mesh']): void => {
    const baseName = sanitizeExportName(node.name, 'Group');
    const worlds = nodeWorldMatrices(node);
    for (let i = 0; i < worlds.length; i++) {
      const copyBase = worlds.length > 1 ? `${baseName} ${i + 1}` : baseName;
      const name = uniqueChildName(roots, copyBase);
      roots.push({
        name,
        path: name,
        localTransform: worlds[i],
        mesh,
        children: [],
      });
    }
  };

  if (options.selection) {
    const groupIds = options.selection.groupIds ?? [];
    if (groupIds.length > 0) {
      const wanted = new Set(groupIds);
      const seen = new Set<number>();
      for (const id of groupIds) {
        if (seen.has(id)) continue;
        const node = scene.findGroup(id);
        if (!node || node === scene.root) continue;
        if (!includeHidden && !isEffectivelyVisible(node)) continue;
        let ancestor = node.parent;
        let coveredByAncestor = false;
        while (ancestor) {
          if (wanted.has(ancestor.id)) {
            coveredByAncestor = true;
            break;
          }
          ancestor = ancestor.parent;
        }
        if (coveredByAncestor) continue;
        seen.add(id);
        const mesh = buildMeshData(node, materials, undefined, includeHidden);
        const before = roots.length;
        appendPlacedNode(node, mesh);
        for (let i = before; i < roots.length; i++) {
          const exported = roots[i];
          for (const child of node.children) appendChildren(exported.children, child, exported.path);
        }
      }
      return { roots, materials: materials.list };
    }
    const faceIds = options.selection.faceIds ?? [];
    if (faceIds.length > 0) {
      const activeNode =
        options.selection.faceNodeId !== undefined
          ? scene.findGroup(options.selection.faceNodeId)
          : undefined;
      if (activeNode && (includeHidden || isEffectivelyVisible(activeNode))) {
        const mesh = buildMeshData(activeNode, materials, new Set(faceIds), includeHidden);
        if (mesh) {
          if (activeNode === scene.root) {
            roots.push({
              name: 'Model',
              path: 'Model',
              localTransform: new Matrix4(),
              mesh,
              children: [],
            });
          } else {
            appendPlacedNode(activeNode, mesh);
          }
        }
      }
      return { roots, materials: materials.list };
    }
    return { roots, materials: materials.list };
  }

  if (!includeHidden && !scene.root.visible) return { roots, materials: materials.list };
  const rootMesh = buildMeshData(scene.root, materials, undefined, includeHidden);
  if (rootMesh) {
    roots.push({
      name: 'Model',
      path: 'Model',
      localTransform: new Matrix4(),
      mesh: rootMesh,
      children: [],
    });
  }
  for (const child of scene.root.children) appendChildren(roots, child, '');
  return { roots, materials: materials.list };
}

/** Export the scene as a Wavefront OBJ text file with one object/group per model node. */
export function exportObj(data: ExportSceneData, options: ExportOptions = {}): string {
  const units = options.units ?? 'in';
  const unitInfo = EXPORT_UNITS[units];
  const factor = unitInfo.factor;
  const lines: string[] = [
    '# Model Max 3-D OBJ export',
    `# Units: ${unitInfo.label} (${unitInfo.note})`,
    '# Axis: Y up. Each group and component is a separate object.',
  ];
  const textured = data.materials.some((material) => materialTextureEntries(material).length > 0);
  if (textured) lines.push(`mtllib ${sanitizeExportName(options.mtlFileName ?? 'model.mtl', 'model.mtl')}`);
  lines.push('');
  let vertexOffset = 0;
  let textureOffset = 0;
  let normalOffset = 0;

  const appendNode = (node: ExportNode, parentWorld: Matrix4): void => {
    const world = parentWorld.clone().multiply(node.localTransform);
    if (node.mesh && node.mesh.materialIndices.length > 0) {
      const mesh = node.mesh;
      const triangleCount = mesh.materialIndices.length;
      const vertexCount = mesh.positions.length / 3;
      const vertexBase = vertexOffset;
      const textureBase = textureOffset;
      const normalBase = normalOffset;
      const mirrored = world.determinant() < 0;
      const cornerOrder = mirrored ? [0, 2, 1] : [0, 1, 2];
      const objectName = sanitizeExportName(node.path, 'Model');
      lines.push(`o ${objectName}`, `g ${objectName}`);

      const point = new Vector3();
      for (let i = 0; i < vertexCount; i++) {
        point.set(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2]);
        point.applyMatrix4(world);
        lines.push(
          `v ${formatNumber(point.x * factor)} ${formatNumber(point.z * factor)} ${formatNumber(-point.y * factor)}`,
        );
      }
      vertexOffset += vertexCount;

      for (let i = 0; i < triangleCount; i++) {
        for (const corner of cornerOrder) {
          const offset = (i * 3 + corner) * 2;
          lines.push(`vt ${formatNumber(mesh.uvs[offset] ?? 0)} ${formatNumber(mesh.uvs[offset + 1] ?? 0)}`);
        }
      }
      textureOffset += triangleCount * 3;

      const normalMatrix = new Matrix3().getNormalMatrix(world);
      const normal = new Vector3();
      for (let i = 0; i < triangleCount; i++) {
        for (const corner of cornerOrder) {
          const offset = (i * 3 + corner) * 3;
          normal.set(mesh.normals[offset], mesh.normals[offset + 1], mesh.normals[offset + 2]);
          normal.applyMatrix3(normalMatrix).normalize();
          lines.push(`vn ${formatNumber(normal.x)} ${formatNumber(normal.z)} ${formatNumber(-normal.y)}`);
        }
      }
      normalOffset += triangleCount * 3;

      let lastMaterial = -1;
      for (let i = 0; i < triangleCount; i++) {
        const materialIndex = mesh.materialIndices[i];
        if (materialIndex !== lastMaterial) {
          lines.push(`usemtl ${data.materials[materialIndex]?.name ?? 'Default'}`);
          lastMaterial = materialIndex;
        }
        const refs: string[] = [];
        for (let positionInOrder = 0; positionInOrder < 3; positionInOrder++) {
          const corner = cornerOrder[positionInOrder];
          const vertexIndex = vertexBase + mesh.polygonVertexIndices[i * 3 + corner] + 1;
          const textureIndex = textureBase + i * 3 + positionInOrder + 1;
          const normalIndex = normalBase + i * 3 + positionInOrder + 1;
          refs.push(`${vertexIndex}/${textureIndex}/${normalIndex}`);
        }
        lines.push(`f ${refs.join(' ')}`);
      }
      lines.push('');
    }
    for (const child of node.children) appendNode(child, world);
  };

  for (const root of data.roots) appendNode(root, new Matrix4());
  return `${lines.join('\n')}\n`;
}

const MTL_MAP_STATEMENTS: Record<ExportTextureMapKey, string> = {
  baseColor: 'map_Kd',
  normal: 'norm',
  roughness: 'map_Pr',
  metalness: 'map_Pm',
  ao: 'map_Ka',
  height: 'disp',
};

/** Texture map images that a material carries, in a stable order. */
export function materialTextureEntries(
  material: ExportMaterial,
): Array<{ mapKey: ExportTextureMapKey; texture: ExportTextureInfo }> {
  const entries: Array<{ mapKey: ExportTextureMapKey; texture: ExportTextureInfo }> = [];
  for (const mapKey of EXPORT_TEXTURE_MAP_KEYS) {
    const texture = material.maps[mapKey];
    if (texture) entries.push({ mapKey, texture });
  }
  return entries;
}

/** Material Library text that pairs with exportObj. */
export function exportMtl(data: ExportSceneData): string {
  const lines: string[] = ['# Model Max 3-D MTL export', ''];
  for (const material of data.materials) {
    const [r, g, b] = material.color;
    lines.push(`newmtl ${material.name}`);
    lines.push(`Kd ${formatNumber(r)} ${formatNumber(g)} ${formatNumber(b)}`);
    lines.push('Ka 0 0 0');
    lines.push('Ks 0 0 0');
    lines.push('Ns 0');
    lines.push(`d ${formatNumber(material.opacity)}`);
    lines.push('illum 1');
    for (const { mapKey, texture } of materialTextureEntries(material)) {
      lines.push(`${MTL_MAP_STATEMENTS[mapKey]} ${texture.filename}`);
    }
    lines.push('');
  }
  return `${lines.join('\n')}\n`;
}

/** Texture image files referenced by the OBJ/MTL or embedded in the FBX. */
export function exportedTextureFiles(data: ExportSceneData): Array<{
  filename: string;
  bytes: Uint8Array;
  mimeType: string;
}> {
  const files: Array<{ filename: string; bytes: Uint8Array; mimeType: string }> = [];
  const seen = new Set<string>();
  for (const material of data.materials) {
    for (const { texture } of materialTextureEntries(material)) {
      const filename = texture.filename.toLowerCase();
      if (seen.has(filename)) continue;
      seen.add(filename);
      files.push({
        filename: texture.filename,
        bytes: texture.bytes,
        mimeType: texture.mimeType || 'image/png',
      });
    }
  }
  return files;
}
