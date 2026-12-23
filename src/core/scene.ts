import { Box3, Matrix4, Vector2, Vector3 } from 'three';
import { pointInPoly } from './arrange2d';
import { remapFaceUvTransform } from './meshGeometry';
import { mergeCoplanarWithSeed } from './merge';
import {
  Model,
  WELD_EPS,
  edgeKey,
  polygonCentroid2D,
  to2D,
  to3D,
  type Face,
} from './model';

/** The eight corners of a bounding box in world space. */
export function boxCorners(box: Box3): Vector3[] {
  const { min, max } = box;
  return [
    new Vector3(min.x, min.y, min.z),
    new Vector3(max.x, min.y, min.z),
    new Vector3(min.x, max.y, min.z),
    new Vector3(max.x, max.y, min.z),
    new Vector3(min.x, min.y, max.z),
    new Vector3(max.x, min.y, max.z),
    new Vector3(min.x, max.y, max.z),
    new Vector3(max.x, max.y, max.z),
  ];
}

export type GlueMode = 'none' | 'any' | 'horizontal' | 'vertical' | 'sloped';

export const GLUE_MODES: GlueMode[] = ['none', 'any', 'horizontal', 'vertical', 'sloped'];

/** True when a glue mode can stick to a face with this outward normal (z is up). */
export function glueModeAcceptsFace(mode: GlueMode, normal: Vector3): boolean {
  const up = Math.abs(normal.clone().normalize().z);
  if (mode === 'any') return true;
  if (mode === 'horizontal') return up >= 1 - 1e-4;
  if (mode === 'vertical') return up <= 1e-4;
  if (mode === 'sloped') return up > 1e-4 && up < 1 - 1e-4;
  return false;
}

function faceCenter(model: Model, face: Face, frame: ReturnType<Model['faceFrame']>): Vector3 {
  const outer = face.loops[0] ?? [];
  if (outer.length === 0) return frame.origin.clone();
  const pts = outer.map((id) => to2D(frame, model.position(id)));
  const centroid = polygonCentroid2D(pts);
  if (pointInPoly(centroid, pts)) return to3D(frame, centroid.x, centroid.y);
  const avg = pts.reduce((sum, p) => sum.add(p), new Vector2()).multiplyScalar(1 / pts.length);
  return to3D(frame, avg.x, avg.y);
}

/** Transform that glues a component to a face, or null when the face is not valid. */
export function glueTransformForFace(
  model: Model,
  faceId: number,
  point?: Vector3,
): Matrix4 | null {
  const face = model.faces.get(faceId);
  if (!face) return null;
  const frame = model.faceFrame(face);
  const normal = frame.normal.clone().normalize();
  const target = point
    ? point.clone().addScaledVector(
        normal,
        -point.clone().sub(frame.origin).dot(normal),
      )
    : faceCenter(model, face, frame);
  const axisX = frame.u.clone().normalize();
  const axisY = new Vector3().crossVectors(normal, axisX).normalize();
  return new Matrix4().makeBasis(axisX, axisY, normal).setPosition(target);
}

type HullPoint = { x: number; y: number };

function convexHull2D(points: HullPoint[]): HullPoint[] {
  const sorted = points
    .map((p) => ({ x: p.x, y: p.y }))
    .sort((a, b) => a.x - b.x || a.y - b.y);
  const unique: HullPoint[] = [];
  for (const p of sorted) {
    const last = unique[unique.length - 1];
    if (!last || Math.hypot(p.x - last.x, p.y - last.y) > 1e-6) unique.push(p);
  }
  if (unique.length < 3) return [];
  const cross = (o: HullPoint, a: HullPoint, b: HullPoint) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: HullPoint[] = [];
  for (const p of unique) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 1e-9) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: HullPoint[] = [];
  for (let i = unique.length - 1; i >= 0; i--) {
    const p = unique[i];
    while (
      upper.length >= 2 &&
      cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 1e-9
    ) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function collectNodeVertices(node: SceneNode, matrix: Matrix4, out: Vector3[]): void {
  for (const v of node.mesh.vertices.values()) {
    out.push(new Vector3(v.x, v.y, v.z).applyMatrix4(matrix));
  }
  for (const child of node.children) {
    collectNodeVertices(child, matrix.clone().multiply(child.localTransform), out);
  }
}

/**
 * Cut the footprint of a glued component out of exactly one face in the parent
 * mesh. The footprint is the projected convex outline of the component and its
 * children. The face keeps its outer loop and gains a clockwise hole loop.
 */
export function cutOpeningInFace(
  parentMesh: Model,
  faceId: number,
  node: SceneNode,
): boolean {
  const face = parentMesh.faces.get(faceId);
  if (!face || !face.loops[0]) return false;
  const frame = parentMesh.faceFrame(face);
  const worldPoints: Vector3[] = [];
  collectNodeVertices(node, node.localTransform, worldPoints);
  if (worldPoints.length === 0) return false;
  const projected = worldPoints.map((p) => {
    const q = to2D(frame, p);
    return { x: q.x, y: q.y };
  });
  const hull = convexHull2D(projected);
  if (hull.length < 3) return false;

  const outer = face.loops[0].map((id) => to2D(frame, parentMesh.position(id)));
  const existingHoles = face.loops
    .slice(1)
    .map((loop) => loop.map((id) => to2D(frame, parentMesh.position(id))));
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const probes = [a, { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }];
    for (const probe of probes) {
      if (!pointInPoly(probe, outer)) return false;
      if (existingHoles.some((hole) => pointInPoly(probe, hole))) return false;
    }
  }

  // Holes run clockwise in the face frame (outer loops run counter-clockwise).
  let twiceArea = 0;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    twiceArea += a.x * b.y - b.x * a.y;
  }
  if (Math.abs(twiceArea) < 1e-6) return false;
  if (twiceArea > 0) hull.reverse();

  const loop: number[] = [];
  for (const p of hull) {
    const point = to3D(frame, p.x, p.y);
    let id = parentMesh.findVertexNear(point, WELD_EPS);
    if (id === null) id = parentMesh.addVertex({ x: point.x, y: point.y, z: point.z });
    loop.push(id);
  }
  face.loops.push(loop);
  return true;
}

export interface MakeContainerOptions {
  name?: string;
  /** Local origin in the parent's local coordinates. Defaults to the bounds minimum. */
  origin?: Vector3;
  /** Local axes in the parent's local coordinates. Defaults to the standard axes. */
  axes?: { x?: Vector3; y?: Vector3; z?: Vector3 };
  glueMode?: GlueMode;
  cutsOpening?: boolean;
}

export interface SerializedDefinition {
  defId: string;
  name: string;
  mesh: unknown;
  children: SerializedGroup[];
  isComponent: boolean;
  glueMode: GlueMode;
  cutsOpening: boolean;
  metadata?: Record<string, unknown>;
}

function cloneMetadata(metadata?: Record<string, unknown>): Record<string, unknown> | undefined {
  if (!metadata) return undefined;
  return JSON.parse(JSON.stringify(metadata)) as Record<string, unknown>;
}

/**
 * Shared geometry container. Instances point to one definition by id.
 * Geometry is stored in definition-local coordinates.
 */
export class ComponentDefinition {
  constructor(
    public defId: string,
    public name: string,
    public mesh = new Model(),
    public isComponent = false,
    public glueMode: GlueMode = 'none',
    public cutsOpening = false,
    public children: SceneNode[] = [],
    public metadata?: Record<string, unknown>,
  ) {}
}

let standaloneDefCounter = 1;

export function validGlueMode(value: unknown): GlueMode {
  return typeof value === 'string' && (GLUE_MODES as string[]).includes(value)
    ? (value as GlueMode)
    : 'none';
}

export interface ArrayModifier {
  enabled: boolean;
  count: number;
  end_offset: Vector3;
}

function arrayModifierCount(value: number): number {
  return Number.isFinite(value) ? Math.max(2, Math.round(value)) : 2;
}

export function cloneArrayModifier(modifier?: ArrayModifier | null): ArrayModifier | undefined {
  if (!modifier) return undefined;
  const offset = modifier.end_offset;
  return {
    enabled: modifier.enabled === true,
    count: arrayModifierCount(modifier.count),
    end_offset: new Vector3(offset.x || 0, offset.y || 0, offset.z || 0),
  };
}

function parseArrayModifier(value: unknown): ArrayModifier | undefined {
  if (!value || typeof value !== 'object') return undefined;
  const raw = value as Record<string, unknown>;
  const offset = raw.end_offset ?? raw.endOffset;
  let x = 0;
  let y = 0;
  let z = 0;
  if (Array.isArray(offset)) {
    x = Number(offset[0]);
    y = Number(offset[1]);
    z = Number(offset[2]);
  } else if (offset && typeof offset === 'object') {
    const vec = offset as Record<string, unknown>;
    x = Number(vec.x);
    y = Number(vec.y);
    z = Number(vec.z);
  } else {
    return undefined;
  }
  if (![x, y, z].every(Number.isFinite)) return undefined;
  return {
    enabled: raw.enabled === true,
    count: arrayModifierCount(Number(raw.count)),
    end_offset: new Vector3(x, y, z),
  };
}

/** Number of rendered instances for a node (1 when no enabled array). */
export function arrayCopyCount(node: SceneNode): number {
  const modifier = node.array_modifier;
  if (!modifier?.enabled) return 1;
  return arrayModifierCount(modifier.count);
}

/** Offset between neighboring array copies in the parent's local space. */
export function arrayStep(node: SceneNode): Vector3 | null {
  const count = arrayCopyCount(node);
  if (count < 2 || !node.array_modifier) return null;
  const offset = node.array_modifier.end_offset;
  return new Vector3(offset.x || 0, offset.y || 0, offset.z || 0).divideScalar(count - 1);
}

/** Local transform of one array copy: Translate(step * i) * node.local_transform. */
export function arrayCopyLocalTransform(node: SceneNode, index: number): Matrix4 {
  const step = index === 0 ? null : arrayStep(node);
  if (!step) return node.localTransform.clone();
  return new Matrix4()
    .makeTranslation(step.x * index, step.y * index, step.z * index)
    .multiply(node.localTransform);
}

export interface SerializedArrayModifier {
  enabled: boolean;
  count: number;
  end_offset: number[];
}

function templateKeyOf(node: SceneNode): number {
  return node.templateKey ?? node.id;
}

export interface SerializedGroup {
  id: number;
  templateKey?: number;
  name: string;
  defId?: string;
  localTransform: number[];
  /** Legacy field from the old node-owned mesh format. */
  mesh?: unknown;
  children: SerializedGroup[];
  defaultMaterial: string | null;
  isLocked: boolean;
  visible: boolean;
  hiddenFaces?: number[];
  hiddenEdges?: string[];
  array_modifier?: SerializedArrayModifier;
  metadata?: Record<string, unknown>;
}

/**
 * A placed instance in the scene tree. Mesh data lives in its ComponentDefinition
 * so sibling instances of the same definition show the same live geometry.
 */
export class SceneNode {
  templateKey?: number;
  children: SceneNode[] = [];
  parent: SceneNode | null = null;
  defaultMaterial: string | null = null;
  isLocked = false;
  visible = true;
  /** Face ids hidden in this node's mesh. Kept so Unhide All can restore them. */
  hiddenFaces = new Set<number>();
  /** Edge keys hidden in this node's mesh. Kept so Unhide All can restore them. */
  hiddenEdges = new Set<string>();
  array_modifier?: ArrayModifier;
  /** Per-instance data that must survive undo and save/load. */
  metadata?: Record<string, unknown>;
  definition: ComponentDefinition;

  constructor(
    public id: number,
    public name: string,
    public localTransform = new Matrix4(),
    meshOrDefinition: Model | ComponentDefinition = new Model(),
  ) {
    if (meshOrDefinition instanceof ComponentDefinition) {
      this.definition = meshOrDefinition;
    } else {
      this.definition = new ComponentDefinition(
        `local-${standaloneDefCounter++}`,
        name,
        meshOrDefinition,
        false,
      );
    }
  }

  get defId(): string {
    return this.definition.defId;
  }

  get mesh(): Model {
    return this.definition.mesh;
  }

  set mesh(value: Model) {
    this.definition.mesh = value;
  }

  addChild(child: SceneNode): void {
    if (child.parent) child.parent.removeChild(child);
    child.parent = this;
    this.children.push(child);
  }

  removeChild(child: SceneNode): void {
    const index = this.children.indexOf(child);
    if (index >= 0) this.children.splice(index, 1);
    if (child.parent === this) child.parent = null;
  }

  /** Transform from this node's local space to world space. */
  worldTransform(): Matrix4 {
    if (!this.parent) return this.localTransform.clone();
    return this.parent.worldTransform().multiply(this.localTransform);
  }

  /** Bounds of this node's definition mesh and children in this node's local space. */
  localBounds(): Box3 | null {
    const box = new Box3();
    let any = false;
    for (const v of this.mesh.vertices.values()) {
      box.expandByPoint(new Vector3(v.x, v.y, v.z));
      any = true;
    }
    for (const child of this.children) {
      const childBox = child.localBounds();
      if (!childBox) continue;
      for (const corner of boxCorners(childBox)) {
        box.expandByPoint(corner.applyMatrix4(child.localTransform));
        any = true;
      }
    }
    return any ? box : null;
  }

  serialize(): SerializedGroup {
    const data: SerializedGroup = {
      id: this.id,
      name: this.name,
      defId: this.defId,
      localTransform: this.localTransform.toArray(),
      children: this.children.map((child) => child.serialize()),
      defaultMaterial: this.defaultMaterial,
      isLocked: this.isLocked,
      visible: this.visible,
    };
    if (this.templateKey !== undefined) data.templateKey = this.templateKey;
    if (this.hiddenFaces.size > 0) data.hiddenFaces = [...this.hiddenFaces].sort((a, b) => a - b);
    if (this.hiddenEdges.size > 0) data.hiddenEdges = [...this.hiddenEdges].sort();
    if (this.metadata) data.metadata = cloneMetadata(this.metadata);
    if (this.array_modifier) {
      const offset = this.array_modifier.end_offset;
      data.array_modifier = {
        enabled: this.array_modifier.enabled === true,
        count: arrayModifierCount(this.array_modifier.count),
        end_offset: [offset.x || 0, offset.y || 0, offset.z || 0],
      };
    }
    return data;
  }

  static deserialize(
    data: SerializedGroup,
    parent: SceneNode | null,
    definitions?: Map<string, ComponentDefinition>,
  ): SceneNode {
    const transform = new Matrix4().fromArray(Array.isArray(data.localTransform) ? data.localTransform : []);
    let definition = data.defId && definitions ? definitions.get(data.defId) : undefined;
    if (!definition) {
      definition = new ComponentDefinition(
        data.defId || `local-${standaloneDefCounter++}`,
        typeof data.name === 'string' && data.name.trim() ? data.name : `Group ${data.id}`,
        data.mesh ? Model.deserialize(JSON.stringify(data.mesh)) : new Model(),
        false,
      );
      if (definitions) definitions.set(definition.defId, definition);
    }
    const node = new SceneNode(
      data.id,
      typeof data.name === 'string' && data.name.trim() ? data.name : `Group ${data.id}`,
      transform,
      definition,
    );
    node.parent = parent;
    node.templateKey = typeof data.templateKey === 'number' ? data.templateKey : undefined;
    node.defaultMaterial = typeof data.defaultMaterial === 'string' ? data.defaultMaterial : null;
    node.isLocked = data.isLocked === true;
    node.visible = data.visible !== false;
    node.hiddenFaces = new Set(
      (Array.isArray(data.hiddenFaces) ? data.hiddenFaces : []).filter(
        (id): id is number => typeof id === 'number' && Number.isFinite(id),
      ),
    );
    node.hiddenEdges = new Set(
      (Array.isArray(data.hiddenEdges) ? data.hiddenEdges : []).filter(
        (key): key is string => typeof key === 'string',
      ),
    );
    node.metadata = cloneMetadata(
      data.metadata && typeof data.metadata === 'object' && !Array.isArray(data.metadata)
        ? (data.metadata as Record<string, unknown>)
        : undefined,
    );
    node.array_modifier = parseArrayModifier(data.array_modifier);
    node.children = (Array.isArray(data.children) ? data.children : []).map((child) =>
      SceneNode.deserialize(child, node, definitions),
    );
    return node;
  }
}

export { SceneNode as GroupNode };

interface SerializedScene {
  root: SerializedGroup;
  definitions?: SerializedDefinition[];
  nextGroupId?: number;
  nextDefId?: number;
  activeContextPath?: number[];
}

export interface GroupSelection {
  faces: number[];
  looseEdges: [number, number][];
  childIds: number[];
}

/**
 * Scene tree and definition library. Root holds world-level geometry. Every node
 * points to a ComponentDefinition by def_id. Groups use single-use definitions
 * (is_component = false); component instances share one definition.
 */
export class Scene {
  root!: SceneNode;
  nextGroupId = 1;
  nextDefId = 1;
  activeContextPath: number[] = [0];
  readonly definitions = new Map<string, ComponentDefinition>();

  constructor() {
    const rootDef = this.createDefinition('Root', false);
    this.root = new SceneNode(0, 'Root', new Matrix4(), rootDef);
  }

  /** Alias that names the definition map as a library. */
  get definitionLibrary(): Map<string, ComponentDefinition> {
    return this.definitions;
  }

  getDefinition(defId: string): ComponentDefinition | null {
    return this.definitions.get(defId) ?? null;
  }

  registerDefinition(definition: ComponentDefinition): ComponentDefinition {
    this.definitions.set(definition.defId, definition);
    const match = /^def-(\d+)$/.exec(definition.defId);
    if (match) this.nextDefId = Math.max(this.nextDefId, Number(match[1]) + 1);
    return definition;
  }

  createDefinition(
    name: string,
    isComponent = false,
    mesh = new Model(),
    glueMode: GlueMode = 'none',
    cutsOpening = false,
  ): ComponentDefinition {
    let defId = `def-${this.nextDefId++}`;
    while (this.definitions.has(defId)) defId = `def-${this.nextDefId++}`;
    const definition = new ComponentDefinition(defId, name, mesh, isComponent, glueMode, cutsOpening);
    this.definitions.set(defId, definition);
    return definition;
  }

  importDefinition(definition: ComponentDefinition): ComponentDefinition {
    const existing = this.definitions.get(definition.defId);
    if (existing) return existing;
    const copy = new ComponentDefinition(
      definition.defId,
      definition.name,
      definition.mesh.clone(),
      definition.isComponent,
      definition.glueMode,
      definition.cutsOpening,
      [],
      cloneMetadata(definition.metadata),
    );
    this.definitions.set(copy.defId, copy);
    const match = /^def-(\d+)$/.exec(copy.defId);
    if (match) this.nextDefId = Math.max(this.nextDefId, Number(match[1]) + 1);
    for (const child of definition.children) {
      copy.children.push(this.cloneTemplate(child));
    }
    return copy;
  }

  static deserialize(json: string): Scene {
    const data = JSON.parse(json) as SerializedScene;
    const scene = new Scene();
    scene.definitions.clear();
    scene.nextDefId = 1;

    for (const item of Array.isArray(data.definitions) ? data.definitions : []) {
      if (!item || typeof item.defId !== 'string' || !item.defId) continue;
      const mesh = item.mesh ? Model.deserialize(JSON.stringify(item.mesh)) : new Model();
      const def = new ComponentDefinition(
        item.defId,
        typeof item.name === 'string' && item.name.trim() ? item.name : item.defId,
        mesh,
        item.isComponent === true,
        validGlueMode(item.glueMode),
        item.cutsOpening === true,
        [],
        item.metadata && typeof item.metadata === 'object' && !Array.isArray(item.metadata)
          ? cloneMetadata(item.metadata as Record<string, unknown>)
          : undefined,
      );
      scene.definitions.set(def.defId, def);
    }
    // Restore definition child templates after all definitions exist.
    for (const item of Array.isArray(data.definitions) ? data.definitions : []) {
      if (!item || typeof item.defId !== 'string') continue;
      const def = scene.definitions.get(item.defId);
      if (!def) continue;
      def.children = (Array.isArray(item.children) ? item.children : []).map((child) =>
        SceneNode.deserialize(child, null, scene.definitions),
      );
    }

    if (data.root && typeof data.root.id === 'number') {
      scene.root = SceneNode.deserialize(data.root, null, scene.definitions);
    } else {
      const rootDef = scene.createDefinition('Root', false);
      scene.root = new SceneNode(0, 'Root', new Matrix4(), rootDef);
    }
    if (!scene.definitions.has(scene.root.defId)) {
      const fallback = scene.createDefinition('Root', false);
      scene.root.definition = fallback;
    }
    // Root geometry lives in the tree only, not in a template.
    scene.root.definition.children = [];
    const ensureTemplateKeys = (node: SceneNode): void => {
      node.templateKey = templateKeyOf(node);
      for (const child of node.children) ensureTemplateKeys(child);
    };
    for (const def of scene.definitions.values()) {
      for (const child of def.children) ensureTemplateKeys(child);
    }
    const bindChildKeys = (node: SceneNode): void => {
      const templates = node.definition.children;
      for (let i = 0; i < templates.length && i < node.children.length; i++) {
        const child = node.children[i];
        if (child.templateKey === undefined) {
          child.templateKey = templateKeyOf(templates[i]);
        }
      }
      for (const child of node.children) bindChildKeys(child);
    };
    bindChildKeys(scene.root);

    let maxId = 0;
    const visitNode = (node: SceneNode): void => {
      maxId = Math.max(maxId, node.id);
      for (const child of node.children) visitNode(child);
    };
    visitNode(scene.root);
    for (const def of scene.definitions.values()) {
      const visitTemplate = (node: SceneNode): void => {
        maxId = Math.max(maxId, node.id);
        for (const child of node.children) visitTemplate(child);
      };
      for (const child of def.children) visitTemplate(child);
    }
    scene.nextGroupId =
      typeof data.nextGroupId === 'number' && data.nextGroupId > maxId
        ? data.nextGroupId
        : maxId + 1;

    let maxDef = 0;
    for (const defId of scene.definitions.keys()) {
      const match = /^def-(\d+)$/.exec(defId);
      if (match) maxDef = Math.max(maxDef, Number(match[1]));
    }
    scene.nextDefId =
      typeof data.nextDefId === 'number' && data.nextDefId > maxDef
        ? data.nextDefId
        : maxDef + 1;

    const path = Array.isArray(data.activeContextPath) ? data.activeContextPath : [0];
    const valid: number[] = [0];
    for (const id of path) {
      if (typeof id !== 'number' || id === 0) continue;
      const node = scene.findGroup(id);
      const current = scene.findGroup(valid[valid.length - 1]);
      if (node && current && node.parent === current) valid.push(id);
    }
    scene.activeContextPath = valid;
    return scene;
  }

  serialize(): string {
    const data: SerializedScene = {
      root: this.root.serialize(),
      definitions: [...this.definitions.values()].map((def) => {
        const item: SerializedDefinition = {
          defId: def.defId,
          name: def.name,
          mesh: JSON.parse(def.mesh.serialize()),
          children: def.children.map((child) => child.serialize()),
          isComponent: def.isComponent,
          glueMode: def.glueMode,
          cutsOpening: def.cutsOpening,
        };
        const metadata = cloneMetadata(def.metadata);
        if (metadata) item.metadata = metadata;
        return item;
      }),
      nextGroupId: this.nextGroupId,
      nextDefId: this.nextDefId,
      activeContextPath: this.activeContextPath,
    };
    return JSON.stringify(data);
  }

  clone(): Scene {
    const copy = new Scene();
    copy.definitions.clear();
    copy.nextDefId = 1;
    const definitions = new Map<string, ComponentDefinition>();
    for (const def of this.definitions.values()) {
      const cloned = new ComponentDefinition(
        def.defId,
        def.name,
        def.mesh.clone(),
        def.isComponent,
        def.glueMode,
        def.cutsOpening,
        [],
        cloneMetadata(def.metadata),
      );
      definitions.set(cloned.defId, cloned);
    }
    const cloneNode = (node: SceneNode, parent: SceneNode | null): SceneNode => {
      let def = definitions.get(node.defId);
      if (!def) {
        def = new ComponentDefinition(
          node.definition.defId,
          node.definition.name,
          node.definition.mesh.clone(),
          node.definition.isComponent,
          node.definition.glueMode,
          node.definition.cutsOpening,
          [],
          cloneMetadata(node.definition.metadata),
        );
        definitions.set(def.defId, def);
      }
      const cloned = new SceneNode(node.id, node.name, node.localTransform.clone(), def);
      cloned.parent = parent;
      cloned.templateKey = node.templateKey;
      cloned.defaultMaterial = node.defaultMaterial;
      cloned.isLocked = node.isLocked;
      cloned.visible = node.visible;
      cloned.hiddenFaces = new Set([...node.hiddenFaces].sort((a, b) => a - b));
      cloned.hiddenEdges = new Set([...node.hiddenEdges].sort());
      cloned.metadata = cloneMetadata(node.metadata);
      cloned.array_modifier = cloneArrayModifier(node.array_modifier);
      cloned.children = node.children.map((child) => cloneNode(child, cloned));
      return cloned;
    };
    // Clone definition templates after all definitions exist, like deserialize.
    for (const def of this.definitions.values()) {
      const clonedDef = definitions.get(def.defId)!;
      clonedDef.children = def.children.map((child) => cloneNode(child, null));
    }
    copy.root = cloneNode(this.root, null);
    for (const [defId, def] of definitions) copy.definitions.set(defId, def);
    copy.root.definition.children = [];
    const ensureTemplateKeys = (node: SceneNode): void => {
      node.templateKey = templateKeyOf(node);
      for (const child of node.children) ensureTemplateKeys(child);
    };
    for (const def of copy.definitions.values()) {
      for (const child of def.children) ensureTemplateKeys(child);
    }
    const bindChildKeys = (node: SceneNode): void => {
      const templates = node.definition.children;
      for (let i = 0; i < templates.length && i < node.children.length; i++) {
        const child = node.children[i];
        if (child.templateKey === undefined) {
          child.templateKey = templateKeyOf(templates[i]);
        }
      }
      for (const child of node.children) bindChildKeys(child);
    };
    bindChildKeys(copy.root);

    let maxId = 0;
    const visitNode = (node: SceneNode): void => {
      maxId = Math.max(maxId, node.id);
      for (const child of node.children) visitNode(child);
    };
    visitNode(copy.root);
    for (const def of copy.definitions.values()) {
      const visitTemplate = (node: SceneNode): void => {
        maxId = Math.max(maxId, node.id);
        for (const child of node.children) visitTemplate(child);
      };
      for (const child of def.children) visitTemplate(child);
    }
    copy.nextGroupId = this.nextGroupId > maxId ? this.nextGroupId : maxId + 1;

    let maxDef = 0;
    for (const defId of copy.definitions.keys()) {
      const match = /^def-(\d+)$/.exec(defId);
      if (match) maxDef = Math.max(maxDef, Number(match[1]));
    }
    copy.nextDefId = this.nextDefId > maxDef ? this.nextDefId : maxDef + 1;
    copy.activeContextPath = [...this.activeContextPath];
    return copy;
  }

  private allNodes(): SceneNode[] {
    const nodes: SceneNode[] = [];
    const visit = (node: SceneNode): void => {
      nodes.push(node);
      for (const child of node.children) visit(child);
    };
    visit(this.root);
    return nodes;
  }

  findGroup(id: number): SceneNode | null {
    if (id === this.root.id) return this.root;
    const stack = [...this.root.children];
    while (stack.length > 0) {
      const node = stack.pop()!;
      if (node.id === id) return node;
      stack.push(...node.children);
    }
    return null;
  }

  get activeGroup(): SceneNode {
    for (let i = this.activeContextPath.length - 1; i >= 0; i--) {
      const node = this.findGroup(this.activeContextPath[i]);
      if (node) return node;
    }
    return this.root;
  }

  /** Path of node ids from root to the group. */
  pathTo(node: SceneNode): number[] {
    const path: number[] = [];
    let cur: SceneNode | null = node;
    while (cur) {
      path.push(cur.id);
      cur = cur.parent;
    }
    return path.reverse();
  }

  enterGroup(id: number): boolean {
    const node = this.findGroup(id);
    const active = this.activeGroup;
    if (!node || node === active || node.parent !== active) return false;
    this.activeContextPath.push(id);
    return true;
  }

  exitGroup(): boolean {
    if (this.activeContextPath.length <= 1) return false;
    this.activeContextPath.pop();
    return true;
  }

  private copyTemplateFields(
    node: SceneNode,
    template: SceneNode,
    definition = template.definition,
  ): void {
    node.name = template.name;
    node.localTransform = template.localTransform.clone();
    node.definition = definition;
    node.templateKey = templateKeyOf(template);
    node.defaultMaterial = template.defaultMaterial;
    node.isLocked = template.isLocked;
    node.visible = template.visible;
    node.array_modifier = cloneArrayModifier(template.array_modifier);
  }

  /** Detached child placement template used by component definitions. */
  private templateNode(node: SceneNode): SceneNode {
    node.templateKey = templateKeyOf(node);
    const copy = new SceneNode(node.id, node.name, node.localTransform.clone(), node.definition);
    this.copyTemplateFields(copy, node);
    copy.children = node.children.map((child) => this.templateNode(child));
    return copy;
  }

  /** Clone a child template into a real node with a fresh instance id. */
  private instantiateTemplate(template: SceneNode, parent: SceneNode | null = null): SceneNode {
    const node = new SceneNode(
      this.nextGroupId++,
      template.name,
      template.localTransform.clone(),
      template.definition,
    );
    this.copyTemplateFields(node, template);
    if (parent) parent.addChild(node);
    for (const child of template.children) this.instantiateTemplate(child, node);
    return node;
  }

  /** Clone a foreign or local template node without adding it to the scene tree. */
  private cloneTemplate(node: SceneNode): SceneNode {
    let def: ComponentDefinition;
    if (node.definition.isComponent) {
      def = this.importDefinition(node.definition);
    } else {
      def = this.createDefinition(
        node.definition.name,
        false,
        node.definition.mesh.clone(),
        node.definition.glueMode,
        node.definition.cutsOpening,
      );
    }
    const copy = new SceneNode(node.id, node.name, node.localTransform.clone(), def);
    this.copyTemplateFields(copy, node, def);
    copy.children = node.children.map((child) => this.cloneTemplate(child));
    if (!def.isComponent) {
      def.children = copy.children.map((child) => this.templateNode(child));
    }
    return copy;
  }

  private applyTemplate(node: SceneNode, template: SceneNode, previous?: SceneNode): void {
    this.copyTemplateFields(node, template);
    this.syncTemplateChildren(node, template.children, previous?.children ?? []);
  }

  /** Update existing children in place so sibling instances keep stable node ids. */
  private syncTemplateChildren(
    parent: SceneNode,
    templates: SceneNode[],
    previousTemplates: SceneNode[],
  ): void {
    const existing = [...parent.children];
    const existingByKey = new Map<number, SceneNode>();
    for (const child of existing) {
      const key = child.templateKey;
      if (key !== undefined && !existingByKey.has(key)) existingByKey.set(key, child);
    }
    const previousByKey = new Map<number, SceneNode>();
    for (const template of previousTemplates) {
      const key = templateKeyOf(template);
      if (!previousByKey.has(key)) previousByKey.set(key, template);
    }
    const used = new Set<SceneNode>();
    const next: SceneNode[] = [];
    for (const template of templates) {
      const key = templateKeyOf(template);
      let child = existingByKey.get(key);
      if (child && used.has(child)) child = undefined;
      if (!child) {
        child = this.instantiateTemplate(template);
      } else {
        this.applyTemplate(child, template, previousByKey.get(key));
      }
      used.add(child);
      next.push(child);
    }
    const nextSet = new Set(next);
    for (const child of existing) {
      if (!nextSet.has(child) && child.parent === parent) parent.removeChild(child);
    }
    parent.children = next;
    for (const child of next) child.parent = parent;
  }

  /** Save the node's child placements into its definition and update sibling instances. */
  syncDefinitionStructure(node: SceneNode): void {
    if (node === this.root) return;
    const def = node.definition;
    const previousTemplates = def.children;
    def.children = node.children.map((child) => this.templateNode(child));
    if (def.isComponent) {
      for (const other of this.allNodes()) {
        if (other === node || other.definition !== def) continue;
        this.syncTemplateChildren(other, def.children, previousTemplates);
      }
    }
    if (node.parent) this.syncDefinitionStructure(node.parent);
  }

  addGroup(parent: SceneNode, name?: string): SceneNode {
    const id = this.nextGroupId++;
    const def = this.createDefinition(name?.trim() || `Group ${id}`, false);
    const group = new SceneNode(id, name?.trim() || `Group ${id}`, new Matrix4(), def);
    parent.addChild(group);
    this.syncDefinitionStructure(parent);
    return group;
  }

  /** Create a new SceneNode pointing at an existing definition. */
  addComponentInstance(
    parent: SceneNode,
    defId: string,
    options: {
      name?: string;
      localTransform?: Matrix4;
      defaultMaterial?: string | null;
      isLocked?: boolean;
      visible?: boolean;
      /** Face in the parent mesh that a glued instance must align to. */
      targetFaceId?: number;
      /** Point on the target face in parent-local space. Defaults to the face centre. */
      targetPoint?: Vector3;
    } = {},
  ): SceneNode | null {
    const def = this.definitions.get(defId);
    if (!def) return null;
    const targetFace = options.targetFaceId !== undefined
      ? parent.mesh.faces.get(options.targetFaceId)
      : undefined;
    const glueTransform = targetFace
      ? glueTransformForFace(parent.mesh, targetFace.id, options.targetPoint)
      : null;
    const glued = !!glueTransform && glueModeAcceptsFace(def.glueMode, parent.mesh.faceNormal(targetFace!));
    let placementTransform = options.localTransform?.clone() ?? new Matrix4();
    if (glued) {
      placementTransform = glueTransform!.clone();
    } else {
      const fallbackPoint = options.targetPoint ??
        (targetFace && !options.localTransform && glueTransform
          ? new Vector3().setFromMatrixPosition(glueTransform)
          : null);
      if (fallbackPoint) {
        placementTransform = new Matrix4().makeTranslation(
          fallbackPoint.x,
          fallbackPoint.y,
          fallbackPoint.z,
        );
      }
    }
    const node = new SceneNode(
      this.nextGroupId++,
      options.name?.trim() || def.name,
      placementTransform,
      def,
    );
    node.defaultMaterial = options.defaultMaterial ?? null;
    node.isLocked = options.isLocked === true;
    node.visible = options.visible !== false;
    parent.addChild(node);
    for (const template of def.children) this.instantiateTemplate(template, node);
    if (glued && def.cutsOpening && targetFace) {
      cutOpeningInFace(parent.mesh, targetFace.id, node);
    }
    this.syncDefinitionStructure(parent);
    return node;
  }

  /** Deep-clone a definition into a new def_id. Geometry and template children are copied. */
  cloneDefinition(definition: ComponentDefinition, name = definition.name): ComponentDefinition {
    const copy = this.createDefinition(
      name,
      definition.isComponent,
      definition.mesh.clone(),
      definition.glueMode,
      definition.cutsOpening,
    );
    copy.children = definition.children.map((child) => this.templateNode(child));
    copy.metadata = cloneMetadata(definition.metadata);
    return copy;
  }

  /** Make a linked copy of a component instance, or an independent copy of a group. */
  duplicateNode(nodeId: number): SceneNode | null {
    const source = this.findGroup(nodeId);
    if (!source || source === this.root || !source.parent) return null;
    const parent = source.parent;
    if (source.definition.isComponent) {
      const copy = this.addComponentInstance(parent, source.defId, {
        name: source.name,
        localTransform: source.localTransform,
        defaultMaterial: source.defaultMaterial,
        isLocked: source.isLocked,
        visible: source.visible,
      });
      if (copy) {
        copy.array_modifier = cloneArrayModifier(source.array_modifier);
        copy.hiddenFaces = new Set(source.hiddenFaces);
        copy.hiddenEdges = new Set(source.hiddenEdges);
      }
      return copy;
    }
    return this.cloneNodeSubtree(source, parent, source.localTransform);
  }

  /** Clone a node subtree. Groups get new independent definitions; component instances stay linked. */
  cloneNodeSubtree(source: SceneNode, parent: SceneNode, localTransform: Matrix4): SceneNode {
    const def = source.definition.isComponent
      ? this.importDefinition(source.definition)
      : this.cloneDefinition(source.definition);
    const node = new SceneNode(this.nextGroupId++, source.name, localTransform.clone(), def);
    node.defaultMaterial = source.defaultMaterial;
    node.isLocked = source.isLocked;
    node.visible = source.visible;
    node.hiddenFaces = new Set(source.hiddenFaces);
    node.hiddenEdges = new Set(source.hiddenEdges);
    node.array_modifier = cloneArrayModifier(source.array_modifier);
    for (const child of source.children) {
      this.cloneNodeSubtree(child, node, child.localTransform);
    }
    parent.addChild(node);
    this.syncDefinitionStructure(node.definition.isComponent ? parent : node);
    return node;
  }

  /**
   * Move selected geometry in the parent mesh into a new child group. The group
   * origin is the minimum corner of the selection bounds in parent local space.
   */
  makeGroup(
    parent: SceneNode,
    selection: GroupSelection,
    options: MakeContainerOptions = {},
  ): SceneNode | null {
    return this.makeContainer(parent, selection, false, options);
  }

  /** Like makeGroup, but creates a reusable component definition. */
  makeComponent(
    parent: SceneNode,
    selection: GroupSelection,
    options: MakeContainerOptions = {},
  ): SceneNode | null {
    return this.makeContainer(parent, selection, true, options);
  }

  private makeContainer(
    parent: SceneNode,
    selection: GroupSelection,
    isComponent: boolean,
    options: MakeContainerOptions,
  ): SceneNode | null {
    const parentMesh = parent.mesh;
    const selectedFaces = new Set(selection.faces.filter((id) => parentMesh.faces.has(id)));
    const selectedEdgeKeys = new Set(selection.looseEdges.map(([a, b]) => edgeKey(a, b)));
    const selectedLoose = parentMesh.looseEdges.filter(([a, b]) =>
      selectedEdgeKeys.has(edgeKey(a, b)),
    );
    const looseKeys = new Set(selectedLoose.map(([a, b]) => edgeKey(a, b)));
    const selectedFaceEdgeKeys = new Set<string>();
    for (const faceId of selectedFaces) {
      const face = parentMesh.faces.get(faceId)!;
      for (const loop of face.loops) {
        for (let i = 0; i < loop.length; i++) {
          selectedFaceEdgeKeys.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
        }
      }
    }
    // Selected edges that belong to unselected faces are duplicated into the group
    // as loose edges; the parent face keeps its own edge.
    const extraEdges: [number, number][] = [];
    const extraSeen = new Set<string>();
    for (const [a, b] of selection.looseEdges) {
      const key = edgeKey(a, b);
      if (looseKeys.has(key) || selectedFaceEdgeKeys.has(key) || extraSeen.has(key)) continue;
      if (!parentMesh.vertices.has(a) || !parentMesh.vertices.has(b)) continue;
      extraSeen.add(key);
      extraEdges.push([a, b]);
    }
    const selectedChildren = parent.children.filter((child) => selection.childIds.includes(child.id));
    if (
      selectedFaces.size === 0 &&
      selectedLoose.length === 0 &&
      extraEdges.length === 0 &&
      selectedChildren.length === 0
    ) {
      return null;
    }

    const box = new Box3();
    let any = false;
    const expandVertex = (id: number): void => {
      const v = parentMesh.vertices.get(id);
      if (!v) return;
      box.expandByPoint(new Vector3(v.x, v.y, v.z));
      any = true;
    };
    for (const faceId of selectedFaces) {
      const face = parentMesh.faces.get(faceId)!;
      for (const loop of face.loops) for (const id of loop) expandVertex(id);
    }
    for (const [a, b] of selectedLoose) {
      expandVertex(a);
      expandVertex(b);
    }
    for (const [a, b] of extraEdges) {
      expandVertex(a);
      expandVertex(b);
    }
    for (const child of selectedChildren) {
      const childBox = child.localBounds();
      if (!childBox) continue;
      for (const corner of boxCorners(childBox)) {
        box.expandByPoint(corner.applyMatrix4(child.localTransform));
        any = true;
      }
    }
    if (!any) return null;
    const origin = options.origin?.clone() ?? box.min.clone();
    const axisX = options.axes?.x?.clone().normalize() ?? new Vector3(1, 0, 0);
    const axisY = options.axes?.y?.clone().normalize() ?? new Vector3(0, 1, 0);
    const axisZ = options.axes?.z?.clone().normalize() ?? new Vector3(0, 0, 1);
    if (axisX.lengthSq() < 1e-12) axisX.set(1, 0, 0);
    if (axisY.lengthSq() < 1e-12) axisY.set(0, 1, 0);
    if (axisZ.lengthSq() < 1e-12) axisZ.set(0, 0, 1);
    const localTransform = new Matrix4().makeBasis(axisX, axisY, axisZ).setPosition(origin);
    const inverseLocal = localTransform.clone().invert();

    const id = this.nextGroupId++;
    const baseName = options.name?.trim() || (isComponent ? `Component ${id}` : `Group ${id}`);
    const def = this.createDefinition(
      baseName,
      isComponent,
      new Model(),
      options.glueMode ?? 'none',
      options.cutsOpening === true,
    );
    const node = new SceneNode(id, baseName, localTransform, def);
    parent.addChild(node);

    const vertexMap = new Map<number, number>();
    const mapVertex = (parentId: number): number => {
      const existing = vertexMap.get(parentId);
      if (existing !== undefined) return existing;
      const v = parentMesh.vertices.get(parentId);
      if (!v) return node.mesh.addVertex({ x: 0, y: 0, z: 0 });
      const p = new Vector3(v.x, v.y, v.z).applyMatrix4(inverseLocal);
      const id = node.mesh.addVertex({ x: p.x, y: p.y, z: p.z });
      vertexMap.set(parentId, id);
      return id;
    };
    for (const faceId of selectedFaces) {
      const face = parentMesh.faces.get(faceId)!;
      const loops = face.loops.map((loop) => loop.map(mapVertex));
      const newFaceId = node.mesh.addFace(loops, face.smooth, face.smoothness, face.materialId);
      copyRemappedFaceUv(parentMesh, node.mesh, face, newFaceId, inverseLocal);
      parentMesh.removeFace(faceId);
    }
    for (const [a, b] of selectedLoose) {
      const a2 = mapVertex(a);
      const b2 = mapVertex(b);
      node.mesh.addLooseEdge(a2, b2);
      const key = edgeKey(a, b);
      parentMesh.looseEdges = parentMesh.looseEdges.filter(
        ([x, y]) => edgeKey(x, y) !== key,
      );
    }
    for (const [a, b] of extraEdges) {
      node.mesh.addLooseEdge(mapVertex(a), mapVertex(b));
    }
    for (const child of selectedChildren) {
      node.addChild(child);
      child.localTransform = inverseLocal.clone().multiply(child.localTransform);
    }
    parentMesh.prune();
    node.mesh.prune();
    this.syncDefinitionStructure(node);
    return node;
  }

  /** Turn a group's single-use definition into a reusable component definition. */
  convertGroupToComponent(groupId: number): ComponentDefinition | null {
    const node = this.findGroup(groupId);
    if (!node || node === this.root || node.definition.isComponent) return null;
    node.definition.isComponent = true;
    node.definition.name = node.name;
    node.definition.children = node.children.map((child) => this.templateNode(child));
    if (!this.definitions.has(node.definition.defId)) {
      this.definitions.set(node.definition.defId, node.definition);
    }
    return node.definition;
  }

  /**
   * Clone each selected instance's shared definition into a new def_id.
   * Selected nodes that share a definition stay linked to one new definition.
   */
  makeUnique(nodeIds: number[]): ComponentDefinition | null {
    const groups = new Map<string, SceneNode[]>();
    for (const id of nodeIds) {
      const node = this.findGroup(id);
      if (!node || node === this.root) continue;
      const list = groups.get(node.defId) ?? [];
      if (!list.includes(node)) list.push(node);
      groups.set(node.defId, list);
    }
    let last: ComponentDefinition | null = null;
    const parents = new Set<SceneNode>();
    for (const nodes of groups.values()) {
      const source = nodes[0].definition;
      const unique = this.cloneDefinition(source, `${source.name} Unique`);
      for (const node of nodes) {
        node.definition = unique;
        if (node.parent) parents.add(node.parent);
      }
      last = unique;
    }
    for (const parent of parents) this.syncDefinitionStructure(parent);
    return last;
  }

  /**
   * Bake enabled array copies into real sibling nodes. Component copies share
   * the original definition; group copies clone their own definitions.
   */
  applyArray(nodeIdOrIds: number | number[]): boolean {
    const ids = Array.isArray(nodeIdOrIds) ? nodeIdOrIds : [nodeIdOrIds];
    let changed = false;
    for (const id of ids) {
      const source = this.findGroup(id);
      if (!source || source === this.root || !source.parent) continue;
      const modifier = source.array_modifier;
      if (!modifier) continue;
      const count = arrayCopyCount(source);
      const step = arrayStep(source);
      const parent = source.parent;
      if (modifier.enabled && count >= 2 && step) {
        // Copies must not inherit the array modifier themselves.
        source.array_modifier = undefined;
        for (let i = 1; i < count; i++) {
          const localTransform = new Matrix4()
            .makeTranslation(step.x * i, step.y * i, step.z * i)
            .multiply(source.localTransform);
          if (source.definition.isComponent) {
            this.addComponentInstance(parent, source.defId, {
              name: source.name,
              localTransform,
              defaultMaterial: source.defaultMaterial,
              isLocked: source.isLocked,
              visible: source.visible,
            });
          } else {
            this.cloneNodeSubtree(source, parent, localTransform);
          }
        }
      }
      delete source.array_modifier;
      changed = true;
    }
    return changed;
  }

  /** Point selected instances to another definition while keeping their transforms. */
  replaceComponent(nodeIdOrIds: number | number[], defId: string): boolean {
    const target = this.definitions.get(defId);
    if (!target) return false;
    const ids = Array.isArray(nodeIdOrIds) ? nodeIdOrIds : [nodeIdOrIds];
    let changed = false;
    const parents = new Set<SceneNode>();
    for (const id of ids) {
      const node = this.findGroup(id);
      if (!node || node === this.root || node.definition === target) continue;
      node.definition = target;
      for (const child of [...node.children]) node.removeChild(child);
      for (const template of target.children) this.instantiateTemplate(template, node);
      if (node.parent) parents.add(node.parent);
      changed = true;
    }
    for (const parent of parents) this.syncDefinitionStructure(parent);
    return changed;
  }

  /** Delete definitions with no scene instances or definition template references. */
  purgeUnusedDefinitions(): string[] {
    const used = new Set<string>();
    const markDefinition = (def: ComponentDefinition): void => {
      if (used.has(def.defId)) return;
      used.add(def.defId);
      if (!def.isComponent) return;
      const visitTemplate = (node: SceneNode): void => {
        markDefinition(node.definition);
        for (const child of node.children) visitTemplate(child);
      };
      for (const child of def.children) visitTemplate(child);
    };
    const visitNode = (node: SceneNode): void => {
      markDefinition(node.definition);
      for (const child of node.children) visitNode(child);
    };
    visitNode(this.root);
    const removed: string[] = [];
    for (const defId of [...this.definitions.keys()]) {
      if (used.has(defId)) continue;
      this.definitions.delete(defId);
      removed.push(defId);
    }
    return removed;
  }

  /** Number of scene tree nodes pointing at a definition. */
  definitionUsageCount(defId: string): number {
    let count = 0;
    const visit = (node: SceneNode): void => {
      if (node.defId === defId && node !== this.root) count++;
      for (const child of node.children) visit(child);
    };
    visit(this.root);
    return count;
  }

  /**
   * Move all geometry and child nodes of a node into its parent. Coordinates are
   * transformed into parent space, then welded and merged with parent geometry.
   * Exploding a component instance never changes its definition.
   */
  explodeGroup(group: SceneNode, options: { autoMerge?: boolean } = {}): boolean {
    const parent = group.parent;
    if (!parent || group === this.root) return false;
    const transform = group.localTransform.clone();

    // Transfer child nodes: parent * transform * childLocal.
    for (const child of [...group.children]) {
      parent.addChild(child);
      child.localTransform = transform.clone().multiply(child.localTransform);
      if (child.defaultMaterial === null && group.defaultMaterial !== null) {
        child.defaultMaterial = group.defaultMaterial;
      }
    }

    // Insert mesh vertices into parent, welding to coincident parent vertices.
    const parentMesh = parent.mesh;
    const vertexMap = new Map<number, number>();
    for (const v of group.mesh.vertices.values()) {
      const p = new Vector3(v.x, v.y, v.z).applyMatrix4(transform);
      let id = parentMesh.findVertexNear(p, WELD_EPS);
      if (id === null) id = parentMesh.addVertex({ x: p.x, y: p.y, z: p.z });
      vertexMap.set(v.id, id);
    }
    const newFaceIds: number[] = [];
    const mirrors = transform.determinant() < 0;
    for (const face of group.mesh.faces.values()) {
      let loops = face.loops.map((loop) => loop.map((id) => vertexMap.get(id)!));
      if (mirrors) loops = loops.map((loop) => [...loop].reverse());
      const materialId = face.materialId ?? group.defaultMaterial;
      const newFaceId = parentMesh.addFace(loops, face.smooth, face.smoothness, materialId);
      copyRemappedFaceUv(group.mesh, parentMesh, face, newFaceId, transform);
      if (group.hiddenFaces.has(face.id)) parent.hiddenFaces.add(newFaceId);
      newFaceIds.push(newFaceId);
    }
    for (const [a, b] of group.mesh.looseEdges) {
      parentMesh.addLooseEdge(vertexMap.get(a)!, vertexMap.get(b)!);
    }
    for (const key of group.hiddenEdges) {
      const [a, b] = key.split('-').map(Number);
      const ta = vertexMap.get(a);
      const tb = vertexMap.get(b);
      if (ta !== undefined && tb !== undefined) parent.hiddenEdges.add(edgeKey(ta, tb));
    }

    // Remove only the instance. Shared component definitions stay untouched.
    parent.removeChild(group);
    group.children = [];

    // Auto-merge/split pass so exploded geometry sticks to the parent mesh.
    parentMesh.prune();
    if (options.autoMerge !== false) {
      splitEdgesAtVertices(parentMesh);
      autoMergeCoplanar(parentMesh, newFaceIds);
      parentMesh.prune();
    }
    this.syncDefinitionStructure(parent);

    return true;
  }
}

/** Tight bounds of all visible geometry below a node, in the node's local space. */
export function visibleNodeBounds(root: SceneNode): Box3 | null {
  const box = new Box3();
  const point = new Vector3();
  let any = false;
  const visit = (node: SceneNode, parentWorld: Matrix4): void => {
    if (!node.visible) return;
    const world = parentWorld.clone().multiply(node.localTransform);
    for (const vertex of node.mesh.vertices.values()) {
      point.set(vertex.x, vertex.y, vertex.z).applyMatrix4(world);
      box.expandByPoint(point);
      any = true;
    }
    for (const child of node.children) visit(child, world);
  };
  visit(root, new Matrix4());
  return any ? box : null;
}

/** Visible geometry of a node subtree in the node's parent local space. */
export function buildGroupPreview(group: SceneNode, transform: Matrix4): Model {
  const model = new Model();
  const visit = (node: SceneNode, matrix: Matrix4): void => {
    if (!node.visible) return;
    if (node.mesh.faces.size > 0 || node.mesh.looseEdges.length > 0) {
      mergeModelInto(model, node.mesh, matrix);
    }
    for (const child of node.children) {
      visit(child, matrix.clone().multiply(child.localTransform));
    }
  };
  visit(group, transform);
  return model;
}

/** Insert source geometry into target, welding vertices and returning new face ids. */
export function mergeModelInto(target: Model, source: Model, transform: Matrix4): number[] {
  const vertexMap = new Map<number, number>();
  for (const v of source.vertices.values()) {
    const p = new Vector3(v.x, v.y, v.z).applyMatrix4(transform);
    let id = target.findVertexNear(p, WELD_EPS);
    if (id === null) id = target.addVertex({ x: p.x, y: p.y, z: p.z });
    vertexMap.set(v.id, id);
  }
  const faceIds: number[] = [];
  const mirrors = transform.determinant() < 0;
  for (const face of source.faces.values()) {
    let loops = face.loops.map((loop) => loop.map((id) => vertexMap.get(id)!));
    if (mirrors) loops = loops.map((loop) => [...loop].reverse());
    const newFaceId = target.addFace(loops, face.smooth, face.smoothness, face.materialId);
    copyRemappedFaceUv(source, target, face, newFaceId, transform);
    faceIds.push(newFaceId);
  }
  for (const [a, b] of source.looseEdges) {
    target.addLooseEdge(vertexMap.get(a)!, vertexMap.get(b)!);
  }
  return faceIds;
}

/** Copy SketchUp face UV mapping to a face rebuilt in another coordinate space. */
function copyRemappedFaceUv(
  source: Model,
  target: Model,
  sourceFace: Face,
  targetFaceId: number,
  transform: Matrix4,
): void {
  const targetFace = target.faces.get(targetFaceId);
  if (!targetFace) return;
  if (sourceFace.uvProjected) targetFace.uvProjected = true;
  if (!sourceFace.uvTransform) return;
  const remapped = remapFaceUvTransform(
    sourceFace.uvTransform,
    source.faceNormal(sourceFace),
    transform,
    target.faceNormal(targetFace),
  );
  if (remapped) {
    targetFace.uvTransform = remapped;
    if (sourceFace.uvAuto === true) targetFace.uvAuto = true;
  }
}

/** Split face boundary edges at vertices that lie on them (T-junction cleanup). */
export function splitEdgesAtVertices(model: Model, eps = WELD_EPS): void {
  const points = [...model.vertices.values()].map((v) => ({
    id: v.id,
    p: new Vector3(v.x, v.y, v.z),
  }));
  for (const face of model.faces.values()) {
    face.loops = face.loops.map((loop) => {
      const out: number[] = [];
      for (let i = 0; i < loop.length; i++) {
        const aId = loop[i];
        const bId = loop[(i + 1) % loop.length];
        out.push(aId);
        const a = model.vertices.get(aId);
        const b = model.vertices.get(bId);
        if (!a || !b) continue;
        const av = new Vector3(a.x, a.y, a.z);
        const bv = new Vector3(b.x, b.y, b.z);
        const ab = bv.clone().sub(av);
        const len2 = ab.lengthSq();
        if (len2 < 1e-12) continue;
        const hits: Array<{ t: number; id: number }> = [];
        for (const pt of points) {
          if (pt.id === aId || pt.id === bId) continue;
          const t = pt.p.clone().sub(av).dot(ab) / len2;
          if (t <= 1e-8 || t >= 1 - 1e-8) continue;
          const closest = av.clone().addScaledVector(ab, t);
          if (closest.distanceToSquared(pt.p) <= eps * eps) hits.push({ t, id: pt.id });
        }
        hits.sort((x, y) => x.t - y.t);
        const seen = new Set<number>();
        let lastT = 0;
        for (const hit of hits) {
          if (seen.has(hit.id) || hit.t - lastT < 1e-8) continue;
          out.push(hit.id);
          seen.add(hit.id);
          lastT = hit.t;
        }
      }
      return out;
    });
  }
}

/** Merge coplanar same-facing neighbors connected to the given faces. */
export function autoMergeCoplanar(model: Model, seedFaceIds: number[]): void {
  for (const id of seedFaceIds) {
    if (model.faces.has(id)) mergeCoplanarWithSeed(model, id);
  }
}

export function faceMaterial(
  face: Face,
  group: SceneNode | null,
): string | null {
  if (face.materialId !== null) return face.materialId;
  let cur: SceneNode | null = group;
  while (cur) {
    if (cur.defaultMaterial !== null) return cur.defaultMaterial;
    cur = cur.parent;
  }
  return null;
}
