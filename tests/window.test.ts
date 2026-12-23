import { describe, expect, it } from 'vitest';
import { Box3, Matrix4, Vector3 } from 'three';
import { History } from '../src/core/history';
import { ModelIndex } from '../src/core/indexing';
import { Model, newellNormal, type Face } from '../src/core/model';
import { addBox } from '../src/core/ops';
import { Scene, faceMaterial, type SceneNode } from '../src/core/scene';
import { buildProjectFile, parseProjectFile } from '../src/core/projectFile';
import {
  DEFAULT_WINDOW_PARAMS,
  MAX_THICK_WALL_DEPTH,
  METERS_TO_INCHES,
  WINDOW_FRAME_MATERIAL_ID,
  WINDOW_GLASS_MATERIAL_ID,
  buildWindowModel,
  buildWindowParts,
  clampWindowParams,
  insertWindowComponent,
  resolveWindowComponent,
  resetCopiedWindows,
  resolveWindowFace,
  updateWindowComponent,
  windowDefinitionName,
  windowParamsFromNode,
  type WindowPart,
  type WindowParams,
} from '../src/core/window';
import { WindowTool } from '../src/tools/window';
import type { App } from '../src/app';
import type { SnapResult } from '../src/core/infer';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);
const closeTo = (actual: number, expected: number, digits = 5) =>
  expect(actual).toBeCloseTo(expected, digits);

/** Vertical rectangular face at y=0 with outward normal +Y. */
function addWallFace(model: Model, width = 48, height = 60, origin = V(0, 0, 0)) {
  const points = [
    origin.clone().add(V(width, 0, 0)),
    origin.clone().add(V(0, 0, 0)),
    origin.clone().add(V(0, 0, height)),
    origin.clone().add(V(width, 0, height)),
  ];
  const ids = points.map((point) => model.addVertex(point));
  const faceId = model.addFace([ids]);
  return { faceId, points };
}

/** Parallel back face behind the wall face at y=0, facing -Y. */
function addBackWallFace(
  model: Model,
  width = 48,
  height = 60,
  thickness = 6,
  origin = V(0, 0, 0),
) {
  const y = origin.y - thickness;
  const points = [
    V(origin.x, y, origin.z),
    V(origin.x + width, y, origin.z),
    V(origin.x + width, y, origin.z + height),
    V(origin.x, y, origin.z + height),
  ];
  const ids = points.map((point) => model.addVertex(point));
  return model.addFace([ids]);
}

function addFloorFace(model: Model, width = 48, height = 60) {
  const ids = [
    V(0, 0, 0),
    V(width, 0, 0),
    V(width, height, 0),
    V(0, height, 0),
  ].map((point) => model.addVertex(point));
  return model.addFace([ids]);
}

function partsOverlap(a: WindowPart, b: WindowPart): boolean {
  const overlap = (a0: number, a1: number, b0: number, b1: number) =>
    Math.min(a1, b1) - Math.max(a0, b0);
  const eps = 1e-7;
  return (
    overlap(a.u0, a.u1, b.u0, b.u1) > eps &&
    overlap(a.v0, a.v1, b.v0, b.v1) > eps &&
    overlap(a.z0, a.z1, b.z0, b.z1) > eps
  );
}

function expectNoOverlaps(parts: WindowPart[]): void {
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      expect(partsOverlap(parts[i], parts[j]), `parts ${i} and ${j} overlap`).toBe(false);
    }
  }
}

function faceCenter(model: Model, faceId: number): Vector3 {
  const face = model.faces.get(faceId)!;
  const ids = face.loops[0];
  return ids
    .map((id) => model.position(id))
    .reduce((sum, point) => sum.add(point), new Vector3())
    .multiplyScalar(1 / ids.length);
}

/** Split boxes by connected vertices and check every face normal points out of its box. */
function expectOutwardBoxes(
  model: Model,
  includeFace: (face: Face) => boolean = () => true,
): number {
  const faces = [...model.faces.values()].filter(includeFace);
  const adjacency = new Map<number, Set<number>>();
  for (const face of faces) {
    const ids = face.loops[0];
    for (const id of ids) {
      if (!adjacency.has(id)) adjacency.set(id, new Set());
      for (const other of ids) if (other !== id) adjacency.get(id)!.add(other);
    }
  }
  const vertexFace = new Map<number, number[]>();
  for (const face of faces) {
    for (const id of face.loops[0]) {
      const list = vertexFace.get(id) ?? [];
      list.push(face.id);
      vertexFace.set(id, list);
    }
  }
  const seenFaces = new Set<number>();
  let boxes = 0;
  for (const face of faces) {
    const faceId = face.id;
    if (seenFaces.has(faceId)) continue;
    const componentFaces: number[] = [];
    const stack = [faceId];
    seenFaces.add(faceId);
    while (stack.length > 0) {
      const current = stack.pop()!;
      componentFaces.push(current);
      const loop = model.faces.get(current)!.loops[0];
      for (const vertexId of loop) {
        for (const nextFace of vertexFace.get(vertexId) ?? []) {
          if (!seenFaces.has(nextFace)) {
            seenFaces.add(nextFace);
            stack.push(nextFace);
          }
        }
      }
    }
    expect(componentFaces).toHaveLength(6);
    boxes++;
    const center = new Vector3();
    let count = 0;
    for (const id of componentFaces) {
      for (const vertexId of model.faces.get(id)!.loops[0]) {
        center.add(model.position(vertexId));
        count++;
      }
    }
    center.multiplyScalar(1 / count);
    for (const id of componentFaces) {
      const face = model.faces.get(id)!;
      const normal = newellNormal(face.loops[0].map((vertexId) => model.position(vertexId))).normalize();
      const centerFace = faceCenter(model, id);
      expect(normal.dot(centerFace.clone().sub(center))).toBeGreaterThan(0);
      const abs = [Math.abs(normal.x), Math.abs(normal.y), Math.abs(normal.z)];
      expect(Math.max(...abs)).toBeCloseTo(1, 6);
    }
  }
  return boxes;
}

describe('Window face frame', () => {
  it('finds U along the bottom edge, V into the face and N along the outward normal', () => {
    const model = new Model();
    const { faceId } = addWallFace(model, 48, 60);
    const result = resolveWindowFace(model, faceId);
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const { basis } = result;
    expect(basis.width).toBeCloseTo(48);
    expect(basis.height).toBeCloseTo(60);
    expect(basis.n.distanceTo(V(0, 1, 0))).toBeLessThan(1e-6);
    expect(basis.u.distanceTo(V(-1, 0, 0))).toBeLessThan(1e-6);
    expect(basis.v.distanceTo(V(0, 0, 1))).toBeLessThan(1e-6);
    expect(basis.origin.distanceTo(V(48, 0, 0))).toBeLessThan(1e-6);
    expect(basis.u.clone().cross(basis.v).distanceTo(basis.n)).toBeLessThan(1e-6);

    const world = basis.origin
      .clone()
      .addScaledVector(basis.u, 12)
      .addScaledVector(basis.v, 30)
      .addScaledVector(basis.n, 4);
    const local = V(12, 30, 4).applyMatrix4(basis.transform);
    expect(local.distanceTo(world)).toBeLessThan(1e-6);
  });

  it('accepts a horizontal rectangular face and rejects bad faces with a clear message', () => {
    const model = new Model();
    const floor = addFloorFace(model, 36, 72);
    const floorResult = resolveWindowFace(model, floor);
    expect(floorResult.ok).toBe(true);
    if (floorResult.ok) {
      expect(floorResult.basis.n.distanceTo(V(0, 0, 1))).toBeLessThan(1e-6);
      expect(floorResult.basis.u.distanceTo(V(1, 0, 0))).toBeLessThan(1e-6);
      expect(floorResult.basis.v.distanceTo(V(0, 1, 0))).toBeLessThan(1e-6);
      expect(floorResult.basis.width).toBeCloseTo(36);
      expect(floorResult.basis.height).toBeCloseTo(72);
    }

    const triangle = model.addFace([
      [V(10, 10, 0), V(20, 10, 0), V(10, 20, 0)].map((point) => model.addVertex(point)),
    ]);
    const triResult = resolveWindowFace(model, triangle);
    expect(triResult.ok).toBe(false);
    if (!triResult.ok) expect(triResult.error).toContain('rectangular');

    const skewed = model.addFace([
      [V(0, 0, 5), V(20, 0, 5), V(23, 10, 5), V(0, 10, 5)].map((point) => model.addVertex(point)),
    ]);
    const skewResult = resolveWindowFace(model, skewed);
    expect(skewResult.ok).toBe(false);
    if (!skewResult.ok) expect(skewResult.error).toContain('rectangular');

    const warped = model.addFace([
      [V(0, 0, 10), V(20, 0, 10), V(20, 10, 10.5), V(0, 10, 10)].map((point) =>
        model.addVertex(point),
      ),
    ]);
    const warpedResult = resolveWindowFace(model, warped);
    expect(warpedResult.ok).toBe(false);
    if (!warpedResult.ok) expect(warpedResult.error).toContain('rectangular');

    const holes = resolveWindowFace(model, floor);
    model.faces.get(floor)!.loops.push([
      model.addVertex(V(5, 5, 0)),
      model.addVertex(V(5, 10, 0)),
      model.addVertex(V(10, 10, 0)),
      model.addVertex(V(10, 5, 0)),
    ]);
    const holeResult = resolveWindowFace(model, floor);
    expect(holes.ok).toBe(true);
    expect(holeResult.ok).toBe(false);
    if (!holeResult.ok) expect(holeResult.error).toContain('rectangular');
  });

  it('ignores a collinear extra corner vertex on a rectangular loop', () => {
    const model = new Model();
    const ids = [
      V(0, 0, 0),
      V(24, 0, 0),
      V(48, 0, 0),
      V(48, 0, 60),
      V(0, 0, 60),
    ].map((point) => model.addVertex(point));
    const faceId = model.addFace([ids]);
    const result = resolveWindowFace(model, faceId);
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.basis.width).toBeCloseTo(48);
      expect(result.basis.height).toBeCloseTo(60);
    }
  });
});

describe('Window parameters and procedural geometry', () => {
  it('uses meter-based defaults converted to model inches', () => {
    const params = clampWindowParams(DEFAULT_WINDOW_PARAMS, 48, 60);
    closeTo(params.frame_width / METERS_TO_INCHES, 0.06);
    closeTo(params.frame_depth / METERS_TO_INCHES, 0.12);
    closeTo(params.frame_offset / METERS_TO_INCHES, -0.06);
    expect(params.include_sash).toBe(true);
    closeTo(params.sash_width / METERS_TO_INCHES, 0.04);
    closeTo(params.sash_depth / METERS_TO_INCHES, 0.05);
    expect(params.rows).toBe(2);
    expect(params.cols).toBe(2);
    closeTo(params.muntin_width / METERS_TO_INCHES, 0.02);
    closeTo(params.muntin_depth / METERS_TO_INCHES, 0.025);
    expect(params.glass_inset_z).toBe(0);
    expect(params.cut_wall_opening).toBe(true);
    expect(params.cut_through_wall).toBe(false);
  });

  it('clamps widths, counts and muntins so every opening stays positive', () => {
    const clamped = clampWindowParams(
      {
        ...DEFAULT_WINDOW_PARAMS,
        frame_width: 1000,
        sash_width: 1000,
        rows: 99,
        cols: 0,
        muntin_width: 1000,
      },
      24,
      30,
    );
    expect(clamped.frame_width).toBeLessThan(24 / 2.2);
    expect(clamped.frame_width).toBeGreaterThan(0);
    expect(clamped.sash_width).toBeGreaterThan(0);
    expect(clamped.rows).toBe(20);
    expect(clamped.cols).toBe(1);
    const parts = buildWindowParts(clamped, 24, 30);
    const panes = parts.filter((part) => part.slot === 'glass');
    expect(panes.length).toBe(20);
    for (const pane of panes) {
      expect(pane.u1 - pane.u0).toBeGreaterThan(0);
      expect(pane.v1 - pane.v0).toBeGreaterThan(0);
    }
    expectNoOverlaps(parts);
  });

  it('builds non-overlapping frame, sash, muntin and glass parts with outward faces', () => {
    const width = 48;
    const height = 60;
    const params = clampWindowParams(DEFAULT_WINDOW_PARAMS, width, height);
    const parts = buildWindowParts(params, width, height);
    expect(parts.filter((part) => part.slot === 'frame')).toHaveLength(11);
    expect(parts.filter((part) => part.slot === 'glass')).toHaveLength(4);
    expectNoOverlaps(parts);

    const frameParts = parts.filter((part) => part.slot === 'frame');
    const glassParts = parts.filter((part) => part.slot === 'glass');
    expect(Math.min(...frameParts.map((part) => part.u0))).toBeCloseTo(0);
    expect(Math.max(...frameParts.map((part) => part.u1))).toBeCloseTo(width);
    expect(Math.min(...frameParts.map((part) => part.v0))).toBeCloseTo(0);
    expect(Math.max(...frameParts.map((part) => part.v1))).toBeCloseTo(height);
    expect(Math.min(...frameParts.map((part) => part.z0))).toBeCloseTo(params.frame_offset);
    expect(Math.max(...frameParts.map((part) => part.z1))).toBeCloseTo(
      params.frame_offset + params.frame_depth,
    );
    const zCenter = params.frame_offset + params.frame_depth / 2;
    for (const pane of glassParts) {
      closeTo(pane.z0, zCenter);
      closeTo(pane.z1, zCenter);
      expect(pane.u0).toBeGreaterThanOrEqual(params.frame_width + params.sash_width - 1e-6);
      expect(pane.u1).toBeLessThanOrEqual(width - params.frame_width - params.sash_width + 1e-6);
    }

    const model = buildWindowModel(params, width, height);
    expect(model.faces.size).toBe(frameParts.length * 6 + glassParts.length);
    expect(expectOutwardBoxes(model, (face) => face.materialId === WINDOW_FRAME_MATERIAL_ID)).toBe(
      frameParts.length,
    );
    const frameFaces = [...model.faces.values()].filter(
      (face) => face.materialId === WINDOW_FRAME_MATERIAL_ID,
    );
    const glassFaces = [...model.faces.values()].filter(
      (face) => face.materialId === WINDOW_GLASS_MATERIAL_ID,
    );
    expect(frameFaces).toHaveLength(11 * 6);
    expect(glassFaces).toHaveLength(4);
    for (const face of glassFaces) {
      expect(face.loops).toHaveLength(1);
      expect(face.loops[0]).toHaveLength(4);
      expect(model.faceNormal(face).z).toBeCloseTo(1, 5);
      for (const id of face.loops[0]) closeTo(model.position(id).z, zCenter);
    }
    expect(windowDefinitionName(width, height)).toBe('Window_48x60');
  });

  it('keeps geometry positive at the smallest accepted face size', () => {
    const width = 0.25;
    const height = 0.25;
    const params = clampWindowParams(
      { ...DEFAULT_WINDOW_PARAMS, frame_width: 1000, sash_width: 1000, muntin_width: 1000 },
      width,
      height,
    );
    expect(params.frame_width).toBeLessThan(width / 2);
    const parts = buildWindowParts(params, width, height);
    expect(parts.length).toBeGreaterThan(0);
    for (const part of parts) {
      expect(part.u1 - part.u0).toBeGreaterThan(0);
      expect(part.v1 - part.v0).toBeGreaterThan(0);
      if (part.slot === 'frame') expect(part.z1 - part.z0).toBeGreaterThan(0);
      else expect(part.z1 - part.z0).toBe(0);
    }
    expectNoOverlaps(parts);
    const frameCount = parts.filter((part) => part.slot === 'frame').length;
    const glassCount = parts.filter((part) => part.slot === 'glass').length;
    const model = buildWindowModel(params, width, height);
    expect(model.faces.size).toBe(frameCount * 6 + glassCount);
  });

  it('skips zero-width muntins instead of returning empty parts', () => {
    const parts = buildWindowParts(
      { ...DEFAULT_WINDOW_PARAMS, include_sash: false, rows: 3, cols: 4, muntin_width: 0 },
      48,
      60,
    );
    expect(parts.filter((part) => part.slot === 'frame')).toHaveLength(4);
    expect(parts.filter((part) => part.slot === 'glass')).toHaveLength(12);
    for (const part of parts) {
      expect(part.u1 - part.u0).toBeGreaterThan(0);
      expect(part.v1 - part.v0).toBeGreaterThan(0);
      if (part.slot === 'frame') expect(part.z1 - part.z0).toBeGreaterThan(0);
      else expect(part.z1 - part.z0).toBe(0);
    }
    expectNoOverlaps(parts);
    const model = buildWindowModel(
      { ...DEFAULT_WINDOW_PARAMS, include_sash: false, rows: 3, cols: 4, muntin_width: 0 },
      48,
      60,
    );
    expect(expectOutwardBoxes(model, (face) => face.materialId === WINDOW_FRAME_MATERIAL_ID)).toBe(4);
  });

  it('builds a plain glass opening and a non-overlapping muntin grid without a sash', () => {
    const params: WindowParams = {
      ...DEFAULT_WINDOW_PARAMS,
      include_sash: false,
      rows: 3,
      cols: 4,
      muntin_width: 0.5,
      muntin_depth: 0.3,
      glass_inset_z: 0.1,
    };
    const parts = buildWindowParts(params, 48, 60);
    expect(parts.filter((part) => part.slot === 'frame')).toHaveLength(4 + 3 + 4 * 2);
    expect(parts.filter((part) => part.slot === 'glass')).toHaveLength(12);
    expectNoOverlaps(parts);
    const center = params.frame_offset + params.frame_depth / 2;
    for (const pane of parts.filter((part) => part.slot === 'glass')) {
      closeTo(pane.z0, center + 0.1);
      closeTo(pane.z1, center + 0.1);
    }
  });
});

describe('Window component insertion', () => {
  it('wraps the window in a component, stores metadata and cuts the source face', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const result = insertWindowComponent(scene, scene.root, faceId, DEFAULT_WINDOW_PARAMS)!;
    expect(result).not.toBeNull();
    expect(result.definition.isComponent).toBe(true);
    expect(result.definition.name).toBe('Window_48x60');
    expect(result.definition.cutsOpening).toBe(true);
    expect(result.definition.metadata?.windowParams).toEqual(result.params);
    expect(scene.root.mesh.faces.has(faceId)).toBe(false);
    expect(scene.root.children).toEqual([result.node]);
    expect(result.node.defId).toBe(result.definition.defId);
    expect(result.node.localTransform.equals(result.basis.transform)).toBe(true);

    const worldBox = new Box3();
    for (const vertex of result.definition.mesh.vertices.values()) {
      worldBox.expandByPoint(
        new Vector3(vertex.x, vertex.y, vertex.z).applyMatrix4(result.node.worldTransform()),
      );
    }
    const params = result.params;
    closeTo(worldBox.min.x, 0, 4);
    closeTo(worldBox.max.x, 48, 4);
    closeTo(worldBox.min.y, params.frame_offset, 4);
    closeTo(worldBox.max.y, params.frame_offset + params.frame_depth, 4);
    closeTo(worldBox.min.z, 0, 4);
    closeTo(worldBox.max.z, 60, 4);

    // Face material lookup inherits the definition face materials.
    const frameFace = [...result.definition.mesh.faces.values()].find(
      (face) => face.materialId === WINDOW_FRAME_MATERIAL_ID,
    )!;
    expect(faceMaterial(frameFace, result.node)).toBe(WINDOW_FRAME_MATERIAL_ID);

    const saved = scene.serialize();
    const loaded = Scene.deserialize(saved);
    const loadedNode = loaded.findGroup(result.node.id)!;
    expect(loadedNode.definition.metadata?.windowParams).toEqual(result.params);
    expect(loadedNode.mesh.faces.size).toBe(result.definition.mesh.faces.size);
    expect(loaded.getDefinition(loadedNode.defId)?.name).toBe('Window_48x60');

    const project = parseProjectFile(buildProjectFile(scene, 'Window project'));
    const projectNode = project.scene.root.children[0];
    expect(projectNode.definition.metadata?.windowParams).toEqual(result.params);
    expect(project.scene.getDefinition(projectNode.defId)?.cutsOpening).toBe(true);

    // Shared duplicate keeps metadata; Make Unique clones it.
    const originalDefId = result.node.defId;
    const duplicate = scene.duplicateNode(result.node.id)!;
    expect(duplicate.defId).toBe(originalDefId);
    const unique = scene.makeUnique([result.node.id])!;
    expect(unique.defId).not.toBe(originalDefId);
    expect(unique.metadata?.windowParams).toEqual(result.params);
  });

  it('cuts a matching hole in a thin back face and bridges four inward reveal faces', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    const wallFace = scene.root.mesh.faces.get(source.faceId)!;
    wallFace.materialId = 'wall-paint';
    const backFace = scene.root.mesh.faces.get(backId)!;
    backFace.materialId = 'wall-structure';
    const result = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_through_wall: true,
    })!;
    expect(result).not.toBeNull();
    expect(result.params.cut_through_wall).toBe(true);
    const model = scene.root.mesh;
    expect(model.faces.has(source.faceId)).toBe(false);
    expect(model.faces.has(backId)).toBe(false);

    const backFaces = [...model.faces.values()].filter(
      (face) => model.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    expect(backFaces).toHaveLength(1);
    expect(backFaces[0].loops).toHaveLength(2);
    expect(backFaces[0].materialId).toBe('wall-structure');
    const index = new ModelIndex(model);
    expect(index.faces.get(backFaces[0].id)!.area).toBeCloseTo(80 * 80 - 48 * 60, 4);

    const revealFaces = [...model.faces.values()].filter(
      (face) => Math.abs(model.faceNormal(face).y) < 1e-6,
    );
    expect(revealFaces).toHaveLength(4);
    const openingCenter = V(24, -3, 30);
    for (const face of revealFaces) {
      expect(face.materialId).toBe('wall-paint');
      const normal = newellNormal(face.loops[0].map((id) => model.position(id))).normalize();
      expect(normal.dot(openingCenter.clone().sub(faceCenter(model, face.id)))).toBeGreaterThan(0);
    }
  });

  it('bridges reveals when the back face matches the wall face size', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    addBackWallFace(scene.root.mesh, 48, 60, 5);
    const result = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_through_wall: true,
    })!;
    expect(result).not.toBeNull();
    const model = scene.root.mesh;
    expect(model.faces.has(source.faceId)).toBe(false);
    const revealFaces = [...model.faces.values()].filter(
      (face) => Math.abs(model.faceNormal(face).y) < 1e-6,
    );
    expect(model.faces.size).toBe(4);
    expect(revealFaces).toHaveLength(4);
    const openingCenter = V(24, -2.5, 30);
    for (const face of revealFaces) {
      const normal = newellNormal(face.loops[0].map((id) => model.position(id))).normalize();
      expect(normal.dot(openingCenter.clone().sub(faceCenter(model, face.id)))).toBeGreaterThan(0);
    }
  });

  it('does not duplicate existing box side faces when the wall matches the window', () => {
    const scene = new Scene();
    addBox(scene.root.mesh, V(0, -6, 0), V(1, 0, 0), V(0, 0, 1), V(0, 1, 0), 48, 60, 6);
    const front = [...scene.root.mesh.faces.values()].find(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, 1, 0)) > 0.999,
    )!;
    insertWindowComponent(scene, scene.root, front.id, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_through_wall: true,
    });
    const model = scene.root.mesh;
    expect(model.faces.size).toBe(4);
    const quads = new Set<string>();
    for (const face of model.faces.values()) {
      expect(Math.abs(model.faceNormal(face).y)).toBeLessThan(1e-6);
      quads.add([...face.loops[0]].sort((a, b) => a - b).join(','));
    }
    expect(quads.size).toBe(4);
  });

  it('leaves thick walls and mismatched back faces as a single front opening', () => {
    for (const setup of [
      { backWidth: 48, backHeight: 60, thickness: MAX_THICK_WALL_DEPTH + 1, origin: V(0, 0, 0) },
      { backWidth: 20, backHeight: 20, thickness: 6, origin: V(14, 0, 20) },
    ]) {
      const scene = new Scene();
      const source = addWallFace(scene.root.mesh, 48, 60);
      const backId = addBackWallFace(
        scene.root.mesh,
        setup.backWidth,
        setup.backHeight,
        setup.thickness,
        setup.origin,
      );
      insertWindowComponent(scene, scene.root, source.faceId, {
        ...DEFAULT_WINDOW_PARAMS,
        cut_through_wall: true,
      });
      const model = scene.root.mesh;
      expect(model.faces.has(source.faceId)).toBe(false);
      expect(model.faces.has(backId)).toBe(true);
      expect(model.faces.get(backId)!.loops).toHaveLength(1);
      expect(model.faces.size).toBe(1);
    }
  });

  it('does not cut the back face when the through-wall option or opening cut is off', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_through_wall: false,
    });
    expect(scene.root.mesh.faces.has(backId)).toBe(true);
    expect(scene.root.mesh.faces.get(backId)!.loops).toHaveLength(1);
    expect(scene.root.mesh.faces.size).toBe(1);

    const openScene = new Scene();
    const openSource = addWallFace(openScene.root.mesh, 48, 60);
    const openBackId = addBackWallFace(openScene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    insertWindowComponent(openScene, openScene.root, openSource.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: false,
      cut_through_wall: true,
    });
    expect(openScene.root.mesh.faces.has(openSource.faceId)).toBe(true);
    expect(openScene.root.mesh.faces.has(openBackId)).toBe(true);
    expect(openScene.root.mesh.faces.size).toBe(2);
  });

  it('keeps the source face when wall opening cutting is off', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const result = insertWindowComponent(scene, scene.root, faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: false,
    })!;
    expect(result).not.toBeNull();
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
    expect(result.definition.cutsOpening).toBe(false);
    expect((result.definition.metadata?.windowParams as WindowParams).cut_wall_opening).toBe(false);
  });

  it('returns null for a face that is not a rectangle', () => {
    const scene = new Scene();
    const faceId = scene.root.mesh.addFace([
      [V(0, 0, 0), V(10, 0, 0), V(5, 10, 0)].map((point) => scene.root.mesh.addVertex(point)),
    ]);
    expect(insertWindowComponent(scene, scene.root, faceId, DEFAULT_WINDOW_PARAMS)).toBeNull();
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
    expect(scene.root.children).toHaveLength(0);
  });
});

interface ToolTestState {
  ghost: ModelIndex | null;
  panelOpen: boolean;
  panelParams: WindowParams | null;
  panelSize: [number, number] | null;
  panelEditing: boolean;
  flashes: string[];
  hints: string[];
  hoveredFace: number | null;
  snap: SnapResult | null;
  pickChild: SceneNode | null;
  commits: number;
}

function makeToolApp(scene: Scene) {
  const state: ToolTestState = {
    ghost: null,
    panelOpen: false,
    panelParams: null,
    panelSize: null,
    panelEditing: false,
    flashes: [],
    hints: [],
    hoveredFace: null,
    snap: null,
    pickChild: null,
    commits: 0,
  };
  const history = new History();
  const app = {
    scene,
    selectedGroupId: null as number | null,
    mouse: { x: 0, y: 0 },
    index: new ModelIndex(scene.activeGroup.mesh),
    selection: { faces: [] as number[], edges: [] as [number, number][] },
    pickChildGroup() {
      return state.pickChild;
    },
    view: {
      setGhost(index: ModelIndex | null) {
        state.ghost = index;
      },
      setHoverFace(_index: ModelIndex, faceId: number | null) {
        state.hoveredFace = faceId;
      },
    },
    snap() {
      return state.snap;
    },
    activeFaceIdForSnap(faceId: number | null) {
      return faceId;
    },
    showSnap() {},
    hideSnap() {},
    showTip() {},
    hideTip() {},
    flash(text: string) {
      state.flashes.push(text);
    },
    showHint(text: string) {
      state.hints.push(text);
    },
    setSelection(selection: { faces: number[]; edges: [number, number][] }) {
      app.selection = selection;
    },
    showWindowPanel(params: WindowParams, width: number, height: number, editing = false) {
      state.panelOpen = true;
      state.panelParams = { ...params };
      state.panelSize = [width, height];
      state.panelEditing = editing;
    },
    hideWindowPanel() {
      state.panelOpen = false;
      state.panelEditing = false;
    },
    syncWindowPanelValues(params: WindowParams) {
      state.panelParams = { ...params };
    },
    commitScene(_label: string, fn: (target: Scene) => void): boolean {
      const before = app.scene.serialize();
      const next = app.scene.clone();
      fn(next);
      if (next.serialize() === before) return false;
      history.record(before);
      app.scene = next;
      app.index = new ModelIndex(app.scene.activeGroup.mesh);
      state.commits++;
      return true;
    },
  };
  return { app: app as unknown as App, state, history };
}

function pointSnap(faceId: number): SnapResult {
  return {
    point: V(0, 0, 0),
    kind: 'grid',
    label: 'Point',
    faceId,
    normal: null,
    screen: { x: 0, y: 0 },
  };
}

describe('Window tool', () => {
  it('starts from a selected face, updates the live preview and cancels cleanly', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const { app, state, history } = makeToolApp(scene);
    app.selection = { faces: [faceId], edges: [] };
    const tool = new WindowTool();
    tool.activate(app);
    tool.beginFromSelection(app);

    expect(state.panelOpen).toBe(true);
    expect(state.panelSize).toEqual([48, 60]);
    expect(state.panelParams?.rows).toBe(2);
    expect(state.ghost).not.toBeNull();
    const defaultFaces = buildWindowModel(DEFAULT_WINDOW_PARAMS, 48, 60).faces.size;
    expect(state.ghost!.model.faces.size).toBe(defaultFaces);
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
    expect(scene.root.children).toHaveLength(0);

    tool.setParams(
      app,
      {
        ...tool.currentParams,
        include_sash: false,
        rows: 3,
        cols: 3,
        frame_width: 1000,
        muntin_width: 1000,
      },
      true,
    );
    expect(state.panelParams?.rows).toBe(3);
    expect(state.panelParams?.cols).toBe(3);
    expect(state.panelParams?.include_sash).toBe(false);
    expect(state.panelParams!.frame_width).toBeLessThan(48 / 2.2);
    const updatedFaces = buildWindowModel(state.panelParams!, 48, 60).faces.size;
    expect(state.ghost!.model.faces.size).toBe(updatedFaces);

    tool.cancelPreview(app);
    expect(state.ghost).toBeNull();
    expect(state.panelOpen).toBe(false);
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
    expect(scene.root.children).toHaveLength(0);
    expect(history.canUndo()).toBe(false);
    expect(state.commits).toBe(0);
  });

  it('commits one atomic undoable component and can start by clicking a face', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const { app, state, history } = makeToolApp(scene);
    state.snap = pointSnap(faceId);
    const tool = new WindowTool();
    tool.activate(app);
    tool.onMove(app);
    expect(state.hoveredFace).toBe(faceId);
    tool.onPointerDown(app);
    expect(state.panelOpen).toBe(true);
    expect(state.ghost).not.toBeNull();

    const nodeId = tool.commit(app)!;
    expect(nodeId).not.toBeNull();
    expect(state.commits).toBe(1);
    expect(state.panelOpen).toBe(false);
    expect(state.ghost).toBeNull();
    expect(app.scene.root.mesh.faces.has(faceId)).toBe(false);
    expect(app.scene.root.children).toHaveLength(1);
    const node = app.scene.findGroup(nodeId)!;
    expect(node.definition.metadata?.windowParams).toEqual(state.panelParams);
    expect(node.definition.isComponent).toBe(true);
    expect(history.canUndo()).toBe(true);
    expect(history.canRedo()).toBe(false);

    const before = history.undo(app.scene.serialize())!;
    const restored = Scene.deserialize(before);
    expect(restored.root.mesh.faces.has(faceId)).toBe(true);
    expect(restored.root.children).toHaveLength(0);
    const after = history.redo(before)!;
    const redone = Scene.deserialize(after);
    expect(redone.root.mesh.faces.has(faceId)).toBe(false);
    expect(redone.root.children).toHaveLength(1);
  });

  it('does not commit into a different active group or a locked group', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const child = scene.addGroup(scene.root, 'Child');
    const { app, state } = makeToolApp(scene);
    app.selection = { faces: [faceId], edges: [] };
    const tool = new WindowTool();
    tool.activate(app);
    tool.beginFromSelection(app);
    scene.activeContextPath = scene.pathTo(child);
    expect(tool.commit(app)).toBeNull();
    expect(state.panelOpen).toBe(false);
    expect(state.commits).toBe(0);
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);

    scene.activeContextPath = [scene.root.id];
    tool.activate(app);
    tool.beginFromSelection(app);
    scene.root.isLocked = true;
    expect(tool.commit(app)).toBeNull();
    expect(state.commits).toBe(0);
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
  });

  it('warns for a non-rectangular face and leaves the model unchanged', () => {
    const scene = new Scene();
    const faceId = scene.root.mesh.addFace([
      [V(0, 0, 0), V(10, 0, 0), V(5, 10, 0)].map((point) => scene.root.mesh.addVertex(point)),
    ]);
    const { app, state, history } = makeToolApp(scene);
    state.snap = pointSnap(faceId);
    const tool = new WindowTool();
    tool.activate(app);
    tool.onPointerDown(app);
    expect(state.panelOpen).toBe(false);
    expect(state.ghost).toBeNull();
    expect(state.flashes[state.flashes.length - 1]).toContain('rectangular');
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
    expect(history.canUndo()).toBe(false);

    app.selection = { faces: [faceId], edges: [] };
    tool.activate(app);
    tool.beginFromSelection(app);
    expect(state.panelOpen).toBe(false);
    expect(state.flashes[state.flashes.length - 1]).toContain('rectangular');
  });
});

describe('Window component editing', () => {
  it('rebuilds a window definition in place and keeps node identity, transform and children', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const placed = insertWindowComponent(scene, scene.root, faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: false,
    })!;
    placed.definition.metadata = { ...placed.definition.metadata, custom: 'keep' };
    const child = scene.addGroup(placed.node, 'Inside');
    const nodeId = placed.node.id;
    const defId = placed.definition.defId;
    const transform = placed.node.localTransform.clone();
    expect(windowParamsFromNode(placed.node)?.rows).toBe(placed.params.rows);
    const resolved = resolveWindowComponent(placed.node)!;
    expect(resolved.width).toBeCloseTo(48, 5);
    expect(resolved.height).toBeCloseTo(60, 5);

    const updated = updateWindowComponent(scene, nodeId, {
      ...placed.params,
      rows: 3,
      cols: 4,
      include_sash: false,
    })!;
    expect(updated).not.toBeNull();
    expect(updated.node.id).toBe(nodeId);
    expect(updated.node.definition.defId).toBe(defId);
    expect(updated.basis.transform.equals(transform)).toBe(true);
    expect(updated.node.children.map((item) => item.id)).toContain(child.id);
    expect(updated.params.rows).toBe(3);
    expect(updated.params.cols).toBe(4);
    expect(updated.params.include_sash).toBe(false);
    expect(updated.definition.mesh.faces.size).toBe(
      buildWindowModel(updated.params, 48, 60).faces.size,
    );
    expect(updated.definition.metadata?.custom).toBe('keep');
    expect(updated.definition.metadata?.windowParams).toEqual(updated.params);
    expect(updated.definition.cutsOpening).toBe(true);
  });

  it('reapplies the wall opening and thick-wall cut when enabled on edit', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: false,
      cut_through_wall: false,
    })!;
    expect(scene.root.mesh.faces.has(source.faceId)).toBe(true);
    expect(scene.root.mesh.faces.get(backId)!.loops).toHaveLength(1);

    const updated = updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    expect(updated.params.cut_wall_opening).toBe(true);
    expect(updated.params.cut_through_wall).toBe(true);
    expect(scene.root.mesh.faces.has(source.faceId)).toBe(false);
    expect(scene.root.mesh.faces.has(backId)).toBe(false);
    const backFaces = [...scene.root.mesh.faces.values()].filter(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    expect(backFaces).toHaveLength(1);
    expect(backFaces[0].loops).toHaveLength(2);
    expect(scene.root.mesh.faces.size).toBe(5);
    expect(updated.definition.cutsOpening).toBe(true);
    const roundTrip = parseProjectFile(buildProjectFile(scene, 'Window edit project'));
    const projectNode = roundTrip.scene.root.children[0];
    expect(projectNode.definition.metadata?.windowParams).toEqual(updated.params);
    expect(roundTrip.scene.getDefinition(projectNode.defId)?.cutsOpening).toBe(true);
  });

  it('restores the front wall face when Cut wall opening turns off on a front-only cut', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    scene.root.mesh.faces.get(source.faceId)!.materialId = 'wall-paint';
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: false,
    })!;
    expect(scene.root.mesh.faces.size).toBe(0);

    const updated = updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: false,
    })!;
    expect(updated.params.cut_wall_opening).toBe(false);
    expect(updated.definition.cutsOpening).toBe(false);
    expect(scene.root.mesh.faces.size).toBe(1);
    const front = [...scene.root.mesh.faces.values()][0];
    expect(scene.root.mesh.faceNormal(front).dot(V(0, 1, 0))).toBeGreaterThan(0.999);
    expect(front.loops).toHaveLength(1);
    expect(front.materialId).toBe('wall-paint');
    const index = new ModelIndex(scene.root.mesh);
    expect(index.faces.get(front.id)!.area).toBeCloseTo(48 * 60, 4);
  });

  it('restores front and back wall faces and removes reveal faces when both cuts turn off', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    scene.root.mesh.faces.get(source.faceId)!.materialId = 'wall-paint';
    scene.root.mesh.faces.get(backId)!.materialId = 'wall-structure';
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    expect(scene.root.mesh.faces.size).toBe(5);

    const updated = updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: false,
    })!;
    expect(updated.params.cut_wall_opening).toBe(false);
    expect(updated.definition.cutsOpening).toBe(false);
    const model = scene.root.mesh;
    expect(model.faces.size).toBe(2);
    const frontFaces = [...model.faces.values()].filter(
      (face) => model.faceNormal(face).dot(V(0, 1, 0)) > 0.999,
    );
    const backFaces = [...model.faces.values()].filter(
      (face) => model.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    const revealFaces = [...model.faces.values()].filter(
      (face) => Math.abs(model.faceNormal(face).y) < 1e-6,
    );
    expect(frontFaces).toHaveLength(1);
    expect(frontFaces[0].loops).toHaveLength(1);
    expect(frontFaces[0].materialId).toBe('wall-paint');
    expect(backFaces).toHaveLength(1);
    expect(backFaces[0].loops).toHaveLength(1);
    expect(backFaces[0].materialId).toBe('wall-structure');
    expect(revealFaces).toHaveLength(0);
    const index = new ModelIndex(model);
    expect(index.faces.get(frontFaces[0].id)!.area).toBeCloseTo(48 * 60, 4);
    expect(index.faces.get(backFaces[0].id)!.area).toBeCloseTo(80 * 80, 4);

    // Turning the opening back on cuts both faces again.
    updateWindowComponent(scene, placed.node.id, {
      ...updated.params,
      cut_wall_opening: true,
    });
    expect(model.faces.size).toBe(5);
    const backFacesAgain = [...model.faces.values()].filter(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    expect(backFacesAgain[0].loops).toHaveLength(2);
  });

  it('restores the back wall face and removes reveals when Cut through thin wall turns off', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    scene.root.mesh.faces.get(source.faceId)!.materialId = 'wall-paint';
    scene.root.mesh.faces.get(backId)!.materialId = 'wall-structure';
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    expect(scene.root.mesh.faces.size).toBe(5);

    const updated = updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_through_wall: false,
    })!;
    expect(updated.params.cut_wall_opening).toBe(true);
    expect(updated.params.cut_through_wall).toBe(false);
    expect(updated.definition.cutsOpening).toBe(true);
    const model = scene.root.mesh;
    expect(model.faces.size).toBe(1);
    expect(
      model.faceNormal([...model.faces.values()][0]).dot(V(0, 1, 0)),
    ).toBeLessThan(0.001);
    const back = [...model.faces.values()][0];
    expect(model.faceNormal(back).dot(V(0, -1, 0))).toBeGreaterThan(0.999);
    expect(back.loops).toHaveLength(1);
    expect(back.materialId).toBe('wall-structure');
    const index = new ModelIndex(model);
    expect(index.faces.get(back.id)!.area).toBeCloseTo(80 * 80, 4);
  });

  it('keeps original box wall side faces when the through cut turns off', () => {
    const scene = new Scene();
    addBox(scene.root.mesh, V(0, -6, 0), V(1, 0, 0), V(0, 0, 1), V(0, 1, 0), 48, 60, 6);
    const front = [...scene.root.mesh.faces.values()].find(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, 1, 0)) > 0.999,
    )!;
    const placed = insertWindowComponent(scene, scene.root, front.id, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    expect(scene.root.mesh.faces.size).toBe(4);
    updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_through_wall: false,
    });
    expect(scene.root.mesh.faces.size).toBe(5);
    const backCount = [...scene.root.mesh.faces.values()].filter(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    ).length;
    expect(backCount).toBe(1);

    updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: false,
      cut_through_wall: false,
    });
    expect(scene.root.mesh.faces.size).toBe(6);
  });

  it('keeps wall cuts per instance for linked window copies through undo and project reload', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    scene.root.mesh.faces.get(source.faceId)!.materialId = 'wall-paint';
    scene.root.mesh.faces.get(backId)!.materialId = 'wall-structure';
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    const copy = scene.duplicateNode(placed.node.id)!;
    resetCopiedWindows(copy);
    copy.localTransform = new Matrix4().makeTranslation(120, 0, 0).multiply(copy.localTransform);
    expect(copy.defId).toBe(placed.node.defId);
    expect(windowParamsFromNode(copy)?.cut_wall_opening).toBe(false);
    expect(windowParamsFromNode(copy)?.cut_through_wall).toBe(false);
    expect(scene.root.mesh.faces.size).toBe(5);

    const copyEdit = updateWindowComponent(scene, copy.id, {
      ...windowParamsFromNode(copy)!,
      rows: 3,
      cut_wall_opening: false,
      cut_through_wall: false,
    })!;
    expect(copyEdit).not.toBeNull();
    expect(windowParamsFromNode(placed.node)?.cut_wall_opening).toBe(true);
    expect(windowParamsFromNode(placed.node)?.cut_through_wall).toBe(true);
    expect(scene.root.mesh.faces.has(source.faceId)).toBe(false);
    expect(scene.root.mesh.faces.size).toBe(5);

    const loaded = parseProjectFile(buildProjectFile(scene, 'Linked windows')).scene;
    const loadedOriginal = loaded.findGroup(placed.node.id)!;
    const loadedCopy = loaded.findGroup(copy.id)!;
    expect(loadedCopy.defId).toBe(loadedOriginal.defId);
    expect(windowParamsFromNode(loadedOriginal)?.cut_wall_opening).toBe(true);
    expect(windowParamsFromNode(loadedOriginal)?.cut_through_wall).toBe(true);
    expect(windowParamsFromNode(loadedCopy)?.cut_wall_opening).toBe(false);
    expect(windowParamsFromNode(loadedCopy)?.cut_through_wall).toBe(false);
    expect(loaded.root.mesh.faces.size).toBe(5);

    const history = new History();
    history.record(scene.serialize());
    const restored = updateWindowComponent(scene, placed.node.id, {
      ...windowParamsFromNode(placed.node)!,
      cut_wall_opening: false,
    })!;
    expect(restored).not.toBeNull();
    expect(scene.root.mesh.faces.size).toBe(2);
    expect(windowParamsFromNode(placed.node)?.cut_wall_opening).toBe(false);
    expect(windowParamsFromNode(copy)?.cut_wall_opening).toBe(false);
    const edited = scene.serialize();
    const undone = Scene.deserialize(history.undo(edited)!);
    expect(undone.root.mesh.faces.size).toBe(5);
    expect(windowParamsFromNode(undone.findGroup(placed.node.id)!)?.cut_wall_opening).toBe(true);
    expect(undone.findGroup(placed.node.id)!.definition).toBe(
      undone.findGroup(copy.id)!.definition,
    );
    const redone = Scene.deserialize(history.redo(undone.serialize())!);
    expect(redone.root.mesh.faces.size).toBe(2);
    expect(windowParamsFromNode(redone.findGroup(placed.node.id)!)?.cut_wall_opening).toBe(false);
    expect(windowParamsFromNode(redone.findGroup(copy.id)!)?.cut_wall_opening).toBe(false);

    const loadedEdited = updateWindowComponent(loaded, loadedOriginal.id, {
      ...windowParamsFromNode(loadedOriginal)!,
      cut_wall_opening: false,
    })!;
    expect(loadedEdited).not.toBeNull();
    expect(loaded.root.mesh.faces.size).toBe(2);
    expect(windowParamsFromNode(loadedCopy)?.cut_wall_opening).toBe(false);
    updateWindowComponent(loaded, loadedCopy.id, {
      ...windowParamsFromNode(loadedCopy)!,
      cut_wall_opening: true,
      cut_through_wall: true,
    });
    expect(loaded.root.mesh.faces.size).toBe(2);
  });

  it('restores a legacy hole cut and removes reveals when node metadata is missing', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    scene.root.mesh.faces.get(source.faceId)!.materialId = 'wall-paint';
    scene.root.mesh.faces.get(backId)!.materialId = 'wall-structure';
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    placed.node.metadata = undefined;
    expect(scene.root.mesh.faces.size).toBe(5);

    const updated = updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: false,
      cut_through_wall: false,
    })!;
    expect(updated).not.toBeNull();
    const model = scene.root.mesh;
    expect(model.faces.size).toBe(2);
    const front = [...model.faces.values()].find(
      (face) => model.faceNormal(face).dot(V(0, 1, 0)) > 0.999,
    )!;
    const back = [...model.faces.values()].find(
      (face) => model.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    )!;
    expect(model.faces.size).toBe(2);
    expect(front.loops).toHaveLength(1);
    expect(front.materialId).toBe('wall-paint');
    expect(back.loops).toHaveLength(1);
    expect(back.materialId).toBe('wall-structure');
    expect(
      [...model.faces.values()].filter((face) => Math.abs(model.faceNormal(face).y) < 1e-6),
    ).toHaveLength(0);
    const index = new ModelIndex(model);
    expect(index.faces.get(front.id)!.area).toBeCloseTo(48 * 60, 4);
    expect(index.faces.get(back.id)!.area).toBeCloseTo(80 * 80, 4);
  });

  it('removes legacy reveals even when the back wall face is already full', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    scene.root.mesh.faces.get(backId)!.materialId = 'wall-structure';
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    const back = [...scene.root.mesh.faces.values()].find(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    )!;
    expect(back.loops).toHaveLength(2);
    back.loops.splice(1, 1);
    placed.node.metadata = undefined;
    expect(scene.root.mesh.faces.size).toBe(5);

    updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: false,
      cut_through_wall: false,
    });
    const model = scene.root.mesh;
    expect(model.faces.size).toBe(2);
    const backFaces = [...model.faces.values()].filter(
      (face) => model.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    expect(backFaces).toHaveLength(1);
    expect(backFaces[0].loops).toHaveLength(1);
    expect(backFaces[0].materialId).toBe('wall-structure');
    const index = new ModelIndex(model);
    expect(index.faces.get(backFaces[0].id)!.area).toBeCloseTo(80 * 80, 4);
    expect(
      [...model.faces.values()].filter((face) => Math.abs(model.faceNormal(face).y) < 1e-6),
    ).toHaveLength(0);
  });

  it('adds a fallback back face when a legacy through cut removed the whole back face', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    addBackWallFace(scene.root.mesh, 48, 60, 6);
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    expect(scene.root.mesh.faces.size).toBe(4);
    placed.node.metadata = undefined;

    updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      cut_wall_opening: false,
      cut_through_wall: false,
    });
    const model = scene.root.mesh;
    expect(model.faces.size).toBe(2);
    const front = [...model.faces.values()].find(
      (face) => model.faceNormal(face).dot(V(0, 1, 0)) > 0.999,
    )!;
    const back = [...model.faces.values()].find(
      (face) => model.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    )!;
    const index = new ModelIndex(model);
    expect(index.faces.get(front.id)!.area).toBeCloseTo(48 * 60, 4);
    expect(index.faces.get(back.id)!.area).toBeCloseTo(48 * 60, 4);
  });

  it('re-cuts a legacy through opening when another parameter changes', () => {
    const scene = new Scene();
    const source = addWallFace(scene.root.mesh, 48, 60);
    addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    placed.node.metadata = undefined;

    const updated = updateWindowComponent(scene, placed.node.id, {
      ...placed.params,
      rows: 3,
      cut_wall_opening: true,
      cut_through_wall: true,
    })!;
    expect(updated).not.toBeNull();
    expect(scene.root.mesh.faces.size).toBe(5);
    expect(windowParamsFromNode(placed.node)?.rows).toBe(3);

    updateWindowComponent(scene, placed.node.id, {
      ...updated.params,
      cut_wall_opening: false,
      cut_through_wall: false,
    });
    expect(scene.root.mesh.faces.size).toBe(2);
    const backFaces = [...scene.root.mesh.faces.values()].filter(
      (face) => scene.root.mesh.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    expect(backFaces).toHaveLength(1);
    expect(backFaces[0].loops).toHaveLength(1);
    const index = new ModelIndex(scene.root.mesh);
    expect(index.faces.get(backFaces[0].id)!.area).toBeCloseTo(80 * 80, 4);
  });

  it('rejects non-window nodes and returns null without changes', () => {
    const scene = new Scene();
    const { faceId } = addWallFace(scene.root.mesh, 48, 60);
    const placed = insertWindowComponent(scene, scene.root, faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: false,
    })!;
    const plain = scene.addGroup(scene.root, 'Plain');
    expect(updateWindowComponent(scene, plain.id, DEFAULT_WINDOW_PARAMS)).toBeNull();
    expect(updateWindowComponent(scene, 999999, DEFAULT_WINDOW_PARAMS)).toBeNull();
    expect(scene.root.mesh.faces.has(faceId)).toBe(true);
    expect(placed.definition.metadata?.windowParams).toBeDefined();
  });
});

describe('Window tool edit mode', () => {
  function placeWindow(scene: Scene, options: Partial<WindowParams> = {}) {
    const source = addWallFace(scene.root.mesh, 48, 60);
    const backId = addBackWallFace(scene.root.mesh, 80, 80, 6, V(-16, 0, -10));
    const placed = insertWindowComponent(scene, scene.root, source.faceId, {
      ...DEFAULT_WINDOW_PARAMS,
      cut_wall_opening: false,
      cut_through_wall: false,
      ...options,
    })!;
    return { source, backId, placed };
  }

  it('opens the panel from a selected window, previews changes and cancels cleanly', () => {
    const scene = new Scene();
    const { placed, source, backId } = placeWindow(scene);
    const { app, state, history } = makeToolApp(scene);
    const raw = app as unknown as { selectedGroupId: number | null };
    raw.selectedGroupId = placed.node.id;
    const tool = new WindowTool();
    tool.activate(app);
    tool.beginFromSelection(app);

    expect(state.panelOpen).toBe(true);
    expect(state.panelEditing).toBe(true);
    expect(state.panelSize).toEqual([48, 60]);
    expect(state.panelParams).toEqual(placed.params);
    expect(state.ghost).not.toBeNull();
    expect(state.ghost!.model.faces.size).toBe(
      buildWindowModel(placed.params, 48, 60).faces.size,
    );

    tool.setParams(app, { ...tool.currentParams, rows: 4, cols: 2, include_sash: false }, true);
    expect(state.panelParams?.rows).toBe(4);
    expect(state.ghost!.model.faces.size).toBe(
      buildWindowModel({ ...placed.params, rows: 4, cols: 2, include_sash: false }, 48, 60).faces.size,
    );
    expect(scene.root.mesh.faces.has(source.faceId)).toBe(true);
    expect(scene.root.mesh.faces.get(backId)!.loops).toHaveLength(1);
    expect(placed.definition.metadata?.windowParams).toEqual(placed.params);

    tool.cancelPreview(app);
    expect(state.panelOpen).toBe(false);
    expect(state.panelEditing).toBe(false);
    expect(state.ghost).toBeNull();
    expect(state.commits).toBe(0);
    expect(history.canUndo()).toBe(false);
    expect(placed.definition.mesh.faces.size).toBe(
      buildWindowModel(placed.params, 48, 60).faces.size,
    );
  });

  it('rebuilds the selected component and cuts the wall opening in one undo step', () => {
    const scene = new Scene();
    const { placed, source, backId } = placeWindow(scene);
    const { app, state, history } = makeToolApp(scene);
    const raw = app as unknown as { selectedGroupId: number | null };
    raw.selectedGroupId = placed.node.id;
    const oldTransform = placed.node.localTransform.clone();
    const oldFaces = placed.definition.mesh.faces.size;
    const tool = new WindowTool();
    tool.activate(app);
    tool.beginFromSelection(app);
    tool.setParams(
      app,
      {
        ...tool.currentParams,
        rows: 3,
        cols: 3,
        include_sash: false,
        cut_wall_opening: true,
        cut_through_wall: true,
      },
      true,
    );
    const editedId = tool.commit(app);
    expect(editedId).toBe(placed.node.id);
    expect(state.commits).toBe(1);
    expect(state.panelOpen).toBe(false);
    expect(state.ghost).toBeNull();
    expect(app.scene.root.children).toHaveLength(1);
    const node = app.scene.findGroup(editedId!)!;
    expect(node.localTransform.equals(oldTransform)).toBe(true);
    expect(node.definition.mesh.faces.size).toBe(
      buildWindowModel(tool.currentParams, 48, 60).faces.size,
    );
    expect(node.definition.mesh.faces.size).not.toBe(oldFaces);
    expect(node.definition.metadata?.windowParams).toEqual(tool.currentParams);
    expect(node.definition.cutsOpening).toBe(true);
    expect(app.scene.root.mesh.faces.has(source.faceId)).toBe(false);
    expect(app.scene.root.mesh.faces.has(backId)).toBe(false);
    const backFaces = [...app.scene.root.mesh.faces.values()].filter(
      (face) => app.scene.root.mesh.faceNormal(face).dot(V(0, -1, 0)) > 0.999,
    );
    expect(backFaces).toHaveLength(1);
    expect(backFaces[0].loops).toHaveLength(2);
    expect(app.scene.root.mesh.faces.size).toBe(5);

    const before = history.undo(app.scene.serialize())!;
    const restored = Scene.deserialize(before);
    expect(restored.root.mesh.faces.has(source.faceId)).toBe(true);
    expect(restored.root.mesh.faces.get(backId)!.loops).toHaveLength(1);
    expect(restored.root.children).toHaveLength(1);
    const restoredNode = restored.findGroup(editedId!)!;
    expect(restoredNode.definition.mesh.faces.size).toBe(oldFaces);
    expect(windowParamsFromNode(restoredNode)).toEqual(placed.params);
    const after = history.redo(before)!;
    const redone = Scene.deserialize(after);
    expect(redone.root.mesh.faces.has(source.faceId)).toBe(false);
    expect(redone.findGroup(editedId!)!.definition.metadata?.windowParams).toEqual(
      tool.currentParams,
    );
  });

  it('starts editing by clicking a placed window and rejects locked or non-window children', () => {
    const scene = new Scene();
    const { placed } = placeWindow(scene);
    const { app, state } = makeToolApp(scene);
    const tool = new WindowTool();
    tool.activate(app);
    state.pickChild = placed.node;
    tool.onPointerDown(app);
    expect(state.panelOpen).toBe(true);
    expect(state.panelEditing).toBe(true);
    expect(state.panelParams).toEqual(placed.params);
    tool.cancelPreview(app);

    placed.node.isLocked = true;
    tool.activate(app);
    tool.onPointerDown(app);
    expect(state.panelOpen).toBe(false);
    expect(state.flashes[state.flashes.length - 1]).toContain('locked');

    placed.node.isLocked = false;
    placed.definition.metadata = {};
    state.snap = null;
    tool.activate(app);
    tool.onPointerDown(app);
    expect(state.panelOpen).toBe(false);
    expect(state.flashes[state.flashes.length - 1]).toContain('rectangular');
  });

  it('does not open edit mode for a non-window selected group', () => {
    const scene = new Scene();
    placeWindow(scene);
    const plain = scene.addGroup(scene.root, 'Plain');
    const { app, state } = makeToolApp(scene);
    const raw = app as unknown as { selectedGroupId: number | null };
    raw.selectedGroupId = plain.id;
    const tool = new WindowTool();
    tool.activate(app);
    tool.beginFromSelection(app);
    expect(state.panelOpen).toBe(false);
    expect(state.ghost).toBeNull();
  });
});
