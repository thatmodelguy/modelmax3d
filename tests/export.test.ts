import { describe, expect, it, vi } from 'vitest';
import { Box3, Matrix4, Object3D, Texture, TextureLoader, Vector3 } from 'three';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';
import {
  EXPORT_UNITS,
  buildExportScene,
  exportConversionMatrix,
  exportMtl,
  exportObj,
  exportedTextureFiles,
  type ExportMaterialSource,
  type ExportUnit,
} from '../src/core/exportModel';
import { exportFbx } from '../src/core/fbxExport';
import { addBox } from '../src/core/ops';
import { Model } from '../src/core/model';
import { ModelIndex } from '../src/core/indexing';
import { triCornerUVs } from '../src/core/meshGeometry';
import { triUVs } from '../src/view/geometry';
import { Scene, visibleNodeBounds } from '../src/core/scene';
import {
  DEFAULT_WINDOW_PARAMS,
  WINDOW_GLASS_MATERIAL_ID,
  WINDOW_MATERIALS,
  buildWindowModel,
} from '../src/core/window';

function addCube(mesh: Model, size: number): void {
  addBox(mesh, new Vector3(), new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1), size, size, size);
  mesh.prune();
}

const materialSource: ExportMaterialSource = (id) => {
  if (id === 'color-red') return { name: 'Red Paint', color: [0.8, 0.1, 0.1] };
  if (id === 'color-blue') return { name: 'Blue Paint', color: [0.1, 0.1, 0.8] };
  return { name: id ?? 'Default', color: [0.9, 0.9, 0.9] };
};

function makeExportScene() {
  const scene = new Scene();
  const wall = scene.addGroup(scene.root, 'Wall Group');
  wall.localTransform = new Matrix4().makeTranslation(72, 0, 0);
  addCube(wall.mesh, 24);
  const windowGroup = scene.addGroup(wall, 'Window');
  windowGroup.localTransform = new Matrix4().makeTranslation(0, 0, 12);
  addCube(windowGroup.mesh, 6);

  const chairDef = scene.createDefinition('Chair', true, new Model());
  addCube(chairDef.mesh, 10);
  [...chairDef.mesh.faces.values()].forEach((face, index) => {
    face.materialId = index % 2 === 0 ? 'color-red' : 'color-blue';
  });
  scene.addComponentInstance(scene.root, chairDef.defId, {
    name: 'Chair A',
    localTransform: new Matrix4().makeTranslation(200, 0, 0),
  });
  scene.addComponentInstance(scene.root, chairDef.defId, {
    name: 'Chair B',
    localTransform: new Matrix4().makeTranslation(250, 0, 0),
  });

  const post = scene.addGroup(scene.root, 'Post');
  addCube(post.mesh, 4);
  post.array_modifier = { enabled: true, count: 3, end_offset: new Vector3(12, 0, 0) };

  const hidden = scene.addGroup(scene.root, 'Hidden Group');
  hidden.visible = false;
  addCube(hidden.mesh, 8);
  return { scene, wall, windowGroup, post, hidden };
}

function parseObj(text: string) {
  const vertices: Vector3[] = [];
  const objects: Array<{ name: string; faces: number; materials: Set<string> }> = [];
  let current: { name: string; faces: number; materials: Set<string> } | null = null;
  for (const line of text.split('\n')) {
    if (line.startsWith('v ')) {
      const parts = line.split(/\s+/).slice(1).map(Number);
      vertices.push(new Vector3(parts[0], parts[1], parts[2]));
    } else if (line.startsWith('o ')) {
      current = { name: line.slice(2), faces: 0, materials: new Set() };
      objects.push(current);
    } else if (line.startsWith('usemtl ') && current) {
      current.materials.add(line.slice(7));
    } else if (line.startsWith('f ') && current) {
      current.faces++;
    }
  }
  return { vertices, objects, box: new Box3().setFromPoints(vertices) };
}

function exportBoxFromAppBox(bounds: Box3, units: ExportUnit): Box3 {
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
}

function expectedExportBox(scene: Scene, units: ExportUnit): Box3 {
  const bounds = visibleNodeBounds(scene.root);
  if (!bounds) throw new Error('Test scene has no visible geometry.');
  return exportBoxFromAppBox(bounds, units);
}

function expectBoxClose(actual: Box3, expected: Box3, digits = 4): void {
  expect(actual.min.x).toBeCloseTo(expected.min.x, digits);
  expect(actual.min.y).toBeCloseTo(expected.min.y, digits);
  expect(actual.min.z).toBeCloseTo(expected.min.z, digits);
  expect(actual.max.x).toBeCloseTo(expected.max.x, digits);
  expect(actual.max.y).toBeCloseTo(expected.max.y, digits);
  expect(actual.max.z).toBeCloseTo(expected.max.z, digits);
}

function fbxBufferFromData(data: ReturnType<typeof buildExportScene>, units: ExportUnit): ArrayBuffer {
  const bytes = exportFbx(data, units);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

function fbxArrayBuffer(scene: Scene, units: ExportUnit, includeHidden = false): ArrayBuffer {
  return fbxBufferFromData(buildExportScene(scene, { includeHidden, materialSource }), units);
}

function loadFbx(buffer: ArrayBuffer): Object3D {
  const loaded = new FBXLoader().parse(buffer, '') as Object3D;
  loaded.updateMatrixWorld(true);
  return loaded;
}

function findLoaded(root: Object3D, originalName: string): Object3D | null {
  let found: Object3D | null = null;
  root.traverse((node) => {
    const name = (node.userData.originalName as string | undefined) ?? node.name;
    if (name === originalName) found = node;
  });
  return found;
}

describe('model export', () => {
  it('exports each visible group and component as its own named OBJ object', () => {
    const { scene } = makeExportScene();
    const data = buildExportScene(scene, { materialSource });
    expect(data.roots.map((root) => root.name)).toEqual([
      'Wall Group',
      'Chair A',
      'Chair B',
      'Post 1',
      'Post 2',
      'Post 3',
    ]);
    expect(data.roots[0].children.map((child) => child.name)).toEqual(['Window']);

    const obj = exportObj(data, { units: 'in' });
    const parsed = parseObj(obj);
    expect(parsed.objects.map((object) => object.name)).toEqual([
      'Wall Group',
      'Wall Group/Window',
      'Chair A',
      'Chair B',
      'Post 1',
      'Post 2',
      'Post 3',
    ]);
    for (const object of parsed.objects) {
      expect(object.faces).toBeGreaterThan(0);
    }
    const chairA = parsed.objects.find((object) => object.name === 'Chair A')!;
    expect([...chairA.materials].sort()).toEqual(['Blue Paint', 'Red Paint']);
    const wall = parsed.objects.find((object) => object.name === 'Wall Group')!;
    expect([...wall.materials]).toEqual(['Default']);
    expect(obj).not.toContain('Hidden Group');
    expect(obj).toContain('g Wall Group/Window');
    expect(obj).toContain('usemtl Red Paint');
  });

  it('includes hidden groups only when asked', () => {
    const { scene } = makeExportScene();
    const hiddenData = buildExportScene(scene, { materialSource, includeHidden: true });
    expect(hiddenData.roots.some((root) => root.name === 'Hidden Group')).toBe(true);
    const visibleData = buildExportScene(scene, { materialSource });
    expect(visibleData.roots.some((root) => root.name === 'Hidden Group')).toBe(false);
    expect(exportObj(hiddenData)).toContain('o Hidden Group');
    expect(exportObj(visibleData)).not.toContain('Hidden Group');
  });

  it('keeps exact scale in OBJ for inches, centimeters and meters', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Box');
    group.localTransform = new Matrix4()
      .makeTranslation(12, -7, 30)
      .multiply(new Matrix4().makeRotationY(0.6))
      .multiply(new Matrix4().makeRotationZ(0.35))
      .multiply(new Matrix4().makeScale(2, 3, 0.5));
    addCube(group.mesh, 8);

    const inchBox = parseObj(exportObj(buildExportScene(scene), { units: 'in' })).box;
    for (const units of ['in', 'cm', 'm'] as ExportUnit[]) {
      const parsed = parseObj(exportObj(buildExportScene(scene), { units }));
      expectBoxClose(parsed.box, expectedExportBox(scene, units));
      expect(parsed.box.getSize(new Vector3())).toBeInstanceOf(Vector3);
    }
    const cmBox = parseObj(exportObj(buildExportScene(scene), { units: 'cm' })).box;
    const mBox = parseObj(exportObj(buildExportScene(scene), { units: 'm' })).box;
    expect(cmBox.getSize(new Vector3()).x).toBeCloseTo(inchBox.getSize(new Vector3()).x * 2.54, 4);
    expect(mBox.getSize(new Vector3()).x).toBeCloseTo(inchBox.getSize(new Vector3()).x * 0.0254, 5);
  });


  it('exports only selected groups and keeps their world transform', () => {
    const scene = new Scene();
    const parent = scene.addGroup(scene.root, 'Parent');
    parent.localTransform = new Matrix4()
      .makeTranslation(100, 20, -30)
      .multiply(new Matrix4().makeRotationZ(0.4))
      .multiply(new Matrix4().makeScale(2, 2, 2));
    addCube(parent.mesh, 6);
    const part = scene.addGroup(parent, 'Part');
    part.localTransform = new Matrix4().makeTranslation(12, 0, 0).multiply(new Matrix4().makeRotationY(0.3));
    addCube(part.mesh, 4);
    const other = scene.addGroup(scene.root, 'Other');
    addCube(other.mesh, 8);

    const data = buildExportScene(scene, { materialSource, selection: { groupIds: [part.id] } });
    expect(data.roots.map((root) => root.name)).toEqual(['Part']);
    expect(data.roots[0].children).toHaveLength(0);
    const appBox = part.localBounds()!.clone().applyMatrix4(part.worldTransform());
    const expectedIn = exportBoxFromAppBox(appBox, 'in');
    const expectedCm = exportBoxFromAppBox(appBox, 'cm');

    const parsed = parseObj(exportObj(data, { units: 'in' }));
    expect(parsed.objects.map((object) => object.name)).toEqual(['Part']);
    expectBoxClose(parsed.box, expectedIn);
    expect(exportObj(data)).not.toContain('Parent');
    expect(exportObj(data)).not.toContain('Other');

    const loaded = loadFbx(fbxBufferFromData(data, 'cm'));
    expect(loaded.userData.unitScaleFactor).toBeCloseTo(EXPORT_UNITS.cm.fbxUnitScaleFactor, 5);
    expect(findLoaded(loaded, 'Parent')).toBeNull();
    expect(findLoaded(loaded, 'Other')).toBeNull();
    const partNode = findLoaded(loaded, 'Part');
    expect(partNode).not.toBeNull();
    expectBoxClose(new Box3().setFromObject(loaded), expectedCm);

    const multi = buildExportScene(scene, { materialSource, selection: { groupIds: [other.id, part.id] } });
    expect(multi.roots.map((root) => root.name)).toEqual(['Other', 'Part']);
  });

  it('exports only the selected faces of the active group', () => {
    const scene = new Scene();
    const box = scene.addGroup(scene.root, 'Box');
    box.localTransform = new Matrix4().makeTranslation(30, 5, 0);
    addCube(box.mesh, 10);
    const other = scene.addGroup(scene.root, 'Other');
    addCube(other.mesh, 5);
    const faceIds = [[...box.mesh.faces.keys()][0]];
    const data = buildExportScene(scene, {
      materialSource,
      selection: { faceNodeId: box.id, faceIds },
    });
    expect(data.roots).toHaveLength(1);
    expect(data.roots[0].name).toBe('Box');
    expect(data.roots[0].children).toHaveLength(0);
    const allData = buildExportScene(scene, { materialSource, selection: { groupIds: [box.id] } });
    const selectedTris = data.roots[0].mesh!.materialIndices.length;
    expect(selectedTris).toBeGreaterThan(0);
    expect(selectedTris).toBeLessThan(allData.roots[0].mesh!.materialIndices.length);

    const parsed = parseObj(exportObj(data));
    expect(parsed.objects.map((object) => object.name)).toEqual(['Box']);
    expect(parsed.objects[0].faces).toBe(selectedTris);
    expect(exportObj(data)).not.toContain('Other');

    const face = box.mesh.faces.get(faceIds[0])!;
    const appBox = new Box3();
    for (const loop of face.loops) {
      for (const id of loop) {
        appBox.expandByPoint(box.mesh.position(id).applyMatrix4(box.worldTransform()));
      }
    }
    const loaded = loadFbx(fbxBufferFromData(data, 'in'));
    expect(findLoaded(loaded, 'Other')).toBeNull();
    const partNode = findLoaded(loaded, 'Box');
    expect(partNode).not.toBeNull();
    expectBoxClose(new Box3().setFromObject(loaded), exportBoxFromAppBox(appBox, 'in'));
  });

  it('skips selection-only exports under hidden ancestors unless hidden groups are included', () => {
    const scene = new Scene();
    const hiddenParent = scene.addGroup(scene.root, 'Hidden Parent');
    hiddenParent.visible = false;
    hiddenParent.localTransform = new Matrix4().makeTranslation(20, 0, 0);
    const child = scene.addGroup(hiddenParent, 'Child');
    child.localTransform = new Matrix4().makeTranslation(3, 0, 0);
    addCube(child.mesh, 4);
    const visibleParent = scene.addGroup(scene.root, 'Visible Parent');
    addCube(visibleParent.mesh, 2);
    const hiddenChild = scene.addGroup(visibleParent, 'Hidden Child');
    hiddenChild.visible = false;
    addCube(hiddenChild.mesh, 2);

    const childFaceIds = [[...child.mesh.faces.keys()][0]];
    expect(
      buildExportScene(scene, { materialSource, selection: { groupIds: [child.id] } }).roots,
    ).toEqual([]);
    expect(
      buildExportScene(scene, {
        materialSource,
        selection: { faceNodeId: child.id, faceIds: childFaceIds },
      }).roots,
    ).toEqual([]);
    expect(
      buildExportScene(scene, {
        materialSource,
        selection: { faceNodeId: hiddenChild.id, faceIds: [[...hiddenChild.mesh.faces.keys()][0]] },
      }).roots,
    ).toEqual([]);

    const withHidden = buildExportScene(scene, {
      materialSource,
      includeHidden: true,
      selection: { groupIds: [child.id] },
    });
    expect(withHidden.roots.map((root) => root.name)).toEqual(['Child']);
    const expectedBox = exportBoxFromAppBox(
      child.localBounds()!.clone().applyMatrix4(child.worldTransform()),
      'in',
    );
    expectBoxClose(parseObj(exportObj(withHidden)).box, expectedBox);
    expect(exportObj(withHidden)).not.toContain('Hidden Parent');

    const full = buildExportScene(scene, { materialSource });
    expect(full.roots.map((root) => root.name)).toEqual(['Visible Parent']);
    expect(exportObj(full)).not.toContain('Hidden Child');
    expect(exportObj(full)).not.toContain('Hidden Parent');
  });

  it('repeats selected groups and faces for array copies on the node and its ancestors', () => {
    const scene = new Scene();
    const parent = scene.addGroup(scene.root, 'Array Parent');
    parent.localTransform = new Matrix4().makeTranslation(100, 0, 0);
    addCube(parent.mesh, 2);
    parent.array_modifier = { enabled: true, count: 3, end_offset: new Vector3(12, 0, 0) };
    const child = scene.addGroup(parent, 'Child');
    child.localTransform = new Matrix4().makeTranslation(2, 0, 0);
    addCube(child.mesh, 2);
    child.array_modifier = { enabled: true, count: 2, end_offset: new Vector3(0, 4, 0) };

    const groupData = buildExportScene(scene, {
      materialSource,
      selection: { groupIds: [child.id] },
    });
    expect(groupData.roots.map((root) => root.name)).toEqual([
      'Child 1',
      'Child 2',
      'Child 3',
      'Child 4',
      'Child 5',
      'Child 6',
    ]);
    const positions = groupData.roots.map((root) =>
      new Vector3().setFromMatrixPosition(root.localTransform),
    );
    expect(positions.map((point) => point.x)).toEqual([102, 102, 108, 108, 114, 114]);
    expect(positions.map((point) => point.y)).toEqual([0, 4, 0, 4, 0, 4]);
    const expectedBox = exportBoxFromAppBox(
      new Box3(new Vector3(102, 0, 0), new Vector3(116, 6, 2)),
      'in',
    );
    const groupObj = parseObj(exportObj(groupData, { units: 'in' }));
    expect(groupObj.objects).toHaveLength(6);
    expectBoxClose(groupObj.box, expectedBox);
    const loaded = loadFbx(fbxBufferFromData(groupData, 'in'));
    for (let i = 1; i <= 6; i++) expect(findLoaded(loaded, `Child ${i}`)).not.toBeNull();
    expectBoxClose(new Box3().setFromObject(loaded), expectedBox);

    const parentFaceData = buildExportScene(scene, {
      materialSource,
      selection: { faceNodeId: parent.id, faceIds: [[...parent.mesh.faces.keys()][0]] },
    });
    expect(parentFaceData.roots.map((root) => root.name)).toEqual([
      'Array Parent 1',
      'Array Parent 2',
      'Array Parent 3',
    ]);
    expect(
      parentFaceData.roots.map((root) =>
        Math.round(new Vector3().setFromMatrixPosition(root.localTransform).x),
      ),
    ).toEqual([100, 106, 112]);

    const childFaceData = buildExportScene(scene, {
      materialSource,
      selection: { faceNodeId: child.id, faceIds: [[...child.mesh.faces.keys()][0]] },
    });
    expect(childFaceData.roots.map((root) => root.name)).toEqual([
      'Child 1',
      'Child 2',
      'Child 3',
      'Child 4',
      'Child 5',
      'Child 6',
    ]);
    const faceObj = parseObj(exportObj(childFaceData));
    expect(faceObj.objects).toHaveLength(6);
    for (const object of faceObj.objects) {
      expect(object.faces).toBeGreaterThan(0);
      expect(object.faces).toBeLessThan(12);
    }
  });

  it('writes a binary FBX 7.4 file that keeps node hierarchy, materials and transforms', () => {
    const { scene } = makeExportScene();
    const buffer = fbxArrayBuffer(scene, 'in');
    const header = new TextDecoder().decode(new Uint8Array(buffer, 0, 23));
    expect(header).toBe('Kaydara FBX Binary  \u0000\u001a\u0000');
    expect(new DataView(buffer).getUint32(23, true)).toBe(7400);

    const loaded = loadFbx(buffer);
    expect(loaded.userData.unitScaleFactor).toBeCloseTo(EXPORT_UNITS.in.fbxUnitScaleFactor, 5);
    const wall = findLoaded(loaded, 'Wall Group');
    const windowNode = findLoaded(loaded, 'Window');
    const chairA = findLoaded(loaded, 'Chair A');
    const chairB = findLoaded(loaded, 'Chair B');
    const post1 = findLoaded(loaded, 'Post 1');
    const post2 = findLoaded(loaded, 'Post 2');
    const post3 = findLoaded(loaded, 'Post 3');
    expect(wall).not.toBeNull();
    expect(windowNode).not.toBeNull();
    expect(chairA).not.toBeNull();
    expect(chairB).not.toBeNull();
    expect(post1).not.toBeNull();
    expect(post2).not.toBeNull();
    expect(post3).not.toBeNull();
    expect(findLoaded(loaded, 'Hidden Group')).toBeNull();
    expect(windowNode!.parent).toBe(wall);
    expect((wall as unknown as { isMesh: boolean }).isMesh).toBe(true);
    expect((windowNode as unknown as { isMesh: boolean }).isMesh).toBe(true);
    expect((post1 as unknown as { isMesh: boolean }).isMesh).toBe(true);
    expect((chairA as unknown as { isMesh: boolean }).isMesh).toBe(true);

    const chairMaterials = (chairA as unknown as { material: unknown }).material;
    expect(Array.isArray(chairMaterials)).toBe(true);
    const names = (chairMaterials as Array<{ name: string }>).map((material) => material.name).sort();
    expect(names).toEqual(['Blue Paint', 'Red Paint']);
    expect(new Box3().setFromObject(loaded)).toBeInstanceOf(Box3);
    expectBoxClose(new Box3().setFromObject(loaded), expectedExportBox(scene, 'in'));
  });

  it('keeps exact scale in FBX for all units and includes hidden groups on request', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Box');
    group.localTransform = new Matrix4()
      .makeTranslation(12, -7, 30)
      .multiply(new Matrix4().makeRotationY(0.6))
      .multiply(new Matrix4().makeRotationZ(0.35))
      .multiply(new Matrix4().makeScale(2, 3, 0.5));
    addCube(group.mesh, 8);

    for (const units of ['in', 'cm', 'm'] as ExportUnit[]) {
      const loaded = loadFbx(fbxArrayBuffer(scene, units));
      expect(loaded.userData.unitScaleFactor).toBeCloseTo(EXPORT_UNITS[units].fbxUnitScaleFactor, 5);
      expectBoxClose(new Box3().setFromObject(loaded), expectedExportBox(scene, units));
    }

    const { scene: fixture } = makeExportScene();
    expect(findLoaded(loadFbx(fbxArrayBuffer(fixture, 'in')), 'Hidden Group')).toBeNull();
    expect(findLoaded(loadFbx(fbxArrayBuffer(fixture, 'cm', true)), 'Hidden Group')).not.toBeNull();
  });

  it('handles array copies and nested groups in FBX node names and hierarchy', () => {
    const { scene } = makeExportScene();
    const loaded = loadFbx(fbxArrayBuffer(scene, 'in'));
    const postNames = ['Post 1', 'Post 2', 'Post 3'].map((name) => findLoaded(loaded, name));
    expect(postNames.every((node) => node !== null)).toBe(true);
    expect(new Set(postNames.map((node) => node!.id)).size).toBe(3);
  });
});

const TEXTURE_PNG = new Uint8Array([
  137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0,
  0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99,
  248, 255, 255, 255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69,
  78, 68, 174, 66, 96, 130,
]);

const texturedMaterialSource: ExportMaterialSource = (id) => {
  if (id === 'tex-brick') {
    return {
      name: 'Brick',
      color: [1, 1, 1],
      opacity: 0.4,
      texture: {
        filename: 'Brick Photo.PNG',
        bytes: TEXTURE_PNG,
        mimeType: 'image/png',
        tileWidth: 10,
        tileHeight: 20,
      },
    };
  }
  return { name: id ?? 'Default', color: [0.9, 0.9, 0.9] };
};

function makeTexturedScene(materialId = 'tex-brick'): Scene {
  const scene = new Scene();
  const panel = scene.addGroup(scene.root, 'Panel');
  panel.localTransform = new Matrix4().makeTranslation(10, 0, 0);
  const mesh = panel.mesh;
  const a = mesh.addVertex({ x: 0, y: 0, z: 0 });
  const b = mesh.addVertex({ x: 10, y: 0, z: 0 });
  const c = mesh.addVertex({ x: 10, y: 20, z: 0 });
  const d = mesh.addVertex({ x: 0, y: 20, z: 0 });
  mesh.addFace([[a, b, c, d]], false, 1, materialId, null, true);
  return scene;
}

const pbrMaterialSource: ExportMaterialSource = (id) => {
  if (id === 'tex-pbr') {
    const map = (filename: string) => ({
      filename,
      bytes: TEXTURE_PNG,
      mimeType: 'image/png',
      tileWidth: 10,
      tileHeight: 20,
    });
    return {
      name: 'PBR Brick',
      color: [1, 1, 1],
      maps: {
        baseColor: map('Brick_Base.png'),
        normal: map('Brick_Normal.png'),
        roughness: map('Brick_Roughness.png'),
        metalness: map('Brick_Metalness.png'),
        ao: map('Brick_AO.png'),
        height: map('Brick_Height.png'),
      },
    };
  }
  return { name: id ?? 'Default', color: [0.9, 0.9, 0.9] };
};

describe('texture export', () => {
  it('writes OBJ UVs, MTL material maps and texture bytes for textured faces', async () => {
    const data = buildExportScene(makeTexturedScene(), { materialSource: texturedMaterialSource });
    const obj = exportObj(data, { units: 'in', mtlFileName: 'Panel.mtl' });
    expect(obj).toContain('mtllib Panel.mtl');
    expect(obj).toContain('usemtl Brick');
    const vtLines = obj.split('\n').filter((line) => line.startsWith('vt '));
    expect(vtLines.length).toBe(6);
    const uvs = vtLines.map((line) => line.split(/\s+/).slice(1).map(Number));
    for (const [u, v] of [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ]) {
      expect(uvs.some(([x, y]) => Math.abs(x - u) < 1e-6 && Math.abs(y - v) < 1e-6)).toBe(true);
    }
    const faces = obj.split('\n').filter((line) => line.startsWith('f '));
    expect(faces.length).toBe(2);
    for (const face of faces) {
      for (const ref of face.slice(2).split(' ')) {
        expect(ref).toMatch(/^\d+\/\d+\/\d+$/);
      }
    }

    const mtl = exportMtl(data);
    expect(mtl).toContain('newmtl Brick');
    expect(mtl).toContain('map_Kd Brick_color.png');
    expect(mtl).toContain('d 0.4');
    const files = exportedTextureFiles(data);
    expect(files.map((file) => file.filename)).toEqual(['Brick_color.png']);
    expect([...new Uint8Array(await new Blob([files[0].bytes as BlobPart]).arrayBuffer())]).toEqual([
      ...TEXTURE_PNG,
    ]);
  });

  it('keeps per-face UVs in full and filtered textured exports', () => {
    const scene = new Scene();
    const panel = scene.addGroup(scene.root, 'Panel');
    const mesh = panel.mesh;
    const quad = (x: number) => [
      mesh.addVertex({ x, y: 0, z: 0 }),
      mesh.addVertex({ x: x + 10, y: 0, z: 0 }),
      mesh.addVertex({ x: x + 10, y: 20, z: 0 }),
      mesh.addVertex({ x, y: 20, z: 0 }),
    ];
    const first = mesh.addFace([quad(0)], false, 1, 'tex-brick', null, true);
    const second = mesh.addFace([quad(20)], false, 1, 'tex-brick', [2, 0, 0.001, 0, 3, 0, 4, 6, 1]);
    const index = new ModelIndex(mesh);
    const expected = (faceId: number): number[] =>
      index.tris
        .filter((tri) => tri.faceId === faceId)
        .flatMap((tri) => triCornerUVs(index, tri, 10, 20));
    const expectUvs = (actual: ArrayLike<number>, wanted: readonly number[]) => {
      expect(actual).toHaveLength(wanted.length);
      for (let i = 0; i < wanted.length; i++) expect(actual[i]).toBeCloseTo(wanted[i], 6);
    };

    const full = buildExportScene(scene, { materialSource: texturedMaterialSource });
    const fullMesh = full.roots.find((root) => root.name === 'Panel')!.mesh!;
    expectUvs(fullMesh.uvs.slice(0, 12), [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1]);
    expectUvs(fullMesh.uvs, [...expected(first), ...expected(second)]);

    const filtered = buildExportScene(scene, {
      materialSource: texturedMaterialSource,
      selection: { faceNodeId: panel.id, faceIds: [second] },
    });
    const filteredMesh = filtered.roots.find((root) => root.name === 'Panel')!.mesh!;
    expectUvs(filteredMesh.uvs, expected(second));
    expectUvs(triUVs(index, new Set([second]), 10, 20), expected(second));
  });

  it('exports all material maps in MTL, OBJ and FBX', async () => {
    const data = buildExportScene(makeTexturedScene('tex-pbr'), { materialSource: pbrMaterialSource });
    const mtl = exportMtl(data);
    expect(mtl).toContain('map_Kd PBR_Brick_color.png');
    expect(mtl).toContain('norm PBR_Brick_normal.png');
    expect(mtl).toContain('map_Pr PBR_Brick_roughness.png');
    expect(mtl).toContain('map_Pm PBR_Brick_metallic.png');
    expect(mtl).toContain('map_Ka PBR_Brick_ambient_occlusion.png');
    expect(mtl).toContain('disp PBR_Brick_height.png');
    const files = exportedTextureFiles(data);
    expect(files.map((file) => file.filename)).toEqual([
      'PBR_Brick_color.png',
      'PBR_Brick_normal.png',
      'PBR_Brick_roughness.png',
      'PBR_Brick_metallic.png',
      'PBR_Brick_ambient_occlusion.png',
      'PBR_Brick_height.png',
    ]);

    const bytes = exportFbx(data, 'in');
    const text = new TextDecoder('latin1').decode(bytes);
    for (const file of files) expect(text).toContain(file.filename);
    for (const connection of [
      'DiffuseColor',
      'NormalMap',
      'ShininessExponent',
      'ReflectionFactor',
      'Maya|TEX_ao_map',
      'DisplacementColor',
    ]) {
      expect(text).toContain(connection);
    }
    let pngSignatures = 0;
    for (let i = 0; i + 3 < bytes.length; i++) {
      if (bytes[i] === 137 && bytes[i + 1] === 80 && bytes[i + 2] === 78 && bytes[i + 3] === 71) {
        pngSignatures++;
      }
    }
    expect(pngSignatures).toBeGreaterThanOrEqual(files.length);

    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockImplementation(() => new Texture());
    const createSpy = vi
      .spyOn(URL, 'createObjectURL')
      .mockImplementation(() => 'blob:fbx-pbr-texture');
    try {
      const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      const loaded = loadFbx(buffer);
      const panel = findLoaded(loaded, 'Panel') as unknown as {
        material: {
          map: Texture | null;
          normalMap: Texture | null;
          aoMap: Texture | null;
          displacementMap: Texture | null;
        };
      };
      expect(panel.material.map?.name).toBe('PBR Brick_color');
      expect(panel.material.normalMap?.name).toBe('PBR Brick_normal');
      expect(panel.material.aoMap?.name).toBe('PBR Brick_ambient_occlusion');
      expect(panel.material.displacementMap?.name).toBe('PBR Brick_height');
    } finally {
      loadSpy.mockRestore();
      createSpy.mockRestore();
    }
  });

  it('keeps embedded textures, opacity and UVs when FBXLoader reads the export', async () => {
    const data = buildExportScene(makeTexturedScene(), { materialSource: texturedMaterialSource });
    const bytes = exportFbx(data, 'in');
    const hasPng = new Uint8Array(bytes).some(
      (_, i) =>
        bytes[i] === 137 &&
        bytes[i + 1] === 80 &&
        bytes[i + 2] === 78 &&
        bytes[i + 3] === 71,
    );
    expect(hasPng).toBe(true);

    const loadedUrls: string[] = [];
    const createdBlobs: Blob[] = [];
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockImplementation((url) => {
      loadedUrls.push(String(url));
      return new Texture();
    });
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
      createdBlobs.push(blob as Blob);
      return 'blob:fbx-texture';
    });
    try {
      const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      const loaded = loadFbx(buffer);
      const panel = findLoaded(loaded, 'Panel');
      expect(panel).not.toBeNull();
      const mesh = panel as unknown as {
        geometry: {
          getAttribute(name: string): {
            count: number;
            itemSize: number;
            getX(index: number): number;
            getY(index: number): number;
          };
        };
        material: {
          name: string;
          opacity: number;
          transparent: boolean;
          map: { name: string } | null;
        };
      };
      const uv = mesh.geometry.getAttribute('uv');
      expect(uv.count).toBe(6);
      expect(uv.itemSize).toBe(2);
      const pairs = Array.from({ length: uv.count }, (_, i) => [uv.getX(i), uv.getY(i)]);
      for (const [u, v] of [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ]) {
        expect(pairs.some(([x, y]) => Math.abs(x - u) < 1e-6 && Math.abs(y - v) < 1e-6)).toBe(true);
      }
      expect(mesh.material.name).toBe('Brick');
      expect(mesh.material.opacity).toBeCloseTo(0.4, 5);
      expect(mesh.material.transparent).toBe(true);
      expect(mesh.material.map?.name).toBe('Brick_color');
      expect(loadedUrls).toEqual(['blob:fbx-texture']);
      expect(createdBlobs).toHaveLength(1);
      expect(createdBlobs[0].type).toBe('image/png');
      expect([...new Uint8Array(await createdBlobs[0].arrayBuffer())]).toEqual([...TEXTURE_PNG]);
    } finally {
      loadSpy.mockRestore();
      createSpy.mockRestore();
    }
  });
});

describe('texture export names', () => {
  it('keeps dots in texture names and uses the chosen format extension', () => {
    const makeSource = (mimeType: string): ExportMaterialSource => (id) => {
      if (id !== 'tex-dot') return { name: id ?? 'Default', color: [0.9, 0.9, 0.9] };
      const map = (filename: string) => ({
        filename,
        bytes: TEXTURE_PNG,
        mimeType,
        tileWidth: 10,
        tileHeight: 20,
      });
      return {
        name: 'Brick 1.2',
        color: [1, 1, 1],
        maps: {
          baseColor: map('Brick 1.2'),
          normal: map('Brick 1.2'),
        },
      };
    };
    const png = buildExportScene(makeTexturedScene('tex-dot'), {
      materialSource: makeSource('image/png'),
    });
    expect(exportedTextureFiles(png).map((file) => file.filename)).toEqual([
      'Brick_1.2_color.png',
      'Brick_1.2_normal.png',
    ]);
    const dds = buildExportScene(makeTexturedScene('tex-dot'), {
      materialSource: makeSource('image/vnd-ms.dds'),
    });
    expect(exportedTextureFiles(dds).map((file) => file.filename)).toEqual([
      'Brick_1.2_color.dds',
      'Brick_1.2_normal.dds',
    ]);
  });
});

describe('window glass export', () => {
  it('exports each flat glass pane with one opacity value', () => {
    const scene = new Scene();
    const windowNode = scene.addGroup(scene.root, 'Window');
    windowNode.definition.mesh = buildWindowModel(DEFAULT_WINDOW_PARAMS, 48, 60);
    const glassMaterial = WINDOW_MATERIALS.find((m) => m.id === WINDOW_GLASS_MATERIAL_ID)!;
    const data = buildExportScene(scene, {
      materialSource: (id) =>
        id === WINDOW_GLASS_MATERIAL_ID
          ? { name: glassMaterial.name, color: [0.6, 0.75, 1], opacity: glassMaterial.opacity }
          : { name: 'Window Frame', color: [0.3, 0.3, 0.3] },
    });
    const glassFaces = [...windowNode.mesh.faces.values()].filter(
      (face) => face.materialId === WINDOW_GLASS_MATERIAL_ID,
    );
    expect(glassFaces).toHaveLength(4);
    for (const face of glassFaces) {
      expect(face.loops).toHaveLength(1);
      expect(face.loops[0]).toHaveLength(4);
      expect(windowNode.mesh.faceNormal(face).z).toBeCloseTo(1, 5);
    }
    expect(data.materials.find((m) => m.name === 'Window Glass')?.opacity).toBeCloseTo(0.35);
    const mtl = exportMtl(data);
    expect(mtl).toContain('newmtl Window Glass');
    expect(mtl).toContain('d 0.35');
  });
});
