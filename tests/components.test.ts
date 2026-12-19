import { describe, expect, it } from 'vitest';
import { Matrix4, Vector3 } from 'three';
import { ModelIndex } from '../src/core/indexing';
import { Model, to2D } from '../src/core/model';
import { addBox, addRectFace } from '../src/core/ops';
import { pushPull } from '../src/core/pushpull';
import { Scene, faceMaterial, type GroupNode } from '../src/core/scene';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function addCube(node: GroupNode, size = 10, corner = V(0, 0, 0)): void {
  addBox(node.mesh, corner, V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), size, size, size);
  node.mesh.prune();
}

function makeSceneWithComponent(size = 10) {
  const scene = new Scene();
  const faces = makeBoxFaces(scene.root.mesh, size);
  const node = scene.makeComponent(scene.root, {
    faces,
    looseEdges: [],
    childIds: [],
  }, { name: 'Box' })!;
  return { scene, node };
}

function makeBoxFaces(model: Model, size = 10): number[] {
  addBox(model, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), size, size, size);
  model.prune();
  return [...model.faces.keys()];
}

function faceIdByNormal(model: Model, normal: Vector3): number {
  for (const face of model.faces.values()) {
    if (model.faceNormal(face).distanceTo(normal) < 1e-4) return face.id;
  }
  throw new Error('face not found');
}

function maxWorldZ(node: GroupNode): number {
  const world = node.worldTransform();
  let max = -Infinity;
  for (const v of node.mesh.vertices.values()) {
    max = Math.max(max, V(v.x, v.y, v.z).applyMatrix4(world).z);
  }
  return max;
}

describe('Components: definitions and instancing', () => {
  it('separates definition geometry from instance placement and supports custom origin and axes', () => {
    const scene = new Scene();
    const rootFaces = makeBoxFaces(scene.root.mesh, 24);
    const node = scene.makeComponent(scene.root, {
      faces: rootFaces,
      looseEdges: [],
      childIds: [],
    }, {
      name: 'Custom Box',
      origin: V(24, 0, 0),
      axes: { x: V(0, 1, 0), y: V(-1, 0, 0), z: V(0, 0, 1) },
      glueMode: 'horizontal',
      cutsOpening: true,
    })!;

    expect(node.defId).toBeTruthy();
    expect(node.name).toBe('Custom Box');
    expect(scene.root.mesh.faces.size).toBe(0);
    const def = scene.definitions.get(node.defId)!;
    expect(def.isComponent).toBe(true);
    expect(def.glueMode).toBe('horizontal');
    expect(def.cutsOpening).toBe(true);
    expect(def.children).toHaveLength(0);

    const inv = node.localTransform.clone().invert();
    for (const v of def.mesh.vertices.values()) {
      const p = V(v.x, v.y, v.z);
      // Local coordinates are relative to the custom origin and axes.
      expect(p.x).toBeGreaterThanOrEqual(-1e-9);
      expect(p.x).toBeLessThanOrEqual(24 + 1e-9);
      expect(p.y).toBeGreaterThanOrEqual(-1e-9);
      expect(p.y).toBeLessThanOrEqual(24 + 1e-9);
    }
    const first = [...def.mesh.vertices.values()][0];
    const world = V(first.x, first.y, first.z).applyMatrix4(node.localTransform);
    const fromLocal = world.clone().applyMatrix4(inv);
    expect(fromLocal.x).toBeCloseTo(first.x);
    expect(fromLocal.y).toBeCloseTo(first.y);
    expect(fromLocal.z).toBeCloseTo(first.z);
    expect(node.localTransform.elements[12]).toBeCloseTo(24);
    expect(node.localTransform.elements[13]).toBeCloseTo(0);
  });

  it('shares one live mesh across linked instances with independent transforms', () => {
    const { scene, node: first } = makeSceneWithComponent(10);
    const i2 = scene.addComponentInstance(scene.root, first.defId, {
      localTransform: new Matrix4().makeTranslation(50, 0, 0).multiply(new Matrix4().makeScale(2, 2, 2)),
    })!;
    const angle = Math.PI / 4;
    const i3 = scene.addComponentInstance(scene.root, first.defId, {
      localTransform: new Matrix4()
        .makeTranslation(100, 0, 0)
        .multiply(new Matrix4().makeRotationZ(angle)),
    })!;
    expect(first.defId).toBe(i2.defId);
    expect(first.defId).toBe(i3.defId);
    expect(first.mesh).toBe(i2.mesh);
    expect(first.mesh).toBe(i3.mesh);

    // Double-clicking into instance 1 edits the shared definition.
    expect(scene.enterGroup(first.id)).toBe(true);
    expect(scene.activeGroup).toBe(first);
    const top = faceIdByNormal(scene.activeGroup.mesh, V(0, 0, 1));
    expect(pushPull(scene.activeGroup.mesh, top, 5)).toBe(true);

    for (const node of [first, i2, i3]) {
      expect(node.mesh).toBe(first.definition.mesh);
      const zs = [...node.mesh.vertices.values()].map((v) => v.z);
      expect(Math.min(...zs)).toBeCloseTo(0);
      expect(Math.max(...zs)).toBeCloseTo(15);
    }
    // Instance 2 is scaled 2x on the outside; instance 1 stays at 1x.
    expect(maxWorldZ(first)).toBeCloseTo(15);
    expect(maxWorldZ(i2)).toBeCloseTo(30);
    expect(maxWorldZ(i3)).toBeCloseTo(15);
    const i2BoxMax = Math.max(
      ...[...i2.mesh.vertices.values()].map((v) => V(v.x, v.y, v.z).applyMatrix4(i2.worldTransform()).x),
    );
    expect(i2BoxMax).toBeCloseTo(50 + 20);
  });

  it('keeps copied groups independent while copied components stay linked', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Group');
    addCube(group, 10);
    const groupCopy = scene.duplicateNode(group.id)!;
    expect(groupCopy.defId).not.toBe(group.defId);
    expect(scene.definitions.get(groupCopy.defId)!.isComponent).toBe(false);
    pushPull(groupCopy.mesh, faceIdByNormal(groupCopy.mesh, V(0, 0, 1)), 5);
    expect([...group.mesh.vertices.values()].every((v) => v.z <= 10 + 1e-9)).toBe(true);
    expect([...groupCopy.mesh.vertices.values()].some((v) => v.z > 14)).toBe(true);

    const second = new Scene();
    const compFaces = makeBoxFaces(second.root.mesh, 10);
    const comp = second.makeComponent(second.root, {
      faces: compFaces,
      looseEdges: [],
      childIds: [],
    }, { name: 'Comp' })!;
    const compCopy = second.duplicateNode(comp.id)!;
    expect(compCopy.defId).toBe(comp.defId);
    compCopy.mesh.faces.get(faceIdByNormal(compCopy.mesh, V(0, 0, 1)))!.materialId = 'paint';
    expect(comp.mesh.faces.get(faceIdByNormal(comp.mesh, V(0, 0, 1)))!.materialId).toBe('paint');
  });

  it('keeps array modifiers on linked component copies', () => {
    const { scene, node } = makeSceneWithComponent(10);
    node.array_modifier = { enabled: true, count: 3, end_offset: V(20, 0, 0) };
    const copy = scene.duplicateNode(node.id)!;
    expect(copy.defId).toBe(node.defId);
    expect(copy.array_modifier).toBeDefined();
    expect(copy.array_modifier!.count).toBe(3);
    expect(copy.array_modifier!.end_offset.x).toBeCloseTo(20, 6);
    copy.array_modifier!.count = 5;
    expect(node.array_modifier!.count).toBe(3);
  });

  it('converts a group in place into a reusable component definition', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Group');
    addCube(group, 12);
    const beforeId = group.defId;
    const def = scene.convertGroupToComponent(group.id)!;
    expect(def).not.toBeNull();
    expect(def.defId).toBe(beforeId);
    expect(def.isComponent).toBe(true);
    expect(scene.getDefinition(beforeId)).toBe(def);
    const copy = scene.addComponentInstance(scene.root, beforeId)!;
    expect(copy).not.toBeNull();
    expect(copy.mesh).toBe(def.mesh);
    expect(scene.makeUnique([group.id])).not.toBeNull();
  });

  it('groups selected instances of Make Unique while leaving unselected instances on the old definition', () => {
    const { scene, node } = makeSceneWithComponent(10);
    const originalDefId = node.defId;
    const instances = [
      node,
      scene.addComponentInstance(scene.root, originalDefId)!,
      scene.addComponentInstance(scene.root, originalDefId)!,
      scene.addComponentInstance(scene.root, originalDefId)!,
    ];
    const unique = scene.makeUnique([instances[0].id, instances[1].id])!;
    expect(unique.isComponent).toBe(true);
    expect(unique.defId).not.toBe(originalDefId);
    expect(instances[0].defId).toBe(unique.defId);
    expect(instances[1].defId).toBe(unique.defId);
    expect(instances[2].defId).toBe(originalDefId);
    expect(instances[3].defId).toBe(originalDefId);
    expect(instances[0].mesh).toBe(instances[1].mesh);
    expect(instances[2].mesh).toBe(instances[3].mesh);
    expect(instances[0].mesh).not.toBe(instances[2].mesh);

    // Edit inside one of the unique instances; only its partner follows.
    scene.enterGroup(instances[0].id);
    const top = faceIdByNormal(scene.activeGroup.mesh, V(0, 0, 1));
    expect(pushPull(scene.activeGroup.mesh, top, 4)).toBe(true);
    expect(Math.max(...[...instances[1].mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(14);
    expect(Math.max(...[...instances[2].mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(10);
    expect(Math.max(...[...instances[3].mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(10);
    scene.exitGroup();

    // Edit inside one of the original two; the unique pair stays unchanged.
    scene.enterGroup(instances[2].id);
    const oldTop = faceIdByNormal(scene.activeGroup.mesh, V(0, 0, 1));
    expect(pushPull(scene.activeGroup.mesh, oldTop, 3)).toBe(true);
    expect(Math.max(...[...instances[3].mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(13);
    expect(Math.max(...[...instances[0].mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(14);
  });

  it('explodes one component instance safely and keeps the definition for its sibling', () => {
    const { scene, node: first } = makeSceneWithComponent(10);
    const second = scene.addComponentInstance(scene.root, first.defId, {
      localTransform: new Matrix4().makeTranslation(40, 0, 0),
    })!;
    const defId = first.defId;
    const def = scene.definitions.get(defId)!;
    const meshBefore = def.mesh.serialize();

    expect(scene.explodeGroup(first)).toBe(true);
    expect(scene.findGroup(first.id)).toBeNull();
    expect(scene.root.mesh.faces.size).toBe(6);
    expect(second.parent).toBe(scene.root);
    expect(second.defId).toBe(defId);
    expect(scene.definitions.get(defId)).toBe(def);
    expect(def.mesh.serialize()).toBe(meshBefore);

    // Instance 2 is still an editable component linked to its definition.
    scene.enterGroup(second.id);
    const top = faceIdByNormal(scene.activeGroup.mesh, V(0, 0, 1));
    expect(pushPull(scene.activeGroup.mesh, top, 2)).toBe(true);
    expect(Math.max(...[...def.mesh.vertices.values()].map((v) => v.z))).toBeCloseTo(12);
    expect(scene.root.mesh.faces.size).toBe(6);
    scene.exitGroup();

    // Exploding the last instance keeps the definition until Purge Unused.
    expect(scene.explodeGroup(second)).toBe(true);
    expect(scene.definitions.has(defId)).toBe(true);
    expect(scene.purgeUnusedDefinitions()).toContain(defId);
    expect(scene.definitions.has(defId)).toBe(false);
  });

  it('replaces selected instances without changing their transforms or the other instances', () => {
    const scene = new Scene();
    const first = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 10),
      looseEdges: [],
      childIds: [],
    }, { name: 'Small' })!;
    const second = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 20),
      looseEdges: [],
      childIds: [],
    }, { name: 'Large' })!;
    first.defaultMaterial = 'red';
    first.localTransform = new Matrix4().makeTranslation(5, 6, 7);
    const originalDefId = first.defId;
    const linked = scene.addComponentInstance(scene.root, first.defId)!;
    linked.localTransform = new Matrix4().makeTranslation(30, 0, 0);
    const transformBefore = first.localTransform.elements.slice();

    expect(scene.replaceComponent(first.id, second.defId)).toBe(true);
    expect(first.defId).toBe(second.defId);
    expect(first.localTransform.elements).toEqual(transformBefore);
    expect(first.defaultMaterial).toBe('red');
    expect(linked.defId).toBe(originalDefId);
    expect(linked.defId).not.toBe(first.defId);
    expect(scene.definitions.get(first.defId)!.name).toBe('Large');
    expect(Math.max(...[...first.mesh.vertices.values()].map((v) => v.x))).toBeCloseTo(20);
    // The unselected instance still uses the original small definition.
    expect(Math.max(...[...linked.mesh.vertices.values()].map((v) => v.x))).toBeCloseTo(10);
  });

  it('keeps instance materials separate and shared inner face paint linked', () => {
    const { scene, node: a } = makeSceneWithComponent(10);
    const b = scene.addComponentInstance(scene.root, a.defId, {
      localTransform: new Matrix4().makeTranslation(30, 0, 0),
    })!;
    a.defaultMaterial = 'red';
    b.defaultMaterial = 'blue';
    const topId = faceIdByNormal(a.mesh, V(0, 0, 1));
    const top = a.mesh.faces.get(topId)!;
    expect(faceMaterial(top, a)).toBe('red');
    expect(faceMaterial(top, b)).toBe('blue');

    top.materialId = 'green';
    expect(faceMaterial(a.mesh.faces.get(topId)!, a)).toBe('green');
    expect(faceMaterial(b.mesh.faces.get(topId)!, b)).toBe('green');
    expect(a.mesh.faces.get(topId)).toBe(b.mesh.faces.get(topId));
  });

  it('serializes definitions once and keeps instances linked after reload', () => {
    const { scene, node } = makeSceneWithComponent(10);
    node.definition.glueMode = 'vertical';
    node.definition.cutsOpening = true;
    const child = scene.addComponentInstance(scene.root, node.defId)!;
    child.localTransform = new Matrix4().makeTranslation(25, 0, 0);

    const loaded = Scene.deserialize(scene.serialize());
    const first = loaded.findGroup(node.id)!;
    const second = loaded.findGroup(child.id)!;
    expect(first.defId).toBe(second.defId);
    expect(first.mesh).toBe(second.mesh);
    const def = loaded.getDefinition(first.defId)!;
    expect(def.glueMode).toBe('vertical');
    expect(def.cutsOpening).toBe(true);
    const topId = faceIdByNormal(first.mesh, V(0, 0, 1));
    first.mesh.faces.get(topId)!.materialId = 'loaded';
    expect(second.mesh.faces.get(topId)!.materialId).toBe('loaded');
    expect(second.localTransform.elements[12]).toBeCloseTo(25);
  });

  it('stores nested child instances in a component definition and clones them on placement', () => {
    const scene = new Scene();
    const innerFaces = makeBoxFaces(scene.root.mesh, 4);
    const inner = scene.makeComponent(scene.root, {
      faces: innerFaces,
      looseEdges: [],
      childIds: [],
    }, { name: 'Inner' })!;
    const child = scene.addComponentInstance(scene.root, inner.defId, {
      localTransform: new Matrix4().makeTranslation(20, 0, 0),
    })!;
    expect(addRectFace(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 2, 2, V(0, 0, -1))).toBe(true);
    scene.root.mesh.prune();
    const face = [...scene.root.mesh.faces.keys()][0];
    const outer = scene.makeComponent(scene.root, {
      faces: [face],
      looseEdges: [],
      childIds: [child.id],
    }, { name: 'Outer' })!;
    expect(scene.findGroup(child.id)).toBe(child);
    expect(child.parent).toBe(outer);
    expect(outer.children).toHaveLength(1);
    expect(outer.definition.children).toHaveLength(1);
    expect(outer.definition.children[0].defId).toBe(inner.defId);

    const placed = scene.addComponentInstance(scene.root, outer.defId)!;
    expect(placed.children).toHaveLength(1);
    expect(placed.children[0].id).not.toBe(outer.children[0].id);
    expect(placed.children[0].defId).toBe(inner.defId);
    expect(placed.children[0].mesh).toBe(inner.mesh);

    const loaded = Scene.deserialize(scene.serialize());
    const loadedOuter = loaded.findGroup(outer.id)!;
    expect(loadedOuter.definition.children).toHaveLength(1);
    const loadedPlaced = loaded.findGroup(placed.id)!;
    expect(loadedPlaced.children).toHaveLength(1);
    expect(loadedPlaced.children[0].defId).toBe(inner.defId);
    expect(loadedPlaced.children[0].mesh).toBe(loaded.getDefinition(inner.defId)!.mesh);
  });

  it('updates sibling outer instances when a nested child is made unique or replaced', () => {
    const scene = new Scene();
    const inner = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 10),
      looseEdges: [],
      childIds: [],
    }, { name: 'Inner' })!;
    addRectFace(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 2, 2, V(0, 0, -1));
    scene.root.mesh.prune();
    const outer = scene.makeComponent(scene.root, {
      faces: [...scene.root.mesh.faces.keys()],
      looseEdges: [],
      childIds: [inner.id],
    }, { name: 'Outer' })!;
    const outerCopy = scene.addComponentInstance(scene.root, outer.defId)!;
    const nested = outer.children[0];
    const innerDefId = nested.defId;
    expect(innerDefId).toBe(inner.defId);
    expect(outerCopy.children[0].defId).toBe(innerDefId);

    const unique = scene.makeUnique([nested.id])!;
    expect(unique.defId).not.toBe(innerDefId);
    expect(nested.defId).toBe(unique.defId);
    expect(outer.definition.children[0].defId).toBe(unique.defId);
    expect(outerCopy.children[0].defId).toBe(unique.defId);

    expect(scene.replaceComponent(nested.id, innerDefId)).toBe(true);
    expect(outer.children[0].defId).toBe(innerDefId);
    expect(outer.definition.children[0].defId).toBe(innerDefId);
    expect(outerCopy.children[0].defId).toBe(innerDefId);
  });

  it('keeps sibling nested child ids stable when the child structure changes', () => {
    const scene = new Scene();
    const first = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 4),
      looseEdges: [],
      childIds: [],
    }, { name: 'First' })!;
    const second = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 4),
      looseEdges: [],
      childIds: [],
    }, { name: 'Second' })!;
    const outer = scene.makeComponent(scene.root, {
      faces: [],
      looseEdges: [],
      childIds: [first.id, second.id],
    }, { name: 'Outer' })!;
    const outerCopy = scene.addComponentInstance(scene.root, outer.defId)!;
    expect(outerCopy.children.map((child) => child.name)).toEqual(['First', 'Second']);
    const firstId = outer.children[0].id;
    const secondId = outer.children[1].id;
    const firstCopyId = outerCopy.children[0].id;
    const secondCopyId = outerCopy.children[1].id;

    // Removing the first child from the copy keeps both remaining second-child ids.
    expect(scene.explodeGroup(outerCopy.children[0])).toBe(true);
    expect(scene.findGroup(firstId)).toBeNull();
    expect(scene.findGroup(firstCopyId)).toBeNull();
    expect(scene.findGroup(secondId)).toBe(outer.children[0]);
    expect(scene.findGroup(secondCopyId)).toBe(outerCopy.children[0]);
    expect(outer.children.map((child) => child.name)).toEqual(['Second']);
    expect(outerCopy.children.map((child) => child.name)).toEqual(['Second']);
    expect(outer.children[0].defId).toBe(outerCopy.children[0].defId);

    // Adding a child to the copy preserves existing ids on both sibling instances.
    const extra = scene.addGroup(outerCopy, 'Extra');
    expect(outer.children.map((child) => child.name)).toEqual(['Second', 'Extra']);
    expect(outer.children[0].id).toBe(secondId);
    expect(outer.children[1].id).not.toBe(extra.id);
    expect(outerCopy.children[1].id).toBe(extra.id);

    // Legacy saves without template keys recover them and keep ids stable later.
    type LegacyNode = { templateKey?: number; children?: LegacyNode[] };
    const stripTemplateKeys = (node: LegacyNode): void => {
      delete node.templateKey;
      for (const child of node.children ?? []) stripTemplateKeys(child);
    };
    const legacy = JSON.parse(scene.serialize()) as {
      root: LegacyNode;
      definitions?: Array<{ children?: LegacyNode[] }>;
    };
    stripTemplateKeys(legacy.root);
    for (const def of legacy.definitions ?? []) {
      for (const child of def.children ?? []) stripTemplateKeys(child);
    }
    const loaded = Scene.deserialize(JSON.stringify(legacy));
    const loadedOuter = loaded.findGroup(outer.id)!;
    const loadedCopy = loaded.findGroup(outerCopy.id)!;
    const loadedExtraId = loadedCopy.children[1].id;
    expect(loaded.explodeGroup(loadedOuter.children[0])).toBe(true);
    expect(loadedCopy.children).toHaveLength(1);
    expect(loadedCopy.children[0].id).toBe(loadedExtraId);
    expect(loadedCopy.children[0].name).toBe('Extra');
  });

  it('keeps nested child ids stable when a grandchild structure changes in a sibling instance', () => {
    const scene = new Scene();
    const first = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 4),
      looseEdges: [],
      childIds: [],
    }, { name: 'First' })!;
    const second = scene.makeComponent(scene.root, {
      faces: makeBoxFaces(scene.root.mesh, 4),
      looseEdges: [],
      childIds: [],
    }, { name: 'Second' })!;
    const assembly = scene.makeComponent(scene.root, {
      faces: [],
      looseEdges: [],
      childIds: [first.id, second.id],
    }, { name: 'Assembly' })!;
    const outer = scene.makeComponent(scene.root, {
      faces: [],
      looseEdges: [],
      childIds: [assembly.id],
    }, { name: 'Outer' })!;
    const outerCopy = scene.addComponentInstance(scene.root, outer.defId)!;
    const assemblyId = outer.children[0].id;
    const secondId = outer.children[0].children[1].id;
    const assemblyCopyId = outerCopy.children[0].id;
    const secondCopyId = outerCopy.children[0].children[1].id;

    expect(scene.explodeGroup(outerCopy.children[0].children[0])).toBe(true);
    expect(outer.children[0].id).toBe(assemblyId);
    expect(outer.children[0].children).toHaveLength(1);
    expect(outer.children[0].children[0].id).toBe(secondId);
    expect(outer.children[0].children[0].name).toBe('Second');
    expect(outerCopy.children[0].id).toBe(assemblyCopyId);
    expect(outerCopy.children[0].children[0].id).toBe(secondCopyId);
  });

  it('registers nested plain-group definitions when importing a foreign component', () => {
    const source = new Scene();
    const part = source.addGroup(source.root, 'Part');
    addCube(part, 6);
    const outer = source.makeComponent(source.root, {
      faces: [],
      looseEdges: [],
      childIds: [part.id],
    }, { name: 'Assembly' })!;
    expect(outer.definition.children[0].defId).toBe(part.defId);

    const destination = new Scene();
    (destination as unknown as {
      importDefinition(definition: typeof outer.definition): typeof outer.definition;
    }).importDefinition(outer.definition);
    const placed = destination.addComponentInstance(destination.root, outer.defId)!;
    const importedTemplateDefId = destination.getDefinition(outer.defId)!.children[0].defId;
    expect(placed.children[0].defId).toBe(importedTemplateDefId);
    expect(destination.definitions.has(placed.children[0].defId)).toBe(true);
    expect(placed.children[0].defId).not.toBe(part.defId);

    const loaded = Scene.deserialize(destination.serialize());
    const loadedChild = loaded.findGroup(placed.id)!.children[0];
    expect(loaded.definitions.has(loadedChild.defId)).toBe(true);
    expect(loadedChild.definition.isComponent).toBe(false);
    expect(loadedChild.mesh.faces.size).toBe(6);
  });

  it('keeps the root definition free of duplicate scene templates', () => {
    const { scene } = makeSceneWithComponent(10);
    const faces = makeBoxFaces(scene.root.mesh, 8);
    scene.makeGroup(scene.root, { faces, looseEdges: [], childIds: [] }, { name: 'Loose' });
    expect(scene.root.children).toHaveLength(2);
    expect(scene.root.definition.children).toHaveLength(0);

    const data = JSON.parse(scene.serialize()) as {
      root: { children: unknown[] };
      definitions: Array<{ defId: string; children: unknown[] }>;
    };
    expect(data.root.children).toHaveLength(2);
    expect(data.definitions.find((def) => def.defId === scene.root.defId)!.children).toHaveLength(0);
    const loaded = Scene.deserialize(JSON.stringify(data));
    expect(loaded.root.definition.children).toHaveLength(0);
  });

  it('aligns a newly placed glued instance to the target face and point', () => {
    const scene = new Scene();
    addRectFace(
      scene.root.mesh,
      V(20, -10, 0),
      V(0, 1, 0),
      V(0, 0, 1),
      20,
      20,
      V(-1, 0, 0),
    );
    const wallId = [...scene.root.mesh.faces.keys()][0];
    addRectFace(scene.root.mesh, V(-10, -10, 10), V(1, 0, 0), V(0, 1, 0), 20, 20, V(0, 0, -1));
    const floorId = [...scene.root.mesh.faces.keys()][1];

    const wallDef = scene.createDefinition('Wall Panel', true, new Model(), 'vertical', false);
    addBox(wallDef.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 4, 5, 1);
    const wallNode = scene.addComponentInstance(scene.root, wallDef.defId, {
      targetFaceId: wallId,
      targetPoint: V(20, 2, 3),
    })!;
    expect(wallNode).not.toBeNull();
    const wallOrigin = V(0, 0, 0).applyMatrix4(wallNode.localTransform);
    expect(wallOrigin.distanceTo(V(20, 2, 3))).toBeLessThan(1e-6);
    const wallZ = V(0, 0, 1).transformDirection(wallNode.localTransform);
    const wallX = V(1, 0, 0).transformDirection(wallNode.localTransform);
    const wallY = V(0, 1, 0).transformDirection(wallNode.localTransform);
    expect(wallZ.distanceTo(V(1, 0, 0))).toBeLessThan(1e-6);
    expect(wallX.dot(V(1, 0, 0))).toBeCloseTo(0, 6);
    expect(wallY.dot(V(1, 0, 0))).toBeCloseTo(0, 6);
    expect(wallX.cross(wallY).dot(wallZ)).toBeCloseTo(1, 6);

    const floorDef = scene.createDefinition('Floor Rug', true, new Model(), 'horizontal', false);
    addBox(floorDef.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 3, 4, 1);
    const floorNode = scene.addComponentInstance(scene.root, floorDef.defId, {
      targetFaceId: floorId,
      targetPoint: V(5, 6, 10),
    })!;
    const floorOrigin = V(0, 0, 0).applyMatrix4(floorNode.localTransform);
    expect(floorOrigin.distanceTo(V(5, 6, 10))).toBeLessThan(1e-6);
    const floorZ = V(0, 0, 1).transformDirection(floorNode.localTransform);
    expect(floorZ.distanceTo(V(0, 0, 1))).toBeLessThan(1e-6);

    // A horizontal-glued component does not glue to a vertical wall, but still
    // sits at the requested point with its default orientation.
    const mismatchPoint = V(20, 2, 3);
    const mismatch = scene.addComponentInstance(scene.root, floorDef.defId, {
      targetFaceId: wallId,
      targetPoint: mismatchPoint,
    })!;
    expect(V(0, 0, 0).applyMatrix4(mismatch.localTransform).distanceTo(mismatchPoint)).toBeLessThan(
      1e-6,
    );
    expect(V(0, 0, 1).transformDirection(mismatch.localTransform).distanceTo(V(0, 0, 1))).toBeLessThan(1e-6);
  });

  it('cuts a hole only in the single face a cuts_opening component is glued to', () => {
    const scene = new Scene();
    addRectFace(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 20, 20, V(0, 0, -1));
    addRectFace(scene.root.mesh, V(20, 0, 0), V(1, 0, 0), V(0, 1, 0), 20, 20, V(0, 0, -1));
    const [targetId, neighborId] = [...scene.root.mesh.faces.keys()];

    const cutter = scene.createDefinition('Window', true, new Model(), 'horizontal', true);
    addBox(cutter.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 6, 4, 2);
    const node = scene.addComponentInstance(scene.root, cutter.defId, {
      targetFaceId: targetId,
      targetPoint: V(10, 10, 0),
    })!;
    expect(node).not.toBeNull();

    const targetFace = scene.root.mesh.faces.get(targetId)!;
    const neighborFace = scene.root.mesh.faces.get(neighborId)!;
    expect(targetFace.loops).toHaveLength(2);
    expect(neighborFace.loops).toHaveLength(1);
    expect(targetFace.loops[0]).toHaveLength(4);
    expect(targetFace.loops[1]).toHaveLength(4);

    const index = new ModelIndex(scene.root.mesh);
    expect(index.faces.get(targetId)!.area).toBeCloseTo(400 - 24, 4);
    expect(index.faces.get(neighborId)!.area).toBeCloseTo(400, 4);
    const frame = scene.root.mesh.faceFrame(targetFace);
    const hole = targetFace.loops[1].map((id) => to2D(frame, scene.root.mesh.position(id)));
    const xs = hole.map((p) => p.x);
    const ys = hole.map((p) => p.y);
    expect(Math.min(...xs)).toBeCloseTo(10, 4);
    expect(Math.max(...xs)).toBeCloseTo(16, 4);
    expect(Math.min(...ys)).toBeCloseTo(10, 4);
    expect(Math.max(...ys)).toBeCloseTo(14, 4);

    // A component without cuts_opening leaves its target face intact.
    const plain = scene.createDefinition('Window Frame', true, new Model(), 'horizontal', false);
    addBox(plain.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 4, 4, 1);
    scene.addComponentInstance(scene.root, plain.defId, {
      targetFaceId: neighborId,
      targetPoint: V(30, 10, 0),
    });
    expect(scene.root.mesh.faces.get(neighborId)!.loops).toHaveLength(1);
  });
});
