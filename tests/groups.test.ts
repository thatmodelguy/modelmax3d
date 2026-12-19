import { describe, expect, it } from 'vitest';
import { Matrix4, Vector3 } from 'three';
import { Model } from '../src/core/model';
import { addBox, addRectFace } from '../src/core/ops';
import { pushPull } from '../src/core/pushpull';
import {
  GroupNode,
  Scene,
  faceMaterial,
  mergeModelInto,
} from '../src/core/scene';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function addCube(group: GroupNode, size = 48, corner = V(0, 0, 0)): void {
  addBox(group.mesh, corner, V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), size, size, size);
  group.mesh.prune();
}

function makeGrid(model: Model): number[][] {
  const ids: number[][] = [];
  for (let y = 0; y <= 2; y++) {
    const row: number[] = [];
    for (let x = 0; x <= 2; x++) row.push(model.addVertex({ x, y, z: 0 }));
    ids.push(row);
  }
  const faces: number[][] = [];
  for (let y = 0; y < 2; y++) {
    for (let x = 0; x < 2; x++) {
      faces.push([
        model.addFace(
          [[ids[y][x], ids[y][x + 1], ids[y + 1][x + 1], ids[y + 1][x]]],
          false,
          1,
          null,
        ),
      ]);
    }
  }
  model.prune();
  return faces;
}

function worldCentroid(group: GroupNode, vertices: number[]): Vector3 {
  const world = group.worldTransform();
  const sum = new Vector3();
  for (const id of vertices) {
    sum.add(group.mesh.position(id).applyMatrix4(world));
  }
  return sum.multiplyScalar(1 / vertices.length);
}

describe('Scene graph and groups', () => {
  it('stores a recursive tree with local transforms, materials, locks and serialization', () => {
    const scene = new Scene();
    const a = scene.addGroup(scene.root, 'A');
    a.localTransform = new Matrix4().makeTranslation(10, 0, 0);
    a.defaultMaterial = 'red';
    a.isLocked = true;
    addCube(a, 10);
    const b = scene.addGroup(a, 'B');
    b.localTransform = new Matrix4().makeTranslation(0, 5, 0);
    b.defaultMaterial = 'blue';
    addCube(b, 4);
    scene.nextGroupId = 10;

    expect(scene.enterGroup(a.id)).toBe(true);
    expect(scene.enterGroup(b.id)).toBe(true);
    expect(scene.activeGroup).toBe(b);
    const loaded = Scene.deserialize(scene.serialize());
    const la = loaded.findGroup(a.id)!;
    const lb = loaded.findGroup(b.id)!;
    expect(la.name).toBe('A');
    expect(la.defaultMaterial).toBe('red');
    expect(la.isLocked).toBe(true);
    expect(la.mesh.faces.size).toBe(6);
    expect(lb.parent).toBe(la);
    expect(lb.localTransform.elements).toEqual(b.localTransform.elements);
    expect(loaded.nextGroupId).toBe(10);
    expect(loaded.activeContextPath).toEqual([0, a.id, b.id]);

    // World transform multiplies parent transforms down to the node.
    const expected = new Matrix4().makeTranslation(10, 5, 0);
    const actual = lb.worldTransform();
    for (let i = 0; i < 16; i++) expect(actual.elements[i]).toBeCloseTo(expected.elements[i]);

    expect(loaded.exitGroup()).toBe(true);
    expect(loaded.activeGroup).toBe(la);
    expect(la.parent).toBe(loaded.root);
  });

  it('selects group materials by face, nearest ancestor default, then global default', () => {
    const scene = new Scene();
    const parent = scene.addGroup(scene.root, 'Parent');
    const child = scene.addGroup(parent, 'Child');
    parent.defaultMaterial = 'parentMat';
    child.defaultMaterial = 'childMat';
    const f1 = child.mesh.addFace([[child.mesh.addVertex({ x: 0, y: 0, z: 0 }), child.mesh.addVertex({ x: 1, y: 0, z: 0 }), child.mesh.addVertex({ x: 0, y: 1, z: 0 })]], false, 1, 'ownMat');
    const f2 = child.mesh.addFace([[child.mesh.addVertex({ x: 0, y: 0, z: 1 }), child.mesh.addVertex({ x: 1, y: 0, z: 1 }), child.mesh.addVertex({ x: 0, y: 1, z: 1 })]], false, 1, null);
    expect(faceMaterial(child.mesh.faces.get(f1)!, child)).toBe('ownMat');
    expect(faceMaterial(child.mesh.faces.get(f2)!, child)).toBe('childMat');
    child.defaultMaterial = null;
    expect(faceMaterial(child.mesh.faces.get(f2)!, child)).toBe('parentMat');
    parent.defaultMaterial = null;
    expect(faceMaterial(child.mesh.faces.get(f2)!, child)).toBeNull();
  });

  it('keeps Box-on-Box geometry isolated when a second group moves', () => {
    const scene = new Scene();
    const groupA = scene.addGroup(scene.root, 'Group A');
    addCube(groupA, 48);
    const aBefore = groupA.mesh.serialize();

    // Rectangle drawn in the root context on top of Group A's top face (z = 48).
    const viewDir = V(0, 0, -1);
    addRectFace(scene.root.mesh, V(12, 12, 48), V(1, 0, 0), V(0, 1, 0), 24, 24, viewDir);
    scene.root.mesh.prune();
    const baseFace = [...scene.root.mesh.faces.values()][0];
    expect(scene.root.mesh.faceNormal(baseFace).z).toBeGreaterThan(0.99);
    expect(pushPull(scene.root.mesh, baseFace.id, 24)).toBe(true);

    const groupB = scene.makeGroup(scene.root, {
      faces: [...scene.root.mesh.faces.keys()],
      looseEdges: [],
      childIds: [],
    })!;
    expect(groupB).not.toBeNull();
    expect(scene.root.mesh.faces.size).toBe(0);
    expect(groupB.mesh.faces.size).toBeGreaterThan(0);

    groupB.localTransform = new Matrix4().makeTranslation(100, 50, 0).multiply(groupB.localTransform);
    expect(groupA.mesh.serialize()).toBe(aBefore);
    for (const face of groupA.mesh.faces.values()) {
      const n = groupA.mesh.faceNormal(face);
      if (n.z > 0.99) {
        for (const loop of face.loops) {
          for (const id of loop) expect(groupA.mesh.position(id).z).toBeCloseTo(48);
        }
      }
    }
    // Moving B did not change the root or its sibling's local geometry.
    expect(groupA.mesh.faces.size).toBe(6);
    expect(scene.root.mesh.faces.size).toBe(0);
  });

  it('splits a shared 2x2 grid on Make Group and leaves the remaining faces intact', () => {
    const scene = new Scene();
    const faces = makeGrid(scene.root.mesh);
    const selected = faces[3][0]; // top-right face, origin (1, 1, 0)
    const otherFaces = [faces[0][0], faces[1][0], faces[2][0]];
    const beforeLoops = new Map(otherFaces.map((id) => [id, scene.root.mesh.faces.get(id)!.loops.map((l) => [...l])]));

    const group = scene.makeGroup(scene.root, {
      faces: [selected],
      looseEdges: [],
      childIds: [],
    })!;
    expect(group).not.toBeNull();
    expect(scene.root.mesh.faces.size).toBe(3);
    expect(group.mesh.faces.size).toBe(1);
    // Local origin is the selection's minimum corner.
    expect(group.localTransform.elements[12]).toBeCloseTo(1);
    expect(group.localTransform.elements[13]).toBeCloseTo(1);
    expect(group.localTransform.elements[14]).toBeCloseTo(0);
    for (const loop of group.mesh.faces.get([...group.mesh.faces.keys()][0])!.loops) {
      for (const id of loop) {
        const p = group.mesh.position(id);
        expect(p.x).toBeGreaterThanOrEqual(-1e-9);
        expect(p.y).toBeGreaterThanOrEqual(-1e-9);
        expect(p.x).toBeLessThanOrEqual(1 + 1e-9);
        expect(p.y).toBeLessThanOrEqual(1 + 1e-9);
      }
    }
    // Every unselected face keeps its exact loops and the parent still has all vertices.
    for (const id of otherFaces) {
      const face = scene.root.mesh.faces.get(id)!;
      expect(face.loops).toEqual(beforeLoops.get(id));
      for (const loop of face.loops) for (const v of loop) expect(scene.root.mesh.vertices.has(v)).toBe(true);
    }
    expect(scene.root.mesh.vertices.size).toBe(8);
    expect(group.mesh.vertices.size).toBe(4);

    // Moving the group does not touch the remaining three parent faces.
    group.localTransform = new Matrix4().makeTranslation(5, 0, 0).multiply(group.localTransform);
    for (const id of otherFaces) {
      expect(scene.root.mesh.faces.get(id)!.loops).toEqual(beforeLoops.get(id));
    }
  });

  it('extrudes along the rotated local normal when editing inside a rotated group', () => {
    const scene = new Scene();
    const group = scene.addGroup(scene.root, 'Rotated');
    addRectFace(group.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 10, 10, V(0, 0, -1));
    group.mesh.prune();
    const faceId = [...group.mesh.faces.keys()][0];
    const angle = Math.PI / 4;
    group.localTransform = new Matrix4()
      .makeTranslation(20, 5, 7)
      .multiply(new Matrix4().makeRotationX(angle));
    expect(pushPull(group.mesh, faceId, 10)).toBe(true);

    const faces = [...group.mesh.faces.values()];
    const bottom = faces.find((face) => group.mesh.faceNormal(face).z < -0.99)!;
    const top = faces.find((face) => group.mesh.faceNormal(face).z > 0.99)!;
    const bottomCentroid = worldCentroid(group, bottom.loops[0]);
    const topCentroid = worldCentroid(group, top.loops[0]);
    const delta = topCentroid.clone().sub(bottomCentroid);
    expect(delta.x).toBeCloseTo(0, 5);
    expect(delta.y).toBeCloseTo(-10 * Math.sin(angle), 5);
    expect(delta.z).toBeCloseTo(10 * Math.cos(angle), 5);
    // The local top face is still at z = 10 before the group transform.
    for (const loop of top.loops) for (const id of loop) expect(group.mesh.position(id).z).toBeCloseTo(10);
  });

  it('pastes geometry across contexts with inverse(WorldB) * WorldA', () => {
    const scene = new Scene();
    const source = scene.addGroup(scene.root, 'A');
    source.localTransform = new Matrix4().makeTranslation(10, 0, 0);
    const target = scene.addGroup(scene.root, 'B');
    target.localTransform = new Matrix4().makeTranslation(5, 3, 0);
    const sourceMesh = new Model();
    sourceMesh.addFace([[sourceMesh.addVertex({ x: 1, y: 2, z: 3 }), sourceMesh.addVertex({ x: 2, y: 2, z: 3 }), sourceMesh.addVertex({ x: 1, y: 3, z: 3 })]], false, 1, null);
    const transform = target.worldTransform().clone().invert().multiply(source.worldTransform());
    const targetMesh = new Model();
    mergeModelInto(targetMesh, sourceMesh, transform);
    const p = targetMesh.position([...targetMesh.vertices.keys()][0]);
    expect(p.x).toBeCloseTo(6);
    expect(p.y).toBeCloseTo(-1);
    expect(p.z).toBeCloseTo(3);
  });

  it('explodes geometry into the parent, reparents children and runs auto-merge', () => {
    const scene = new Scene();
    expect(addRectFace(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 10, 10, V(0, 0, -1))).toBe(true);
    scene.root.mesh.prune();
    expect(scene.root.mesh.faces.size).toBe(1);
    const group = scene.addGroup(scene.root, 'Explode');
    group.localTransform = new Matrix4().makeTranslation(10, 0, 0);
    group.defaultMaterial = 'mat';
    addRectFace(group.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), 10, 10, V(0, 0, -1));
    group.mesh.prune();
    const nested = scene.addGroup(group, 'Nested');
    nested.localTransform = new Matrix4().makeTranslation(0, 0, 5);
    addCube(nested, 2);

    expect(scene.explodeGroup(group)).toBe(true);
    expect(scene.findGroup(group.id)).toBeNull();
    expect(scene.root.children).toContain(nested);
    expect(nested.parent).toBe(scene.root);
    expect(nested.localTransform.elements[12]).toBeCloseTo(10);
    expect(nested.localTransform.elements[14]).toBeCloseTo(5);
    // The two coplanar adjacent faces merged into one 20 x 10 face.
    expect(scene.root.mesh.faces.size).toBe(1);
    const merged = [...scene.root.mesh.faces.values()][0];
    const xs = merged.loops.flat().map((id) => scene.root.mesh.position(id).x);
    expect(Math.min(...xs)).toBeCloseTo(0);
    expect(Math.max(...xs)).toBeCloseTo(20);

    // Unpainted faces of an exploded group receive its default material.
    const painted = scene.addGroup(scene.root, 'Painted');
    painted.localTransform = new Matrix4().makeTranslation(100, 0, 0);
    painted.defaultMaterial = 'mat2';
    addCube(painted, 4);
    expect(scene.explodeGroup(painted)).toBe(true);
    const paintedFaces = [...scene.root.mesh.faces.values()].filter(
      (face) => face.materialId === 'mat2',
    );
    expect(paintedFaces.length).toBeGreaterThanOrEqual(6);
  });

  it('keeps the exploded group material on child groups without their own material', () => {
    const scene = new Scene();
    const parent = scene.addGroup(scene.root, 'Parent');
    parent.defaultMaterial = 'mat';
    const child = scene.addGroup(parent, 'Child');
    addCube(child, 4);
    const own = scene.addGroup(parent, 'Own');
    own.defaultMaterial = 'own';
    addCube(own, 2);

    expect(scene.explodeGroup(parent)).toBe(true);
    expect(child.parent).toBe(scene.root);
    expect(child.defaultMaterial).toBe('mat');
    expect(own.defaultMaterial).toBe('own');
    for (const face of child.mesh.faces.values()) expect(faceMaterial(face, child)).toBe('mat');
  });
});
