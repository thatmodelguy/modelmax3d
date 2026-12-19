import { describe, expect, it } from 'vitest';
import { Matrix4, PerspectiveCamera, Ray, Vector3 } from 'three';
import type { App } from '../src/app';
import { Model } from '../src/core/model';
import { addBox } from '../src/core/ops';
import {
  Scene,
  arrayCopyCount,
  arrayCopyLocalTransform,
  arrayStep,
  type GroupNode,
} from '../src/core/scene';
import { ArrayTool } from '../src/tools/array';
import { emptySelection } from '../src/view/view';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function addCube(node: GroupNode, size = 10): void {
  addBox(node.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), size, size, size);
  node.mesh.prune();
}

function makeArrayScene(component = false) {
  const scene = new Scene();
  let node: GroupNode;
  if (component) {
    const def = scene.createDefinition('Box', true, new Model());
    addCube(scene.addGroup(scene.root, 'Temp'), 10);
    const temp = scene.root.children[0];
    def.mesh = temp.mesh;
    // Use a real component instance so its definition is registered and shared.
    const componentNode = scene.makeComponent(scene.root, {
      faces: [...scene.root.mesh.faces.keys()],
      looseEdges: [],
      childIds: [],
    }, { name: 'Box' });
    node = componentNode ?? scene.addComponentInstance(scene.root, def.defId)!;
  } else {
    node = scene.addGroup(scene.root, 'Box');
    addCube(node, 10);
  }
  node.localTransform = new Matrix4().makeTranslation(5, 0, 0);
  return { scene, node };
}

function makeMockApp(scene: Scene, group: GroupNode) {
  let selectedId: number | null = group.id;
  let zoomEnabled = true;
  let rebuilds = 0;
  let lastFlash = '';
  let snapPoint = V(0, 0, 0);
  const camera = new PerspectiveCamera(45, 800 / 600, 0.1, 10000);
  camera.up.set(0, 0, 1);
  camera.position.set(130, -170, 130);
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  const app = {
    scene,
    get selectedGroupId() {
      return selectedId;
    },
    set selectedGroupId(id: number | null) {
      selectedId = id;
    },
    get selectedGroup() {
      return selectedId === null ? null : scene.findGroup(selectedId);
    },
    localCamera: camera,
    ray: new Ray(),
    mouse: { x: 0, y: 0 },
    selection: emptySelection(),
    view: {
      camera,
      controls: {
        get enableZoom() {
          return zoomEnabled;
        },
        set enableZoom(value: boolean) {
          zoomEnabled = value;
        },
      },
    },
    snap() {
      return {
        point: snapPoint.clone(),
        kind: 'grid' as const,
        label: 'Point',
        faceId: null,
        normal: null,
        screen: { x: 0, y: 0 },
      };
    },
    showSnap() {},
    hideSnap() {},
    showTip() {},
    hideTip() {},
    flash(text: string) {
      lastFlash = text;
    },
    rebuild() {
      rebuilds += 1;
    },
    setCameraZoomLock(locked: boolean) {
      zoomEnabled = !locked;
    },
    setArrayModifier(groupId: number, modifier: {
      enabled: boolean;
      count: number;
      end_offset: Vector3;
    } | null) {
      const target = scene.findGroup(groupId);
      if (!target) return false;
      if (modifier) {
        target.array_modifier = {
          enabled: modifier.enabled,
          count: modifier.count,
          end_offset: modifier.end_offset.clone(),
        };
      } else {
        delete target.array_modifier;
      }
      return true;
    },
  };
  return {
    app: app as unknown as App,
    state: {
      setSnapPoint(point: Vector3) {
        snapPoint = point.clone();
      },
      get zoomEnabled() {
        return zoomEnabled;
      },
      get rebuilds() {
        return rebuilds;
      },
      get lastFlash() {
        return lastFlash;
      },
    },
  };
}

describe('Array modifier data and baking', () => {
  it('stores array_modifier and computes evenly spaced transforms from the shared transform', () => {
    const { node } = makeArrayScene(false);
    node.localTransform = new Matrix4()
      .makeTranslation(5, 2, 0)
      .multiply(new Matrix4().makeRotationZ(Math.PI / 2));
    node.array_modifier = {
      enabled: true,
      count: 4,
      end_offset: V(30, 0, 0),
    };
    expect(arrayCopyCount(node)).toBe(4);
    expect(arrayStep(node)!.distanceTo(V(10, 0, 0))).toBeLessThan(1e-9);
    for (let i = 0; i < 4; i++) {
      const expected = new Matrix4()
        .makeTranslation(10 * i, 0, 0)
        .multiply(node.localTransform);
      expect(arrayCopyLocalTransform(node, i).elements).toEqual(expected.elements);
    }
    // Minimum count is 2 even if a low count is supplied.
    node.array_modifier.count = 1;
    expect(arrayCopyCount(node)).toBe(2);
    node.array_modifier.enabled = false;
    expect(arrayCopyCount(node)).toBe(1);
    expect(arrayCopyLocalTransform(node, 3).elements).toEqual(node.localTransform.elements);
  });

  it('serializes array_modifier and keeps it through scene clone and reload', () => {
    const { scene, node } = makeArrayScene(false);
    node.array_modifier = { enabled: true, count: 5, end_offset: V(40, 10, -5) };
    const loaded = Scene.deserialize(scene.serialize());
    const copy = loaded.findGroup(node.id)!;
    expect(copy.array_modifier).toBeDefined();
    expect(copy.array_modifier!.enabled).toBe(true);
    expect(copy.array_modifier!.count).toBe(5);
    expect(copy.array_modifier!.end_offset.x).toBe(40);
    expect(copy.array_modifier!.end_offset.y).toBe(10);
    expect(copy.array_modifier!.end_offset.z).toBe(-5);
  });

  it('applies a component array into sibling instances sharing the same def_id', () => {
    const scene = new Scene();
    addBox(scene.root.mesh, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), 10, 10, 10);
    scene.root.mesh.prune();
    const component = scene.makeComponent(
      scene.root,
      { faces: [...scene.root.mesh.faces.keys()], looseEdges: [], childIds: [] },
      { name: 'Bolt' },
    )!;
    component.localTransform = new Matrix4().makeTranslation(2, 0, 0);
    component.array_modifier = { enabled: true, count: 3, end_offset: V(20, 0, 0) };

    expect(scene.applyArray(component.id)).toBe(true);
    expect(component.array_modifier).toBeUndefined();
    expect(scene.root.children).toHaveLength(3);
    const copies = scene.root.children.filter((child) => child.id !== component.id);
    for (const copy of copies) {
      expect(copy.defId).toBe(component.defId);
      expect(copy.mesh).toBe(component.mesh);
    }
    expect(copies[0].localTransform.elements[12]).toBeCloseTo(12);
    expect(copies[1].localTransform.elements[12]).toBeCloseTo(22);
  });

  it('applies a group array into separate groups with cloned def_ids', () => {
    const { scene, node } = makeArrayScene(false);
    const originalDefId = node.defId;
    node.array_modifier = { enabled: true, count: 4, end_offset: V(30, 0, 0) };

    expect(scene.applyArray(node.id)).toBe(true);
    expect(node.array_modifier).toBeUndefined();
    expect(scene.root.children).toHaveLength(4);
    const copies = scene.root.children.filter((child) => child.id !== node.id);
    expect(copies).toHaveLength(3);
    for (const [index, copy] of copies.entries()) {
      expect(copy.defId).not.toBe(originalDefId);
      expect(copy.mesh).not.toBe(node.mesh);
      if (index > 0) expect(copy.defId).not.toBe(copies[index - 1].defId);
      expect(copy.localTransform.elements[12]).toBeCloseTo(5 + 10 * (index + 1));
      expect(copy.mesh.faces.size).toBe(6);
    }
    // Editing one baked group does not change the original or the other copies.
    copies[0].mesh.vertices.forEach((v) => {
      v.z += 3;
    });
    expect(node.mesh.vertices.values().next().value!.z).toBeCloseTo(0);
  });
});

describe('ArrayTool workflow', () => {
  it('drags, scrolls to fill, consumes wheel, locks zoom, and confirms', () => {
    const { scene, node } = makeArrayScene(false);
    const mock = makeMockApp(scene, node);
    const tool = new ArrayTool();
    tool.activate();

    mock.state.setSnapPoint(V(0, 0, 0));
    tool.onPointerDown(mock.app);
    expect(mock.state.zoomEnabled).toBe(false);

    mock.state.setSnapPoint(V(12, 0, 0));
    tool.onMove(mock.app);
    expect(node.array_modifier?.enabled).toBe(true);
    expect(node.array_modifier?.count).toBe(2);
    expect(node.array_modifier?.end_offset.x).toBeCloseTo(12);

    const wheel = { deltaY: -100 } as WheelEvent;
    expect(tool.onWheel(mock.app, wheel)).toBe(true);
    expect(node.array_modifier?.count).toBe(3);
    expect(tool.onWheel(mock.app, { deltaY: -100 } as WheelEvent)).toBe(true);
    expect(node.array_modifier?.count).toBe(4);
    expect(tool.onWheel(mock.app, { deltaY: 100 } as WheelEvent)).toBe(true);
    expect(node.array_modifier?.count).toBe(3);
    expect(tool.onWheel(mock.app, { deltaY: 100 } as WheelEvent)).toBe(true);
    expect(node.array_modifier?.count).toBe(2);
    expect(tool.onWheel(mock.app, { deltaY: 100 } as WheelEvent)).toBe(true);
    expect(node.array_modifier?.count).toBe(2);

    // Typing a number sets count directly.
    tool.onSubmit(mock.app, '6');
    expect(node.array_modifier?.count).toBe(6);

    // Confirm with a second click.
    tool.onPointerDown(mock.app);
    expect(node.array_modifier?.enabled).toBe(true);
    expect(node.array_modifier?.count).toBe(6);
    expect(node.array_modifier?.end_offset.x).toBeCloseTo(12);
    expect(mock.state.zoomEnabled).toBe(true);
    expect(mock.state.lastFlash).toContain('6');
    // Wheel is no longer consumed after confirmation.
    expect(tool.onWheel(mock.app, { deltaY: -100 } as WheelEvent)).toBe(false);
  });

  it('restores the original modifier and camera zoom when canceled', () => {
    const { scene, node } = makeArrayScene(false);
    node.array_modifier = { enabled: true, count: 3, end_offset: V(9, 0, 0) };
    const mock = makeMockApp(scene, node);
    const tool = new ArrayTool();
    tool.activate();

    mock.state.setSnapPoint(V(0, 0, 0));
    tool.onPointerDown(mock.app);
    mock.state.setSnapPoint(V(20, 0, 0));
    tool.onMove(mock.app);
    expect(node.array_modifier?.end_offset.x).toBeCloseTo(20);
    expect(mock.state.zoomEnabled).toBe(false);

    tool.onCancel(mock.app);
    expect(node.array_modifier?.enabled).toBe(true);
    expect(node.array_modifier?.count).toBe(3);
    expect(node.array_modifier?.end_offset.x).toBeCloseTo(9);
    expect(mock.state.zoomEnabled).toBe(true);
  });

  it('edits count on an existing array modifier and ignores invalid typed counts', () => {
    const { scene, node } = makeArrayScene(false);
    node.array_modifier = { enabled: true, count: 2, end_offset: V(10, 0, 0) };
    const mock = makeMockApp(scene, node);
    const tool = new ArrayTool();
    expect(tool.currentCount(mock.app)).toBe(2);
    expect(tool.setCount(mock.app, 5)).toBe(true);
    expect(node.array_modifier?.count).toBe(5);
    expect(tool.currentCount(mock.app)).toBe(5);
    tool.onSubmit(mock.app, '1');
    expect(node.array_modifier?.count).toBe(5);
    expect(mock.state.lastFlash).toContain('2 or more');
  });
});
