import { describe, expect, it } from 'vitest';
import { Matrix4, Vector3 } from 'three';
import { computeFaceUv, create, faceUvBasis } from 'openskp';
import { importSkpToScene, skpInstanceMatrix } from '../src/core/skpImport';
import type { SkpImportProgress } from '../src/core/skpImportTypes';
import { ModelIndex } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { drawLineOnFace } from '../src/core/ops';
import { Scene, faceMaterial, mergeModelInto, visibleNodeBounds } from '../src/core/scene';
import { triCornerUVs, triUVs } from '../src/view/geometry';

function faceCornerUvs(model: Model, faceId: number): number[][] {
  const index = new ModelIndex(model);
  const out: number[][] = [];
  for (const tri of index.tris) {
    if (tri.faceId !== faceId) continue;
    const uv = triCornerUVs(index, tri, 24, 12);
    out.push([uv[0], uv[1]], [uv[2], uv[3]], [uv[4], uv[5]]);
  }
  return out;
}

function expectSameUvSet(actual: number[][], expected: number[][]): void {
  const uniquePairs = (pairs: number[][]): number[][] => {
    const out: number[][] = [];
    for (const pair of pairs) {
      if (!out.some((p) => Math.abs(p[0] - pair[0]) < 1e-6 && Math.abs(p[1] - pair[1]) < 1e-6)) {
        out.push(pair);
      }
    }
    return out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  };
  const a = uniquePairs(actual);
  const e = uniquePairs(expected);
  expect(a.length).toBe(e.length);
  for (let i = 0; i < a.length; i++) {
    expect(a[i][0]).toBeCloseTo(e[i][0], 6);
    expect(a[i][1]).toBeCloseTo(e[i][1], 6);
  }
}

const TEST_PNG = new Uint8Array([
  137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1,
  8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 255,
  255, 255, 127, 0, 9, 251, 3, 253, 160, 134, 49, 137, 0, 0, 0, 0, 73, 69, 78, 68, 174,
  66, 96, 130,
]);

function makeMaterialModelBytes(): Uint8Array {
  const builder = create();
  const red = builder.addMaterial('Red Paint', [200, 40, 40]);
  const blue = builder.addMaterial('Blue Paint', [20, 60, 220]);
  const wood = builder.addTextureMaterialBytes('Wood Floor', TEST_PNG, {
    width: 60,
    height: 30,
  });
  const panel = builder.addComponentDefinition('Panel', (def) => {
    def.addFace(
      [
        [0, 0, 20],
        [20, 0, 20],
        [0, 10, 20],
      ],
      {
        material: wood,
        frontUv: [
          [[0, 0, 20], [0, 0]],
          [[20, 0, 20], [1, 0]],
          [[0, 10, 20], [0, 1]],
        ],
      },
    );
  });
  builder.addGroup(
    (def) => {
      def.addFace([
        [0, 0, 40],
        [10, 0, 40],
        [0, 10, 40],
      ]);
    },
    { name: 'Painted Group', material: blue },
  );
  builder.addGroup(
    (def) => {
      def.addFace(
        [
          [0, 0, 50],
          [10, 0, 50],
          [0, 10, 50],
        ],
        { material: red },
      );
    },
    { name: 'Mixed Group', material: blue },
  );
  builder.addInstance(panel, { translation: [0, 20, 0], name: 'Panel A' });
  builder.addFace(
    [
      [0, 0, 0],
      [10, 0, 0],
      [0, 10, 0],
    ],
    { material: red },
  );
  builder.addFace(
    [
      [0, 0, 10],
      [60, 0, 10],
      [60, 30, 10],
      [0, 30, 10],
    ],
    { material: wood },
  );
  builder.addFace(
    [
      [0, 0, 70],
      [10, 0, 70],
      [0, 10, 70],
    ],
    { backMaterial: red },
  );
  return builder.toBytes();
}

function makeModelBytes(): Uint8Array {
  const builder = create();
  const paint = builder.addMaterial('Paint', [200, 40, 40]);

  const bolt = builder.addComponentDefinition('Bolt', (def) => {
    def.addFace(
      [
        [0, 0, 0],
        [5, 0, 0],
        [5, 5, 0],
        [0, 5, 0],
      ],
      { material: paint },
    );
  });

  const panel = builder.addComponentDefinition('Panel', (def) => {
    def.addFace(
      [
        [0, 0, 0],
        [40, 0, 0],
        [40, 40, 0],
        [0, 40, 0],
      ],
      {
        holes: [
          [
            [10, 10, 0],
            [20, 10, 0],
            [20, 20, 0],
            [10, 20, 0],
          ],
        ],
      },
    );
    def.addInstance(bolt, { translation: [5, 5, 0] });
  });

  builder.addGroup(
    (def) => {
      def.addFace([
        [0, 0, 0],
        [10, 0, 0],
        [0, 10, 0],
      ]);
      def.addPolyline([
        [20, 0, 0],
        [30, 0, 0],
        [30, 10, 0],
      ]);
      def.addPolyline([
        [40, 0, 0],
        [50, 0, 0],
      ], { softEdges: true, smoothEdges: true });
      def.addFace(
        [
          [0, 0, 0],
          [10, 0, 0],
          [0, 10, 0],
        ],
        { hidden: true },
      );
    },
    { name: 'Triangle Group', translation: [100, 10, 0] },
  );

  builder.addGroup(
    (def) => {
      def.addFace([
        [0, 0, 0],
        [4, 0, 0],
        [0, 4, 0],
      ]);
    },
    { name: 'Hidden Group', translation: [0, 30, 0], hidden: true },
  );

  builder.addInstance(panel, { translation: [10, 20, 30], name: 'Panel One' });
  builder.addInstance(panel, { translation: [100, 0, 0], name: 'Panel Two' });
  builder.addInstance(bolt, { translation: [0, 0, 50], name: 'Bolt One' });
  builder.addInstance(bolt, { translation: [20, 0, 50], name: 'Bolt Two' });

  builder.addFace([
    [0, 0, 0],
    [6, 0, 0],
    [0, 6, 0],
  ]);

  return builder.toBytes();
}

describe('SketchUp import', () => {
  it('converts a row-major SketchUp instance matrix into a three.js matrix', () => {
    const matrix = skpInstanceMatrix([
      0, -1, 0,
      1, 0, 0,
      0, 0, 1,
      10, 20, 30,
      1,
    ]);
    const expected = new Matrix4().makeRotationZ(Math.PI / 2);
    expected.setPosition(10, 20, 30);
    const point = new Vector3(1, 2, 3).applyMatrix4(matrix);
    const expectedPoint = new Vector3(1, 2, 3).applyMatrix4(expected);
    expect(point.distanceTo(expectedPoint)).toBeLessThan(1e-9);
  });

  it('imports nested groups, shared components, holes, loose edges, and root faces', () => {
    const result = importSkpToScene(makeModelBytes());
    const scene = result.scene;

    expect(scene.root.mesh.faces.size).toBe(1);
    expect(scene.root.children).toHaveLength(6);
    expect(result.groupCount).toBe(2);
    expect(result.componentCount).toBe(6);

    const group = scene.root.children.find((node) => node.name === 'Triangle Group');
    expect(group).toBeTruthy();
    expect(group!.definition.isComponent).toBe(false);
    expect(group!.mesh.faces.size).toBe(1);
    expect(group!.mesh.looseEdges).toHaveLength(2);
    expect(result.edgeCount).toBe(2);
    expect(group!.localTransform.elements[12]).toBeCloseTo(100, 6);
    expect(group!.localTransform.elements[13]).toBeCloseTo(10, 6);

    const hidden = scene.root.children.find((node) => node.name === 'Hidden Group');
    expect(hidden).toBeTruthy();
    expect(hidden!.visible).toBe(false);

    const panes = scene.root.children.filter((node) => node.name.startsWith('Panel '));
    expect(panes).toHaveLength(2);
    expect(panes[0].definition.isComponent).toBe(true);
    expect(panes[0].defId).toBe(panes[1].defId);
    expect(panes[0].mesh.faces.size).toBe(1);
    const paneFace = [...panes[0].mesh.faces.values()][0];
    expect(paneFace.loops).toHaveLength(2);
    expect(paneFace.loops[0]).toHaveLength(4);
    expect(paneFace.loops[1]).toHaveLength(4);
    expect(paneFace.materialId).toBeNull();
    expect(panes[0].localTransform.elements[12]).toBeCloseTo(10, 6);
    expect(panes[0].localTransform.elements[13]).toBeCloseTo(20, 6);
    expect(panes[0].localTransform.elements[14]).toBeCloseTo(30, 6);

    expect(panes[0].children).toHaveLength(1);
    expect(panes[1].children).toHaveLength(1);
    expect(panes[0].children[0].definition.isComponent).toBe(true);
    expect(panes[0].children[0].defId).toBe(panes[1].children[0].defId);
    expect(panes[0].children[0].localTransform.elements[12]).toBeCloseTo(5, 6);
    expect(panes[0].children[0].localTransform.elements[13]).toBeCloseTo(5, 6);

    const bolts = scene.root.children.filter((node) => node.name.startsWith('Bolt '));
    expect(bolts).toHaveLength(2);
    expect(bolts[0].defId).toBe(panes[0].children[0].defId);
    const paint = result.materials.find((material) => material.name === 'Paint');
    expect(paint?.kind).toBe('color');
    expect(paint?.color).toBe('#c82828');
    expect([...bolts[0].mesh.faces.values()][0].materialId).toBe(paint!.id);
  });

  it('imports solid colors, texture images, tile sizes, instance paint, and positioned UV maps', () => {
    const result = importSkpToScene(makeMaterialModelBytes());
    expect(result.materialCount).toBe(3);
    expect(result.textureCount).toBe(1);
    expect(result.materials).toHaveLength(3);
    const red = result.materials.find((material) => material.name === 'Red Paint');
    const blue = result.materials.find((material) => material.name === 'Blue Paint');
    const wood = result.materials.find((material) => material.name === 'Wood Floor');
    expect(red).toMatchObject({ kind: 'color', color: '#c82828' });
    expect(blue).toMatchObject({ kind: 'color', color: '#143cdc' });
    expect(wood).toMatchObject({ kind: 'texture', tileWidth: 60, tileHeight: 30, mimeType: 'image/png' });
    expect(wood!.image).toBeInstanceOf(Uint8Array);
    expect([...wood!.image!]).toEqual([...TEST_PNG]);
    expect(wood!.filename?.endsWith('.png')).toBe(true);

    const scene = result.scene;
    const rootFaces = [...scene.root.mesh.faces.values()];
    expect(rootFaces).toHaveLength(3);
    expect(rootFaces.map((face) => face.materialId)).toEqual([red!.id, wood!.id, red!.id]);

    const panel = scene.root.children.find((node) => node.name === 'Panel A')!;
    const panelFace = [...panel.mesh.faces.values()][0];
    expect(panelFace.materialId).toBe(wood!.id);
    expect(panelFace.uvTransform).toHaveLength(9);

    const paintedGroup = scene.root.children.find((node) => node.name === 'Painted Group')!;
    const paintedFace = [...paintedGroup.mesh.faces.values()][0];
    expect(paintedGroup.defaultMaterial).toBe(blue!.id);
    expect(paintedFace.materialId).toBeNull();
    expect(faceMaterial(paintedFace, paintedGroup)).toBe(blue!.id);

    const mixedGroup = scene.root.children.find((node) => node.name === 'Mixed Group')!;
    const mixedFace = [...mixedGroup.mesh.faces.values()][0];
    expect(mixedGroup.defaultMaterial).toBe(blue!.id);
    expect(mixedFace.materialId).toBe(red!.id);
    expect(faceMaterial(mixedFace, mixedGroup)).toBe(red!.id);

    const index = new ModelIndex(panel.mesh);
    const uvs = triUVs(index, new Set([panelFace.id]), wood!.tileWidth, wood!.tileHeight);
    const basis = faceUvBasis([0, 0, 1]);
    const tri = index.tris.find((item) => item.faceId === panelFace.id)!;
    const points = [tri.a, tri.b, tri.c];
    const expected = points.flatMap((point) =>
      computeFaceUv(
        [point.x, point.y, point.z],
        basis.xr,
        basis.yr,
        panelFace.uvTransform,
        wood!.tileWidth,
        wood!.tileHeight,
      ),
    );
    expect([...uvs]).toHaveLength(expected.length);
    for (let i = 0; i < expected.length; i++) expect(uvs[i]).toBeCloseTo(expected[i], 6);

    const reloaded = Scene.deserialize(scene.serialize());
    const reloadedPanel = reloaded.root.children.find((node) => node.name === 'Panel A')!;
    const reloadedFace = [...reloadedPanel.mesh.faces.values()][0];
    expect(reloadedFace.materialId).toBe(wood!.id);
    expect(reloadedFace.uvTransform).toEqual(panelFace.uvTransform);
  });

  it('computes tight bounds from visible geometry only', () => {
    const scene = new Scene();
    const visible = scene.addGroup(scene.root, 'Visible');
    const v0 = visible.mesh.addVertex({ x: 0, y: 0, z: 0 });
    const v1 = visible.mesh.addVertex({ x: 10, y: 0, z: 0 });
    const v2 = visible.mesh.addVertex({ x: 0, y: 10, z: 0 });
    visible.mesh.addFace([[v0, v1, v2]]);
    const hidden = scene.addGroup(scene.root, 'Hidden');
    const h0 = hidden.mesh.addVertex({ x: 1000, y: 0, z: 0 });
    const h1 = hidden.mesh.addVertex({ x: 1010, y: 0, z: 0 });
    const h2 = hidden.mesh.addVertex({ x: 1000, y: 10, z: 0 });
    hidden.mesh.addFace([[h0, h1, h2]]);
    hidden.visible = false;

    const bounds = visibleNodeBounds(scene.root);
    expect(bounds).not.toBeNull();
    expect(bounds!.min.x).toBeCloseTo(0, 6);
    expect(bounds!.min.y).toBeCloseTo(0, 6);
    expect(bounds!.max.x).toBeCloseTo(10, 6);
    expect(bounds!.max.y).toBeCloseTo(10, 6);
  });

  it('reports parsing and building progress while converting a model', () => {
    const events: SkpImportProgress[] = [];
    const result = importSkpToScene(makeModelBytes(), {
      onProgress: (progress) => events.push(progress),
    });

    expect(result.faceCount).toBeGreaterThan(0);
    expect(events[0].phase).toBe('parsing');
    expect(events.some((event) => event.phase === 'building' && event.fraction === 0)).toBe(true);
    const last = events[events.length - 1];
    expect(last.phase).toBe('building');
    expect(last.fraction).toBe(1);
  });

  it('reports intermediate face conversion progress for large models', () => {
    const builder = create();
    builder.addGroup((def) => {
      for (let i = 0; i < 600; i++) {
        const x = i * 2;
        def.addFace([
          [x, 0, 0],
          [x + 1, 0, 0],
          [x, 1, 0],
        ]);
      }
    });
    const events: SkpImportProgress[] = [];
    importSkpToScene(builder.toBytes(), { onProgress: (progress) => events.push(progress) });
    const building = events.filter((event) => event.phase === 'building');
    expect(
      building.some((event) => event.fraction !== null && event.fraction > 0 && event.fraction < 1),
    ).toBe(true);
    expect(building[building.length - 1].fraction).toBe(1);
  });

  it('preserves material opacity for colors, textures, groups and components', () => {
    const builder = create();
    const glass = builder.addMaterial('Glass', [160, 210, 255], 0.35);
    const opaque = builder.addMaterial('Opaque', [200, 40, 40]);
    const tint = builder.addTextureMaterialBytes('Tinted Glass', TEST_PNG, {
      width: 24,
      height: 12,
      opacity: 0.4,
    });
    builder.addGroup(
      (def) => {
        def.addFace([
          [0, 0, 0],
          [10, 0, 0],
          [0, 10, 0],
        ]);
      },
      { name: 'Glass Group', material: glass },
    );
    const panel = builder.addComponentDefinition('Panel', (def) => {
      def.addFace([
        [0, 0, 0],
        [4, 0, 0],
        [0, 4, 0],
      ]);
    });
    builder.addInstance(panel, { name: 'Glass Panel', translation: [20, 0, 0], material: glass });
    builder.addInstance(panel, { name: 'Opaque Panel', translation: [20, 10, 0], material: opaque });
    builder.addInstance(panel, { name: 'Tinted Panel', translation: [20, 20, 0], material: tint });
    builder.addFace(
      [
        [0, 0, 20],
        [12, 0, 20],
        [0, 12, 20],
      ],
      { material: tint },
    );

    const result = importSkpToScene(builder.toBytes());
    const glassMaterial = result.materials.find((material) => material.name === 'Glass')!;
    const opaqueMaterial = result.materials.find((material) => material.name === 'Opaque')!;
    const tintMaterial = result.materials.find((material) => material.name === 'Tinted Glass')!;
    expect(glassMaterial).toMatchObject({ kind: 'color', color: '#a0d2ff' });
    expect(glassMaterial.opacity).toBeCloseTo(0.35, 6);
    expect(opaqueMaterial.opacity).toBeCloseTo(1, 6);
    expect(tintMaterial).toMatchObject({ kind: 'texture' });
    expect(tintMaterial.opacity).toBeCloseTo(0.4, 6);

    const scene = result.scene;
    const glassGroup = scene.root.children.find((node) => node.name === 'Glass Group')!;
    const groupFace = [...glassGroup.mesh.faces.values()][0];
    expect(glassGroup.defaultMaterial).toBe(glassMaterial.id);
    expect(groupFace.materialId).toBeNull();
    expect(faceMaterial(groupFace, glassGroup)).toBe(glassMaterial.id);

    const glassPanel = scene.root.children.find((node) => node.name === 'Glass Panel')!;
    const glassPanelFace = [...glassPanel.mesh.faces.values()][0];
    expect(glassPanel.defaultMaterial).toBe(glassMaterial.id);
    expect(faceMaterial(glassPanelFace, glassPanel)).toBe(glassMaterial.id);

    const opaquePanel = scene.root.children.find((node) => node.name === 'Opaque Panel')!;
    expect(faceMaterial([...opaquePanel.mesh.faces.values()][0], opaquePanel)).toBe(opaqueMaterial.id);

    const tintedPanel = scene.root.children.find((node) => node.name === 'Tinted Panel')!;
    expect(tintedPanel.defaultMaterial).toBe(tintMaterial.id);
    expect(faceMaterial([...tintedPanel.mesh.faces.values()][0], tintedPanel)).toBe(tintMaterial.id);

    const rootFace = [...scene.root.mesh.faces.values()][0];
    expect(rootFace.materialId).toBe(tintMaterial.id);
    expect(faceMaterial(rootFace, scene.root)).toBe(tintMaterial.id);
  });

  it('keeps positioned UV mappings when faces are split, grouped, moved, and exploded', () => {
    const scene = new Scene();
    const mesh = scene.root.mesh;
    const points = [
      [12, 7, 5],
      [72, 7, 5],
      [72, 37, 5],
      [12, 37, 5],
    ];
    const ids = points.map(([x, y, z]) => mesh.addVertex({ x, y, z }));
    const uvTransform = [0.02, 0.014, 0.003, -0.005, 0.025, -0.004, 0.15, -0.3, 1];
    const faceId = mesh.addFace([ids], false, 1, 'mapped', uvTransform, true);

    const split = drawLineOnFace(mesh, faceId, new Vector3(30, 7, 5), new Vector3(30, 37, 5));
    expect(split.changed).toBe(true);
    expect(split.faceIds.length).toBeGreaterThan(1);
    for (const id of split.faceIds) {
      const face = mesh.faces.get(id)!;
      expect(face.materialId).toBe('mapped');
      expect(face.uvTransform).toEqual(uvTransform);
      expect(face.uvProjected).toBe(true);
    }

    const pieceBefore = faceCornerUvs(mesh, split.faceIds[0]);
    const group = scene.makeGroup(scene.root, {
      faces: [split.faceIds[0]],
      looseEdges: [],
      childIds: [],
    })!;
    const groupFace = [...group.mesh.faces.values()][0];
    expect(groupFace.uvProjected).toBe(true);
    expectSameUvSet(faceCornerUvs(group.mesh, groupFace.id), pieceBefore);

    group.localTransform = new Matrix4()
      .makeRotationZ(0.7)
      .multiply(new Matrix4().makeTranslation(15, -8, 4))
      .multiply(group.localTransform);
    expect(scene.explodeGroup(group)).toBe(true);
    const exploded = [...mesh.faces.values()].filter((face) => face.materialId === 'mapped');
    expect(exploded.length).toBe(2);
    const matches = exploded.some((face) => {
      const actual = faceCornerUvs(mesh, face.id);
      if (actual.length !== pieceBefore.length) return false;
      const sortPairs = (pairs: number[][]): number[][] =>
        [...pairs].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const a = sortPairs(actual);
      const e = sortPairs(pieceBefore);
      return a.every(
        (pair, index) =>
          Math.abs(pair[0] - e[index][0]) < 1e-6 && Math.abs(pair[1] - e[index][1]) < 1e-6,
      );
    });
    expect(matches).toBe(true);
  });

  it('keeps positioned UVs through 3D rotation and mirroring', () => {
    const source = new Scene();
    const mesh = source.root.mesh;
    const origin = new Vector3(5, -3, 2);
    const u = new Vector3(1, 0, 0);
    const v = new Vector3(0, 0.6, 0.8);
    const corners = [
      [0, 0],
      [40, 0],
      [40, 25],
      [0, 25],
    ].map(([a, b]) => origin.clone().addScaledVector(u, a).addScaledVector(v, b));
    const ids = corners.map((p) => mesh.addVertex({ x: p.x, y: p.y, z: p.z }));
    const faceId = mesh.addFace(
      [ids],
      false,
      1,
      'mapped',
      [0.03, 0.011, 0.004, -0.009, 0.021, -0.003, 0.2, -0.4, 1],
      true,
    );
    const expected = faceCornerUvs(mesh, faceId);
    const transforms = [
      new Matrix4()
        .makeTranslation(10, -20, 5)
        .multiply(new Matrix4().makeRotationY(-0.4))
        .multiply(new Matrix4().makeRotationX(0.9)),
      new Matrix4()
        .makeTranslation(-6, 4, 9)
        .multiply(new Matrix4().makeRotationZ(1.1))
        .multiply(new Matrix4().makeScale(-1, 1, 1)),
    ];
    for (const transform of transforms) {
      const target = new Model();
      const newIds = mergeModelInto(target, mesh, transform);
      expect(newIds).toHaveLength(1);
      const face = target.faces.get(newIds[0])!;
      expect(face.materialId).toBe('mapped');
      expect(face.uvProjected).toBe(true);
      expectSameUvSet(faceCornerUvs(target, face.id), expected);
    }
  });

  it('rejects a file that is not a SketchUp model', () => {
    expect(() => importSkpToScene(new Uint8Array([1, 2, 3, 4]))).toThrow();
  });
});
