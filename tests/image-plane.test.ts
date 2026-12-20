import { afterEach, describe, expect, it, vi } from 'vitest';
import { Texture, TextureLoader, Vector3 } from 'three';
import { App } from '../src/app';
import { ImageTool } from '../src/tools/image';
import {
  buildImagePlaneModel,
  imagePlaneCorners,
  imagePlaneFrame,
  imagePlaneNormal,
  imagePlaneSize,
  type ImagePlaneOrientation,
} from '../src/core/imagePlane';
import { ModelIndex } from '../src/core/indexing';
import { triCornerUVs } from '../src/core/meshGeometry';
import {
  buildProjectFile,
  parseProjectFile,
} from '../src/core/projectFile';
import { Scene } from '../src/core/scene';
import { TexturePalette } from '../src/view/textures';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function faceUvBounds(model: ReturnType<typeof buildImagePlaneModel>, width: number, height: number) {
  const index = new ModelIndex(model);
  const face = [...model.faces.values()][0];
  const vertexUvs = new Map<number, { x: number; y: number }>();
  const tris = index.tris.filter((tri) => tri.faceId === face.id);
  for (const tri of tris) {
    const uv = triCornerUVs(index, tri, width, height);
    [tri.va, tri.vb, tri.vc].forEach((vertexId, i) => {
      vertexUvs.set(vertexId, { x: uv[i * 2], y: uv[i * 2 + 1] });
    });
  }
  return { index, face, vertexUvs };
}

describe('image reference planes', () => {
  it('uses a physical image size from the natural pixel aspect ratio', () => {
    expect(imagePlaneSize(1600, 900, 48)).toEqual({ width: 48, height: 27 });
    expect(imagePlaneSize(600, 1200, 24)).toEqual({ width: 24, height: 48 });
    expect(imagePlaneSize(0, 100, 36)).toEqual({ width: 36, height: 36 });
    expect(imagePlaneSize(100, 100, -4)).toEqual({ width: 48, height: 48 });
    expect(imagePlaneSize(100, 100, 999999).width).toBe(10000);
  });

  it('builds right-handed upright frames for every orientation', () => {
    const cases: Array<[ImagePlaneOrientation, Vector3, Vector3, Vector3]> = [
      ['flat', V(0, 0, 1), V(1, 0, 0), V(0, 1, 0)],
      ['vertical-xz', V(0, -1, 0), V(1, 0, 0), V(0, 0, 1)],
      ['vertical-yz', V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)],
    ];
    for (const [orientation, normal, u, v] of cases) {
      const frame = imagePlaneFrame(imagePlaneNormal(orientation));
      expect(frame.normal.x).toBeCloseTo(normal.x, 6);
      expect(frame.normal.y).toBeCloseTo(normal.y, 6);
      expect(frame.normal.z).toBeCloseTo(normal.z, 6);
      expect(frame.u.x).toBeCloseTo(u.x, 6);
      expect(frame.u.y).toBeCloseTo(u.y, 6);
      expect(frame.u.z).toBeCloseTo(u.z, 6);
      expect(frame.v.x).toBeCloseTo(v.x, 6);
      expect(frame.v.y).toBeCloseTo(v.y, 6);
      expect(frame.v.z).toBeCloseTo(v.z, 6);
      expect(frame.u.clone().cross(frame.v).dot(frame.normal)).toBeCloseTo(1, 6);
    }
    const matched = imagePlaneNormal('face', V(0, 1, 1));
    expect(matched.x).toBe(0);
    expect(matched.y).toBeCloseTo(Math.SQRT1_2, 6);
    expect(matched.z).toBeCloseTo(Math.SQRT1_2, 6);
    expect(imagePlaneNormal('face', null)).toEqual(V(0, 0, 1));
  });

  it('maps an image exactly once across the plane, upright from every view', () => {
    const width = 48;
    const height = 27;
    const center = V(12, -6, 30);
    const orientations: ImagePlaneOrientation[] = [
      'flat',
      'vertical-xz',
      'vertical-yz',
      'face',
    ];
    for (const orientation of orientations) {
      const normal =
        orientation === 'face' ? V(0.4, 0.7, 0.5) : imagePlaneNormal(orientation);
      const model = buildImagePlaneModel({
        materialId: 'image-plane-test',
        width,
        height,
        normal,
        center,
      });
      expect(model.faces.size).toBe(1);
      expect(model.vertices.size).toBe(4);
      const { index, face, vertexUvs } = faceUvBounds(model, width, height);
      expect(face.uvTransform).toHaveLength(9);
      expect(index.faces.get(face.id)!.normal.dot(normal.clone().normalize())).toBeCloseTo(1, 6);
      const loop = face.loops[0];
      const corners = imagePlaneCorners(center, width, height, normal);
      // Bottom-left, bottom-right, top-right, top-left get the four image corners.
      const expected = [
        { x: 0, y: 0 },
        { x: 1, y: 0 },
        { x: 1, y: 1 },
        { x: 0, y: 1 },
      ];
      loop.forEach((vertexId, i) => {
        const p = model.position(vertexId);
        expect(p.distanceTo(corners[i])).toBeLessThan(1e-5);
        const uv = vertexUvs.get(vertexId)!;
        expect(uv.x).toBeCloseTo(expected[i].x, 5);
        expect(uv.y).toBeCloseTo(expected[i].y, 5);
      });
    }
  });

  it('keeps the image upright on a vertical plane and flat on the ground', () => {
    const upright = buildImagePlaneModel({
      materialId: 'tex',
      width: 48,
      height: 24,
      normal: imagePlaneNormal('vertical-xz'),
    });
    const corners = [...upright.vertices.values()].map((v) => V(v.x, v.y, v.z));
    const maxY = Math.max(...corners.map((p) => p.y));
    const minY = Math.min(...corners.map((p) => p.y));
    expect(maxY - minY).toBeLessThan(1e-5);
    const maxZ = Math.max(...corners.map((p) => p.z));
    const minZ = Math.min(...corners.map((p) => p.z));
    expect(maxZ - minZ).toBeCloseTo(24, 5);
    const minX = Math.min(...corners.map((p) => p.x));
    const maxX = Math.max(...corners.map((p) => p.x));
    expect(maxX - minX).toBeCloseTo(48, 5);
  });

  it('renders both sides and supports alpha cutout for an image texture', () => {
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    const palette = new TexturePalette();
    const file = new Blob(['png'], { type: 'image/png' });
    try {
    const entry = palette.addTexture({
      kind: 'texture',
      id: 'image-plane-1',
      name: 'Reference',
      category: 'Reference Images',
      tileWidth: 48,
      tileHeight: 27,
      lockTile: false,
      urls: { baseColor: 'blob:image' },
      files: { baseColor: file },
      opacity: 0.6,
      doubleSided: true,
      cutout: true,
    });
    expect(entry.material.side).toBe(2); // THREE.DoubleSide
    expect(entry.material.alphaTest).toBeGreaterThan(0);
    expect(entry.material.transparent).toBe(true);
    expect(entry.material.depthWrite).toBe(false);
    expect(entry.doubleSided).toBe(true);
    expect(entry.cutout).toBe(true);

    const opaqueCutout = palette.addTexture({
      kind: 'texture',
      id: 'image-plane-2',
      name: 'Sticker',
      tileWidth: 24,
      tileHeight: 24,
      lockTile: false,
      urls: { baseColor: 'blob:image2' },
      files: { baseColor: file },
      doubleSided: true,
      cutout: true,
    });
    expect(opaqueCutout.material.side).toBe(2);
    expect(opaqueCutout.material.alphaTest).toBeGreaterThan(0);
    expect(opaqueCutout.material.transparent).toBe(false);
    expect(opaqueCutout.material.depthWrite).toBe(true);
    palette.dispose();
    } finally {
      loadSpy.mockRestore();
    }
  });

  it('previews and places an image plane group at the snap point with the chosen options', () => {
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    const scene = new Scene();
    const palette = new TexturePalette();
    const state = {
      preview: null as Vector3[] | null,
      tip: null as string | null,
      hint: '',
      flash: '',
      selectedId: null as number | null,
      snap: {
        point: V(10, 20, 30),
        kind: 'face',
        label: 'On Face',
        faceId: 7,
        normal: V(0, 1, 0),
        screen: { x: 0, y: 0 },
      },
      activeTool: { id: 'image' } as { id: string },
    };
    const app = Object.create(App.prototype) as App;
    const raw = app as unknown as Record<string, unknown>;
    const file = new Blob(['png'], { type: 'image/png' });
    Object.assign(raw, {
      activeTool: state.activeTool,
      pendingImage: {
        name: 'floor-plan.png',
        file,
        url: 'blob:floor-plan',
        naturalWidth: 1600,
        naturalHeight: 900,
      },
      scene,
      palette,
      imageOrientationInput: { value: 'face' },
      imageWidthInput: { valueAsNumber: 24 },
      imagePlaneWidth: 24,
      imageOpacityInput: { valueAsNumber: 60 },
      imageCutoutInput: { checked: true },
      imageOpacityValueEl: { textContent: '' },
      view: {
        setPreviewPolygon(points: Vector3[] | null) {
          state.preview = points ? points.map((p) => p.clone()) : null;
        },
      },
      snap: () => state.snap,
      showSnap() {},
      hideSnap() {},
      showTip(text: string) {
        state.tip = text;
      },
      hideTip() {
        state.tip = null;
      },
      commitScene(_label: string, fn: (target: Scene) => void): boolean {
        const before = scene.serialize();
        const next = scene.clone();
        fn(next);
        if (next.serialize() === before) return false;
        (raw as { scene: Scene }).scene = next;
        return true;
      },
      setTool(id: string) {
        state.activeTool = { id };
      },
      selectGroupNode(id: number) {
        state.selectedId = id;
      },
      updateTexturePaletteUI() {},
      ensureCustomCategory(category: string) {
        return category;
      },
      removePaletteEntry(id: string) {
        palette.remove(id);
      },
      showHint(text: string) {
        state.hint = text;
      },
      flash(text: string) {
        state.flash = text;
      },
    });

    const tool = new ImageTool();
    tool.onMove(app);
    expect(state.preview).not.toBeNull();
    expect(state.preview).toHaveLength(4);
    expect(state.tip).toBe('24" × 13.5"');
    const center = state.preview!.reduce((sum, p) => sum.add(p), new Vector3()).multiplyScalar(0.25);
    expect(center.distanceTo(V(10, 20, 30))).toBeLessThan(1e-6);
    // Match hovered face (+Y) makes a vertical plane facing +Y.
    for (const p of state.preview!) expect(p.y).toBeCloseTo(20, 5);
    expect(Math.max(...state.preview!.map((p) => p.z)) - Math.min(...state.preview!.map((p) => p.z))).toBeCloseTo(13.5, 5);

    tool.onPointerDown(app);
    expect(state.flash).toBe('');
    expect(state.activeTool.id).toBe('select');
    const current = (raw as { scene: Scene }).scene;
    expect(current.root.children).toHaveLength(1);
    const node = current.root.children[0];
    expect(node.name).toBe('Image: floor-plan');
    expect(state.selectedId).toBe(node.id);
    expect(node.localTransform.elements[12]).toBeCloseTo(10, 6);
    expect(node.localTransform.elements[13]).toBeCloseTo(20, 6);
    expect(node.localTransform.elements[14]).toBeCloseTo(30, 6);
    expect(node.mesh.faces.size).toBe(1);
    const face = [...node.mesh.faces.values()][0];
    expect(face.materialId).toMatch(/^image-plane-/);
    expect(face.uvTransform).toHaveLength(9);
    expect(node.mesh.faceNormal(face).dot(V(0, 1, 0))).toBeCloseTo(1, 6);
    const entry = palette.entries.get(face.materialId!);
    expect(entry?.kind).toBe('texture');
    if (entry?.kind === 'texture') {
      expect(entry.category).toBe('Reference Images');
      expect(entry.tileWidth).toBe(24);
      expect(entry.tileHeight).toBe(13.5);
      expect(entry.opacity).toBeCloseTo(0.6, 6);
      expect(entry.doubleSided).toBe(true);
      expect(entry.cutout).toBe(true);
      expect(entry.material.side).toBe(2);
      expect(entry.material.alphaTest).toBeGreaterThan(0);
    }
    expect((raw as { pendingImage: unknown }).pendingImage).toBeNull();
    expect(state.hint).toContain('Imported "floor-plan"');
    loadSpy.mockRestore();
  });

  it('reads an image file, starts the image tool and revokes the URL on cancel', async () => {
    class FakeImage {
      naturalWidth = 1200;
      naturalHeight = 600;
      width = 1200;
      height = 600;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      set src(_value: string) {
        queueMicrotask(() => this.onload?.());
      }
    }
    vi.stubGlobal('Image', FakeImage);
    const createSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:new-image');
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const scene = new Scene();
    const state = {
      activeTool: { id: 'select' } as { id: string },
      hint: '',
      previewCleared: false,
      polygon: null as Vector3[] | null,
    };
    const app = Object.create(App.prototype) as App;
    const raw = app as unknown as Record<string, unknown>;
    const imageTool = new ImageTool();
    const selectTool = {
      id: 'select',
      name: 'Select',
      measurementLabel: null,
      hint: 'Ready',
      onMove() {},
      onPointerDown() {},
    };
    Object.assign(raw, {
      activeTool: state.activeTool,
      pendingImage: null,
      scene,
      tools: { select: selectTool, image: imageTool },
      imageOrientationInput: { value: 'flat' },
      imageWidthInput: { valueAsNumber: 36 },
      imagePlaneWidth: 36,
      imageOpacityInput: { valueAsNumber: 100 },
      imageCutoutInput: { checked: false },
      imageOpacityValueEl: { textContent: '' },
      view: {
        setPreviewPolygon(points: Vector3[] | null) {
          state.polygon = points;
          if (points === null) state.previewCleared = true;
        },
      },
      snap: () => null,
      showSnap() {},
      hideSnap() {},
      showTip() {},
      hideTip() {},
      setTool(id: string) {
        state.activeTool = { id: id === 'image' ? 'image' : 'select' };
        (raw as { activeTool: unknown }).activeTool = state.activeTool;
      },
      showHint(text: string) {
        state.hint = text;
      },
      flash() {},
    });

    const file = Object.assign(new Blob(['jpeg'], { type: 'image/jpeg' }), { name: 'plan.jpg' }) as File;
    expect(await app.startImageImport(file)).toBe(true);
    expect(createSpy).toHaveBeenCalledWith(file);
    expect(state.activeTool.id).toBe('image');
    const pending = (raw as { pendingImage: { name: string; naturalWidth: number; naturalHeight: number } }).pendingImage;
    expect(pending.name).toBe('plan.jpg');
    expect(pending.naturalWidth).toBe(1200);
    expect(pending.naturalHeight).toBe(600);
    expect(state.hint).toContain('plan.jpg');

    app.cancelImagePlacement();
    expect(revokeSpy).toHaveBeenCalledWith('blob:new-image');
    expect((raw as { pendingImage: unknown }).pendingImage).toBeNull();
    expect(state.activeTool.id).toBe('select');
    expect(state.previewCleared).toBe(true);
  });

  it('clears the pending image and revokes its URL when placement fails', () => {
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    const revokeSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const scene = new Scene();
    const palette = new TexturePalette();
    const state = {
      activeTool: { id: 'image' } as { id: string },
      preview: [] as Vector3[] | null,
      flash: '',
      snap: {
        point: V(1, 2, 3),
        kind: 'face',
        label: 'On Face',
        faceId: 1,
        normal: V(0, 0, 1),
        screen: { x: 0, y: 0 },
      },
    };
    const app = Object.create(App.prototype) as App;
    const raw = app as unknown as Record<string, unknown>;
    const file = new Blob(['png'], { type: 'image/png' });
    Object.assign(raw, {
      activeTool: state.activeTool,
      pendingImage: {
        name: 'bad.png',
        file,
        url: 'blob:failed-image',
        naturalWidth: 100,
        naturalHeight: 50,
      },
      scene,
      palette,
      imageOrientationInput: { value: 'flat' },
      imagePlaneWidth: 24,
      imageOpacityInput: { valueAsNumber: 100 },
      imageCutoutInput: { checked: false },
      view: {
        setPreviewPolygon(points: Vector3[] | null) {
          state.preview = points;
        },
      },
      snap: () => state.snap,
      showSnap() {},
      hideSnap() {},
      showTip() {},
      hideTip() {},
      commitScene() {
        return false;
      },
      setTool(id: string) {
        state.activeTool = { id };
        (raw as { activeTool: unknown }).activeTool = state.activeTool;
      },
      updateTexturePaletteUI() {},
      ensureCustomCategory(category: string) {
        return category;
      },
      flash(text: string) {
        state.flash = text;
      },
    });

    try {
      app.commitImageAtCursor();
      expect((raw as { pendingImage: unknown }).pendingImage).toBeNull();
      expect(palette.entries.size).toBe(0);
      expect(revokeSpy).toHaveBeenCalledWith('blob:failed-image');
      expect(state.activeTool.id).toBe('select');
      expect(state.preview).toBeNull();
      expect(state.flash).toBe('Could not place the image.');
    } finally {
      palette.dispose();
      loadSpy.mockRestore();
      revokeSpy.mockRestore();
    }
  });

  it('stores reference image planes in a project file with cutout settings', () => {
    const scene = new Scene();
    const node = scene.addGroup(scene.root, 'Image: Reference');
    node.definition.mesh = buildImagePlaneModel({
      materialId: 'image-plane-abc',
      width: 48,
      height: 27,
      normal: imagePlaneNormal('vertical-xz'),
      center: V(10, 20, 30),
    });
    const text = buildProjectFile(scene, 'refs', [
      {
        id: 'image-plane-abc',
        name: 'Reference',
        category: 'Reference Images',
        tileWidth: 48,
        tileHeight: 27,
        lockTile: false,
        opacity: 0.75,
        doubleSided: true,
        cutout: true,
        files: { baseColor: { type: 'image/png', data: 'iVBORw0KGgo=' } },
      },
    ]);
    const parsed = parseProjectFile(text);
    expect(parsed.textures).toHaveLength(1);
    expect(parsed.textures[0].doubleSided).toBe(true);
    expect(parsed.textures[0].cutout).toBe(true);
    expect(parsed.textures[0].opacity).toBe(0.75);
    const restored = parsed.scene.findGroup(node.id)!;
    expect(restored.mesh.faces.size).toBe(1);
    const face = [...restored.mesh.faces.values()][0];
    expect(face.materialId).toBe('image-plane-abc');
    expect(face.uvTransform).toHaveLength(9);
  });
});
