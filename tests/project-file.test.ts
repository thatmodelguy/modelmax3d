import { describe, expect, it, vi } from 'vitest';
import { Matrix4, Texture, TextureLoader, Vector3 } from 'three';
import {
  PROJECT_SAVE_CHUNK_BYTES,
  collectProjectPaletteData,
  projectFileChunks,
} from '../src/app/projectFiles';
import { TexturePalette } from '../src/view/textures';
import { arcPoints } from '../src/core/arc';
import { addBox } from '../src/core/ops';
import {
  PROJECT_FORMAT,
  PROJECT_VERSION,
  buildProjectFile,
  bytesToBase64,
  parseProjectFile,
  type ProjectColorData,
  type ProjectTextureData,
} from '../src/core/projectFile';
import { Model } from '../src/core/model';
import { Scene } from '../src/core/scene';

const V3 = (x: number, y: number, z: number) => new Vector3(x, y, z);

function addCube(mesh: Model, size: number): void {
  addBox(mesh, new Vector3(), new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1), size, size, size);
  mesh.prune();
}

function makeProjectScene(): Scene {
  const scene = new Scene();
  const outer = scene.addGroup(scene.root, 'Outer Group');
  outer.localTransform = new Matrix4().makeTranslation(12, -4, 7);
  outer.defaultMaterial = 'color-red';
  addCube(outer.mesh, 10);
  const inner = scene.addGroup(outer, 'Inner Group');
  inner.localTransform = new Matrix4().makeTranslation(0, 0, 5);
  inner.visible = false;
  addCube(inner.mesh, 4);
  const definition = scene.createDefinition('Chair', true, new Model());
  addCube(definition.mesh, 8);
  const chair = scene.addComponentInstance(scene.root, definition.defId, {
    name: 'Chair A',
    localTransform: new Matrix4().makeTranslation(40, 0, 0),
  })!;
  chair.array_modifier = { enabled: true, count: 3, end_offset: new Vector3(24, 0, 0) };
  chair.isLocked = true;
  const post = scene.addGroup(scene.root, 'Post');
  addCube(post.mesh, 2);
  post.array_modifier = { enabled: true, count: 2, end_offset: new Vector3(0, 6, 0) };
  return scene;
}

describe('project files', () => {
  it('round-trips the scene, groups, components, transforms and visibility', () => {
    const scene = makeProjectScene();
    const before = scene.serialize();
    const text = buildProjectFile(scene, 'My Room');
    const parsed = parseProjectFile(text);
    expect(parsed.name).toBe('My Room');
    expect(parsed.scene.serialize()).toBe(before);
    expect(parsed.textures).toEqual([]);
  });

  it('splits old loose lines where an arc end touches them when opening a project', () => {
    const scene = new Scene();
    const m = scene.root.mesh;
    const bottom = m.addVertex(V3(0, 0, 0));
    const corner = m.addVertex(V3(0, 0, 48));
    const right = m.addVertex(V3(48, 0, 48));
    m.addLooseEdge(bottom, corner);
    m.addLooseEdge(corner, right);
    const pts = arcPoints(V3(0, 0, 24), V3(24, 0, 48), -8, V3(0, 1, 0), 4);
    const arcIds = pts.map((p) => m.addVertex(p));
    for (let i = 0; i + 1 < arcIds.length; i++) m.addLooseEdge(arcIds[i], arcIds[i + 1]);
    m.prune();
    expect(m.looseEdges).toHaveLength(6);

    const parsed = parseProjectFile(buildProjectFile(scene, 'Old Arc'));
    const mesh = parsed.scene.root.mesh;
    expect(mesh.looseEdges).toHaveLength(8);
    const start = [...mesh.vertices.values()].find(
      (v) => Math.hypot(v.x, v.y, v.z - 24) < 1e-4,
    )!;
    expect(mesh.looseEdges.filter(([a, b]) => a === start.id || b === start.id)).toHaveLength(3);
  });

  it('does not store texture images in a project file', () => {
    const scene = makeProjectScene();
    const before = scene.serialize();
    const images: Record<string, Uint8Array> = {
      baseColor: new Uint8Array([1, 2, 3, 250, 251, 252]),
      normal: new Uint8Array([9, 8, 7]),
    };
    const textures: ProjectTextureData[] = [
      {
        id: 'tex-1',
        name: 'Brick Wall',
        category: 'Brick',
        tileWidth: 24,
        tileHeight: 12,
        lockTile: false,
        files: {
          baseColor: { type: 'image/png', data: bytesToBase64(images.baseColor) },
          normal: { type: 'image/png', data: bytesToBase64(images.normal) },
        },
      },
    ];
    const text = buildProjectFile(scene, 'Textured', textures);
    const parsed = parseProjectFile(text);
    expect(parsed.name).toBe('Textured');
    expect(parsed.textures).toEqual([]);
    expect(parsed.scene.serialize()).toBe(before);
    expect(text).not.toContain(bytesToBase64(images.baseColor));
    expect(text).not.toContain(bytesToBase64(images.normal));
  });

  it('stores and restores custom palette colors and drops invalid ones', () => {
    const scene = new Scene();
    const colors: ProjectColorData[] = [
      { id: 'skp-material-10', name: 'Paint', color: '#c82828' },
      { id: 'color-blue', name: 'Blue', color: '#2563eb' },
    ];
    const parsed = parseProjectFile(buildProjectFile(scene, 'Painted', [], colors));
    expect(parsed.colors).toEqual(colors);
    const data = {
      format: PROJECT_FORMAT,
      version: PROJECT_VERSION,
      name: 'Mixed',
      scene: JSON.parse(scene.serialize()),
      colors: [
        { id: 'good', name: 'Good', color: '#ABCDEF' },
        { id: 'bad-color', name: 'Bad', color: 'red' },
        { id: '', name: 'Empty', color: '#123456' },
        { id: 'good', name: 'Duplicate', color: '#000000' },
        null,
      ],
    };
    const parsedMixed = parseProjectFile(JSON.stringify(data));
    expect(parsedMixed.colors).toEqual([{ id: 'good', name: 'Good', color: '#abcdef' }]);
  });

  it('drops invalid texture entries but keeps valid ones', () => {
    const scene = new Scene();
    const data = {
      format: PROJECT_FORMAT,
      version: PROJECT_VERSION,
      name: 'Mixed',
      scene: JSON.parse(scene.serialize()),
      textures: [
        { id: 'missing-base', name: 'Bad', tileWidth: 24, tileHeight: 24, lockTile: true, files: {} },
        {
          id: 'good',
          name: 'Wood',
          tileWidth: 24,
          tileHeight: 24,
          lockTile: true,
          files: { baseColor: { type: 'image/png', data: bytesToBase64(new Uint8Array([5, 6])) } },
        },
        null,
      ],
    };
    const parsed = parseProjectFile(JSON.stringify(data));
    expect(parsed.textures).toHaveLength(1);
    expect(parsed.textures[0].id).toBe('good');
  });

  it('drops corrupt base64 texture maps and duplicate texture ids', () => {
    const scene = new Scene();
    const firstBytes = bytesToBase64(new Uint8Array([1, 2, 3]));
    const secondBytes = bytesToBase64(new Uint8Array([9, 8]));
    const data = {
      format: PROJECT_FORMAT,
      version: PROJECT_VERSION,
      name: 'Corrupt',
      scene: JSON.parse(scene.serialize()),
      textures: [
        {
          id: 'bad',
          name: 'Bad Base64',
          tileWidth: 24,
          tileHeight: 24,
          lockTile: true,
          files: { baseColor: { type: 'image/png', data: 'not base64!' } },
        },
        {
          id: 'partial',
          name: 'Partial',
          tileWidth: 12,
          tileHeight: 12,
          lockTile: true,
          files: {
            baseColor: { type: 'image/png', data: firstBytes },
            normal: { type: 'image/png', data: '***' },
          },
        },
        {
          id: 'partial',
          name: 'Duplicate',
          tileWidth: 24,
          tileHeight: 24,
          lockTile: true,
          files: { baseColor: { type: 'image/png', data: secondBytes } },
        },
      ],
    };
    const parsed = parseProjectFile(JSON.stringify(data));
    expect(parsed.textures).toHaveLength(1);
    expect(parsed.textures[0].id).toBe('partial');
    expect(parsed.textures[0].name).toBe('Partial');
    expect(parsed.textures[0].files.baseColor?.data).toBe(firstBytes);
    expect(parsed.textures[0].files.normal).toBeUndefined();
  });

  it('streams a project file in pieces that match the single-pass file text', async () => {
    const loadSpy = vi.spyOn(TextureLoader.prototype, 'load').mockReturnValue(new Texture());
    try {
      const scene = makeProjectScene();
      const palette = new TexturePalette();
      const base = new Uint8Array(PROJECT_SAVE_CHUNK_BYTES + 1001);
      for (let i = 0; i < base.length; i++) base[i] = (i * 31 + 7) % 256;
      const normal = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9]);
      palette.addTexture({
        kind: 'texture',
        id: 'tex-stream',
        name: 'Big "Quoted" Texture',
        category: 'Test',
        tileWidth: 24,
        tileHeight: 12,
        lockTile: false,
        urls: { baseColor: 'blob:base', normal: 'blob:normal' },
        files: {
          baseColor: new Blob([base], { type: 'image/png' }),
          normal: new Blob([normal], { type: 'image/png' }),
        },
        opacity: 0.5,
        tint: '#AABBCC',
        cutout: true,
      });
      palette.addColor({ kind: 'color', id: 'color-custom', name: 'Custom', color: '#123456', opacity: 0.5 });

      const chunks: string[] = [];
      for await (const chunk of projectFileChunks(scene, 'Stream "Test"', palette)) chunks.push(chunk);
      expect(chunks.length).toBeGreaterThan(3);
      const streamed = chunks.join('');
      const { textures, colors } = await collectProjectPaletteData(palette);
      expect(textures).toEqual([]);
      const built = buildProjectFile(scene, 'Stream _Test_', [], colors);
      expect(streamed).toBe(built);
      expect(streamed.length).toBeLessThan(base.length);
      expect(streamed).not.toContain('blob:base');

      const parsed = parseProjectFile(streamed);
      expect(parsed.name).toBe('Stream _Test_');
      expect(parsed.scene.serialize()).toBe(scene.serialize());
      expect(parsed.textures).toEqual([]);
      expect(parsed.colors).toEqual(colors);
    } finally {
      loadSpy.mockRestore();
    }
  });

  it('stores and restores colorized texture tints and drops invalid ones', () => {
    const scene = new Scene();
    const base64 = bytesToBase64(new Uint8Array([1, 2, 3]));
    const textures: ProjectTextureData[] = [
      {
        id: 'tex-tinted',
        name: 'Tinted',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: true,
        tint: '#FFCC00',
        files: { baseColor: { type: 'image/png', data: base64 } },
      },
    ];
    expect(parseProjectFile(buildProjectFile(scene, 'Tinted', textures)).textures).toEqual([]);
    const legacy = parseProjectFile(
      JSON.stringify({
        format: PROJECT_FORMAT,
        version: PROJECT_VERSION,
        name: 'Tinted',
        scene: JSON.parse(scene.serialize()),
        textures,
      }),
    );
    expect(legacy.textures[0].tint).toBe('#ffcc00');

    const data = {
      format: PROJECT_FORMAT,
      version: PROJECT_VERSION,
      name: 'Bad tint',
      scene: JSON.parse(scene.serialize()),
      textures: [
        {
          id: 'tex-bad-tint',
          name: 'Bad Tint',
          tileWidth: 24,
          tileHeight: 24,
          lockTile: true,
          tint: 'yellow',
          files: { baseColor: { type: 'image/png', data: base64 } },
        },
      ],
    };
    const parsedBad = parseProjectFile(JSON.stringify(data));
    expect(parsedBad.textures[0].tint).toBeUndefined();
  });

  it('stores and restores material opacity and clamps invalid values', () => {
    const scene = new Scene();
    const textures: ProjectTextureData[] = [
      {
        id: 'tex-tint',
        name: 'Tinted Glass',
        tileWidth: 24,
        tileHeight: 24,
        lockTile: true,
        opacity: 0.4,
        files: {
          baseColor: { type: 'image/png', data: bytesToBase64(new Uint8Array([1, 2, 3])) },
        },
      },
    ];
    const colors: ProjectColorData[] = [
      { id: 'skp-material-1', name: 'Glass', color: '#a0d2ff', opacity: 0.35 },
      { id: 'skp-material-2', name: 'Clear', color: '#ffffff' },
    ];
    const parsed = parseProjectFile(buildProjectFile(scene, 'Glass', textures, colors));
    expect(parsed.textures).toEqual([]);
    expect(parsed.colors).toEqual(colors);
    const legacy = parseProjectFile(
      JSON.stringify({
        format: PROJECT_FORMAT,
        version: PROJECT_VERSION,
        name: 'Glass',
        scene: JSON.parse(scene.serialize()),
        textures,
        colors,
      }),
    );
    expect(legacy.textures).toEqual(textures);

    const data = {
      format: PROJECT_FORMAT,
      version: PROJECT_VERSION,
      name: 'Clamped',
      scene: JSON.parse(scene.serialize()),
      textures: [{ ...textures[0], opacity: 2 }],
      colors: [
        { id: 'high', name: 'High', color: '#ffffff', opacity: 9 },
        { id: 'low', name: 'Low', color: '#000000', opacity: -4 },
        { id: 'bad', name: 'Bad', color: '#123456', opacity: 'wide' },
      ],
    };
    const parsedClamped = parseProjectFile(JSON.stringify(data));
    expect(parsedClamped.textures[0].opacity).toBe(1);
    expect(parsedClamped.colors).toEqual([
      { id: 'high', name: 'High', color: '#ffffff', opacity: 1 },
      { id: 'low', name: 'Low', color: '#000000', opacity: 0 },
      { id: 'bad', name: 'Bad', color: '#123456' },
    ]);
  });

  it('rejects files that are not valid project files', () => {
    expect(() => parseProjectFile('not json')).toThrow('not valid JSON');
    expect(() => parseProjectFile('[]')).toThrow('not a Model Max 3-D project');
    expect(() => parseProjectFile(JSON.stringify({ format: 'other', version: 1, scene: {} }))).toThrow(
      'not a Model Max 3-D project',
    );
    expect(() =>
      parseProjectFile(JSON.stringify({ format: PROJECT_FORMAT, version: 99, scene: {} })),
    ).toThrow('version is not supported');
    expect(() =>
      parseProjectFile(JSON.stringify({ format: PROJECT_FORMAT, version: PROJECT_VERSION, scene: {} })),
    ).toThrow('model data is damaged');
  });
});
