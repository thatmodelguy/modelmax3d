import { describe, expect, it } from 'vitest';
import { Color, Matrix4, PerspectiveCamera, Vector3 } from 'three';
import { bevelEdges } from '../src/core/bevel';
import { projectToScreen, type Viewport } from '../src/core/infer';
import { ModelIndex, edgeFade } from '../src/core/indexing';
import { Model } from '../src/core/model';
import { addBox, addLooseEdge } from '../src/core/ops';
import { pickEdge } from '../src/core/selection';
import {
  edgeRenderData,
  selectedEdgePositions,
  themeEdgeRenderData,
  selectedEdgeRenderData,
  transformTrianglesForRender,
  triNormals,
  triPositions,
} from '../src/view/geometry';

const V = (x: number, y: number, z: number) => new Vector3(x, y, z);

function makeBox(w = 24, d = 36, h = 48): Model {
  const m = new Model();
  addBox(m, V(0, 0, 0), V(1, 0, 0), V(0, 1, 0), V(0, 0, 1), w, d, h);
  m.prune();
  return m;
}

/** Two quads that meet along the ridge from (0, 0, h) to (1, 0, h). Each side runs 1 unit. */
function makeRoof(h: number, smooth: boolean, smoothness = 1): Model {
  const m = new Model();
  const r0 = m.addVertex(V(0, 0, h));
  const r1 = m.addVertex(V(1, 0, h));
  const l0 = m.addVertex(V(0, -1, 0));
  const l1 = m.addVertex(V(1, -1, 0));
  const q0 = m.addVertex(V(0, 1, 0));
  const q1 = m.addVertex(V(1, 1, 0));
  m.addFace([[r0, l0, l1, r1]], smooth, smoothness);
  m.addFace([[r0, r1, q1, q0]], smooth, smoothness);
  m.prune();
  return m;
}

function vertexId(model: Model, x: number, y: number, z: number): number {
  for (const v of model.vertices.values()) {
    if (Math.hypot(v.x - x, v.y - y, v.z - z) < 1e-4) return v.id;
  }
  throw new Error(`vertex (${x}, ${y}, ${z}) not found`);
}

interface CornerNormal {
  faceId: number;
  point: Vector3;
  normal: Vector3;
}

function cornerNormals(index: ModelIndex): CornerNormal[] {
  const normals = triNormals(index);
  expect(normals.length).toBe(index.tris.length * 9);
  const out: CornerNormal[] = [];
  index.tris.forEach((t, i) => {
    const pts = [t.a, t.b, t.c];
    for (let k = 0; k < 3; k++) {
      const o = i * 9 + k * 3;
      out.push({
        faceId: t.faceId,
        point: pts[k],
        normal: new Vector3(normals[o], normals[o + 1], normals[o + 2]),
      });
    }
  });
  return out;
}

describe('face shading', () => {
  it('saves and loads the smooth flag and strength, and treats missing values as flat and full', () => {
    const m = makeBox();
    const id = [...m.faces.keys()][0];
    m.faces.get(id)!.smooth = true;
    m.faces.get(id)!.smoothness = 0.4;
    const copy = Model.deserialize(m.serialize());
    expect(copy.faces.get(id)!.smooth).toBe(true);
    expect(copy.faces.get(id)!.smoothness).toBeCloseTo(0.4, 6);
    expect(copy.serialize()).toBe(m.serialize());

    const raw = JSON.parse(m.serialize()) as { faces: Array<{ smooth?: boolean; smoothness?: number }> };
    for (const f of raw.faces) {
      delete f.smooth;
      delete f.smoothness;
    }
    const old = Model.deserialize(JSON.stringify(raw));
    for (const f of old.faces.values()) {
      expect(f.smooth).toBe(false);
      expect(f.smoothness).toBe(1);
    }
  });

  it('returns normals for only the requested faces', () => {
    const index = new ModelIndex(makeRoof(0.5, true));
    const ids = new Set([1]);
    const normals = triNormals(index, ids);
    expect(normals.length).toBe(triPositions(index, ids).length);
    expect(normals.length).toBe(index.tris.filter((t) => t.faceId === 1).length * 9);
  });

  it('uses the face normal for every corner of a flat box', () => {
    const index = new ModelIndex(makeBox());
    for (const c of cornerNormals(index)) {
      const fi = index.faces.get(c.faceId)!;
      expect(c.normal.length()).toBeCloseTo(1, 6);
      expect(c.normal.dot(fi.normal)).toBeCloseTo(1, 6);
    }
  });

  it('blends smooth faces that meet at a shallow angle along their shared vertices', () => {
    const index = new ModelIndex(makeRoof(0.5, true));
    const ridge = [V(0, 0, 0.5), V(1, 0, 0.5)];
    let ridgeCorners = 0;
    for (const c of cornerNormals(index)) {
      expect(c.normal.length()).toBeCloseTo(1, 5);
      const onRidge = ridge.some((p) => p.distanceTo(c.point) < 1e-5);
      if (onRidge) {
        ridgeCorners++;
        // The two face normals are (0, -0.5, 1) and (0, 0.5, 1): their average is +Z.
        expect(c.normal.x).toBeCloseTo(0, 5);
        expect(c.normal.y).toBeCloseTo(0, 5);
        expect(c.normal.z).toBeCloseTo(1, 5);
      } else {
        const fi = index.faces.get(c.faceId)!;
        expect(c.normal.dot(fi.normal)).toBeCloseTo(1, 5);
      }
    }
    expect(ridgeCorners).toBeGreaterThan(0);
  });

  it('keeps sharp corners crisp when smooth faces meet at 90 degrees', () => {
    const index = new ModelIndex(makeRoof(1, true));
    for (const c of cornerNormals(index)) {
      const fi = index.faces.get(c.faceId)!;
      expect(c.normal.dot(fi.normal)).toBeCloseTo(1, 5);
    }
  });

  it('changes the blend amount with the smoothness value', () => {
    const ridgeNormal = (smoothness: number) => {
      const corners = cornerNormals(new ModelIndex(makeRoof(0.5, true, smoothness)));
      const corner = corners.find(
        (c) => c.faceId === 1 && c.point.distanceTo(V(0, 0, 0.5)) < 1e-5,
      );
      expect(corner).toBeDefined();
      expect(corner!.normal.length()).toBeCloseTo(1, 5);
      return corner!.normal;
    };
    const full = ridgeNormal(1);
    const half = ridgeNormal(0.5);
    const zero = ridgeNormal(0);
    expect(full.z).toBeCloseTo(1, 5);
    expect(zero.z).toBeCloseTo(2 / Math.sqrt(5), 5);
    expect(half.z).toBeGreaterThan(zero.z);
    expect(half.z).toBeLessThan(full.z);
  });

  it('fades the edges between smooth faces with the smoothness amount', () => {
    const m = makeBox();
    bevelEdges(m, [[vertexId(m, 0, 0, 48), vertexId(m, 24, 0, 48)]], 6, {
      round: true,
      segments: 6,
    });
    const index = new ModelIndex(m);
    const softEdge = index.edgeList.find(
      (e) => e.faces.length === 2 && e.faces.every((id) => index.faces.get(id)!.face.smooth),
    );
    const boundaryEdge = index.edgeList.find(
      (e) => e.faces.length === 2 && e.faces.some((id) => !index.faces.get(id)!.face.smooth),
    );
    expect(softEdge).toBeDefined();
    expect(boundaryEdge).toBeDefined();

    const alphaOf = (idx: ModelIndex, key: string) => {
      const data = edgeRenderData(idx);
      const pos = idx.edgeList.findIndex((e) => e.key === key);
      expect(pos).toBeGreaterThanOrEqual(0);
      return data.colors[pos * 8 + 3];
    };
    const edgeColor = edgeRenderData(index).colors;
    const dark = new Color(0x1f2937);
    const selectedBlue = new Color(0x2563eb);
    expect(edgeColor[0]).toBeCloseTo(dark.r, 6);
    expect(edgeColor[1]).toBeCloseTo(dark.g, 6);
    expect(edgeColor[2]).toBeCloseTo(dark.b, 6);
    expect(edgeColor[3]).toBeCloseTo(1, 6);

    expect(edgeFade(index, softEdge!)).toBeCloseTo(1, 5);
    expect(edgeFade(index, boundaryEdge!)).toBe(0);
    expect(alphaOf(index, softEdge!.key)).toBeCloseTo(0, 5);
    expect(alphaOf(index, boundaryEdge!.key)).toBeCloseTo(1, 5);
    // A fully softened edge is not drawn as a selected edge either.
    expect(selectedEdgePositions(index, [[softEdge!.a, softEdge!.b]]).length).toBe(0);

    for (const f of m.faces.values()) if (f.smooth) f.smoothness = 0.4;
    const half = new ModelIndex(m);
    expect(edgeFade(half, softEdge!)).toBeCloseTo(0.4, 5);
    expect(alphaOf(half, softEdge!.key)).toBeCloseTo(0.6, 5);
    expect(selectedEdgePositions(half, [[softEdge!.a, softEdge!.b]]).length).toBe(6);
    const selHalf = selectedEdgeRenderData(half, [[softEdge!.a, softEdge!.b]]);
    expect(selHalf.positions.length).toBe(6);
    expect(selHalf.colors.length).toBe(8);
    expect(selHalf.colors[0]).toBeCloseTo(selectedBlue.r, 6);
    expect(selHalf.colors[1]).toBeCloseTo(selectedBlue.g, 6);
    expect(selHalf.colors[2]).toBeCloseTo(selectedBlue.b, 6);
    expect(selHalf.colors[3]).toBeCloseTo(0.6, 5);
    expect(selHalf.colors[7]).toBeCloseTo(0.6, 5);

    for (const f of m.faces.values()) if (f.smooth) f.smoothness = 0;
    const flatLook = new ModelIndex(m);
    expect(alphaOf(flatLook, softEdge!.key)).toBeCloseTo(1, 5);
  });

  it('uses bright loose edges in dark mode and keeps face edges dark', () => {
    const m = makeBox();
    const a = m.addVertex(V(100, 0, 0));
    const b = m.addVertex(V(124, 0, 0));
    addLooseEdge(m, a, b);
    m.prune();
    const index = new ModelIndex(m);
    const looseAt = index.edgeList.findIndex((e) => e.faces.length === 0);
    const faceAt = index.edgeList.findIndex((e) => e.faces.length === 2);
    expect(looseAt).toBeGreaterThanOrEqual(0);
    expect(faceAt).toBeGreaterThanOrEqual(0);

    const face = new Color(0x1f2937);
    const looseDark = new Color(0xe2e8f0);
    const faceRgb = [face.r, face.g, face.b];
    const looseRgb = [looseDark.r, looseDark.g, looseDark.b];
    const lightData = edgeRenderData(index);
    const darkData = themeEdgeRenderData(index);
    for (let i = 0; i < 3; i++) {
      expect(lightData.colors[looseAt * 8 + i]).toBeCloseTo(faceRgb[i], 6);
      expect(darkData.lightColors[looseAt * 8 + i]).toBeCloseTo(faceRgb[i], 6);
      expect(darkData.darkColors[looseAt * 8 + i]).toBeCloseTo(looseRgb[i], 6);
      expect(darkData.darkColors[faceAt * 8 + i]).toBeCloseTo(faceRgb[i], 6);
    }
    expect(darkData.darkColors[looseAt * 8 + 3]).toBeCloseTo(1, 6);
    expect(darkData.darkColors[faceAt * 8 + 3]).toBeCloseTo(1, 6);
  });

  it('keeps visible lines that soft-edge hiding must not hide', () => {
    const allSolid = (index: ModelIndex) => {
      const data = edgeRenderData(index);
      for (const e of index.edgeList) expect(edgeFade(index, e)).toBe(0);
      for (let i = 3; i < data.colors.length; i += 4) expect(data.colors[i]).toBe(1);
    };
    // Sharp 90-degree crease between smooth faces.
    allSolid(new ModelIndex(makeRoof(1, true)));
    // Flat box.
    allSolid(new ModelIndex(makeBox()));
    // Edge between a smooth face and a flat face at a shallow angle.
    const mixed = makeRoof(0.5, false);
    [...mixed.faces.values()][0].smooth = true;
    allSolid(new ModelIndex(mixed));
    // Open boundary of a single smooth face.
    const single = new Model();
    const ids = [V(0, 0, 0), V(10, 0, 0), V(10, 10, 0), V(0, 10, 0)].map((p) => single.addVertex(p));
    single.addFace([ids], true, 1);
    allSolid(new ModelIndex(single));
    // Loose edge next to a smooth model.
    const loose = makeRoof(0.5, true);
    const a = loose.addVertex(V(5, 5, 0));
    const b = loose.addVertex(V(8, 5, 0));
    addLooseEdge(loose, a, b);
    const looseIndex = new ModelIndex(loose);
    const looseEdge = looseIndex.edgeList.find((e) => e.faces.length === 0)!;
    expect(looseEdge).toBeDefined();
    expect(edgeFade(looseIndex, looseEdge)).toBe(0);
  });

  it('does not pick a fully softened edge between smooth faces', () => {
    const m = makeRoof(0.5, true);
    // Scale the roof up so the ridge is the only edge near its screen midpoint.
    for (const v of m.vertices.values()) {
      v.x *= 100;
      v.y *= 100;
      v.z *= 100;
    }
    const index = new ModelIndex(m);
    const camera = new PerspectiveCamera(50, 800 / 600, 0.1, 10000);
    camera.up.set(0, 0, 1);
    camera.position.set(130, -170, 130);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    const vp: Viewport = { camera, left: 0, top: 0, width: 800, height: 600 };
    const s = projectToScreen(V(50, 0, 50), camera, vp);
    const ridge: [number, number] = [
      vertexId(m, 0, 0, 50),
      vertexId(m, 100, 0, 50),
    ];
    const sorted = (edge: [number, number] | null) => (edge ? [...edge].sort((a, b) => a - b) : null);
    expect(pickEdge(m, index, camera, vp, s.x, s.y)).toBeNull();

    for (const f of m.faces.values()) f.smoothness = 0;
    const flatIndex = new ModelIndex(m);
    expect(sorted(pickEdge(m, flatIndex, camera, vp, s.x, s.y))).toEqual(sorted(ridge));
  });

  it('keeps rounded bevel faces smooth when strength is lowered, with a smaller blend', () => {
    const fullModel = makeBox();
    bevelEdges(fullModel, [[vertexId(fullModel, 0, 0, 48), vertexId(fullModel, 24, 0, 48)]], 6, {
      round: true,
      segments: 6,
    });
    const halfModel = fullModel.clone();
    for (const f of halfModel.faces.values()) if (f.smooth) f.smoothness = 0.5;

    const maxDeviation = (m: Model) => {
      const index = new ModelIndex(m);
      let max = 0;
      for (const c of cornerNormals(index)) {
        if (!index.faces.get(c.faceId)!.face.smooth) continue;
        max = Math.max(max, 1 - c.normal.dot(index.faces.get(c.faceId)!.normal));
      }
      return max;
    };
    const fullDev = maxDeviation(fullModel);
    const halfDev = maxDeviation(halfModel);
    expect(fullDev).toBeGreaterThan(1e-4);
    expect(halfDev).toBeGreaterThan(1e-5);
    expect(halfDev).toBeLessThan(fullDev);
  });

  it('does not blend a smooth face with flat neighbours', () => {
    const m = makeRoof(0.5, false);
    const faces = [...m.faces.values()];
    faces[0].smooth = true;
    const index = new ModelIndex(m);
    for (const c of cornerNormals(index)) {
      const fi = index.faces.get(c.faceId)!;
      expect(c.normal.dot(fi.normal)).toBeCloseTo(1, 5);
    }
  });

  it('reverses triangle winding for a mirrored transform so front faces match their normals', () => {
    const index = new ModelIndex(makeBox());
    const positions = triPositions(index);
    const normals = triNormals(index);
    const mirrored = transformTrianglesForRender(positions, normals, new Matrix4().makeScale(-1, 1, 1));
    expect(mirrored.normals).not.toBeNull();
    expect(mirrored.normals!.length).toBe(normals.length);
    for (let i = 0; i + 8 < mirrored.positions.length; i += 9) {
      const a = V(mirrored.positions[i], mirrored.positions[i + 1], mirrored.positions[i + 2]);
      const b = V(mirrored.positions[i + 3], mirrored.positions[i + 4], mirrored.positions[i + 5]);
      const c = V(mirrored.positions[i + 6], mirrored.positions[i + 7], mirrored.positions[i + 8]);
      const winding = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
      const normal = V(mirrored.normals![i], mirrored.normals![i + 1], mirrored.normals![i + 2]);
      expect(winding.dot(normal)).toBeGreaterThan(0.999);
    }
    // The first vertex mirrored across X.
    expect(mirrored.positions[0]).toBeCloseTo(-positions[0], 5);
  });

  it('gives rounded bevel faces smooth blended normals and keeps the box faces flat', () => {
    const m = makeBox();
    expect(
      bevelEdges(m, [[vertexId(m, 0, 0, 48), vertexId(m, 24, 0, 48)]], 6, {
        round: true,
        segments: 6,
      }),
    ).toBe(true);
    const index = new ModelIndex(m);
    expect(index.faces.size).toBe(12);
    const smoothIds = new Set<number>();
    for (const fi of index.faces.values()) {
      if (fi.face.smooth) smoothIds.add(fi.face.id);
    }
    expect(smoothIds.size).toBe(6);

    let blended = 0;
    for (const c of cornerNormals(index)) {
      expect(c.normal.length()).toBeCloseTo(1, 5);
      const fi = index.faces.get(c.faceId)!;
      if (!smoothIds.has(c.faceId)) {
        expect(c.normal.dot(fi.normal)).toBeCloseTo(1, 5);
      } else if (c.normal.dot(fi.normal) < 0.9999) {
        blended++;
        // Blended corners point between the front (-Y) and top (+Z) faces.
        expect(c.normal.y).toBeLessThan(0);
        expect(c.normal.z).toBeGreaterThan(0);
      }
    }
    expect(blended).toBeGreaterThan(0);
  });
});
