import { Color, Matrix3, Matrix4 } from 'three';
import { CREASE_COS, ModelIndex } from '../core/indexing';
import { clampSmoothness, edgeKey } from '../core/model';
import { appendTriangleUvs, prepareFaceUv, type FaceUvData } from '../core/meshGeometry';

export { remapFaceUvTransform, triCornerUVs, triNormals } from '../core/meshGeometry';

/** Edge colors in the renderer's linear working color space. */
const EDGE_COLOR = new Color(0x1f2937);
const DARK_LOOSE_EDGE_COLOR = new Color(0xe2e8f0);
const SELECT_EDGE_COLOR = new Color(0x2563eb);

/**
 * Transform triangle positions and normals for rendering. A mirror transform
 * reverses each triangle's winding so front faces and normals still agree.
 */
export function transformTrianglesForRender(
  positions: Float32Array,
  normals: Float32Array | null,
  matrix: Matrix4,
): { positions: Float32Array; normals: Float32Array | null } {
  const e = matrix.elements;
  if (
    e[0] === 1 && e[1] === 0 && e[2] === 0 && e[3] === 0 &&
    e[4] === 0 && e[5] === 1 && e[6] === 0 && e[7] === 0 &&
    e[8] === 0 && e[9] === 0 && e[10] === 1 && e[11] === 0 &&
    e[12] === 0 && e[13] === 0 && e[14] === 0 && e[15] === 1
  ) {
    return { positions, normals };
  }
  const outPositions = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    outPositions[i] = e[0] * x + e[4] * y + e[8] * z + e[12];
    outPositions[i + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
    outPositions[i + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
  }
  let outNormals: Float32Array | null = null;
  if (normals) {
    const n = new Matrix3().getNormalMatrix(matrix);
    const ne = n.elements;
    outNormals = new Float32Array(normals.length);
    for (let i = 0; i < normals.length; i += 3) {
      const x = normals[i];
      const y = normals[i + 1];
      const z = normals[i + 2];
      let nx = ne[0] * x + ne[3] * y + ne[6] * z;
      let ny = ne[1] * x + ne[4] * y + ne[7] * z;
      let nz = ne[2] * x + ne[5] * y + ne[8] * z;
      const len = Math.hypot(nx, ny, nz) || 1;
      outNormals[i] = nx / len;
      outNormals[i + 1] = ny / len;
      outNormals[i + 2] = nz / len;
    }
  }
  if (matrix.determinant() < 0) {
    for (let i = 0; i + 8 < outPositions.length; i += 9) {
      for (let k = 0; k < 3; k++) {
        const b = i + 3 + k;
        const c = i + 6 + k;
        const tmp = outPositions[b];
        outPositions[b] = outPositions[c];
        outPositions[c] = tmp;
        if (outNormals) {
          const nt = outNormals[b];
          outNormals[b] = outNormals[c];
          outNormals[c] = nt;
        }
      }
    }
  }
  return { positions: outPositions, normals: outNormals };
}

/** Triangle positions for all faces, or only the given face ids. */
export function triPositions(index: ModelIndex, faceIds?: Set<number>): Float32Array {
  let count = 0;
  if (faceIds) {
    for (const t of index.tris) if (faceIds.has(t.faceId)) count++;
  } else {
    count = index.tris.length;
  }
  const out = new Float32Array(count * 9);
  let offset = 0;
  for (const t of index.tris) {
    if (faceIds && !faceIds.has(t.faceId)) continue;
    out[offset++] = t.a.x;
    out[offset++] = t.a.y;
    out[offset++] = t.a.z;
    out[offset++] = t.b.x;
    out[offset++] = t.b.y;
    out[offset++] = t.b.z;
    out[offset++] = t.c.x;
    out[offset++] = t.c.y;
    out[offset++] = t.c.z;
  }
  return out;
}



/** World-aligned tiled UVs for the triangles of the given faces. */
export function triUVs(
  index: ModelIndex,
  faceIds: Set<number>,
  tileWidth: number,
  tileHeight: number,
  transformOverride?: readonly number[],
): Float32Array {
  const arr: number[] = [];
  const su = 1 / Math.max(tileWidth, 1e-6);
  const sv = 1 / Math.max(tileHeight, 1e-6);
  const cache: (FaceUvData | undefined)[] = new Array(index.faceList.length);
  for (const t of index.tris) {
    if (!faceIds.has(t.faceId)) continue;
    let data = cache[t.slot];
    if (!data) {
      data = prepareFaceUv(index.faceList[t.slot], transformOverride);
      cache[t.slot] = data;
    }
    appendTriangleUvs(t, data, su, sv, arr);
  }
  return new Float32Array(arr);
}

interface EdgeLineData {
  positions: Float32Array;
  colors: Float32Array;
}

export interface ThemeEdgeLineData {
  positions: Float32Array;
  lightColors: Float32Array;
  darkColors: Float32Array;
}

interface EdgeLineOptions {
  /** Only include these edges. When omitted, include all edges. */
  keys?: Set<string>;
  color: Color;
  /** Leave out edges that are fully softened and hidden. */
  skipHidden?: boolean;
  /** Fade soft edges with their smoothness. */
  fade?: boolean;
}

/** One edge builder for model edges, ghost edges, selection highlights and hover edges. */
function buildEdgeLines(index: ModelIndex, opts: EdgeLineOptions): EdgeLineData {
  const max = index.edgeList.length;
  const positions = new Float32Array(max * 6);
  const colors = new Float32Array(max * 8);
  let posOffset = 0;
  let colorOffset = 0;
  const m = index.model;
  const faceList = index.faceList;
  const useFade = opts.skipHidden || opts.fade;
  const { r: cr, g: cg, b: cb } = opts.color;
  for (const e of index.edgeList) {
    if (opts.keys && !opts.keys.has(e.key)) continue;
    let fade = 0;
    if (useFade && e.faces.length === 2) {
      const f0 = faceList[e.slotA];
      const f1 = faceList[e.slotB];
      if (f0 && f1 && f0.face.smooth && f1.face.smooth) {
        const n0 = f0.normal;
        const n1 = f1.normal;
        if (n0.x * n1.x + n0.y * n1.y + n0.z * n1.z >= CREASE_COS - 1e-9) {
          fade = Math.min(clampSmoothness(f0.face.smoothness), clampSmoothness(f1.face.smoothness));
        }
      }
    }
    if (opts.skipHidden && fade >= 0.95) continue;
    const alpha = opts.fade ? (fade >= 0.95 ? 0 : 1 - fade) : 1;
    const va = m.vertices.get(e.a);
    const vb = m.vertices.get(e.b);
    positions[posOffset++] = va ? va.x : 0;
    positions[posOffset++] = va ? va.y : 0;
    positions[posOffset++] = va ? va.z : 0;
    positions[posOffset++] = vb ? vb.x : 0;
    positions[posOffset++] = vb ? vb.y : 0;
    positions[posOffset++] = vb ? vb.z : 0;
    colors[colorOffset++] = cr;
    colors[colorOffset++] = cg;
    colors[colorOffset++] = cb;
    colors[colorOffset++] = alpha;
    colors[colorOffset++] = cr;
    colors[colorOffset++] = cg;
    colors[colorOffset++] = cb;
    colors[colorOffset++] = alpha;
  }
  return {
    positions: positions.subarray(0, posOffset),
    colors: colors.subarray(0, colorOffset),
  };
}

function edgeKeySet(edges: [number, number][]): Set<string> {
  return new Set(edges.map(([a, b]) => edgeKey(a, b)));
}

/** Model edges with colors; edges between smooth faces fade out with smoothness. */
export function edgeRenderData(index: ModelIndex): EdgeLineData {
  return buildEdgeLines(index, { color: EDGE_COLOR, fade: true });
}

/** Model edge positions and colors for both themes; only loose edges change in dark mode. */
export function themeEdgeRenderData(index: ModelIndex): ThemeEdgeLineData {
  const light = buildEdgeLines(index, { color: EDGE_COLOR, fade: true });
  let darkColors = light.colors;
  let hasLoose = false;
  for (let i = 0; i < index.edgeList.length; i++) {
    if (index.edgeList[i].faces.length !== 0) continue;
    if (!hasLoose) {
      darkColors = new Float32Array(light.colors);
      hasLoose = true;
    }
    for (const offset of [i * 8, i * 8 + 4]) {
      darkColors[offset] = DARK_LOOSE_EDGE_COLOR.r;
      darkColors[offset + 1] = DARK_LOOSE_EDGE_COLOR.g;
      darkColors[offset + 2] = DARK_LOOSE_EDGE_COLOR.b;
    }
  }
  return { positions: light.positions, lightColors: light.colors, darkColors };
}

/** Plain segment endpoints for all edges (face boundaries and loose edges). */
export function edgePositions(index: ModelIndex): Float32Array {
  return buildEdgeLines(index, { color: EDGE_COLOR }).positions;
}

/** Blue highlight data for selected edges; soft edges fade out with the model edges. */
export function selectedEdgeRenderData(index: ModelIndex, edges: [number, number][]): EdgeLineData {
  return buildEdgeLines(index, {
    keys: edgeKeySet(edges),
    color: SELECT_EDGE_COLOR,
    skipHidden: true,
    fade: true,
  });
}

/** Plain segment endpoints for hovered edges. */
export function selectedEdgePositions(index: ModelIndex, edges: [number, number][]): Float32Array {
  return buildEdgeLines(index, {
    keys: edgeKeySet(edges),
    color: SELECT_EDGE_COLOR,
    skipHidden: true,
  }).positions;
}
