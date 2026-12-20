import { Vector3 } from 'three';
import type { ModelIndex } from './indexing';
import { skpUvBasis, tryInvert3, type Vec2 } from './meshGeometry';
import { edgeKey, frameFromNormal, type Face, type Model } from './model';

/** Faces up to this angle apart belong to the same painted unwrap patch. */
const AUTO_UV_MIN_DOT = 0.5;

export interface AutoUvOptions {
  /** Resolved material id for a face (including a group default). */
  materialOf: (face: Face) => string | null;
  /** Material ids that are tiled textures. Only these faces get auto UVs. */
  textureMaterialIds: ReadonlySet<string>;
  /** Optional limit: only rebuild patches that contain one of these faces. */
  onlyFaces?: ReadonlySet<number>;
}

interface EdgeRec {
  a: number;
  b: number;
  faces: number[];
}

interface CutTriangle {
  a: number;
  b: number;
  c: number;
}

function connect(map: Map<number, number[]>, a: number, b: number): void {
  let la = map.get(a);
  if (!la) {
    la = [];
    map.set(a, la);
  }
  la.push(b);
  let lb = map.get(b);
  if (!lb) {
    lb = [];
    map.set(b, lb);
  }
  lb.push(a);
}

/**
 * Generate continuous UV transforms for painted texture patches. Flat patches
 * keep the default projection. Curved patches with open borders are flattened
 * with a boundary-pinned harmonic map; tubes are first cut between their border
 * loops. Closed rounded boxes use one perspective projection. Returns the face
 * ids that changed.
 */
export function assignAutoPaintedUvs(
  model: Model,
  index: ModelIndex,
  options: AutoUvOptions,
): number[] {
  const changed: number[] = [];
  const materialByFace = new Map<number, string>();
  const eligible = new Set<number>();

  for (const face of model.faces.values()) {
    const material = options.materialOf(face);
    if (!material || !options.textureMaterialIds.has(material)) continue;
    if (face.uvProjected === true) continue;
    if (face.uvTransform && face.uvAuto !== true) continue;
    if (!index.faces.has(face.id)) continue;
    materialByFace.set(face.id, material);
    eligible.add(face.id);
  }
  if (eligible.size === 0) return changed;

  const edgeMap = new Map<string, EdgeRec>();
  const seenEdgeByFace = new Set<string>();
  for (const faceId of eligible) {
    const face = model.faces.get(faceId);
    if (!face) continue;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        if (a === b) continue;
        const key = edgeKey(a, b);
        const marker = `${faceId}|${key}`;
        if (seenEdgeByFace.has(marker)) continue;
        seenEdgeByFace.add(marker);
        let rec = edgeMap.get(key);
        if (!rec) {
          rec = { a: Math.min(a, b), b: Math.max(a, b), faces: [] };
          edgeMap.set(key, rec);
        }
        rec.faces.push(faceId);
      }
    }
  }

  const internalEdges = new Set<string>();
  const adjacency = new Map<number, number[]>();
  for (const id of eligible) adjacency.set(id, []);
  for (const [key, rec] of edgeMap) {
    if (rec.faces.length !== 2) continue;
    const fa = rec.faces[0];
    const fb = rec.faces[1];
    if (materialByFace.get(fa) !== materialByFace.get(fb)) continue;
    const na = index.faces.get(fa)?.normal;
    const nb = index.faces.get(fb)?.normal;
    if (!na || !nb || na.dot(nb) < AUTO_UV_MIN_DOT) continue;
    internalEdges.add(key);
    adjacency.get(fa)!.push(fb);
    adjacency.get(fb)!.push(fa);
  }

  const visited = new Set<number>();
  const components: number[][] = [];
  for (const start of eligible) {
    if (visited.has(start)) continue;
    const comp: number[] = [];
    const stack = [start];
    visited.add(start);
    while (stack.length > 0) {
      const id = stack.pop()!;
      comp.push(id);
      for (const next of adjacency.get(id) ?? []) {
        if (visited.has(next)) continue;
        visited.add(next);
        stack.push(next);
      }
    }
    components.push(comp);
  }

  for (const comp of components) {
    if (options.onlyFaces && !comp.some((id) => options.onlyFaces!.has(id))) continue;
    const compSet = new Set(comp);
    const firstInfo = index.faces.get(comp[0]);
    if (!firstInfo) continue;
    let planar = true;
    for (const id of comp) {
      const info = index.faces.get(id);
      if (!info || Math.abs(info.normal.dot(firstInfo.normal)) < 1 - 1e-9) {
        planar = false;
        break;
      }
    }
    if (planar) continue;

    const patch = unwrapComponent(model, index, comp, compSet, edgeMap, internalEdges);
    let transforms: Array<{ id: number; transform: number[] }> | null = patch
      ? transformsFromPatch(model, index, comp, patch)
      : null;
    if (!transforms) {
      transforms = boxProjectionTransforms(model, index, comp);
    }
    for (const item of transforms) {
      const face = model.faces.get(item.id);
      if (!face) continue;
      face.uvTransform = item.transform;
      face.uvAuto = true;
      changed.push(item.id);
    }
  }
  return changed;
}

type FaceTransform = { id: number; transform: number[] };

/** Fit each face transform from one harmonic patch solution. */
function transformsFromPatch(
  model: Model,
  index: ModelIndex,
  comp: number[],
  patch: PatchResult,
): FaceTransform[] | null {
  const transforms: FaceTransform[] = [];
  for (const id of comp) {
    const info = index.faces.get(id);
    const face = model.faces.get(id);
    if (!info || !face) return null;
    const outer = face.loops[0] ?? [];
    const seen = new Set<number>();
    const pts: Array<{ p: Vec2; t: Vec2 }> = [];
    const basis = skpUvBasis(info.normal);
    for (const vid of outer) {
      if (seen.has(vid)) continue;
      seen.add(vid);
      const cut = patch.cornerCut.get(`${id}|${vid}`);
      const t = cut === undefined ? undefined : patch.uv.get(cut);
      if (cut === undefined || !t) return null;
      const p = model.position(vid);
      pts.push({ p: { x: p.dot(basis.xr), y: p.dot(basis.yr) }, t });
    }
    if (pts.length < 3) return null;
    let mpx = 0;
    let mpy = 0;
    let mtx = 0;
    let mty = 0;
    for (const item of pts) {
      mpx += item.p.x;
      mpy += item.p.y;
      mtx += item.t.x;
      mty += item.t.y;
    }
    mpx /= pts.length;
    mpy /= pts.length;
    mtx /= pts.length;
    mty /= pts.length;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;
    let tux = 0;
    let tuy = 0;
    let tvx = 0;
    let tvy = 0;
    for (const item of pts) {
      const dx = item.p.x - mpx;
      const dy = item.p.y - mpy;
      const du = item.t.x - mtx;
      const dv = item.t.y - mty;
      sxx += dx * dx;
      sxy += dx * dy;
      syy += dy * dy;
      tux += dx * du;
      tuy += dy * du;
      tvx += dx * dv;
      tvy += dy * dv;
    }
    const det = sxx * syy - sxy * sxy;
    if (!Number.isFinite(det) || det < 1e-12) return null;
    const a00 = (tux * syy - tuy * sxy) / det;
    const a10 = (tuy * sxx - tux * sxy) / det;
    const a01 = (tvx * syy - tvy * sxy) / det;
    const a11 = (tvy * sxx - tvx * sxy) / det;
    const bx = mtx - (a00 * mpx + a10 * mpy);
    const by = mty - (a01 * mpx + a11 * mpy);
    // Row-vector map from face-plane coordinates to texture coordinates.
    const toTexture = [a00, a01, 0, a10, a11, 0, bx, by, 1];
    const transform = tryInvert3(toTexture);
    if (!transform || transform.some((value) => !Number.isFinite(value))) return null;
    transforms.push({ id, transform });
  }
  return transforms;
}

/** World-axis box projection transform for a closed or complex painted patch. */
function boxUvTransform(model: Model, face: Face, normal: Vector3): number[] | null {
  const ax = Math.abs(normal.x);
  const ay = Math.abs(normal.y);
  const az = Math.abs(normal.z);
  let u: Vector3;
  let v: Vector3;
  if (ax >= ay && ax >= az) {
    u = new Vector3(0, normal.x >= 0 ? 1 : -1, 0);
    v = new Vector3(0, 0, 1);
  } else if (ay >= ax && ay >= az) {
    u = new Vector3(0, 0, normal.y >= 0 ? 1 : -1);
    v = new Vector3(1, 0, 0);
  } else {
    u = new Vector3(normal.z >= 0 ? 1 : -1, 0, 0);
    v = new Vector3(0, 1, 0);
  }
  return projectedUvTransform(model, face, normal, u, v);
}

/** Orthographic projection transform from face-plane coordinates to u/v axes. */
function projectedUvTransform(
  model: Model,
  face: Face,
  normal: Vector3,
  u: Vector3,
  v: Vector3,
): number[] | null {
  const outer = face.loops[0] ?? [];
  if (outer.length === 0) return null;
  const basis = skpUvBasis(normal);
  const d = model.position(outer[0]).dot(normal);
  const a00 = basis.xr.dot(u);
  const a10 = basis.yr.dot(u);
  const a01 = basis.xr.dot(v);
  const a11 = basis.yr.dot(v);
  const bx = d * normal.dot(u);
  const by = d * normal.dot(v);
  const toTexture = [a00, a01, 0, a10, a11, 0, bx, by, 1];
  const transform = tryInvert3(toTexture);
  if (!transform || transform.some((value) => !Number.isFinite(value))) return null;
  return transform;
}

/** Closed patch transforms: one perspective view for a rounded box, else box projection. */
function boxProjectionTransforms(
  model: Model,
  index: ModelIndex,
  comp: number[],
): FaceTransform[] {
  const cornerCounts = new Map<string, number>();
  for (const id of comp) {
    const info = index.faces.get(id);
    if (!info) continue;
    const n = info.normal;
    if (Math.abs(n.x) > 1e-4 && Math.abs(n.y) > 1e-4 && Math.abs(n.z) > 1e-4) {
      const key = `${n.x > 0 ? '+' : '-'}${n.y > 0 ? '+' : '-'}${n.z > 0 ? '+' : '-'}`;
      cornerCounts.set(key, (cornerCounts.get(key) ?? 0) + 1);
    }
  }
  const roundedBox =
    cornerCounts.size === 8 && [...cornerCounts.values()].every((count) => count >= 3);
  if (roundedBox) {
    const perspective = roundedBoxPerspectiveTransforms(model, index, comp);
    if (perspective) return perspective;
  }
  const transforms: FaceTransform[] = [];
  for (const id of comp) {
    const info = index.faces.get(id);
    if (!info) continue;
    const transform = boxUvTransform(model, info.face, info.normal);
    if (transform) transforms.push({ id, transform });
  }
  return transforms;
}

/**
 * One perspective projection for a closed rounded box. A single center keeps
 * every shared edge continuous, so corner patches meet edge strips with no
 * seam. All faces share it, so flat faces use the same oblique view.
 */
function roundedBoxPerspectiveTransforms(
  model: Model,
  index: ModelIndex,
  comp: number[],
): FaceTransform[] | null {
  const min = new Vector3(Infinity, Infinity, Infinity);
  const max = new Vector3(-Infinity, -Infinity, -Infinity);
  for (const id of comp) {
    const face = model.faces.get(id);
    if (!face) return null;
    for (const loop of face.loops) {
      for (const vid of loop) {
        const p = model.position(vid);
        min.min(p);
        max.max(p);
      }
    }
  }
  const center = min.clone().add(max).multiplyScalar(0.5);
  const half = max.clone().sub(min).multiplyScalar(0.5);
  if (half.x < 1e-6 || half.y < 1e-6 || half.z < 1e-6) return null;

  const direction = new Vector3(1, -1, 1).normalize();
  const planeBasis = skpUvBasis(direction);
  const u = planeBasis.xr;
  const v = planeBasis.yr;
  const visibleCorner = new Vector3(center.x + half.x, center.y - half.y, center.z + half.z);
  // Keep the eye outside the box so every face denominator stays nonzero.
  const margin = 3 * Math.max(half.x, half.y, half.z);
  const eye = visibleCorner.clone().addScaledVector(direction, margin);
  const planeDistance = direction.dot(center);
  const rayScale = planeDistance - direction.dot(eye);
  const uEye = u.dot(eye);
  const vEye = v.dot(eye);
  const transforms: FaceTransform[] = [];
  for (const id of comp) {
    const face = model.faces.get(id);
    const info = index.faces.get(id);
    if (!face || !info) return null;
    const outer = face.loops[0] ?? [];
    if (outer.length < 3) return null;
    const normal = info.normal.clone().normalize();
    const plane = skpUvBasis(normal);
    const xr = plane.xr;
    const yr = plane.yr;
    for (const vid of outer) {
      if (Math.abs(direction.dot(model.position(vid).sub(eye))) < 1e-6) return null;
    }
    const d0 = normal.dot(model.position(outer[0]));
    const w0 = normal.clone().multiplyScalar(d0).sub(eye);
    const den0 = direction.dot(w0);
    const ax = direction.dot(xr);
    const ay = direction.dot(yr);
    const ux = u.dot(xr);
    const uy = u.dot(yr);
    const vx = v.dot(xr);
    const vy = v.dot(yr);
    const toTexture = [
      rayScale * ux + uEye * ax,
      rayScale * uy + uEye * ay,
      rayScale * u.dot(w0) + uEye * den0,
      rayScale * vx + vEye * ax,
      rayScale * vy + vEye * ay,
      rayScale * v.dot(w0) + vEye * den0,
      ax,
      ay,
      den0,
    ];
    if (toTexture.some((value) => !Number.isFinite(value))) return null;
    const inverse = tryInvert3(toTexture);
    if (!inverse || inverse.some((value) => !Number.isFinite(value))) return null;
    // Face transforms map texture space to face-plane coordinates.
    transforms.push({
      id,
      transform: [
        inverse[0], inverse[3], inverse[6],
        inverse[1], inverse[4], inverse[7],
        inverse[2], inverse[5], inverse[8],
      ],
    });
  }
  return transforms.length === comp.length ? transforms : null;
}

interface PatchResult {
  cornerCut: Map<string, number>;
  uv: Map<number, Vec2>;
}

interface TriangleQuality {
  flips: number;
  minRatio: number;
  maxRatio: number;
}

function triangleQuality(
  cutPos: Vector3[],
  triangles: CutTriangle[],
  uv: Map<number, Vec2>,
): TriangleQuality | null {
  let positive = 0;
  let negative = 0;
  let minRatio = Infinity;
  let maxRatio = 0;
  for (const tri of triangles) {
    const id = [tri.a, tri.b, tri.c];
    const p = id.map((v) => uv.get(v));
    if (p.some((point) => !point)) return null;
    const q0 = cutPos[tri.a];
    const q1 = cutPos[tri.b];
    const q2 = cutPos[tri.c];
    const e1x = q1.x - q0.x;
    const e1y = q1.y - q0.y;
    const e1z = q1.z - q0.z;
    const e2x = q2.x - q0.x;
    const e2y = q2.y - q0.y;
    const e2z = q2.z - q0.z;
    const cross3 = Math.hypot(
      e1y * e2z - e1z * e2y,
      e1z * e2x - e1x * e2z,
      e1x * e2y - e1y * e2x,
    );
    const maxEdge = Math.max(
      cutPos[tri.a].distanceTo(cutPos[tri.b]),
      cutPos[tri.b].distanceTo(cutPos[tri.c]),
      cutPos[tri.c].distanceTo(cutPos[tri.a]),
    );
    if (cross3 < 1e-9 * maxEdge * maxEdge) continue;
    const area =
      (p[1]!.x - p[0]!.x) * (p[2]!.y - p[0]!.y) -
      (p[1]!.y - p[0]!.y) * (p[2]!.x - p[0]!.x);
    const uvEdges = [
      Math.hypot(p[1]!.x - p[0]!.x, p[1]!.y - p[0]!.y),
      Math.hypot(p[2]!.x - p[1]!.x, p[2]!.y - p[1]!.y),
      Math.hypot(p[0]!.x - p[2]!.x, p[0]!.y - p[2]!.y),
    ];
    const maxUvEdge = Math.max(...uvEdges);
    const areaTol = 1e-12 * maxUvEdge * maxUvEdge;
    if (area > areaTol) positive++;
    else if (area < -areaTol) negative++;
    for (let e = 0; e < 3; e++) {
      const i = id[e];
      const j = id[(e + 1) % 3];
      const len3 = cutPos[i].distanceTo(cutPos[j]);
      if (len3 < 1e-12) continue;
      const ratio = uvEdges[e] / len3;
      if (ratio < minRatio) minRatio = ratio;
      if (ratio > maxRatio) maxRatio = ratio;
    }
  }
  return {
    flips: Math.min(positive, negative),
    minRatio: minRatio === Infinity ? 1 : minRatio,
    maxRatio: maxRatio === 0 ? 1 : maxRatio,
  };
}

function smallestEigenvector(values: number[]): Vector3 {
  const a = [
    [values[0], values[1], values[2]],
    [values[3], values[4], values[5]],
    [values[6], values[7], values[8]],
  ];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 32; sweep++) {
    let p = 0;
    let q = 1;
    let max = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > max) {
      max = Math.abs(a[0][2]);
      p = 0;
      q = 2;
    }
    if (Math.abs(a[1][2]) > max) {
      max = Math.abs(a[1][2]);
      p = 1;
      q = 2;
    }
    if (max < 1e-12) break;
    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi);
    const s = Math.sin(phi);
    for (let k = 0; k < 3; k++) {
      if (k === p || k === q) continue;
      const akp = a[k][p];
      const akq = a[k][q];
      a[k][p] = c * akp - s * akq;
      a[p][k] = a[k][p];
      a[k][q] = s * akp + c * akq;
      a[q][k] = a[k][q];
    }
    a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    a[p][q] = 0;
    a[q][p] = 0;
    for (let k = 0; k < 3; k++) {
      const vkp = v[k][p];
      const vkq = v[k][q];
      v[k][p] = c * vkp - s * vkq;
      v[k][q] = s * vkp + c * vkq;
    }
  }
  let index = 0;
  if (a[1][1] < a[index][index]) index = 1;
  if (a[2][2] < a[index][index]) index = 2;
  const result = new Vector3(v[0][index], v[1][index], v[2][index]);
  return result.lengthSq() > 1e-20 ? result.normalize() : new Vector3(0, 0, 1);
}

function fitCircle2D(points: Vec2[]): Vec2 | null {
  let sxx = 0;
  let sxy = 0;
  let sx = 0;
  let syy = 0;
  let sy = 0;
  let count = 0;
  let sxz = 0;
  let syz = 0;
  let sz = 0;
  for (const point of points) {
    const z = point.x * point.x + point.y * point.y;
    sxx += point.x * point.x;
    sxy += point.x * point.y;
    sx += point.x;
    syy += point.y * point.y;
    sy += point.y;
    sxz += point.x * z;
    syz += point.y * z;
    sz += z;
    count++;
  }
  if (count < 3) return null;
  const det3 = (m: number[][]): number =>
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const matrix = [
    [sxx, sxy, sx],
    [sxy, syy, sy],
    [sx, sy, count],
  ];
  const det = det3(matrix);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const detA = det3([
    [sxz, sxy, sx],
    [syz, syy, sy],
    [sz, sy, count],
  ]);
  const detB = det3([
    [sxx, sxz, sx],
    [sxy, syz, sy],
    [sx, sz, count],
  ]);
  return { x: detA / (2 * det), y: detB / (2 * det) };
}

// Unroll a tube-like patch around the axis found from its face normals.
// Harmonic unwrap can fold when a notched boundary adds extra corners.
function unwrapTubePatch(
  model: Model,
  index: ModelIndex,
  comp: number[],
  cutPos: Vector3[],
  triangles: CutTriangle[],
  boundaryLoops: number[][],
  boundaryLoop: number[],
  corners: number[],
  seamCutIds: ReadonlySet<number>,
  allCutVertices: Set<number>,
  width: number,
): Map<number, Vec2> | null {
  const normals: Vector3[] = [];
  for (const id of comp) {
    const info = index.faces.get(id);
    if (info) normals.push(info.normal);
  }
  const meanNormal = new Vector3();
  for (const normal of normals) meanNormal.add(normal);
  if (normals.length > 0) meanNormal.multiplyScalar(1 / normals.length);
  const cov = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (const normal of normals) {
    const dx = normal.x - meanNormal.x;
    const dy = normal.y - meanNormal.y;
    const dz = normal.z - meanNormal.z;
    cov[0] += dx * dx;
    cov[1] += dx * dy;
    cov[2] += dx * dz;
    cov[3] += dy * dx;
    cov[4] += dy * dy;
    cov[5] += dy * dz;
    cov[6] += dz * dx;
    cov[7] += dz * dy;
    cov[8] += dz * dz;
  }
  const axis = smallestEigenvector(cov);
  const helper =
    Math.abs(axis.x) < 0.9 ? new Vector3(1, 0, 0) : new Vector3(0, 1, 0);
  const basisU = new Vector3().crossVectors(axis, helper).normalize();
  const basisV = new Vector3().crossVectors(axis, basisU).normalize();
  let centerU = 0;
  let centerV = 0;
  let centerCount = 0;
  for (const loop of boundaryLoops) {
    const pts = loop.map((id) => {
      const p = model.position(id);
      return { x: p.dot(basisU), y: p.dot(basisV) };
    });
    const center = fitCircle2D(pts);
    if (center) {
      centerU += center.x;
      centerV += center.y;
      centerCount++;
    }
  }
  if (centerCount === 0) {
    const average = new Vector3();
    for (const id of allCutVertices) average.add(cutPos[id]);
    average.multiplyScalar(1 / Math.max(allCutVertices.size, 1));
    centerU = average.dot(basisU);
    centerV = average.dot(basisV);
    centerCount = 1;
  }
  const origin = new Vector3()
    .addScaledVector(basisU, centerU / centerCount)
    .addScaledVector(basisV, centerV / centerCount);
  const seamPoint = cutPos[boundaryLoop[corners[0]]];
  const seamRadial = seamPoint.clone().sub(origin);
  seamRadial.addScaledVector(axis, -seamRadial.dot(axis));
  if (seamRadial.lengthSq() < 1e-12) {
    seamRadial.copy(cutPos[boundaryLoop[corners[2]]]).sub(origin);
    seamRadial.addScaledVector(axis, -seamRadial.dot(axis));
  }
  if (seamRadial.lengthSq() <= 1e-12) return null;
  const thetaStart = Math.atan2(seamRadial.dot(basisV), seamRadial.dot(basisU));
  const scaleU = width / (2 * Math.PI);
  const delta = new Map<number, number>();
  for (const id of allCutVertices) {
    const rel = cutPos[id].clone().sub(origin);
    const radial = rel.clone().addScaledVector(axis, -rel.dot(axis));
    const phi = Math.atan2(radial.dot(basisV), radial.dot(basisU));
    let d = phi - thetaStart;
    d = ((d % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    delta.set(id, d);
  }
  const adjacency = new Map<number, Set<number>>();
  for (const tri of triangles) {
    const ids = [tri.a, tri.b, tri.c];
    for (let e = 0; e < 3; e++) {
      const a = ids[e];
      const b = ids[(e + 1) % 3];
      let la = adjacency.get(a);
      if (!la) {
        la = new Set();
        adjacency.set(a, la);
      }
      la.add(b);
      let lb = adjacency.get(b);
      if (!lb) {
        lb = new Set();
        adjacency.set(b, lb);
      }
      lb.add(a);
    }
  }
  const candidate = new Map<number, Vec2>();
  for (const id of allCutVertices) {
    const rel = cutPos[id].clone().sub(origin);
    const axial = rel.dot(axis);
    const d = delta.get(id)!;
    let u = d * scaleU;
    if (seamCutIds.has(id)) {
      let sum = 0;
      let count = 0;
      for (const nb of adjacency.get(id) ?? []) {
        if (seamCutIds.has(nb)) continue;
        const dn = delta.get(nb)!;
        sum += dn > Math.PI ? dn - 2 * Math.PI : dn;
        count++;
      }
      const side = count > 0 ? sum / count : 0;
      u = side < 0 ? width : 0;
    }
    candidate.set(id, { x: u, y: axial });
  }
  const quality = triangleQuality(cutPos, triangles, candidate);
  if (
    quality &&
    quality.flips === 0 &&
    quality.maxRatio <= 3 &&
    quality.minRatio >= 0.3
  ) {
    return candidate;
  }
  return null;
}

function unwrapComponent(
  model: Model,
  index: ModelIndex,
  comp: number[],
  compSet: Set<number>,
  edgeMap: Map<string, EdgeRec>,
  internalEdges: Set<string>,
): PatchResult | null {
  const boundaryEdges = new Set<string>();
  const compEdges = new Map<string, number[]>();
  const primal = new Map<number, Set<number>>();
  const incidentEdges = new Map<number, Set<string>>();

  const addPrimal = (a: number, b: number): void => {
    let la = primal.get(a);
    if (!la) {
      la = new Set();
      primal.set(a, la);
    }
    la.add(b);
    let lb = primal.get(b);
    if (!lb) {
      lb = new Set();
      primal.set(b, lb);
    }
    lb.add(a);
  };

  for (const faceId of comp) {
    const face = model.faces.get(faceId);
    if (!face) return null;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        if (a === b) continue;
        const key = edgeKey(a, b);
        let list = compEdges.get(key);
        if (!list) {
          list = [];
          compEdges.set(key, list);
        }
        if (!list.includes(faceId)) list.push(faceId);
        if (!internalEdges.has(key)) boundaryEdges.add(key);
        addPrimal(a, b);
        let va = incidentEdges.get(a);
        if (!va) {
          va = new Set();
          incidentEdges.set(a, va);
        }
        va.add(key);
        let vb = incidentEdges.get(b);
        if (!vb) {
          vb = new Set();
          incidentEdges.set(b, vb);
        }
        vb.add(key);
      }
    }
  }

  const boundaryAdj = new Map<number, number[]>();
  for (const key of boundaryEdges) {
    const rec = edgeMap.get(key);
    if (!rec) continue;
    connect(boundaryAdj, rec.a, rec.b);
  }
  for (const list of boundaryAdj.values()) if (list.length !== 2) return null;

  const boundaryLoops: number[][] = [];
  const usedBoundary = new Set<number>();
  for (const start of boundaryAdj.keys()) {
    if (usedBoundary.has(start)) continue;
    const loop: number[] = [];
    let prev = -1;
    let cur = start;
    while (cur !== start || loop.length === 0) {
      if (usedBoundary.has(cur)) return null;
      loop.push(cur);
      usedBoundary.add(cur);
      const nbrs = boundaryAdj.get(cur)!;
      const next = nbrs[0] === prev ? nbrs[1] : nbrs[0];
      prev = cur;
      cur = next;
    }
    if (loop.length < 3) return null;
    boundaryLoops.push(loop);
  }
  if (boundaryLoops.length === 0) return null;

  const seamEdges = new Set<string>();
  const seamVertices = new Set<number>();
  const seamCorners: number[] = [];
  for (let li = 1; li < boundaryLoops.length; li++) {
    const sources = boundaryLoops[0];
    const targets = new Set(boundaryLoops[li]);
    const parent = new Map<number, number | null>();
    const queue: number[] = [];
    for (const s of sources) {
      parent.set(s, null);
      queue.push(s);
    }
    let end: number | null = null;
    for (let head = 0; head < queue.length && end === null; head++) {
      const cur = queue[head];
      for (const next of primal.get(cur) ?? []) {
        if (parent.has(next)) continue;
        parent.set(next, cur);
        if (targets.has(next)) {
          end = next;
          break;
        }
        queue.push(next);
      }
    }
    if (end === null) return null;
    let cur = end;
    let first = end;
    seamVertices.add(cur);
    while (true) {
      const prev = parent.get(cur);
      if (prev === undefined || prev === null) {
        first = cur;
        break;
      }
      seamEdges.add(edgeKey(prev, cur));
      cur = prev;
      seamVertices.add(cur);
    }
    seamCorners.push(first, end);
  }

  const cornerCut = new Map<string, number>();
  const cutPos: Vector3[] = [];
  const cutOriginal: number[] = [];
  const vertexFaces = new Map<number, number[]>();
  for (const faceId of comp) {
    const face = model.faces.get(faceId);
    if (!face) return null;
    const seen = new Set<number>();
    for (const loop of face.loops) {
      for (const vid of loop) {
        if (seen.has(vid)) continue;
        seen.add(vid);
        let list = vertexFaces.get(vid);
        if (!list) {
          list = [];
          vertexFaces.set(vid, list);
        }
        list.push(faceId);
      }
    }
  }

  const addCut = (position: Vector3, originalId: number): number => {
    const id = cutPos.length;
    cutPos.push(position.clone());
    cutOriginal.push(originalId);
    return id;
  };

  if (seamEdges.size === 0) {
    const cutByVertex = new Map<number, number>();
    for (const [vid, faces] of vertexFaces) {
      const cut = addCut(model.position(vid), vid);
      cutByVertex.set(vid, cut);
      for (const faceId of faces) cornerCut.set(`${faceId}|${vid}`, cut);
    }
  } else {
    for (const [vid, faces] of vertexFaces) {
      const parent = new Map<number, number>();
      for (const faceId of faces) parent.set(faceId, faceId);
      const find = (x: number): number => {
        let root = x;
        while (parent.get(root) !== root) root = parent.get(root)!;
        let cur = x;
        while (cur !== root) {
          const next = parent.get(cur)!;
          parent.set(cur, root);
          cur = next;
        }
        return root;
      };
      const union = (a: number, b: number): void => {
        const ra = find(a);
        const rb = find(b);
        if (ra === rb) return;
        parent.set(ra, rb);
      };
      for (const key of incidentEdges.get(vid) ?? []) {
        if (seamEdges.has(key)) continue;
        const owners = compEdges.get(key);
        if (!owners || owners.length < 2) continue;
        for (let i = 1; i < owners.length; i++) union(owners[0], owners[i]);
      }
      const rootCut = new Map<number, number>();
      for (const faceId of faces) {
        const root = find(faceId);
        let cut = rootCut.get(root);
        if (cut === undefined) {
          cut = addCut(model.position(vid), vid);
          rootCut.set(root, cut);
        }
        cornerCut.set(`${faceId}|${vid}`, cut);
      }
    }
  }

  const triangles: CutTriangle[] = [];
  for (const tri of index.tris) {
    if (!compSet.has(tri.faceId)) continue;
    const a = cornerCut.get(`${tri.faceId}|${tri.va}`);
    const b = cornerCut.get(`${tri.faceId}|${tri.vb}`);
    const c = cornerCut.get(`${tri.faceId}|${tri.vc}`);
    if (a === undefined || b === undefined || c === undefined) return null;
    if (a === b || b === c || a === c) continue;
    triangles.push({ a, b, c });
  }
  if (triangles.length === 0) return null;

  const edgeStats = new Map<string, { a: number; b: number; count: number }>();
  const weights = new Map<string, { i: number; j: number; w: number }>();
  const addWeight = (i: number, j: number, w: number): void => {
    const key = edgeKey(i, j);
    let rec = weights.get(key);
    if (!rec) {
      rec = { i: Math.min(i, j), j: Math.max(i, j), w: 0 };
      weights.set(key, rec);
    }
    rec.w += w;
  };
  const addEdgeCount = (i: number, j: number): void => {
    const key = edgeKey(i, j);
    let rec = edgeStats.get(key);
    if (!rec) {
      rec = { a: Math.min(i, j), b: Math.max(i, j), count: 0 };
      edgeStats.set(key, rec);
    }
    rec.count++;
  };

  for (const tri of triangles) {
    const ids = [tri.a, tri.b, tri.c];
    for (let e = 0; e < 3; e++) {
      const i = ids[e];
      const j = ids[(e + 1) % 3];
      const k = ids[(e + 2) % 3];
      addEdgeCount(i, j);
      const pi = cutPos[i];
      const pj = cutPos[j];
      const pk = cutPos[k];
      const v1x = pi.x - pk.x;
      const v1y = pi.y - pk.y;
      const v1z = pi.z - pk.z;
      const v2x = pj.x - pk.x;
      const v2y = pj.y - pk.y;
      const v2z = pj.z - pk.z;
      const cx = v1y * v2z - v1z * v2y;
      const cy = v1z * v2x - v1x * v2z;
      const cz = v1x * v2y - v1y * v2x;
      const crossLen = Math.hypot(cx, cy, cz);
      const len1 = Math.hypot(v1x, v1y, v1z);
      const len2 = Math.hypot(v2x, v2y, v2z);
      if (crossLen < 1e-12 || crossLen < 1e-9 * len1 * len2) continue;
      const cot = (v1x * v2x + v1y * v2y + v1z * v2z) / crossLen;
      addWeight(i, j, 0.5 * cot);
    }
  }
  for (const rec of weights.values()) if (rec.w < 1e-4) rec.w = 1e-4;

  const cutBoundaryAdj = new Map<number, number[]>();
  for (const rec of edgeStats.values()) {
    if (rec.count === 1) connect(cutBoundaryAdj, rec.a, rec.b);
  }
  if (cutBoundaryAdj.size === 0) return null;
  for (const list of cutBoundaryAdj.values()) if (list.length !== 2) return null;
  const boundaryLoop: number[] = [];
  const boundaryStart = cutBoundaryAdj.keys().next().value as number;
  {
    let prev = -1;
    let cur = boundaryStart;
    while (cur !== boundaryStart || boundaryLoop.length === 0) {
      if (boundaryLoop.length > cutBoundaryAdj.size) return null;
      if (boundaryLoop.includes(cur)) return null;
      boundaryLoop.push(cur);
      const nbrs = cutBoundaryAdj.get(cur)!;
      const next = nbrs[0] === prev ? nbrs[1] : nbrs[0];
      prev = cur;
      cur = next;
    }
    if (boundaryLoop.length !== cutBoundaryAdj.size) return null;
  }

  const boundarySet = new Set(boundaryLoop);
  const incidentTris = new Map<number, CutTriangle[]>();
  for (const tri of triangles) {
    for (const v of [tri.a, tri.b, tri.c]) {
      let list = incidentTris.get(v);
      if (!list) {
        list = [];
        incidentTris.set(v, list);
      }
      list.push(tri);
    }
  }
  const m = boundaryLoop.length;
  const boundaryUV = new Map<number, Vec2>();
  {
    const theta = new Map<number, number>();
    for (const v of boundaryLoop) {
      let sum = 0;
      for (const tri of incidentTris.get(v) ?? []) {
        const others = [tri.a, tri.b, tri.c].filter((x) => x !== v);
        if (others.length < 2) continue;
        const pv = cutPos[v];
        const p1 = cutPos[others[0]];
        const p2 = cutPos[others[1]];
        const ax = p1.x - pv.x;
        const ay = p1.y - pv.y;
        const az = p1.z - pv.z;
        const bx = p2.x - pv.x;
        const by = p2.y - pv.y;
        const bz = p2.z - pv.z;
        const la = Math.hypot(ax, ay, az);
        const lb = Math.hypot(bx, by, bz);
        if (la < 1e-12 || lb < 1e-12) continue;
        const cos = Math.max(-1, Math.min(1, (ax * bx + ay * by + az * bz) / (la * lb)));
        sum += Math.acos(cos);
      }
      theta.set(v, sum);
    }
    const lengths: number[] = [];
    for (let i = 0; i < m; i++) {
      lengths.push(cutPos[boundaryLoop[i]].distanceTo(cutPos[boundaryLoop[(i + 1) % m]]));
    }
    const turns = boundaryLoop.map((v) => Math.PI - (theta.get(v) ?? Math.PI));
    const residual = 2 * Math.PI - turns.reduce((sum, value) => sum + value, 0);
    if (Number.isFinite(residual)) {
      const adjust = residual / m;
      for (let i = 0; i < m; i++) turns[i] += adjust;
    }
    const cornerIndices: number[] = [];
    for (let i = 0; i < m; i++) {
      const value = theta.get(boundaryLoop[i]) ?? Math.PI;
      if (value < (3 * Math.PI) / 4) cornerIndices.push(i);
    }
    if (cornerIndices.length === 4) {
      const corners = cornerIndices;
      const arcLengths: number[] = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        let i = corners[k];
        const end = corners[(k + 1) % 4];
        let dist = 0;
        while (i !== end) {
          dist += lengths[i];
          i = (i + 1) % m;
        }
        arcLengths[k] = dist;
      }
      const width = (arcLengths[0] + arcLengths[2]) / 2;
      const height = (arcLengths[1] + arcLengths[3]) / 2;
      if (!(width > 1e-9) || !(height > 1e-9)) return null;
      const cornerPos: Vec2[] = [
        { x: 0, y: 0 },
        { x: width, y: 0 },
        { x: width, y: height },
        { x: 0, y: height },
      ];
      for (let k = 0; k < 4; k++) {
        boundaryUV.set(boundaryLoop[corners[k]], cornerPos[k]);
      }
      for (let k = 0; k < 4; k++) {
        const start = corners[k];
        const end = corners[(k + 1) % 4];
        const p0 = cornerPos[k];
        const p1 = cornerPos[(k + 1) % 4];
        let i = start;
        let dist = 0;
        while (i !== end) {
          dist += lengths[i];
          const next = (i + 1) % m;
          const t = arcLengths[k] > 1e-12 ? dist / arcLengths[k] : 0;
          boundaryUV.set(boundaryLoop[next], {
            x: p0.x + (p1.x - p0.x) * t,
            y: p0.y + (p1.y - p0.y) * t,
          });
          i = next;
        }
      }
    } else {
      let x = 0;
      let y = 0;
      let angle = 0;
      boundaryUV.set(boundaryLoop[0], { x: 0, y: 0 });
      for (let i = 0; i < m - 1; i++) {
        x += Math.cos(angle) * lengths[i];
        y += Math.sin(angle) * lengths[i];
        boundaryUV.set(boundaryLoop[i + 1], { x, y });
        angle += turns[(i + 1) % m];
      }
    }
  }
  let area2 = 0;
  for (let i = 0; i < m; i++) {
    const p = boundaryUV.get(boundaryLoop[i])!;
    const q = boundaryUV.get(boundaryLoop[(i + 1) % m])!;
    area2 += p.x * q.y - q.x * p.y;
  }
  if (Math.abs(area2) < 1e-9) return null;

  const neighbors = new Map<number, Array<{ j: number; w: number }>>();
  const addNeighbor = (i: number, j: number, w: number): void => {
    let list = neighbors.get(i);
    if (!list) {
      list = [];
      neighbors.set(i, list);
    }
    list.push({ j, w });
  };
  for (const rec of weights.values()) {
    addNeighbor(rec.i, rec.j, rec.w);
    addNeighbor(rec.j, rec.i, rec.w);
  }

  const allCutVertices = new Set<number>();
  for (const tri of triangles) {
    allCutVertices.add(tri.a);
    allCutVertices.add(tri.b);
    allCutVertices.add(tri.c);
  }
  const interior: number[] = [];
  for (const v of allCutVertices) if (!boundarySet.has(v)) interior.push(v);
  interior.sort((a, b) => a - b);
  const seamCutIds = new Set<number>();
  for (let id = 0; id < cutOriginal.length; id++) {
    if (seamVertices.has(cutOriginal[id])) seamCutIds.add(id);
  }

  const solveHarmonic = (): Map<number, Vec2> | null => {
    const result = new Map<number, Vec2>();
    let avgU = 0;
    let avgV = 0;
    for (const [id, point] of boundaryUV) {
      result.set(id, { x: point.x, y: point.y });
      avgU += point.x;
      avgV += point.y;
    }
    if (boundaryUV.size > 0) {
      avgU /= boundaryUV.size;
      avgV /= boundaryUV.size;
    }
    if (interior.length === 0) return result;
    const rowIndex = new Map<number, number>();
    for (let i = 0; i < interior.length; i++) rowIndex.set(interior[i], i);
    const n = interior.length;
    const diag = new Float64Array(n);
    const rows: Array<Array<{ col: number; w: number }>> = Array.from({ length: n }, () => []);
    const rhsU = new Float64Array(n);
    const rhsV = new Float64Array(n);
    for (let r = 0; r < n; r++) {
      const v = interior[r];
      for (const { j, w } of neighbors.get(v) ?? []) {
        const col = rowIndex.get(j);
        if (col === undefined) {
          const point = boundaryUV.get(j);
          if (!point) return null;
          rhsU[r] += w * point.x;
          rhsV[r] += w * point.y;
        } else {
          rows[r].push({ col, w });
        }
        diag[r] += w;
      }
      if (diag[r] < 1e-12) return null;
    }
    const solve = (rhs: Float64Array, init: number): Float64Array | null => {
      const x = new Float64Array(n);
      x.fill(init);
      const apply = (src: Float64Array, dst: Float64Array): void => {
        for (let r = 0; r < n; r++) {
          let value = diag[r] * src[r];
          for (const { col, w } of rows[r]) value -= w * src[col];
          dst[r] = value;
        }
      };
      const r = new Float64Array(n);
      const z = new Float64Array(n);
      const p = new Float64Array(n);
      const ap = new Float64Array(n);
      const ax = new Float64Array(n);
      apply(x, ax);
      for (let i = 0; i < n; i++) r[i] = rhs[i] - ax[i];
      let rhsNorm = 0;
      for (let i = 0; i < n; i++) rhsNorm += rhs[i] * rhs[i];
      const tol2 = Math.max(1, rhsNorm) * 1e-16;
      let rNorm = 0;
      for (let i = 0; i < n; i++) rNorm += r[i] * r[i];
      if (rNorm <= tol2) return x;
      let rz = 0;
      for (let i = 0; i < n; i++) {
        z[i] = r[i] / diag[i];
        p[i] = z[i];
        rz += r[i] * z[i];
      }
      const maxIter = Math.max(500, n * 4);
      for (let iter = 0; iter < maxIter; iter++) {
        apply(p, ap);
        let pap = 0;
        for (let i = 0; i < n; i++) pap += p[i] * ap[i];
        if (!Number.isFinite(pap) || Math.abs(pap) < 1e-30) return null;
        const alpha = rz / pap;
        rNorm = 0;
        for (let i = 0; i < n; i++) {
          x[i] += alpha * p[i];
          r[i] -= alpha * ap[i];
          rNorm += r[i] * r[i];
        }
        if (rNorm <= tol2) return x;
        let rzNext = 0;
        for (let i = 0; i < n; i++) {
          z[i] = r[i] / diag[i];
          rzNext += r[i] * z[i];
        }
        if (!Number.isFinite(rzNext) || Math.abs(rz) < 1e-30) return null;
        const beta = rzNext / rz;
        for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
        rz = rzNext;
      }
      return x;
    };
    const solvedU = solve(rhsU, avgU);
    const solvedV = solve(rhsV, avgV);
    if (!solvedU || !solvedV) return null;
    for (let r = 0; r < n; r++) {
      result.set(interior[r], { x: solvedU[r], y: solvedV[r] });
    }
    return result;
  };

  let uv = solveHarmonic();
  if (!uv) return null;
  const harmonicQuality = triangleQuality(cutPos, triangles, uv);
  if (
    !harmonicQuality ||
    harmonicQuality.flips > 0 ||
    harmonicQuality.maxRatio > 4 ||
    harmonicQuality.minRatio < 0.25
  ) {
    let replacement: Map<number, Vec2> | null = null;
    if (seamCorners.length === 2) {
      const seamA = model.position(seamCorners[0]);
      const seamB = model.position(seamCorners[1]);
      const cornerIndices: number[] = [];
      for (let i = 0; i < m; i++) {
        const point = cutPos[boundaryLoop[i]];
        if (
          point.distanceToSquared(seamA) < 1e-12 ||
          point.distanceToSquared(seamB) < 1e-12
        ) {
          cornerIndices.push(i);
        }
      }
      if (cornerIndices.length === 4) {
        const corners = cornerIndices;
        const startPos = cutPos[boundaryLoop[corners[0]]];
        const endPos = cutPos[boundaryLoop[corners[2]]];
        const dir = endPos.clone().sub(startPos);
        const hasDir = dir.lengthSq() > 1e-12;
        if (hasDir) dir.normalize();
        const arcLengths = [0, 0, 0, 0];
        const sideLengths = [0, 0, 0, 0];
        for (let k = 0; k < 4; k++) {
          let i = corners[k];
          const end = corners[(k + 1) % 4];
          while (i !== end) {
            const p0 = cutPos[boundaryLoop[i]];
            const p1 = cutPos[boundaryLoop[(i + 1) % m]];
            const len = p0.distanceTo(p1);
            arcLengths[k] += len;
            let include = true;
            if (hasDir && len > 1e-12) {
              const dot =
                ((p1.x - p0.x) * dir.x +
                  (p1.y - p0.y) * dir.y +
                  (p1.z - p0.z) * dir.z) /
                len;
              if (Math.abs(dot) > 0.75) include = false;
            }
            if (include) sideLengths[k] += len;
            i = (i + 1) % m;
          }
          if (sideLengths[k] < 1e-9) sideLengths[k] = arcLengths[k];
        }
        const width = (sideLengths[0] + sideLengths[2]) / 2;
        const height = (arcLengths[1] + arcLengths[3]) / 2;
        if (width > 1e-9 && height > 1e-9) {
          replacement = unwrapTubePatch(
            model,
            index,
            comp,
            cutPos,
            triangles,
            boundaryLoops,
            boundaryLoop,
            corners,
            seamCutIds,
            allCutVertices,
            width,
          );
        }
      }
    }
    if (!replacement) return null;
    uv = replacement;
  }

  // Align the patch to the default projection of its first face, without
  // changing the texture scale.
  const seedId = comp.reduce((min, id) => Math.min(min, id), comp[0]);
  const seedFace = model.faces.get(seedId);
  const seedInfo = index.faces.get(seedId);
  if (!seedFace || !seedInfo) return null;
  const seedLoop = seedFace.loops[0] ?? [];
  const seedCut: number[] = [];
  const seedDefault: Vec2[] = [];
  const defaultFrame = frameFromNormal(new Vector3(0, 0, 0), seedInfo.normal);
  for (const vid of seedLoop) {
    const cut = cornerCut.get(`${seedId}|${vid}`);
    if (cut === undefined || !uv.has(cut)) return null;
    seedCut.push(cut);
    const p = model.position(vid);
    seedDefault.push({ x: p.dot(defaultFrame.u), y: p.dot(defaultFrame.v) });
  }
  if (seedCut.length < 3) return null;
  let seedAreaH = 0;
  let seedAreaD = 0;
  for (let i = 0; i < seedCut.length; i++) {
    const j = (i + 1) % seedCut.length;
    const a = uv.get(seedCut[i])!;
    const b = uv.get(seedCut[j])!;
    seedAreaH += a.x * b.y - b.x * a.y;
    seedAreaD += seedDefault[i].x * seedDefault[j].y - seedDefault[j].x * seedDefault[i].y;
  }
  if (Math.abs(seedAreaH) < 1e-12 || Math.abs(seedAreaD) < 1e-12) return null;
  if (seedAreaH * seedAreaD < 0) {
    for (const [id, p] of uv) uv.set(id, { x: -p.x, y: p.y });
  }
  let edgeIndex = -1;
  let edgeLenD = 0;
  for (let i = 0; i < seedLoop.length; i++) {
    const j = (i + 1) % seedLoop.length;
    const dx = seedDefault[j].x - seedDefault[i].x;
    const dy = seedDefault[j].y - seedDefault[i].y;
    const len = dx * dx + dy * dy;
    if (len > edgeLenD) {
      edgeLenD = len;
      edgeIndex = i;
    }
  }
  if (edgeIndex < 0) return null;
  {
    const j = (edgeIndex + 1) % seedCut.length;
    const h0 = uv.get(seedCut[edgeIndex])!;
    const h1 = uv.get(seedCut[j])!;
    const hx = h1.x - h0.x;
    const hy = h1.y - h0.y;
    const d0 = seedDefault[edgeIndex];
    const d1 = seedDefault[j];
    const dx = d1.x - d0.x;
    const dy = d1.y - d0.y;
    const hl = Math.hypot(hx, hy);
    const dl = Math.hypot(dx, dy);
    if (hl < 1e-10 || dl < 1e-10) return null;
    const cos = (hx * dx + hy * dy) / (hl * dl);
    const sin = (hx * dy - hy * dx) / (hl * dl);
    const rotated0x = h0.x * cos - h0.y * sin;
    const rotated0y = h0.x * sin + h0.y * cos;
    const shiftX = d0.x - rotated0x;
    const shiftY = d0.y - rotated0y;
    for (const [id, p] of uv) {
      uv.set(id, {
        x: p.x * cos - p.y * sin + shiftX,
        y: p.x * sin + p.y * cos + shiftY,
      });
    }
  }

  return { cornerCut, uv };
}
