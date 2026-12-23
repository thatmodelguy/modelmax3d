import { Vector3 } from 'three';
import {
  Model,
  WELD_EPS,
  collapseDuplicates,
  edgeKey,
  faceUsesEdge,
  frameFromNormal,
  newellNormal,
  to2D,
  type Face,
} from './model';

/**
 * Bevel (chamfer) of a solid edge.
 *
 * Convex solids are beveled by cutting every selected edge with its bevel
 * planes and capping each cut. Cuts that meet at a corner trim each other into
 * miters. A rounded edge uses several tangent planes around the arc. Other
 * solids use the general edge-trim path with the same chamfer and rounding
 * options. Unsupported edges return false and leave the model unchanged.
 */

const EPS = 1e-4;
const EDGE_PACK_BASE = 67108864;

/** Numeric edge key for large-model scans (vertex ids stay below the base). */
function packEdge(a: number, b: number): number {
  return a < b ? a * EDGE_PACK_BASE + b : b * EDGE_PACK_BASE + a;
}
/** Smallest normal dot product accepted between smooth corner faces. */
const MIN_SMOOTH_DOT = 0.5;
const MIN_CAP_DOT = 0.05;
/** How far past the strip seam the shared lens vertices move. */
const LENS_SETBACK = 1.5;
/** Tolerance for the two generator lines to meet at the seam. */
const LENS_LINE_GAP_TOL = 1e-4;
/** Keep moved profile points this far from the edge end. */
const LENS_EDGE_MARGIN = 1e-5;

/** Options for a bevel. Omit angle for a symmetrical chamfer. */
export interface BevelOptions {
  /** Chamfer angle in degrees, measured from the reference face next to the edge. */
  angle?: number;
  /** Make a rounded edge with arc segments instead of a flat chamfer. */
  round?: boolean;
  /** Number of segments in a rounded edge (default 6, clamped to 2..32). */
  segments?: number;
}

interface BevelSettings {
  round: boolean;
  angle: number | null;
  segments: number;
}

function bevelSettings(options: BevelOptions): BevelSettings | null {
  if (options.round === true) {
    const raw = options.segments ?? 6;
    if (!Number.isFinite(raw)) return null;
    return { round: true, angle: null, segments: Math.max(2, Math.min(32, Math.round(raw))) };
  }
  const angle = options.angle ?? null;
  if (angle !== null && (!Number.isFinite(angle) || angle <= 0 || angle >= 180)) return null;
  return { round: false, angle, segments: 6 };
}

/** True when the two faces walk the edge a-b in opposite directions. */
function edgeDirectionsOpposite(f1: Face, f2: Face, a: number, b: number): boolean {
  const walk = (face: Face): number => {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const x = loop[i];
        const y = loop[(i + 1) % loop.length];
        if (x === a && y === b) return 1;
        if (x === b && y === a) return -1;
      }
    }
    return 0;
  };
  const d1 = walk(f1);
  const d2 = walk(f2);
  return d1 !== 0 && d2 !== 0 && d1 !== d2;
}

/** True when the edge between f1 and f2 is a convex solid corner. */
function edgePairConvex(model: Model, f1: Face, f2: Face, a: number, b: number): boolean {
  const n1 = model.faceNormal(f1);
  const n2 = model.faceNormal(f2);
  if (Math.abs(n1.dot(n2)) > 1 - 1e-6) return false;
  const inward1 = edgeInward(model, f1, a, b);
  const inward2 = edgeInward(model, f2, a, b);
  if (!inward1 || !inward2) return false;
  return n2.dot(inward1) < -EPS && n1.dot(inward2) < -EPS;
}

/** All faces that use edge a-b. */
function edgeUsers(model: Model, a: number, b: number): Face[] {
  const adjacent: Face[] = [];
  for (const f of model.faces.values()) if (faceUsesEdge(f, a, b)) adjacent.push(f);
  return adjacent;
}

/**
 * The two faces next to an edge. The order is stable and independent of face
 * ids: the face normal closest to Z is the angle reference, then Y, then X.
 * Ties fall back to the face id. A flat rim face can share an edge with two
 * box faces: two of the three faces are coplanar on opposite sides of the
 * edge, and the corner is between the third face and the coplanar face that
 * makes a convex edge.
 */
function adjacentFaces(model: Model, a: number, b: number): [Face, Face] | null {
  if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) return null;
  return adjacentFacesFrom(model, a, b, edgeUsers(model, a, b));
}

/** Pick the bevel face pair from a known list of faces on edge a-b. */
function adjacentFacesFrom(
  model: Model,
  a: number,
  b: number,
  adjacent: Face[],
): [Face, Face] | null {
  if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) return null;
  let pair: [Face, Face] | null = null;
  if (adjacent.length === 2) {
    pair = [adjacent[0], adjacent[1]];
  } else if (adjacent.length === 3) {
    for (let i = 0; i < 3 && !pair; i++) {
      for (let j = i + 1; j < 3 && !pair; j++) {
        const f1 = adjacent[i];
        const f2 = adjacent[j];
        if (model.faceNormal(f1).dot(model.faceNormal(f2)) < 1 - 1e-6) continue;
        const other = adjacent[3 - i - j];
        if (edgeDirectionsOpposite(f1, f2, a, b)) {
          if (edgePairConvex(model, f1, other, a, b)) pair = [f1, other];
          else if (edgePairConvex(model, f2, other, a, b)) pair = [f2, other];
        } else {
          // Overlapping coplanar faces on the same side of the edge: pair the
          // corner face with the solid face next to the overlapping sheet.
          if (edgePairConvex(model, f1, other, a, b)) pair = [f1, other];
          else if (edgePairConvex(model, f2, other, a, b)) pair = [f2, other];
        }
      }
    }
  }
  if (!pair) return null;
  const rank = (face: Face): [number, number, number, number] => {
    const n = model.faceNormal(face);
    return [Math.abs(n.z), Math.abs(n.y), Math.abs(n.x), face.id];
  };
  const ra = rank(pair[0]);
  const rb = rank(pair[1]);
  let cmp = 0;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(ra[i] - rb[i]) > 1e-6) {
      cmp = rb[i] - ra[i];
      break;
    }
  }
  if (cmp === 0) cmp = ra[3] - rb[3];
  return cmp <= 0 ? [pair[0], pair[1]] : [pair[1], pair[0]];
}

/** True when edge a-b can be beveled: two faces, or a box edge under a flat rim. */
export function canBevelEdge(model: Model, a: number, b: number): boolean {
  return adjacentFaces(model, a, b) !== null;
}

function clampedDot(a: Vector3, b: Vector3): number {
  return Math.max(-1, Math.min(1, a.dot(b)));
}

/** Angles and face-2 offset for an angled chamfer measured from face 1. */
function chamferFit(
  n1: Vector3,
  n2: Vector3,
  distance: number,
  angleDeg: number,
): { rad: number; second: number } | null {
  const dot = clampedDot(n1, n2);
  if (dot > 1 - 1e-6 || dot < -1 + 1e-4) return null;
  const alpha = Math.acos(dot);
  const rad = (angleDeg * Math.PI) / 180;
  if (rad <= EPS || rad >= alpha - EPS) return null;
  const other = Math.sin(alpha - rad);
  if (other <= 1e-6) return null;
  const second = (distance * Math.sin(rad)) / other;
  if (!(second > EPS)) return null;
  return { rad, second };
}

interface ArcProfile {
  normals: Vector3[];
  middleDirs: Vector3[];
  trim: number;
  tangent: number;
  spread: number;
  centerOffset: Vector3;
}

/** Tangent normals and centers for a rounded edge between two faces. */
function arcProfile(
  n1: Vector3,
  n2: Vector3,
  radius: number,
  segments: number,
  concave: boolean,
): ArcProfile | null {
  const dot = clampedDot(n1, n2);
  if (dot > 1 - 1e-6 || dot < -1 + 1e-3) return null;
  const alpha = Math.acos(dot);
  const half = alpha / 2;
  if (half >= Math.PI / 2 - 1e-3) return null;
  const tangent = radius * Math.tan(half);
  const delta = alpha / segments;
  const trim = tangent - radius * Math.tan(delta / 4);
  if (!(trim > EPS)) return null;
  const e = n2.clone().addScaledVector(n1, -dot);
  if (e.lengthSq() < 1e-12) return null;
  e.normalize();
  const normalAt = (beta: number): Vector3 =>
    n1.clone().multiplyScalar(Math.cos(beta)).addScaledVector(e, Math.sin(beta)).normalize();
  const normals: Vector3[] = [];
  for (let i = 0; i < segments; i++) normals.push(normalAt((i + 0.5) * delta));
  const middleDirs: Vector3[] = [];
  for (let j = 1; j < segments; j++) middleDirs.push(normalAt(j * delta));
  const sign = concave ? 1 : -1;
  const centerOffset = n1
    .clone()
    .multiplyScalar(sign * radius)
    .addScaledVector(e, sign * tangent);
  return { normals, middleDirs, trim, tangent, spread: radius / Math.cos(delta / 2), centerOffset };
}

interface GeneralEdgePlan {
  a: number;
  b: number;
  f1: Face;
  f2: Face;
  n1: Vector3;
  n2: Vector3;
  d1: number;
  d2: number;
  concave: boolean;
  round: (ArcProfile & { radialSign: number }) | null;
}

function faceInward(normal: Vector3, dir: Vector3): Vector3 | null {
  const inward = new Vector3().crossVectors(normal, dir);
  return inward.length() < 0.5 ? null : inward.normalize();
}

/** In-face direction into the face from edge a-b, following the face loop. */
function edgeInward(model: Model, face: Face, a: number, b: number): Vector3 | null {
  const normal = model.faceNormal(face);
  for (const loop of face.loops) {
    const n = loop.length;
    for (let i = 0; i < n; i++) {
      const x = loop[i];
      const y = loop[(i + 1) % n];
      if (!((x === a && y === b) || (x === b && y === a))) continue;
      const dir = model.position(y).sub(model.position(x));
      if (dir.length() < EPS) return null;
      dir.normalize();
      return faceInward(normal, dir);
    }
  }
  return null;
}

interface Point2 {
  x: number;
  y: number;
}

function projectPoints2D(points: Vector3[], normal: Vector3): Point2[] {
  const frame = frameFromNormal(points[0], normal);
  return points.map((p) => to2D(frame, p));
}

function cross2(a: Point2, b: Point2, c: Point2): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function pointInTriangle(p: Point2, a: Point2, b: Point2, c: Point2): boolean {
  return cross2(p, a, b) > 1e-9 && cross2(p, b, c) > 1e-9 && cross2(p, c, a) > 1e-9;
}

/** True when a polygon does not cross itself in the plane with the given normal. */
function isSimpleLoop2D(pts: Vector3[], normal: Vector3): boolean {
  if (pts.length < 4) return true;
  const flat = projectPoints2D(pts, normal);
  const n = flat.length;
  for (let i = 0; i < n; i++) {
    const a = flat[i];
    const b = flat[(i + 1) % n];
    for (let j = i + 1; j < n; j++) {
      if ((j + 1) % n === i || j === (i + 1) % n) continue;
      const c = flat[j];
      const d = flat[(j + 1) % n];
      const c1 = cross2(a, b, c);
      const c2 = cross2(a, b, d);
      const c3 = cross2(c, d, a);
      const c4 = cross2(c, d, b);
      const eps = 1e-9;
      if (
        ((c1 > eps && c2 < -eps) || (c1 < -eps && c2 > eps)) &&
        ((c3 > eps && c4 < -eps) || (c3 < -eps && c4 > eps))
      ) {
        return false;
      }
    }
  }
  return true;
}

function addWeldedVertex(model: Model, p: Vector3): number {
  const existing = model.findVertexNear(p, WELD_EPS);
  return existing !== null ? existing : model.addVertex(p);
}

interface EdgeOcc {
  faceId: number;
  loopIndex: number;
  index: number;
  u: number;
  v: number;
}

interface PatchTriangle {
  ids: number[];
  nrm: Vector3;
}

interface ChainEdge {
  occ: EdgeOcc;
  face: Face | null;
  normal: Vector3;
  farU: Vector3 | null;
  farV: Vector3 | null;
}

type ChainEdgeLookup = Map<string, ChainEdge>;

interface LensSlideLine {
  id: number;
  from: Vector3;
  unit: Vector3;
  len: number;
}

/** Build the two-strip lens patch for a rounded corner loop. */
function buildLensPatch(
  chainA: number[],
  chainD: number[],
  segments: number,
  posOf: (id: number) => Vector3,
  normal: Vector3,
): PatchTriangle[] | null {
  const tris: PatchTriangle[] = [];
  const total = new Vector3();
  for (let k = 0; k < segments; k++) {
    for (const ids of [
      [chainA[k], chainA[k + 1], chainD[k + 1]],
      [chainA[k], chainD[k + 1], chainD[k]],
    ]) {
      if (new Set(ids).size !== 3) continue;
      const nrm = newellNormal(ids.map(posOf));
      if (nrm.length() < 1e-9) return null;
      total.add(nrm);
      tris.push({ ids, nrm });
    }
  }
  if (total.dot(normal) < 1e-12) return null;
  const flip = total.dot(normal) < 0;
  return tris.map(({ ids, nrm }) =>
    flip ? { ids: [ids[0], ids[2], ids[1]], nrm: nrm.clone().negate() } : { ids, nrm },
  );
}

/** Check that a corner patch faces outward and flows into the strip faces. */
/** True when two triangles of a smooth patch meet at a visible crease. */
function patchHasFold(tris: PatchTriangle[]): boolean {
  const byEdge = new Map<string, Vector3[]>();
  for (const tri of tris) {
    const n = tri.nrm.clone().normalize();
    for (let i = 0; i < 3; i++) {
      const k = edgeKey(tri.ids[i], tri.ids[(i + 1) % 3]);
      const list = byEdge.get(k);
      if (!list) {
        byEdge.set(k, [n]);
        continue;
      }
      for (const other of list) {
        if (n.dot(other) < MIN_SMOOTH_DOT) return true;
      }
      list.push(n);
    }
  }
  return false;
}

function validateCornerPatch(
  tris: PatchTriangle[],
  capNormal: Vector3,
  lookup: ChainEdgeLookup,
): boolean {
  for (const tri of tris) {
    const nrm = tri.nrm.clone().normalize();
    if (nrm.dot(capNormal) <= MIN_CAP_DOT) return false;
    for (let i = 0; i < 3; i++) {
      const edge = lookup.get(edgeKey(tri.ids[i], tri.ids[(i + 1) % 3]));
      if (edge && nrm.dot(edge.normal) < MIN_SMOOTH_DOT) return false;
    }
  }
  return true;
}

function farEndOnEdge(edge: ChainEdge | undefined, vertex: number): Vector3 | null {
  if (!edge) return null;
  if (vertex === edge.occ.u) return edge.farU;
  if (vertex === edge.occ.v) return edge.farV;
  return null;
}

function lensSlideLine(
  lookup: ChainEdgeLookup,
  chain: number[],
  k: number,
  posOf: (id: number) => Vector3,
): LensSlideLine | null {
  const id = chain[k];
  const edge = lookup.get(edgeKey(id, chain[k + 1]));
  const far = farEndOnEdge(edge, id);
  if (!far) return null;
  const from = posOf(id);
  const dir = far.clone().sub(from);
  const len = dir.length();
  if (len < WELD_EPS) return null;
  return { id, from, unit: dir.multiplyScalar(1 / len), len };
}

function lensSlideIntersection(
  sa: LensSlideLine,
  sd: LensSlideLine,
): { ta: number; td: number } | null {
  const r = sd.from.clone().sub(sa.from);
  const c = sa.unit.dot(sd.unit);
  const denom = 1 - c * c;
  if (denom < 1e-8) return null;
  const ra = r.dot(sa.unit);
  const rd = r.dot(sd.unit);
  return { ta: (ra - c * rd) / denom, td: (c * ra - rd) / denom };
}

function lensSlidePoints(
  sa: LensSlideLine,
  sd: LensSlideLine,
): { a: Vector3; d: Vector3 } | null {
  const hit = lensSlideIntersection(sa, sd);
  if (!hit) return null;
  const { ta, td } = hit;
  const qa = sa.from.clone().addScaledVector(sa.unit, ta);
  const qd = sd.from.clone().addScaledVector(sd.unit, td);
  const gapTol = LENS_LINE_GAP_TOL * Math.max(1, Math.min(sa.len, sd.len));
  const newTa = ta * LENS_SETBACK;
  const newTd = td * LENS_SETBACK;
  if (
    qa.distanceTo(qd) > gapTol ||
    ta <= 1e-6 ||
    td <= 1e-6 ||
    newTa >= sa.len - LENS_EDGE_MARGIN ||
    newTd >= sd.len - LENS_EDGE_MARGIN
  ) {
    return null;
  }
  const a = sa.from.clone().addScaledVector(sa.unit, newTa);
  const d = sd.from.clone().addScaledVector(sd.unit, newTd);
  // Compare with the edge scale, not a fixed length. Small bevel distances
  // give a small seam separation that must still be usable.
  if (a.distanceTo(d) < 1e-7 * Math.max(1, Math.min(sa.len, sd.len))) return null;
  return { a, d };
}

/**
 * At a reflex corner the two rounded strips overlap past their intersection
 * seam, so the corner loop faces inward. Move the shared profile vertices
 * along their generator edges to the kept side of the seam. Returns null when
 * the seam cannot be used.
 */
function reflexLensSlides(
  chainA: number[],
  chainD: number[],
  segments: number,
  lookup: ChainEdgeLookup,
  posOf: (id: number) => Vector3,
): Map<number, Vector3> | null {
  const moves = new Map<number, Vector3>();
  for (let k = 1; k < segments; k++) {
    const sa = lensSlideLine(lookup, chainA, k, posOf);
    const sd = lensSlideLine(lookup, chainD, k, posOf);
    if (!sa || !sd || sa.id === sd.id || moves.has(sa.id) || moves.has(sd.id)) return null;
    const slide = lensSlidePoints(sa, sd);
    if (!slide) return null;
    moves.set(sa.id, slide.a);
    moves.set(sd.id, slide.d);
  }
  return moves.size > 0 ? moves : null;
}

/** Replace the target geometry with a finished work model. */
function replaceModelGeometry(target: Model, source: Model): void {
  target.vertices.clear();
  for (const [id, v] of source.vertices) target.vertices.set(id, v);
  target.faces.clear();
  for (const [id, f] of source.faces) target.faces.set(id, f);
  target.looseEdges = source.looseEdges;
  target.nextVertexId = source.nextVertexId;
  target.nextFaceId = source.nextFaceId;
}

/**
 * General bevel path for solids that are not convex. Each face loop moves its
 * selected edges inward by the cut distance. Bevel faces join the moved edges.
 * At edge ends, leftover boundary loops either trim a corner or become a cap.
 */
function bevelGeneralEdges(
  model: Model,
  edges: Array<[number, number]>,
  distance: number,
  settings: BevelSettings,
  restoreOrientation?: ReadonlySet<number>,
  removeFaceIds?: ReadonlySet<number>,
  ignoredEdges?: ReadonlyArray<[number, number]>,
): boolean {
  const plans = new Map<string, GeneralEdgePlan>();
  for (const [a, b] of edges) {
    const k = edgeKey(a, b);
    const faces = adjacentFaces(model, a, b);
    if (!faces) continue;
    const [f1, f2] = faces;
    const n1 = model.faceNormal(f1);
    const n2 = model.faceNormal(f2);
    const inward1 = edgeInward(model, f1, a, b);
    if (!inward1) continue;
    const edgeDot = n2.dot(inward1);
    if (Math.abs(edgeDot) < 1e-6) continue;
    const concave = edgeDot > 0;
    if (clampedDot(n1, n2) > 1 - 1e-6) continue;
    let d1 = distance;
    let d2 = distance;
    let round: GeneralEdgePlan['round'] = null;
    if (settings.round) {
      const profile = arcProfile(n1, n2, distance, settings.segments, concave);
      if (!profile) continue;
      d1 = profile.trim;
      d2 = profile.trim;
      round = { ...profile, radialSign: concave ? -1 : 1 };
    } else if (settings.angle !== null) {
      const fit = chamferFit(n1, n2, distance, settings.angle);
      if (!fit) continue;
      d1 = distance;
      d2 = fit.second;
    }
    plans.set(k, { a, b, f1, f2, n1, n2, d1, d2, concave, round });
  }
  if (plans.size === 0) return false;

  const work = new Model();
  for (const v of model.vertices.values()) work.vertices.set(v.id, { ...v });
  work.nextVertexId = model.nextVertexId;
  work.nextFaceId = model.nextFaceId;
  work.looseEdges = model.looseEdges.map(([x, y]) => [x, y]);
  // Keep weld tolerance below the size of the cut so small bevels do not
  // merge profile vertices from separate strips at a corner.
  const weldEps = Math.min(WELD_EPS, Math.max(1e-8, distance * 1e-3));
  const addVertex = (p: Vector3): number => {
    const existing = work.findVertexNear(p, weldEps);
    return existing !== null ? existing : work.addVertex(p);
  };
  const cornersByFace = new Map<number, Map<number, number>>();
  /** Work vertex for each original vertex that the bevel did not move. */
  const origToWork = new Map<number, number>();
  const faceKind = new Map<number, 'orig' | 'bevel' | 'cap'>();
  const facePlanes = new Map<number, { normal: Vector3; c: number }>();
  /** Work face for each original face, and work faces of temporary closing caps. */
  const origWorkIds = new Map<number, number>();
  const modifiedWorkIds = new Set<number>();
  const temporaryWorkIds = new Set<number>();
  /** The two original faces next to each new bevel face. */
  const bevelOrigins = new Map<number, [number, number]>();
  /** Original vertex for each generated round-profile vertex at an edge end. */
  const profileOwner = new Map<number, number>();
  /** Original edge key for each middle round-profile vertex. */
  const profileEdge = new Map<number, string>();

  const addWorkFace = (
    loops: number[][],
    kind: 'orig' | 'bevel' | 'cap',
    face: Face | null = null,
    smooth = false,
  ): number => {
    const id = work.addFace(
      loops,
      face ? face.smooth : smooth,
      face ? face.smoothness : 1,
      face ? face.materialId : null,
      face?.uvTransform ?? null,
      face?.uvProjected === true,
      face?.uvAuto === true,
    );
    faceKind.set(id, kind);
    return id;
  };

  for (const face of model.faces.values()) {
    let hasSelected = false;
    for (const loop of face.loops) {
      if (loop.length < 3) return false;
      for (let i = 0; i < loop.length; i++) {
        if (plans.has(edgeKey(loop[i], loop[(i + 1) % loop.length]))) {
          hasSelected = true;
          break;
        }
      }
      if (hasSelected) break;
    }
    if (!hasSelected) {
      cornersByFace.set(face.id, new Map());
      for (const loop of face.loops) for (const id of loop) origToWork.set(id, id);
      const workId = addWorkFace(face.loops, 'orig', face);
      origWorkIds.set(face.id, workId);
      if (removeFaceIds?.has(face.id)) temporaryWorkIds.add(workId);
      continue;
    }
    const normal = model.faceNormal(face);
    const newLoops: number[][] = [];
    const cornerMap = new Map<number, number>();
    let faceHasSelected = false;
    for (const loop of face.loops) {
      const n = loop.length;
      if (n < 3) return false;
      // Outer loops wind with the face normal; hole loops wind against it.
      const loopSign = newellNormal(loop.map((id) => model.position(id))).dot(normal) < 0 ? -1 : 1;
      const lines: Array<{ selected: boolean; point: Vector3; dir: Vector3 }> = [];
      let anySelected = false;
      for (let i = 0; i < n; i++) {
        const u = loop[i];
        const v = loop[(i + 1) % n];
        const pu = model.position(u);
        const pv = model.position(v);
        const dir = pv.clone().sub(pu);
        const len = dir.length();
        if (len < EPS) return false;
        dir.multiplyScalar(1 / len);
        const plan = plans.get(edgeKey(u, v));
        if (plan) {
          anySelected = true;
          faceHasSelected = true;
          let side = plan.f1.id === face.id ? 0 : plan.f2.id === face.id ? 1 : -1;
          if (side < 0) {
            // A second coplanar face can overlap the selected face on the
            // same side of this edge. Move its edge with the matching side.
            if (normal.dot(plan.n1) > 1 - 1e-6) side = 0;
            else if (normal.dot(plan.n2) > 1 - 1e-6) side = 1;
          }
          if (side < 0) return false;
          const dist = side === 0 ? plan.d1 : plan.d2;
          const inward = faceInward(normal, dir);
          if (!inward) return false;
          lines.push({ selected: true, point: pu.clone().addScaledVector(inward, dist), dir });
        } else {
          lines.push({ selected: false, point: pu.clone(), dir });
        }
      }
      if (!anySelected) {
        for (const id of loop) origToWork.set(id, id);
        newLoops.push([...loop]);
        continue;
      }
      const buildLoop = (
        squareEnds: boolean,
      ): { ids: number[]; corners: Map<number, number> } | null => {
        const ids: number[] = [];
        const corners = new Map<number, number>();
        for (let k = 0; k < n; k++) {
          const prev = lines[(k - 1 + n) % n];
          const next = lines[k];
          const pv = model.position(loop[k]);
          if (!prev.selected && !next.selected) {
            const vid = loop[k];
            ids.push(vid);
            corners.set(loop[k], vid);
            origToWork.set(loop[k], vid);
            continue;
          }
          const denom = new Vector3().crossVectors(prev.dir, next.dir).dot(normal);
          let corner: Vector3 | null = null;
          if (Math.abs(denom) >= 1e-9) {
            const rhs = new Vector3().subVectors(next.point, prev.point);
            const t = new Vector3().crossVectors(rhs, next.dir).dot(normal) / denom;
            if (Number.isFinite(t)) corner = prev.point.clone().addScaledVector(prev.dir, t);
          }
          let inside = corner !== null;
          if (!corner && prev.selected && next.selected) {
            // Two straight selected edges meet at a split vertex: their offset
            // lines coincide, so the corner moves with them.
            const gap = new Vector3().subVectors(next.point, prev.point);
            const along = gap.dot(prev.dir);
            gap.addScaledVector(prev.dir, -along);
            if (gap.length() < 1e-6) {
              corner = prev.point.clone().addScaledVector(prev.dir, along);
              inside = true;
            }
          }
          if (corner) {
            for (const neighbor of [loop[(k - 1 + n) % n], loop[(k + 1) % n]]) {
              const d = model.position(neighbor).sub(pv);
              const len = d.length();
              if (len < EPS) return null;
              d.multiplyScalar(1 / len);
              if (corner.clone().sub(pv).dot(d) > len - 1e-5) inside = false;
            }
          }
          if (corner && inside && (!squareEnds || prev.selected === next.selected)) {
            const vid = addVertex(corner);
            ids.push(vid);
            corners.set(loop[k], vid);
            continue;
          }
          // An offset edge on a shallow corner can pass the next vertex, or
          // cut across the loop, or meet a straight edge that continues
          // through this vertex. End the cut squarely at this vertex and let
          // a cap close the small gap.
          if (prev.selected === next.selected) return null;
          const selectedLine = prev.selected ? prev : next;
          const along = pv.clone().sub(selectedLine.point).dot(selectedLine.dir);
          const foot = selectedLine.point.clone().addScaledVector(selectedLine.dir, along);
          const footId = addVertex(foot);
          const vertexId = addVertex(pv);
          if (footId === vertexId) return null;
          if (prev.selected) ids.push(footId, vertexId);
          else ids.push(vertexId, footId);
          corners.set(loop[k], footId);
        }
        for (let i = 0; i < ids.length; i++) {
          if (work.position(ids[i]).distanceTo(work.position(ids[(i + 1) % ids.length])) < weldEps) {
            return null;
          }
        }
        const pts = ids.map((id) => work.position(id));
        const nrm = newellNormal(pts);
        if (nrm.length() < 1e-8 || nrm.dot(normal) * loopSign <= 0) return null;
        if (!isSimpleLoop2D(pts, normal)) return null;
        return { ids, corners };
      };
      let built = buildLoop(false);
      if (!built) built = buildLoop(true);
      if (!built) return false;
      for (const [id, vid] of built.corners) cornerMap.set(id, vid);
      newLoops.push(built.ids);
    }
    cornersByFace.set(face.id, cornerMap);
    const workId = addWorkFace(newLoops, 'orig', face);
    origWorkIds.set(face.id, workId);
    if (faceHasSelected) modifiedWorkIds.add(workId);
    if (removeFaceIds?.has(face.id)) temporaryWorkIds.add(workId);
  }

  const roundProfile = (
    plan: GeneralEdgePlan,
    vertexId: number,
    q1: number,
    q2: number,
  ): number[] => {
    const info = plan.round!;
    const base = model.position(vertexId);
    const edgeDir = model.position(plan.b).sub(model.position(plan.a)).normalize();
    const shift1 = work.position(q1).sub(base).dot(edgeDir);
    const shift2 = work.position(q2).sub(base).dot(edgeDir);
    const count = info.middleDirs.length + 1;
    const ids = [q1];
    for (let j = 0; j < info.middleDirs.length; j++) {
      const t = (j + 1) / count;
      const center = base
        .clone()
        .addScaledVector(edgeDir, shift1 + (shift2 - shift1) * t)
        .add(info.centerOffset);
      const p = center.addScaledVector(info.middleDirs[j], info.radialSign * info.spread);
      ids.push(addVertex(p));
    }
    ids.push(q2);
    return ids;
  };

  for (const plan of plans.values()) {
    const c1 = cornersByFace.get(plan.f1.id);
    const c2 = cornersByFace.get(plan.f2.id);
    if (!c1 || !c2) return false;
    const q1a = c1.get(plan.a);
    const q1b = c1.get(plan.b);
    const q2a = c2.get(plan.a);
    const q2b = c2.get(plan.b);
    if (q1a === undefined || q1b === undefined || q2a === undefined || q2b === undefined) return false;
    if (plan.round) {
      const profA = roundProfile(plan, plan.a, q1a, q2a);
      const profB = roundProfile(plan, plan.b, q1b, q2b);
      for (const id of profA) profileOwner.set(id, plan.a);
      for (const id of profB) profileOwner.set(id, plan.b);
      const planKey = edgeKey(plan.a, plan.b);
      for (let i = 1; i + 1 < profA.length; i++) profileEdge.set(profA[i], planKey);
      for (let i = 1; i + 1 < profB.length; i++) profileEdge.set(profB[i], planKey);
      for (let i = 0; i < plan.round.normals.length; i++) {
        let loop = [profA[i], profB[i], profB[i + 1], profA[i + 1]];
        const pts = loop.map((id) => work.position(id));
        const nrm = newellNormal(pts);
        if (nrm.length() < 1e-9) return false;
        if (nrm.dot(plan.round.normals[i]) < 0) loop = loop.reverse();
        const stripId = addWorkFace([loop], 'bevel', null, true);
        bevelOrigins.set(stripId, [plan.f1.id, plan.f2.id]);
      }
    } else {
      let loop = [q1a, q1b, q2b, q2a];
      const pts = loop.map((id) => work.position(id));
      const nrm = newellNormal(pts);
      if (nrm.length() < 1e-9) return false;
      const outward = plan.n1.clone().add(plan.n2);
      if (nrm.dot(outward) < 0) loop = loop.reverse();
      const bevelId = addWorkFace([loop], 'bevel');
      bevelOrigins.set(bevelId, [plan.f1.id, plan.f2.id]);
      const planePts = loop.map((id) => work.position(id));
      const planeRaw = newellNormal(planePts);
      if (planeRaw.length() < 1e-9) return false;
      const planeNormal = planeRaw.clone().normalize();
      facePlanes.set(bevelId, { normal: planeNormal, c: planeNormal.dot(planePts[0]) });
    }
  }

  // Pre-existing boundary and non-manifold edges away from the selection stay
  // unchanged. Leave them out of the corner repair and final closed check.
  const ignoredKeys = new Set<string>();
  const openVerts = new Set<number>();
  if (ignoredEdges) {
    // A corner can move to a new vertex id, so ignore every copy of the edge.
    const variants = new Map<number, Set<number>>();
    const addVariant = (orig: number, workId: number): void => {
      let set = variants.get(orig);
      if (!set) {
        set = new Set([orig]);
        variants.set(orig, set);
      }
      set.add(workId);
    };
    for (const map of cornersByFace.values()) {
      for (const [orig, workId] of map) addVariant(orig, workId);
    }
    for (const [a, b] of ignoredEdges) {
      const as = variants.get(a) ?? new Set([a]);
      const bs = variants.get(b) ?? new Set([b]);
      for (const wa of as) {
        for (const wb of bs) ignoredKeys.add(edgeKey(wa, wb));
        openVerts.add(wa);
      }
      for (const wb of bs) openVerts.add(wb);
    }
  }

  // Insert vertices that lie on another face's edge so shared edges match.
  const usedIds = new Set<number>();
  for (const f of work.faces.values()) {
    for (const loop of f.loops) for (const id of loop) usedIds.add(id);
  }
  const candidates: Array<{ id: number; x: number; y: number; z: number }> = [];
  for (const id of usedIds) {
    const v = work.vertices.get(id);
    if (v) candidates.push({ id, x: v.x, y: v.y, z: v.z });
  }
  // An untouched face never gains a new T-junction from an unchanged vertex.
  // Scan all vertices only on the changed faces and the new bevel faces.
  const originalWorkIds = new Set(origWorkIds.values());
  const movedCandidates = candidates.filter((c) => !origToWork.has(c.id));
  const nonProfileCandidates = candidates.filter((c) => !profileOwner.has(c.id));
  for (const f of work.faces.values()) {
    const untouched = originalWorkIds.has(f.id) && !modifiedWorkIds.has(f.id);
    const isBevel = faceKind.get(f.id) === 'bevel';
    // Rounded profile points near a corner stay on their own strip and
    // join through the corner patch, not by splitting a strip edge.
    const cands = untouched ? movedCandidates : isBevel ? nonProfileCandidates : candidates;
    for (let li = 0; li < f.loops.length; li++) {
      const loop = f.loops[li];
      const out: number[] = [];
      for (let i = 0; i < loop.length; i++) {
        const u = loop[i];
        const v = loop[(i + 1) % loop.length];
        if (out.length === 0 || out[out.length - 1] !== u) out.push(u);
        const uv = work.vertices.get(u);
        const vv = work.vertices.get(v);
        if (!uv || !vv) continue;
        const dx = vv.x - uv.x;
        const dy = vv.y - uv.y;
        const dz = vv.z - uv.z;
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len < EPS) continue;
        const inv = 1 / len;
        const ux = dx * inv;
        const uy = dy * inv;
        const uz = dz * inv;
        const mids: Array<{ id: number; t: number }> = [];
        for (const cand of cands) {
          if (cand.id === u || cand.id === v || cand.id === loop[i]) continue;
          const rx = cand.x - uv.x;
          const ry = cand.y - uv.y;
          const rz = cand.z - uv.z;
          const t = rx * ux + ry * uy + rz * uz;
          if (t <= 1e-5 || t >= len - 1e-5) continue;
          const ox = rx - ux * t;
          const oy = ry - uy * t;
          const oz = rz - uz * t;
          if (Math.sqrt(ox * ox + oy * oy + oz * oz) > 5e-4) continue;
          mids.push({ id: cand.id, t });
        }
        if (mids.length > 0) {
          mids.sort((x, y) => x.t - y.t);
          for (const m of mids) {
            if (m.id !== out[out.length - 1] && m.id !== v) out.push(m.id);
          }
        }
      }
      if (out.length > 1 && out[0] === out[out.length - 1]) out.pop();
      if (out.length < 3) return false;
      f.loops[li] = out;
    }
  }

  /**
   * Centre point for a rounded corner fan. Convex and concave trihedral
   * corners use a sphere centred at the intersection of the three offset face
   * planes. Other corners return the loop centroid as a fallback when a
   * fairing patch cannot be built.
   */
  const roundedCornerCenter = (
    vertexId: number,
    loopPts: Vector3[],
  ): { center: Vector3; spherical: boolean; sphereCenter?: Vector3; radius?: number } | null => {
    if (loopPts.length < 3) return null;
    const vertex = model.vertices.get(vertexId);
    if (!vertex) return null;
    const origin = model.position(vertexId);
    const incidentFaces: Face[] = [];
    for (const face of model.faces.values()) {
      if (face.loops.some((loop) => loop.includes(vertexId))) incidentFaces.push(face);
    }
    const incidentPlans = [...plans.values()].filter((p) => p.a === vertexId || p.b === vertexId);
    let allConvex = incidentPlans.length > 0;
    let allConcave = incidentPlans.length > 0;
    for (const p of incidentPlans) {
      if (!p.round) {
        allConvex = false;
        allConcave = false;
      } else if (p.concave) {
        allConvex = false;
      } else {
        allConcave = false;
      }
    }
    if ((allConvex || allConcave) && incidentFaces.length === 3 && incidentPlans.length === 3) {
      const normals = incidentFaces.map((f) => model.faceNormal(f));
      const [n1, n2, n3] = normals;
      const det = n1.dot(new Vector3().crossVectors(n2, n3));
      if (Math.abs(det) > 1e-7) {
        const offset = allConvex ? -distance : distance;
        const d1 = n1.dot(origin) + offset;
        const d2 = n2.dot(origin) + offset;
        const d3 = n3.dot(origin) + offset;
        const center = new Vector3()
          .addScaledVector(new Vector3().crossVectors(n2, n3), d1)
          .addScaledVector(new Vector3().crossVectors(n3, n1), d2)
          .addScaledVector(new Vector3().crossVectors(n1, n2), d3)
          .multiplyScalar(1 / det);
        const dir = origin.clone().sub(center);
        if (dir.lengthSq() > 1e-10) {
          dir.normalize();
          const radii = loopPts.map((p) => p.distanceTo(center));
          const radius = radii.reduce((sum, r) => sum + r, 0) / radii.length;
          if (radius > weldEps) {
            return {
              center: center.clone().addScaledVector(dir, radius),
              spherical: true,
              sphereCenter: center.clone(),
              radius,
            };
          }
        }
      }
    }
    const centroid = new Vector3();
    for (const p of loopPts) centroid.add(p);
    centroid.multiplyScalar(1 / loopPts.length);
    return { center: centroid, spherical: false };
  };

  /**
   * Build a fairing patch for a three-chain corner loop. A triangular grid
   * spans the loop and its interior points relax to a smooth surface, so the
   * three arcs flow into each other without a fold at the corner point.
   */
  const buildMixedCornerPatch = (loop: number[], corners: number[]): PatchTriangle[] | null => {
    const n = settings.segments;
    if (loop.length !== 3 * n || corners.length !== 3) return null;
    const c0 = corners[0];
    if (corners[1] !== c0 + n || corners[2] !== c0 + 2 * n) return null;
    const L = loop.length;
    const chainA: number[] = [];
    const chainB: number[] = [];
    const chainC: number[] = [];
    for (let m = 0; m <= n; m++) {
      chainA.push(loop[(c0 + m) % L]);
      chainB.push(loop[(c0 + n + m) % L]);
      chainC.push(loop[(c0 + 2 * n + m) % L]);
    }
    if (chainA[n] !== chainB[0] || chainB[n] !== chainC[0] || chainC[n] !== chainA[0]) return null;
    const grid = new Map<string, number>();
    const gkey = (i: number, j: number, k: number): string => `${i},${j},${k}`;
    for (let m = 0; m <= n; m++) {
      grid.set(gkey(n - m, m, 0), chainA[m]);
      grid.set(gkey(0, n - m, m), chainB[m]);
      grid.set(gkey(m, 0, n - m), chainC[m]);
    }
    const cornerA = work.position(chainA[0]);
    const cornerB = work.position(chainB[0]);
    const cornerC = work.position(chainC[0]);
    const used = new Set<number>(loop);
    const interior: Array<{ i: number; j: number; k: number; id: number }> = [];
    for (let i = 1; i < n - 1; i++) {
      for (let j = 1; j < n - i; j++) {
        const k = n - i - j;
        if (k < 1) continue;
        const p = new Vector3()
          .addScaledVector(cornerA, i / n)
          .addScaledVector(cornerB, j / n)
          .addScaledVector(cornerC, k / n);
        const id = addVertex(p);
        if (used.has(id)) return null;
        used.add(id);
        grid.set(gkey(i, j, k), id);
        interior.push({ i, j, k, id });
      }
    }
    const offsets = [
      [1, -1, 0],
      [-1, 1, 0],
      [1, 0, -1],
      [-1, 0, 1],
      [0, 1, -1],
      [0, -1, 1],
    ];
    for (let iter = 0; iter < 80; iter++) {
      for (const v of interior) {
        const sum = new Vector3();
        let count = 0;
        for (const [di, dj, dk] of offsets) {
          const id = grid.get(gkey(v.i + di, v.j + dj, v.k + dk));
          if (id === undefined) continue;
          sum.add(work.position(id));
          count++;
        }
        if (count === 0) continue;
        sum.multiplyScalar(1 / count);
        const vert = work.vertices.get(v.id);
        if (vert) {
          vert.x = sum.x;
          vert.y = sum.y;
          vert.z = sum.z;
        }
      }
    }
    const tris: PatchTriangle[] = [];
    const pushTri = (ids: number[]): boolean => {
      const nrm = newellNormal(ids.map((id) => work.position(id)));
      if (nrm.length() < 1e-9) return false;
      tris.push({ ids, nrm });
      return true;
    };
    for (let i = 0; i <= n - 1; i++) {
      for (let j = 0; j <= n - 1 - i; j++) {
        const k = n - 1 - i - j;
        if (k < 0) continue;
        const a = grid.get(gkey(i + 1, j, k));
        const b = grid.get(gkey(i, j + 1, k));
        const c = grid.get(gkey(i, j, k + 1));
        if (a === undefined || b === undefined || c === undefined) return null;
        if (!pushTri([a, b, c])) return null;
      }
    }
    for (let i = 0; i <= n - 2; i++) {
      for (let j = 0; j <= n - 2 - i; j++) {
        const k = n - 2 - i - j;
        if (k < 0) continue;
        const a = grid.get(gkey(i, j + 1, k + 1));
        const b = grid.get(gkey(i + 1, j, k + 1));
        const c = grid.get(gkey(i + 1, j + 1, k));
        if (a === undefined || b === undefined || c === undefined) return null;
        if (!pushTri([a, b, c])) return null;
      }
    }
    const capN = newellNormal(loop.map((id) => work.position(id)));
    if (capN.length() < 1e-9) return null;
    const total = new Vector3();
    for (const tri of tris) total.add(tri.nrm);
    if (total.dot(capN) < 1e-12) return null;
    const flip = total.dot(capN) < 0;
    return tris.map(({ ids, nrm }) =>
      flip ? { ids: [ids[0], ids[2], ids[1]], nrm: nrm.clone().negate() } : { ids, nrm },
    );
  };

  /**
   * Build the same three-chain corner grid on a sphere so a lopsided corner
   * (two long chains and one tiny chain) does not flatten or fold.
   */
  const buildSphericalCornerPatch = (
    loop: number[],
    corners: number[],
    sphereCenter: Vector3,
    radius: number,
  ): PatchTriangle[] | null => {
    const n = settings.segments;
    if (loop.length !== 3 * n || corners.length !== 3) return null;
    const c0 = corners[0];
    if (corners[1] !== c0 + n || corners[2] !== c0 + 2 * n) return null;
    const L = loop.length;
    const chainA: number[] = [];
    const chainB: number[] = [];
    const chainC: number[] = [];
    for (let m = 0; m <= n; m++) {
      chainA.push(loop[(c0 + m) % L]);
      chainB.push(loop[(c0 + n + m) % L]);
      chainC.push(loop[(c0 + 2 * n + m) % L]);
    }
    if (chainA[n] !== chainB[0] || chainB[n] !== chainC[0] || chainC[n] !== chainA[0]) return null;
    const grid = new Map<string, number>();
    const gkey = (i: number, j: number, k: number): string => `${i},${j},${k}`;
    for (let m = 0; m <= n; m++) {
      grid.set(gkey(n - m, m, 0), chainA[m]);
      grid.set(gkey(0, n - m, m), chainB[m]);
      grid.set(gkey(m, 0, n - m), chainC[m]);
    }
    const projectToSphere = (p: Vector3): Vector3 | null => {
      const offset = p.sub(sphereCenter);
      if (offset.lengthSq() < 1e-12) return null;
      return sphereCenter.clone().addScaledVector(offset.normalize(), radius);
    };
    const cornerA = work.position(chainA[0]);
    const cornerB = work.position(chainB[0]);
    const cornerC = work.position(chainC[0]);
    const used = new Set<number>(loop);
    const interior: Array<{ i: number; j: number; k: number; id: number }> = [];
    for (let i = 1; i < n - 1; i++) {
      for (let j = 1; j < n - i; j++) {
        const k = n - i - j;
        if (k < 1) continue;
        const chord = new Vector3()
          .addScaledVector(cornerA, i / n)
          .addScaledVector(cornerB, j / n)
          .addScaledVector(cornerC, k / n);
        const p = projectToSphere(chord);
        if (!p) return null;
        const id = addVertex(p);
        if (used.has(id)) return null;
        used.add(id);
        grid.set(gkey(i, j, k), id);
        interior.push({ i, j, k, id });
      }
    }
    const offsets = [
      [1, -1, 0],
      [-1, 1, 0],
      [1, 0, -1],
      [-1, 0, 1],
      [0, 1, -1],
      [0, -1, 1],
    ];
    for (let iter = 0; iter < 80; iter++) {
      for (const v of interior) {
        const sum = new Vector3();
        let count = 0;
        for (const [di, dj, dk] of offsets) {
          const id = grid.get(gkey(v.i + di, v.j + dj, v.k + dk));
          if (id === undefined) continue;
          sum.add(work.position(id));
          count++;
        }
        if (count === 0) continue;
        const p = projectToSphere(sum.multiplyScalar(1 / count));
        if (!p) continue;
        const vert = work.vertices.get(v.id);
        if (vert) {
          vert.x = p.x;
          vert.y = p.y;
          vert.z = p.z;
        }
      }
    }
    const tris: PatchTriangle[] = [];
    const pushTri = (ids: number[]): boolean => {
      const nrm = newellNormal(ids.map((id) => work.position(id)));
      if (nrm.length() < 1e-9) return false;
      tris.push({ ids, nrm });
      return true;
    };
    for (let i = 0; i <= n - 1; i++) {
      for (let j = 0; j <= n - 1 - i; j++) {
        const k = n - 1 - i - j;
        if (k < 0) continue;
        const a = grid.get(gkey(i + 1, j, k));
        const b = grid.get(gkey(i, j + 1, k));
        const c = grid.get(gkey(i, j, k + 1));
        if (a === undefined || b === undefined || c === undefined) return null;
        if (!pushTri([a, b, c])) return null;
      }
    }
    for (let i = 0; i <= n - 2; i++) {
      for (let j = 0; j <= n - 2 - i; j++) {
        const k = n - 2 - i - j;
        if (k < 0) continue;
        const a = grid.get(gkey(i, j + 1, k + 1));
        const b = grid.get(gkey(i + 1, j, k + 1));
        const c = grid.get(gkey(i + 1, j + 1, k));
        if (a === undefined || b === undefined || c === undefined) return null;
        if (!pushTri([a, b, c])) return null;
      }
    }
    const capN = newellNormal(loop.map((id) => work.position(id)));
    if (capN.length() < 1e-9) return null;
    const total = new Vector3();
    for (const tri of tris) total.add(tri.nrm);
    if (total.dot(capN) < 1e-12) return null;
    const flip = total.dot(capN) < 0;
    return tris.map(({ ids, nrm }) =>
      flip ? { ids: [ids[0], ids[2], ids[1]], nrm: nrm.clone().negate() } : { ids, nrm },
    );
  };

  const addMixedCornerPatch = (loop: number[], lookup: ChainEdgeLookup): boolean => {
    const corners: number[] = [];
    for (let i = 0; i < loop.length; i++) if (!profileEdge.has(loop[i])) corners.push(i);
    const tris = buildMixedCornerPatch(loop, corners);
    if (!tris || patchHasFold(tris)) return false;
    const capN = newellNormal(loop.map((id) => work.position(id)));
    if (capN.length() < 1e-9) return false;
    if (!validateCornerPatch(tris, capN.normalize(), lookup)) return false;
    for (const tri of tris) addWorkFace([tri.ids], 'cap', null, true);
    return true;
  };

  /**
   * Close a lopsided three-chain corner as a lens strip between its two long
   * chains, with a small fan that carries the short opposite chain.
   */
  const buildLensFanCornerPatch = (loop: number[]): PatchTriangle[] | null => {
    const n = settings.segments;
    const L = loop.length;
    if (L !== 3 * n) return null;
    const corners: number[] = [];
    for (let i = 0; i < L; i++) if (!profileEdge.has(loop[i])) corners.push(i);
    if (corners.length !== 3) return null;
    const c0 = corners[0];
    if (corners[1] !== c0 + n || corners[2] !== c0 + 2 * n) return null;
    const chainLength = (start: number): number => {
      let len = 0;
      for (let m = 0; m < n; m++) {
        len += work.position(loop[(start + m) % L]).distanceTo(work.position(loop[(start + m + 1) % L]));
      }
      return len;
    };
    let short = 0;
    let shortLen = Infinity;
    for (let k = 0; k < 3; k++) {
      const len = chainLength(c0 + k * n);
      if (len < shortLen) {
        shortLen = len;
        short = k;
      }
    }
    const cB = c0 + short * n;
    const cC = c0 + ((short + 1) % 3) * n;
    const cA = c0 + ((short + 2) % 3) * n;
    const chainA: number[] = [];
    const chainB: number[] = [];
    const chainC: number[] = [];
    for (let m = 0; m <= n; m++) {
      chainA.push(loop[(cA + m) % L]);
      chainB.push(loop[(cB + m) % L]);
      chainC.push(loop[(cC + m) % L]);
    }
    if (chainA[n] !== chainB[0] || chainB[n] !== chainC[0] || chainC[n] !== chainA[0]) return null;
    const tris: PatchTriangle[] = [];
    const pushTri = (ids: number[]): boolean => {
      if (new Set(ids).size !== 3) return true;
      const nrm = newellNormal(ids.map((id) => work.position(id)));
      if (nrm.length() < 1e-9) return false;
      tris.push({ ids, nrm });
      return true;
    };
    for (let k = 0; k <= n - 2; k++) {
      const p0 = chainA[k];
      const p1 = chainA[k + 1];
      const q0 = chainC[n - k];
      const q1 = chainC[n - k - 1];
      if (!pushTri([p0, p1, q1])) return null;
      if (!pushTri([p0, q1, q0])) return null;
    }
    const apex = chainA[n - 1];
    for (let m = 0; m < n; m++) {
      if (!pushTri([apex, chainB[m], chainB[m + 1]])) return null;
    }
    if (!pushTri([apex, chainB[n], chainC[1]])) return null;
    const capN = newellNormal(loop.map((id) => work.position(id)));
    if (capN.length() < 1e-9) return null;
    const total = new Vector3();
    for (const tri of tris) total.add(tri.nrm);
    if (total.dot(capN) < 1e-12) return null;
    const flip = total.dot(capN) < 0;
    return tris.map(({ ids, nrm }) =>
      flip ? { ids: [ids[0], ids[2], ids[1]], nrm: nrm.clone().negate() } : { ids, nrm },
    );
  };

  const addLensFanCornerPatch = (loop: number[], lookup: ChainEdgeLookup): boolean => {
    const tris = buildLensFanCornerPatch(loop);
    if (!tris || patchHasFold(tris)) return false;
    const capN = newellNormal(loop.map((id) => work.position(id)));
    if (capN.length() < 1e-9) return false;
    capN.normalize();
    for (const tri of tris) {
      if (tri.nrm.clone().normalize().dot(capN) <= 1e-6) return false;
    }
    for (let i = 0; i < loop.length; i++) {
      const edge = lookup.get(edgeKey(loop[i], loop[(i + 1) % loop.length]));
      if (!edge) continue;
      const tri = tris.find((t) => t.ids.includes(loop[i]) && t.ids.includes(loop[(i + 1) % loop.length]));
      if (!tri || tri.nrm.clone().normalize().dot(edge.normal) < MIN_SMOOTH_DOT) return false;
    }
    for (const tri of tris) addWorkFace([tri.ids], 'cap', null, true);
    return true;
  };

  /** Cache the face, strip normal, and far end of every chain edge. */
  const buildChainEdgeLookup = (chain: EdgeOcc[]): ChainEdgeLookup => {
    const lookup: ChainEdgeLookup = new Map();
    for (const occ of chain) {
      const face = work.faces.get(occ.faceId) ?? null;
      const faceLoop = face?.loops[occ.loopIndex] ?? null;
      let normal = new Vector3();
      if (face?.loops[0]) {
        normal = newellNormal(face.loops[0].map((id) => work.position(id))).normalize();
      }
      let farU: Vector3 | null = null;
      let farV: Vector3 | null = null;
      if (faceLoop && faceLoop.length >= 3) {
        const count = faceLoop.length;
        if (faceLoop[occ.index] === occ.u && faceLoop[(occ.index + 1) % count] === occ.v) {
          farU = work.position(faceLoop[(occ.index - 1 + count) % count]);
          farV = work.position(faceLoop[(occ.index + 2) % count]);
        }
      }
      lookup.set(edgeKey(occ.u, occ.v), { occ, face, normal, farU, farV });
    }
    return lookup;
  };

  /**
   * Fill a corner where two rounded edges meet and the third edge is not
   * beveled. The loop has two profile chains of `segments` edges between the
   * face corner and the point on the untouched edge. A ruled strip between
   * the two chains closes it without a pinched fan.
   */
  const addRoundedLensPatch = (loop: number[], chainLookup: ChainEdgeLookup): boolean => {
    const n = settings.segments;
    if (loop.length !== 2 * n) return false;
    const corners: number[] = [];
    for (let i = 0; i < loop.length; i++) if (!profileEdge.has(loop[i])) corners.push(i);
    if (corners.length !== 2) return false;
    const c0 = corners[0];
    if (corners[1] !== c0 + n) return false;
    const L = loop.length;
    const chainA: number[] = [];
    const chainD: number[] = [];
    for (let k = 0; k <= n; k++) {
      chainA.push(loop[(c0 + k) % L]);
      chainD.push(loop[(c0 + 2 * n - k) % L]);
    }
    if (chainA[0] !== chainD[0] || chainA[n] !== chainD[n]) return false;

    let capN = newellNormal(loop.map((id) => work.position(id)));
    if (capN.length() < 1e-9) return false;
    capN = capN.normalize();
    const stripSum = new Vector3();
    for (let k = 0; k < n; k++) {
      for (const c of [chainA, chainD]) {
        const edge = chainLookup.get(edgeKey(c[k], c[k + 1]));
        if (edge) stripSum.add(edge.normal);
      }
    }

    const currentPos = (id: number): Vector3 => work.position(id);
    let patch: PatchTriangle[] | null = null;
    if (stripSum.lengthSq() > 1e-12 && capN.dot(stripSum) < 0) {
      const moves = reflexLensSlides(chainA, chainD, n, chainLookup, currentPos);
      if (moves) {
        const posOf = (id: number): Vector3 => moves.get(id) ?? work.position(id);
        const nextN = newellNormal(loop.map(posOf));
        const nextUnit = nextN.length() > 1e-9 ? nextN.normalize() : null;
        const candidate =
          nextUnit && nextUnit.dot(stripSum) > 0
            ? buildLensPatch(chainA, chainD, n, posOf, nextUnit)
            : null;
        if (candidate && nextUnit && validateCornerPatch(candidate, nextUnit, chainLookup)) {
          for (const [id, to] of moves) {
            const vert = work.vertices.get(id)!;
            vert.x = to.x;
            vert.y = to.y;
            vert.z = to.z;
          }
          capN = nextUnit;
          patch = candidate;
        }
      }
    }
    if (!patch) patch = buildLensPatch(chainA, chainD, n, currentPos, capN);
    if (!patch) return false;
    for (const tri of patch) addWorkFace([tri.ids], 'cap', null, true);
    return true;
  };

  /**
   * Fill a rounded corner loop where two profile chains meet one unselected
   * face edge. Subdivide that edge to the profile segment count, then use the
   * fairing grid to join the three equal chains smoothly.
   */
  const addSplitEdgeCornerPatch = (chain: EdgeOcc[], chainLookup: ChainEdgeLookup): boolean => {
    const n = settings.segments;
    if (n < 2 || chain.length !== 2 * n + 1) return false;
    const splitIndex = chain.findIndex((o) => faceKind.get(o.faceId) === 'orig');
    if (splitIndex < 0) return false;
    const ordered = [...chain.slice(splitIndex), ...chain.slice(0, splitIndex)];
    for (let i = 1; i < ordered.length; i++) {
      const o = ordered[i];
      const edge = chainLookup.get(edgeKey(o.u, o.v));
      if (faceKind.get(o.faceId) !== 'bevel' || edge?.face?.smooth !== true) return false;
    }
    const split = ordered[0];
    const face = chainLookup.get(edgeKey(split.u, split.v))?.face ?? null;
    const faceLoop = face?.loops[split.loopIndex];
    if (
      !face ||
      !faceLoop ||
      faceLoop[split.index] !== split.u ||
      faceLoop[(split.index + 1) % faceLoop.length] !== split.v
    ) {
      return false;
    }
    const V = ordered.map((o) => o.u);
    const p0 = work.position(V[0]);
    const p1 = work.position(V[1]);
    const subIds: number[] = [];
    for (let m = 1; m < n; m++) {
      subIds.push(addVertex(p0.clone().lerp(p1, m / n)));
    }
    if (new Set([V[0], V[1], ...subIds]).size !== n + 1) return false;
    const loop: number[] = [];
    for (let k = n + 1; k >= 2; k--) loop.push(V[k]);
    loop.push(V[1], ...subIds.slice().reverse(), V[0]);
    for (let k = 2 * n; k >= n + 2; k--) loop.push(V[k]);
    const tris = buildMixedCornerPatch(loop, [0, n, 2 * n]);
    if (!tris || patchHasFold(tris)) return false;
    const capN = newellNormal(loop.map((id) => work.position(id))).normalize();
    if (!validateCornerPatch(tris, capN, chainLookup)) return false;
    // The split edge is not in the chain lookup. Check its smooth face fit
    // against the subdivided boundary edges directly.
    if (face.smooth) {
      const faceN = newellNormal(face.loops[0].map((id) => work.position(id)));
      if (faceN.length() > 1e-9) {
        faceN.normalize();
        for (let k = 0; k < n; k++) {
          const a = loop[n + k];
          const b = loop[(n + k + 1) % loop.length];
          const tri = tris.find((t) => t.ids.includes(a) && t.ids.includes(b));
          if (!tri) continue;
          if (tri.nrm.clone().normalize().dot(faceN) < MIN_SMOOTH_DOT) return false;
        }
      }
    }
    faceLoop.splice(split.index + 1, 0, ...subIds);
    for (const tri of tris) addWorkFace([tri.ids], 'cap', null, true);
    return true;
  };

  const ignoredNumeric = new Set<number>();
  for (const key of ignoredKeys) {
    const dash = key.indexOf('-');
    if (dash > 0) ignoredNumeric.add(packEdge(Number(key.slice(0, dash)), Number(key.slice(dash + 1))));
  }
  let guard = 0;
  for (;;) {
    if (++guard > 2000) return false;
    const counts = new Map<number, number>();
    for (const face of work.faces.values()) {
      for (const loop of face.loops) {
        for (let i = 0; i < loop.length; i++) {
          const u = loop[i];
          const v = loop[(i + 1) % loop.length];
          if (u === v) break;
          const k = packEdge(u, v);
          const dirBit = u < v ? 1 : 2;
          const prev = counts.get(k);
          counts.set(
            k,
            prev === undefined
              ? 4 | dirBit
              : (((prev >> 2) + 1) << 2) | ((prev & 3) | dirBit),
          );
        }
      }
    }
    const boundaryKeys = new Set<number>();
    for (const [k, value] of counts) {
      if (ignoredNumeric.has(k)) continue;
      const count = value >> 2;
      const mask = value & 3;
      if (count === 1) boundaryKeys.add(k);
      else if (count === 2) {
        if (mask === 1 || mask === 2) return false;
      } else {
        return false;
      }
    }
    if (boundaryKeys.size === 0) break;
    const boundary: EdgeOcc[] = [];
    for (const face of work.faces.values()) {
      face.loops.forEach((loop, loopIndex) => {
        for (let i = 0; i < loop.length; i++) {
          const u = loop[i];
          const v = loop[(i + 1) % loop.length];
          if (u === v) return;
          if (!boundaryKeys.has(packEdge(u, v))) continue;
          boundary.push({ faceId: face.id, loopIndex, index: i, u, v });
        }
      });
    }

    const unused = new Set<EdgeOcc>(boundary);
    const start = boundary[0];
    const chain: EdgeOcc[] = [start];
    unused.delete(start);
    let cur = start;
    let closed = cur.v === start.u;
    while (!closed) {
      const next = [...unused].find((o) => o.u === cur.v);
      if (!next || chain.length > boundary.length) break;
      chain.push(next);
      unused.delete(next);
      cur = next;
      closed = cur.v === start.u;
    }
    if (!closed) {
      // A cut next to pre-existing open edges can inherit their opening.
      if (chain.some((o) => openVerts.has(o.u) || openVerts.has(o.v))) {
        for (const o of chain) {
          ignoredKeys.add(edgeKey(o.u, o.v));
          ignoredNumeric.add(packEdge(o.u, o.v));
        }
        continue;
      }
      return false;
    }

    let trimmed = false;
    const m = chain.length;
    for (let j = 0; j < m && !trimmed; j++) {
      const eIn = chain[(j - 1 + m) % m];
      const eOut = chain[j];
      if (eIn.faceId !== eOut.faceId) continue;
      if (faceKind.get(eIn.faceId) !== 'orig') continue;
      const face = work.faces.get(eIn.faceId);
      if (!face) continue;
      let foundLoop = -1;
      let foundIndex = -1;
      face.loops.forEach((loop, li) => {
        const idx = loop.indexOf(eOut.u);
        if (idx < 0) return;
        const n = loop.length;
        if (loop[(idx - 1 + n) % n] === eIn.u && loop[(idx + 1) % n] === eOut.v) {
          foundLoop = li;
          foundIndex = idx;
        }
      });
      if (foundLoop < 0) continue;
      const middle: EdgeOcc[] = [];
      for (let k = j + 1; k !== (j - 1 + m) % m; k = (k + 1) % m) {
        middle.push(chain[k]);
      }
      if (middle.some((o) => faceKind.get(o.faceId) !== 'bevel')) continue;
      const insert = middle.slice(0, -1).map((o) => o.v).reverse();
      const loop = face.loops[foundLoop];
      // The absorbed corner must stay in the face plane and keep the loop simple.
      const planeN = newellNormal(loop.map((id) => work.position(id)));
      if (planeN.length() < 1e-9) continue;
      planeN.normalize();
      // Do not fold a smooth strip into a smooth face at a sharp angle.
      if (face.smooth) {
        let sharp = false;
        for (const o of middle) {
          const midFace = work.faces.get(o.faceId);
          if (!midFace?.smooth) continue;
          const midN = newellNormal(midFace.loops[0].map((id) => work.position(id)));
          if (midN.length() < 1e-9) continue;
          if (midN.normalize().dot(planeN) < MIN_SMOOTH_DOT) {
            sharp = true;
            break;
          }
        }
        if (sharp) continue;
      }
      const origin = work.position(loop[0]);
      if (insert.some((id) => Math.abs(planeN.dot(work.position(id).sub(origin))) > 1e-3)) {
        continue;
      }
      if (new Set([...loop, ...insert]).size !== loop.length + insert.length) continue;
      const testLoop = [...loop];
      testLoop.splice(foundIndex, 1, ...insert);
      const testPts = testLoop.map((id) => work.position(id));
      let simple = true;
      for (let i = 0; i < testPts.length; i++) {
        if (testPts[i].distanceTo(testPts[(i + 1) % testPts.length]) < weldEps) {
          simple = false;
          break;
        }
      }
      if (!simple) continue;
      const testN = newellNormal(testPts);
      if (testN.length() < 1e-8 || testN.dot(planeN) <= 0) continue;
      if (!isSimpleLoop2D(testPts, planeN)) continue;
      face.loops[foundLoop] = testLoop;
      trimmed = true;
    }
    if (trimmed) continue;

    // At a corner where three flat bevel faces meet, replace the three end
    // edges with a single miter point on all three bevel planes. Each bevel
    // face then meets the other two along a miter edge, with no corner cap.
    if (
      chain.length === 3 &&
      chain.every((o) => faceKind.get(o.faceId) === 'bevel') &&
      new Set(chain.map((o) => o.faceId)).size === 3
    ) {
      const planes = chain.map((o) => facePlanes.get(o.faceId));
      const [p1, p2, p3] = planes;
      if (p1 && p2 && p3) {
        const n2n3 = new Vector3().crossVectors(p2.normal, p3.normal);
        const det = p1.normal.dot(n2n3);
        if (Math.abs(det) > 1e-7) {
          const miter = new Vector3()
            .addScaledVector(n2n3, p1.c)
            .addScaledVector(new Vector3().crossVectors(p3.normal, p1.normal), p2.c)
            .addScaledVector(new Vector3().crossVectors(p1.normal, p2.normal), p3.c)
            .multiplyScalar(1 / det);
          const chainPoints = chain.map((o) => work.position(o.u));
          const diameter = Math.max(...chainPoints.flatMap((a) => chainPoints.map((b) => a.distanceTo(b))));
          const nearExisting = chainPoints.some((p) => p.distanceTo(miter) < weldEps);
          let valid = miter.lengthSq() < 1e6 && !nearExisting;
          if (valid) {
            const limit = Math.max(diameter * 6, distance * 12);
            valid = chainPoints.every((p) => p.distanceTo(miter) <= limit);
          }
          const inserts: Array<{ loop: number[]; edgeIndex: number }> = [];
          if (valid) {
            for (let ci = 0; ci < chain.length; ci++) {
              const o = chain[ci];
              const plane = planes[ci]!;
              const face = work.faces.get(o.faceId);
              if (!face) {
                valid = false;
                break;
              }
              const loop = face.loops[o.loopIndex];
              if (!loop || loop[o.index] !== o.u || loop[(o.index + 1) % loop.length] !== o.v) {
                valid = false;
                break;
              }
              const testLoop = [...loop];
              testLoop.splice(o.index + 1, 0, -1);
              const testPts = testLoop.map((id) => (id === -1 ? miter : work.position(id)));
              if (newellNormal(testPts).dot(plane.normal) <= 1e-7) {
                valid = false;
                break;
              }
              inserts.push({ loop, edgeIndex: o.index });
            }
          }
          if (valid) {
            const mid = addVertex(miter);
            for (const ins of inserts) ins.loop.splice(ins.edgeIndex + 1, 0, mid);
            continue;
          }
        }
      }
    }

    let chainLookup: ChainEdgeLookup | null = null;
    const chainEdges = (): ChainEdgeLookup => (chainLookup ??= buildChainEdgeLookup(chain));
    const capLoop = chain.map((o) => o.u).reverse();
    if (capLoop.length < 3) return false;
    const pts = capLoop.map((id) => work.position(id));
    const capNormal = newellNormal(pts);
    if (capNormal.length() < 1e-9) return false;
    // Only a cap between smooth bevel strips continues the rounded shading.
    // A flat end cap next to an original face must stay flat.
    const capSmooth = chain.every((o) => {
      const face = work.faces.get(o.faceId);
      return faceKind.get(o.faceId) === 'bevel' && face?.smooth === true;
    });
    const roundCorner =
      capLoop.length > 3 &&
      chain.every((o) => {
        const face = work.faces.get(o.faceId);
        return faceKind.get(o.faceId) === 'bevel' && face?.smooth === true;
      });
    if (roundCorner) {
      const owners = new Set<number>();
      let hasOwner = true;
      for (const o of chain) {
        const a = profileOwner.get(o.u);
        const b = profileOwner.get(o.v);
        if (a === undefined || b === undefined || a !== b) {
          hasOwner = false;
          break;
        }
        owners.add(a);
      }
      const owner = hasOwner && owners.size === 1 ? [...owners][0] : null;
      const loopPts = capLoop.map((id) => work.position(id));
      const fan = owner !== null ? roundedCornerCenter(owner, loopPts) : null;
      if (fan && !fan.spherical && owner !== null) {
        if (addMixedCornerPatch(capLoop, chainEdges())) continue;
        if (addLensFanCornerPatch(capLoop, chainEdges())) continue;
        if (addRoundedLensPatch(capLoop, chainEdges())) continue;
      }
      if (fan) {
        const center = fan.center;
        const nearBoundary = loopPts.some((p) => p.distanceTo(center) < weldEps * 4);
        if (!nearBoundary) {
          const centerId = addVertex(center);
          const fanTris: PatchTriangle[] = [];
          let valid = !capLoop.includes(centerId);
          if (valid) {
            for (let i = 0; i < capLoop.length; i++) {
              const ids = [centerId, capLoop[i], capLoop[(i + 1) % capLoop.length]];
              const n = newellNormal(ids.map((id) => work.position(id)));
              if (n.length() < 1e-10) {
                valid = false;
                break;
              }
              fanTris.push({ ids, nrm: n });
            }
          }
          // A lopsided trihedral corner can fold a flat fan. Fair the corner
          // with an interior grid instead when that gives a valid smooth patch.
          let fanFolded = valid && patchHasFold(fanTris);
          if (valid && !fanFolded && fan.spherical) {
            const lookup = chainEdges();
            for (let i = 0; i < capLoop.length; i++) {
              const edge = lookup.get(edgeKey(capLoop[i], capLoop[(i + 1) % capLoop.length]));
              if (!edge) continue;
              if (fanTris[i].nrm.clone().normalize().dot(edge.normal) < MIN_SMOOTH_DOT) {
                fanFolded = true;
                break;
              }
            }
          }
          if (valid && fan.spherical && fanFolded) {
            const corners: number[] = [];
            for (let i = 0; i < capLoop.length; i++) if (!profileEdge.has(capLoop[i])) corners.push(i);
            const tris =
              corners.length === 3 && fan.sphereCenter !== undefined && fan.radius !== undefined
                ? buildSphericalCornerPatch(capLoop, corners, fan.sphereCenter, fan.radius)
                : corners.length === 3
                  ? buildMixedCornerPatch(capLoop, corners)
                  : null;
            if (
              tris &&
              !patchHasFold(tris) &&
              validateCornerPatch(tris, capNormal.clone().normalize(), chainEdges())
            ) {
              for (const tri of tris) addWorkFace([tri.ids], 'cap', null, true);
              continue;
            }
          }
          if (valid) {
            for (const tri of fanTris) addWorkFace([tri.ids], 'cap', null, true);
            continue;
          }
        }
      }
    }
    if (addSplitEdgeCornerPatch(chain, chainEdges())) continue;
    if (capLoop.length === 3) {
      addWorkFace([capLoop], 'cap', null, capSmooth);
    } else {
      // Ear-clip a multipoint corner patch in the loop plane. Flat triangles
      // keep the corner closed without a warped n-gon face.
      const flat = projectPoints2D(pts, capNormal);
      const remaining = capLoop.map((_, i) => i);
      const tris: number[][] = [];
      while (remaining.length > 3) {
        let ear = -1;
        for (let i = 0; i < remaining.length; i++) {
          const ia = remaining[(i - 1 + remaining.length) % remaining.length];
          const ib = remaining[i];
          const ic = remaining[(i + 1) % remaining.length];
          const a = flat[ia];
          const b = flat[ib];
          const c = flat[ic];
          if (cross2(a, b, c) <= 1e-9) continue;
          let blocked = false;
          for (const j of remaining) {
            if (j === ia || j === ib || j === ic) continue;
            if (pointInTriangle(flat[j], a, b, c)) {
              blocked = true;
              break;
            }
          }
          if (!blocked) {
            ear = i;
            break;
          }
        }
        if (ear < 0) return false;
        const ia = remaining[(ear - 1 + remaining.length) % remaining.length];
        const ib = remaining[ear];
        const ic = remaining[(ear + 1) % remaining.length];
        tris.push([capLoop[ia], capLoop[ib], capLoop[ic]]);
        remaining.splice(ear, 1);
      }
      tris.push([capLoop[remaining[0]], capLoop[remaining[1]], capLoop[remaining[2]]]);
      for (const tri of tris) {
        const triPts = tri.map((id) => work.position(id));
        const triN = newellNormal(triPts);
        if (triN.length() < 1e-9) return false;
        if (triN.dot(capNormal) <= 1e-9) return false;
        addWorkFace([tri], 'cap', null, capSmooth);
      }
    }
  }

  if (!closedManifold(work, ignoredKeys)) return false;
  // Shells with a twisted seam are made consistent for the trim. Restore their
  // original winding and give new faces the winding of the faces they sit on.
  if (restoreOrientation && restoreOrientation.size > 0) {
    const flipped = new Set<number>();
    for (const [origId, wid] of origWorkIds) {
      if (temporaryWorkIds.has(wid)) continue;
      if (restoreOrientation.has(origId)) flipped.add(wid);
    }
    const users = new Map<string, number[]>();
    for (const face of work.faces.values()) {
      if (temporaryWorkIds.has(face.id)) continue;
      for (const loop of face.loops) {
        for (let i = 0; i < loop.length; i++) {
          const k = edgeKey(loop[i], loop[(i + 1) % loop.length]);
          const list = users.get(k);
          if (list) list.push(face.id);
          else users.set(k, [face.id]);
        }
      }
    }
    const neighborsOf = (face: Face, kinds: ReadonlyArray<'orig' | 'bevel' | 'cap'>): number[] => {
      const ids = new Set<number>();
      for (const loop of face.loops) {
        for (let i = 0; i < loop.length; i++) {
          const k = edgeKey(loop[i], loop[(i + 1) % loop.length]);
          for (const otherId of users.get(k) ?? []) {
            if (otherId === face.id) continue;
            const kind = faceKind.get(otherId);
            if (kind && kinds.includes(kind)) ids.add(otherId);
          }
        }
      }
      return [...ids];
    };
    // A bevel face follows the faces of the edge it replaces. Then caps follow
    // any flipped face around them, so rim and skirt cuts keep the same side
    // showing as the faces they belong to.
    for (const [workId, origin] of bevelOrigins) {
      if (restoreOrientation.has(origin[0]) || restoreOrientation.has(origin[1])) {
        flipped.add(workId);
      }
    }
    let grew = true;
    while (grew) {
      grew = false;
      for (const face of work.faces.values()) {
        if (faceKind.get(face.id) !== 'cap' || flipped.has(face.id)) continue;
        if (neighborsOf(face, ['orig', 'bevel', 'cap']).some((id) => flipped.has(id))) {
          flipped.add(face.id);
          grew = true;
        }
      }
    }
    // A bevel face that ends at a flipped corner patch follows that patch.
    // A wall face that runs past a rim (for example the inner wall of a
    // collar) is twisted there: its hole corner must show the same side as
    // the rim cut it meets, not the outside of the wall below the rim.
    for (const face of work.faces.values()) {
      if (faceKind.get(face.id) !== 'bevel' || flipped.has(face.id)) continue;
      if (neighborsOf(face, ['cap']).some((id) => flipped.has(id))) flipped.add(face.id);
    }
    for (const wid of flipped) {
      const face = work.faces.get(wid);
      if (face) face.loops = face.loops.map((loop) => [...loop].reverse());
    }
  }
  for (const id of temporaryWorkIds) work.faces.delete(id);
  work.prune();
  replaceModelGeometry(model, work);
  return true;
}

/**
 * Bevel (chamfer) one edge by `distance` inches. Returns false when the edge
 * cannot be beveled or the distance is not valid.
 */
export function bevelEdge(
  model: Model,
  a: number,
  b: number,
  distance: number,
  options: BevelOptions = {},
): boolean {
  return bevelEdges(model, [[a, b]], distance, options);
}

interface BevelPlane {
  normal: Vector3;
  c: number;
  /** The cut face is part of a rounded edge and gets smooth shading. */
  smooth?: boolean;
}

/** Two convex faces next to an edge, in the stable angle-reference order. */
function convexEdgeInfo(
  model: Model,
  a: number,
  b: number,
): { f1: Face; f2: Face; n1: Vector3; n2: Vector3 } | null {
  const faces = adjacentFaces(model, a, b);
  if (!faces) return null;
  const [f1, f2] = faces;
  const n1 = model.faceNormal(f1);
  const n2 = model.faceNormal(f2);
  const dot = n1.dot(n2);
  if (dot > 1 - 1e-6 || dot < -1 + 1e-4) return null;
  const inward1 = edgeInward(model, f1, a, b);
  const inward2 = edgeInward(model, f2, a, b);
  if (!inward1 || !inward2) return null;
  // A convex edge has each face normal pointing away from the other face interior.
  if (n2.dot(inward1) > -EPS || n1.dot(inward2) > -EPS) return null;
  return { f1, f2, n1, n2 };
}

/** Equal-offset cut plane of one beveled edge. Kept side: normal . p <= c. */
function edgePlaneFor(model: Model, a: number, b: number, distance: number): BevelPlane | null {
  const info = convexEdgeInfo(model, a, b);
  if (!info) return null;
  const dot = clampedDot(info.n1, info.n2);
  const normal = info.n1.clone().add(info.n2);
  if (normal.lengthSq() < 1e-12) return null;
  normal.normalize();
  const halfSin = Math.sqrt(Math.max(0, (1 - dot) / 2));
  const c = normal.dot(model.position(a)) - distance * halfSin;
  return { normal, c };
}

/** Chamfer cut plane at an angle from the first face next to the edge. */
function anglePlaneFor(
  model: Model,
  a: number,
  b: number,
  distance: number,
  angleDeg: number,
): BevelPlane | null {
  if (!(distance > EPS)) return null;
  const info = convexEdgeInfo(model, a, b);
  if (!info) return null;
  const fit = chamferFit(info.n1, info.n2, distance, angleDeg);
  if (!fit) return null;
  const e = info.n2.clone().addScaledVector(info.n1, -clampedDot(info.n1, info.n2));
  if (e.lengthSq() < 1e-12) return null;
  e.normalize();
  const normal = info.n1
    .clone()
    .multiplyScalar(Math.cos(fit.rad))
    .addScaledVector(e, Math.sin(fit.rad));
  normal.normalize();
  const c = normal.dot(model.position(a)) - distance * Math.sin(fit.rad);
  return { normal, c };
}

/**
 * Tangent cut planes for a rounded edge. The arc is split into segments around
 * the edge; the solid is kept inside every tangent plane.
 */
function roundPlanesFor(
  model: Model,
  a: number,
  b: number,
  radius: number,
  segments: number,
): BevelPlane[] | null {
  if (!(radius > EPS)) return null;
  const info = convexEdgeInfo(model, a, b);
  if (!info) return null;
  const profile = arcProfile(info.n1, info.n2, radius, segments, false);
  if (!profile) return null;
  const center = model.position(a).add(profile.centerOffset);
  return profile.normals.map((normal) => ({ normal, c: normal.dot(center) + radius, smooth: true }));
}

/** Cut planes for one edge, or null when the edge cannot be beveled. */
function bevelPlanesFor(
  model: Model,
  a: number,
  b: number,
  distance: number,
  settings: BevelSettings,
): BevelPlane[] | null {
  if (settings.round) return roundPlanesFor(model, a, b, distance, settings.segments);
  if (settings.angle !== null) {
    const plane = anglePlaneFor(model, a, b, distance, settings.angle);
    return plane ? [plane] : null;
  }
  const plane = edgePlaneFor(model, a, b, distance);
  return plane ? [plane] : null;
}

/** True when the solid has plain convex faces with no holes. */
function isConvexSolid(model: Model): boolean {
  if (model.faces.size < 4) return false;
  const used = new Set<number>();
  for (const face of model.faces.values()) {
    if (face.loops.length !== 1) return false;
    const loop = face.loops[0];
    if (loop.length < 3) return false;
    for (const id of loop) {
      if (!model.vertices.has(id)) return false;
      used.add(id);
    }
    const normal = model.faceNormal(face);
    const pts = loop.map((id) => model.position(id));
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      const dir = b.clone().sub(a);
      if (dir.length() < EPS) return false;
      for (let j = 0; j < pts.length; j++) {
        if (j === i || j === (i + 1) % pts.length) continue;
        if (normal.dot(new Vector3().crossVectors(dir, pts[j].clone().sub(a))) < -1e-3) return false;
      }
    }
  }
  for (const face of model.faces.values()) {
    const normal = model.faceNormal(face);
    const origin = model.position(face.loops[0][0]);
    for (const id of used) {
      if (normal.dot(model.position(id).sub(origin)) > 1e-3) return false;
    }
  }
  return true;
}

/** Vertex where a clipped edge meets a plane; welds with nearby vertices. */
function cutVertex(model: Model, a: number, b: number, sa: number, sb: number): number | null {
  const denom = sa - sb;
  if (Math.abs(denom) < 1e-12) return null;
  const t = Math.min(1, Math.max(0, sa / denom));
  return addWeldedVertex(model, model.position(a).lerp(model.position(b), t));
}

const SIDE_EPS = 1e-6;

/** True for a very narrow face, such as a tiny ridge sliver. */
function faceIsSliver(model: Model, face: Face): boolean {
  if (face.loops.length !== 1) return false;
  const loop = face.loops[0];
  if (loop.length < 3) return false;
  const pts = loop.map((id) => model.position(id));
  let maxEdge = 0;
  for (let i = 0; i < pts.length; i++) {
    maxEdge = Math.max(maxEdge, pts[i].distanceTo(pts[(i + 1) % pts.length]));
  }
  if (!(maxEdge > EPS)) return false;
  const area = newellNormal(pts).length() / 2;
  const minWidth = (2 * area) / maxEdge;
  return minWidth < maxEdge * 0.02;
}

/**
 * Clip every face of a convex solid by one plane and add the cut face on that
 * plane. A face that vanishes is recorded in `vanished` when given; otherwise
 * it fails. Returns false if the cut leaves a bad face or opening.
 */
function clipSolidByPlane(
  model: Model,
  normal: Vector3,
  c: number,
  smooth = false,
  vanished: Set<number> | null = null,
): boolean {
  const updates = new Map<number, number[] | null>();
  const cutIds = new Set<number>();
  let didCut = false;
  for (const face of [...model.faces.values()]) {
    if (face.loops.length !== 1) return false;
    const loop = face.loops[0];
    const n = loop.length;
    if (n < 3) return false;
    const sides = loop.map((id) => normal.dot(model.position(id)) - c);
    if (!sides.some((s) => s > SIDE_EPS)) continue;
    didCut = true;
    if (sides.every((s) => s > SIDE_EPS)) {
      if (!vanished) return false;
      vanished.add(face.id);
      updates.set(face.id, null);
      continue;
    }

    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      const pi = (i - 1 + n) % n;
      const prevId = loop[pi];
      const currId = loop[i];
      const sp = sides[pi];
      const sc = sides[i];
      const pin = sp <= SIDE_EPS;
      const cin = sc <= SIDE_EPS;
      if (cin) {
        if (!pin) {
          const id = cutVertex(model, prevId, currId, sp, sc);
          if (id === null) return false;
          out.push(id);
          cutIds.add(id);
        }
        out.push(currId);
        if (Math.abs(sc) <= SIDE_EPS) cutIds.add(currId);
      } else if (pin) {
        const id = cutVertex(model, prevId, currId, sp, sc);
        if (id === null) return false;
        out.push(id);
        cutIds.add(id);
      }
    }
    const clipped = collapseDuplicates(out);
    if (clipped.length < 3 || newellNormal(clipped.map((id) => model.position(id))).length() < 1e-6) {
      if (!vanished) return false;
      vanished.add(face.id);
      updates.set(face.id, null);
      continue;
    }
    updates.set(face.id, clipped);
  }

  if (!didCut) return true;
  for (const [faceId, loop] of updates) {
    if (loop === null) {
      model.faces.delete(faceId);
      continue;
    }
    const face = model.faces.get(faceId);
    if (!face) return false;
    face.loops = [loop];
  }

  const onPlane: number[] = [];
  const seen = new Set<number>();
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (const id of loop) {
        if (seen.has(id) || !cutIds.has(id)) continue;
        seen.add(id);
        onPlane.push(id);
      }
    }
  }
  if (onPlane.length < 3) return false;

  const centroid = new Vector3();
  for (const id of onPlane) centroid.add(model.position(id));
  centroid.multiplyScalar(1 / onPlane.length);
  const frame = frameFromNormal(centroid, normal);
  const angle = (id: number): number => {
    const p = to2D(frame, model.position(id));
    return Math.atan2(p.y, p.x);
  };
  onPlane.sort((a, b) => angle(a) - angle(b));
  const pts = onPlane.map((id) => model.position(id));
  const nrm = newellNormal(pts);
  if (nrm.length() < 1e-6) return false;
  const loop = nrm.dot(normal) > 0 ? onPlane : [...onPlane].reverse();
  model.addFace([loop], smooth, 1, null);
  return true;
}

function closedManifold(model: Model, ignored?: ReadonlySet<string>): boolean {
  if (model.faces.size === 0) return false;
  const counts = new Map<string, number>();
  for (const face of model.faces.values()) {
    if (face.loops.length === 0) return false;
    for (const loop of face.loops) {
      if (loop.length < 3) return false;
      for (let i = 0; i < loop.length; i++) {
        const k = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        counts.set(k, (counts.get(k) ?? 0) + 1);
      }
    }
  }
  for (const [k, count] of counts) {
    if (ignored?.has(k)) continue;
    if (count !== 2) return false;
  }
  return true;
}

/**
 * Bevel several edges of a convex solid by cutting it with every bevel plane.
 * Cuts that meet at a shared corner trim each other, so the new faces join along
 * a miter edge instead of skipping an edge or leaving a gap. A very thin sliver
 * face may disappear; any other lost face rejects the whole bevel.
 */
function bevelConvexEdges(model: Model, planes: BevelPlane[]): boolean {
  const work = model.clone();
  const nonSliverIds = new Set<number>();
  for (const face of work.faces.values()) {
    if (!faceIsSliver(work, face)) nonSliverIds.add(face.id);
  }
  for (const plane of planes) {
    const vanished = new Set<number>();
    if (!clipSolidByPlane(work, plane.normal, plane.c, plane.smooth === true, vanished)) return false;
    for (const id of vanished) if (nonSliverIds.has(id)) return false;
  }
  work.prune();
  if (!closedManifold(work)) return false;
  replaceModelGeometry(model, work);
  return true;
}

/**
 * Round every edge of a convex solid from its inward offset core. Offsetting
 * each face plane by the radius gives a smaller solid. Rounding that core with
 * the same radius gives the finished shape: faces that vanish keep their
 * neighbours as a new edge, so a thin ridge gets one smooth round instead of
 * overlapping edge cuts.
 */
function bevelRoundConvexSolid(model: Model, radius: number, segments: number): boolean {
  const faces = [...model.faces.values()];
  if (faces.length < 4) return false;
  const normals = faces.map((f) => model.faceNormal(f));
  const offsets = faces.map((f, i) => normals[i].dot(model.position(f.loops[0][0])));
  const planes: BevelPlane[] = [];
  const activeFaces = new Set<number>();
  for (let i = 0; i < faces.length; i++) {
    for (let j = i + 1; j < faces.length; j++) {
      const ni = normals[i];
      const nj = normals[j];
      const d = new Vector3().crossVectors(ni, nj);
      const dl2 = d.lengthSq();
      if (dl2 < 1e-8) continue;
      const ci = offsets[i] - radius;
      const cj = offsets[j] - radius;
      const x0 = new Vector3()
        .addScaledVector(new Vector3().crossVectors(nj, d), ci)
        .addScaledVector(new Vector3().crossVectors(d, ni), cj)
        .multiplyScalar(1 / dl2);
      const dh = d.clone().multiplyScalar(1 / Math.sqrt(dl2));
      let tmin = -Infinity;
      let tmax = Infinity;
      let feasible = true;
      for (let k = 0; k < faces.length; k++) {
        if (k === i || k === j) continue;
        const a = normals[k].dot(x0) - (offsets[k] - radius);
        const b = normals[k].dot(dh);
        if (b > 1e-7) tmax = Math.min(tmax, -a / b);
        else if (b < -1e-7) tmin = Math.max(tmin, -a / b);
        else if (a > 1e-5) {
          feasible = false;
          break;
        }
      }
      if (!feasible || tmax - tmin <= 1e-4) continue;
      activeFaces.add(i);
      activeFaces.add(j);
      const dot = clampedDot(ni, nj);
      if (dot > 1 - 1e-6 || dot < -1 + 1e-4) continue;
      const alpha = Math.acos(dot);
      const e = nj.clone().addScaledVector(ni, -dot);
      if (e.lengthSq() < 1e-12) continue;
      e.normalize();
      const delta = alpha / segments;
      for (let s = 0; s < segments; s++) {
        const theta = (s + 0.5) * delta;
        const u = ni
          .clone()
          .multiplyScalar(Math.cos(theta))
          .addScaledVector(e, Math.sin(theta))
          .normalize();
        planes.push({ normal: u, c: u.dot(x0) + radius, smooth: true });
      }
    }
  }
  if (activeFaces.size < 4 || planes.length === 0) return false;
  // Spherical corner facets: tangent planes around each vertex of the inner
  // solid fill the gap between the edge strips with small, even steps.
  const activeList = [...activeFaces];
  const seenVertices: Array<{ p: Vector3; faces: Set<number> }> = [];
  for (let ai = 0; ai < activeList.length; ai++) {
    for (let aj = ai + 1; aj < activeList.length; aj++) {
      for (let ak = aj + 1; ak < activeList.length; ak++) {
        const i = activeList[ai];
        const j = activeList[aj];
        const k = activeList[ak];
        const ni = normals[i];
        const nj = normals[j];
        const nk = normals[k];
        const njxk = new Vector3().crossVectors(nj, nk);
        const det = ni.dot(njxk);
        if (Math.abs(det) < 1e-7) continue;
        const x = new Vector3()
          .addScaledVector(njxk, offsets[i] - radius)
          .addScaledVector(new Vector3().crossVectors(nk, ni), offsets[j] - radius)
          .addScaledVector(new Vector3().crossVectors(ni, nj), offsets[k] - radius)
          .multiplyScalar(1 / det);
        let feasible = true;
        for (let l = 0; l < faces.length; l++) {
          if (normals[l].dot(x) - (offsets[l] - radius) > 1e-4) {
            feasible = false;
            break;
          }
        }
        if (!feasible) continue;
        const incident = new Set<number>();
        for (const l of activeList) {
          if (Math.abs(normals[l].dot(x) - (offsets[l] - radius)) <= 1e-4) incident.add(l);
        }
        if (incident.size < 3) continue;
        const existing = seenVertices.find((v) => v.p.distanceTo(x) < 1e-4);
        if (existing) {
          for (const l of incident) existing.faces.add(l);
        } else {
          seenVertices.push({ p: x, faces: incident });
        }
      }
    }
  }
  // The inner core must be a real 3D solid. Reject a radius that collapses it
  // onto a plane or line, such as half the width of a box.
  if (seenVertices.length < 4) return false;
  const corePts = seenVertices.map((v) => v.p);
  const p0 = corePts[0];
  let p1 = p0;
  let maxD = 0;
  for (const p of corePts) {
    const d = p.distanceTo(p0);
    if (d > maxD) {
      maxD = d;
      p1 = p;
    }
  }
  if (maxD < 1e-7) return false;
  let maxArea = 0;
  for (const p of corePts) {
    maxArea = Math.max(maxArea, new Vector3().crossVectors(p1.clone().sub(p0), p.clone().sub(p0)).length());
  }
  if (maxArea <= 1e-8 * maxD * maxD) return false;
  let maxVol = 0;
  const e1 = p1.clone().sub(p0);
  for (const p of corePts) {
    const e2 = p.clone().sub(p0);
    const cr = new Vector3().crossVectors(e1, e2);
    for (const q of corePts) {
      maxVol = Math.max(maxVol, Math.abs(cr.dot(q.clone().sub(p0))));
    }
  }
  if (maxVol <= 1e-8 * maxD * maxD * maxD) return false;

  // Sample each spherical normal cone with angle-based geodesic steps. Linear
  // face-normal weights bunch up and leave big creases when face angles differ
  // from 90 degrees. The outer boundary arc of every cone is already covered
  // by the edge strip planes, so only interior and cone-spoke points are added.
  const cornerSteps = Math.min(Math.max(segments, 3), 4);
  const cornerDirections = new Set<string>();
  const slerpDir = (a: Vector3, b: Vector3, t: number): Vector3 => {
    const theta = Math.acos(clampedDot(a, b));
    const sin = Math.sin(theta);
    if (theta < 1e-5 || sin < 1e-8) return a.clone().lerp(b, t).normalize();
    return a
      .clone()
      .multiplyScalar(Math.sin((1 - t) * theta) / sin)
      .addScaledVector(b, Math.sin(t * theta) / sin);
  };
  for (const vertex of seenVertices) {
    const idList = [...vertex.faces];
    const axis = new Vector3();
    for (const id of idList) axis.add(normals[id]);
    if (axis.lengthSq() < 1e-10) continue;
    axis.normalize();
    const ref = Math.abs(axis.x) > 0.9 ? new Vector3(0, 1, 0) : new Vector3(1, 0, 0);
    const u = new Vector3().crossVectors(axis, ref).normalize();
    const v = new Vector3().crossVectors(axis, u);
    idList.sort((a, b) => {
      const na = normals[a];
      const nb = normals[b];
      return Math.atan2(na.dot(v), na.dot(u)) - Math.atan2(nb.dot(v), nb.dot(u));
    });
    for (let s = 0; s < idList.length; s++) {
      const na = normals[idList[s]];
      const nb = normals[idList[(s + 1) % idList.length]];
      if (Math.abs(na.dot(new Vector3().crossVectors(nb, axis))) < 1e-7) continue;
      for (let i = 0; i <= cornerSteps; i++) {
        for (let j = 0; j <= cornerSteps - i; j++) {
          const k = cornerSteps - i - j;
          if (k === 0) continue;
          const denom = i + j;
          const tab = denom > 0 ? i / denom : 0;
          const pab = slerpDir(na, nb, tab);
          const uDir = slerpDir(pab, axis, k / cornerSteps);
          if (uDir.lengthSq() < 1e-12) continue;
          uDir.normalize();
          const key = `${uDir.x.toFixed(4)},${uDir.y.toFixed(4)},${uDir.z.toFixed(4)}`;
          if (cornerDirections.has(key)) continue;
          cornerDirections.add(key);
          planes.push({ normal: uDir, c: uDir.dot(vertex.p) + radius, smooth: true });
        }
      }
    }
  }
  for (const i of activeFaces) planes.push({ normal: normals[i], c: offsets[i] });
  return bevelConvexEdges(model, planes);
}

interface ModelComponent {
  faceIds: number[];
  vertexIds: Set<number>;
}

/** Split the faces into connected solids. */
function modelComponents(model: Model): { byFace: Map<number, number>; comps: ModelComponent[] } {
  const edgeFaces = new Map<string, number[]>();
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const k = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        const list = edgeFaces.get(k);
        if (list) {
          if (!list.includes(face.id)) list.push(face.id);
        } else {
          edgeFaces.set(k, [face.id]);
        }
      }
    }
  }
  const adjacency = new Map<number, Set<number>>();
  for (const id of model.faces.keys()) adjacency.set(id, new Set());
  for (const list of edgeFaces.values()) {
    for (let i = 0; i < list.length; i++) {
      for (let j = i + 1; j < list.length; j++) {
        adjacency.get(list[i])!.add(list[j]);
        adjacency.get(list[j])!.add(list[i]);
      }
    }
  }
  const byFace = new Map<number, number>();
  const comps: ModelComponent[] = [];
  for (const face of model.faces.values()) {
    if (byFace.has(face.id)) continue;
    const index = comps.length;
    const queue = [face.id];
    const faceIds: number[] = [];
    byFace.set(face.id, index);
    while (queue.length > 0) {
      const id = queue.pop()!;
      faceIds.push(id);
      for (const neighbor of adjacency.get(id) ?? []) {
        if (!byFace.has(neighbor)) {
          byFace.set(neighbor, index);
          queue.push(neighbor);
        }
      }
    }
    const vertexIds = new Set<number>();
    for (const id of faceIds) {
      const f = model.faces.get(id);
      if (!f) continue;
      for (const loop of f.loops) for (const v of loop) vertexIds.add(v);
    }
    comps.push({ faceIds, vertexIds });
  }
  return { byFace, comps };
}

function buildComponentModel(
  model: Model,
  comp: ModelComponent,
  nextVertexId: number,
  nextFaceId: number,
  skip?: ReadonlySet<number>,
): Model {
  const sub = new Model();
  for (const id of comp.vertexIds) {
    const v = model.vertices.get(id);
    if (v) sub.vertices.set(id, { ...v });
  }
  for (const id of comp.faceIds) {
    if (skip?.has(id)) continue;
    const f = model.faces.get(id);
    if (!f) continue;
    const copy: Face = { ...f, loops: f.loops.map((l) => [...l]) };
    if (f.uvTransform) copy.uvTransform = [...f.uvTransform];
    sub.faces.set(id, copy);
  }
  sub.nextVertexId = nextVertexId;
  sub.nextFaceId = nextFaceId;
  return sub;
}

/**
 * Flat rim faces that share an edge with two box faces in the component. They
 * are set aside while the box is beveled and joined back unchanged after.
 */
function rimFacesOfComponent(model: Model, comp: ModelComponent): Set<number> {
  const users = new Map<string, { a: number; b: number; faces: number[] }>();
  for (const id of comp.faceIds) {
    const f = model.faces.get(id);
    if (!f) continue;
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        const k = edgeKey(a, b);
        const rec = users.get(k);
        if (rec) {
          if (!rec.faces.includes(id)) rec.faces.push(id);
        } else {
          users.set(k, { a, b, faces: [id] });
        }
      }
    }
  }
  const rims = new Set<number>();
  for (const rec of users.values()) {
    if (rec.faces.length !== 3) continue;
    const adjacent: Face[] = [];
    for (const id of rec.faces) {
      const face = model.faces.get(id);
      if (face) adjacent.push(face);
    }
    const pair = adjacentFacesFrom(model, rec.a, rec.b, adjacent);
    if (!pair) continue;
    for (const id of rec.faces) {
      if (id !== pair[0].id && id !== pair[1].id) rims.add(id);
    }
  }
  return rims;
}

/** Faces whose winding must be flipped so every shared edge runs opposite ways. */
function orientationFlips(model: Model): Set<number> | null {
  const walks = new Map<string, Array<{ id: number; dir: number }>>();
  for (const f of model.faces.values()) {
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        const k = edgeKey(a, b);
        const dir = a < b ? 1 : -1;
        const list = walks.get(k);
        if (list) list.push({ id: f.id, dir });
        else walks.set(k, [{ id: f.id, dir }]);
      }
    }
  }
  const links = new Map<number, Array<{ other: number; flip: boolean }>>();
  const link = (x: number, y: number, flip: boolean): void => {
    let a = links.get(x);
    if (!a) {
      a = [];
      links.set(x, a);
    }
    a.push({ other: y, flip });
    let b = links.get(y);
    if (!b) {
      b = [];
      links.set(y, b);
    }
    b.push({ other: x, flip });
  };
  for (const list of walks.values()) {
    if (list.length !== 2 || list[0].id === list[1].id) continue;
    // Faces that walk the edge the same way need opposite flips.
    link(list[0].id, list[1].id, list[0].dir === list[1].dir);
  }
  const signs = new Map<number, number>();
  for (const face of model.faces.values()) {
    if (signs.has(face.id)) continue;
    signs.set(face.id, 1);
    const queue = [face.id];
    while (queue.length > 0) {
      const cur = queue.pop()!;
      const sign = signs.get(cur)!;
      for (const step of links.get(cur) ?? []) {
        const want = step.flip ? -sign : sign;
        const have = signs.get(step.other);
        if (have === undefined) {
          signs.set(step.other, want);
          queue.push(step.other);
        } else if (have !== want) {
          return null;
        }
      }
    }
  }
  const flips = new Set<number>();
  for (const [id, sign] of signs) if (sign < 0) flips.add(id);
  return flips;
}

/**
 * Close each open boundary loop with a temporary flat face. Boundary loops that
 * cannot close are collected in `ignored` and left open.
 */
function closeBoundaryLoops(
  model: Model,
  ignored: Array<[number, number]>,
): number[] | null {
  const walks = new Map<string, { u: number; v: number; count: number }>();
  for (const f of model.faces.values()) {
    for (const loop of f.loops) {
      for (let i = 0; i < loop.length; i++) {
        const u = loop[i];
        const v = loop[(i + 1) % loop.length];
        const k = edgeKey(u, v);
        const rec = walks.get(k);
        if (rec) rec.count++;
        else walks.set(k, { u, v, count: 1 });
      }
    }
  }
  const boundary = [...walks.values()].filter((e) => e.count === 1);
  const used = new Set<(typeof boundary)[number]>();
  const caps: number[] = [];
  const giveUp = (chain: Array<{ u: number; v: number }>): boolean => {
    for (const e of chain) ignored.push([e.u, e.v]);
    return false;
  };
  for (const start of boundary) {
    if (used.has(start)) continue;
    const chain = [start];
    used.add(start);
    let cur = start;
    let closed = cur.v === start.u;
    while (!closed) {
      const next = boundary.find((e) => !used.has(e) && e.u === cur.v);
      if (!next || chain.length > boundary.length) break;
      chain.push(next);
      used.add(next);
      cur = next;
      closed = cur.v === start.u;
    }
    if (!closed) {
      if (giveUp(chain)) return null;
      continue;
    }
    const loop = chain.map((e) => e.u).reverse();
    const pts = loop.map((id) => model.position(id));
    const normal = newellNormal(pts);
    let valid = chain.length >= 3 && normal.length() >= 1e-9;
    if (valid) {
      const unit = normal.clone().normalize();
      const origin = pts[0];
      valid =
        !pts.some((p) => Math.abs(unit.dot(p.clone().sub(origin))) > 1e-3) &&
        isSimpleLoop2D(pts, unit);
    }
    if (!valid) {
      if (giveUp(chain)) return null;
      continue;
    }
    caps.push(model.addFace([loop]));
  }
  return caps;
}

/**
 * General bevel for a shell: make the winding consistent, close open boundary
 * loops with temporary faces, bevel, then remove the temporary faces and put the
 * original winding back. Unrelated open or non-manifold edges are ignored so a
 * small bevel works inside a larger imperfect model.
 */
function bevelGeneralComponent(
  model: Model,
  edges: Array<[number, number]>,
  distance: number,
  settings: BevelSettings,
): boolean {
  const ignored: Array<[number, number]> = [];
  const walks = new Map<string, { u: number; v: number; count: number }>();
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const u = loop[i];
        const v = loop[(i + 1) % loop.length];
        const k = edgeKey(u, v);
        const rec = walks.get(k);
        if (rec) rec.count++;
        else walks.set(k, { u, v, count: 1 });
      }
    }
  }
  for (const rec of walks.values()) {
    if (rec.count > 2) ignored.push([rec.u, rec.v]);
  }
  const flips = orientationFlips(model);
  if (!flips) return false;
  for (const id of flips) {
    const face = model.faces.get(id);
    if (face) face.loops = face.loops.map((loop) => [...loop].reverse());
  }
  const caps = closeBoundaryLoops(model, ignored);
  if (!caps) return false;
  return bevelGeneralEdges(model, edges, distance, settings, flips, new Set(caps), ignored);
}

function mergeComponent(target: Model, source: Model, comp: ModelComponent): void {
  for (const id of comp.faceIds) target.faces.delete(id);
  for (const id of comp.vertexIds) target.vertices.delete(id);
  for (const [id, v] of source.vertices) target.vertices.set(id, { ...v });
  for (const [id, f] of source.faces) target.faces.set(id, f);
  target.nextVertexId = Math.max(target.nextVertexId, source.nextVertexId);
  target.nextFaceId = Math.max(target.nextFaceId, source.nextFaceId);
}

/**
 * Flip the convex bevel of a whole top edge ring inside out under a rim. A
 * normal bevel cuts the walls down and moves the top face inward, which leaves
 * the rim hole edge floating above an open slot. Reflecting every vertex above
 * the bottom in the rim normal about the middle of the cut lifts the wall tops
 * back onto the hole edge and turns the cut into a cove that runs from the hole
 * edge down to the lowered top face. The solid stays closed and the rounded
 * bevel stays in view from above. Returns false, with `sub` unchanged, when
 * `sub` is not a box top cut in the expected shape.
 */
function recessUnderRim(
  sub: Model,
  origin: Model,
  rimFace: Face,
  hole: number[],
  topId: number,
  wallIds: number[],
): boolean {
  const TOL = 2e-3;
  const rimNormal = origin.faceNormal(rimFace);
  const height = (p: Vector3): number => rimNormal.dot(p);
  const pos = (id: number): Vector3 | null => {
    const v = sub.vertices.get(id);
    return v ? new Vector3(v.x, v.y, v.z) : null;
  };
  if (hole.length < 3 || wallIds.length !== hole.length) return false;
  if (new Set(wallIds).size !== wallIds.length) return false;
  const holePos: Vector3[] = [];
  for (const id of hole) {
    const v = origin.vertices.get(id);
    if (!v) return false;
    holePos.push(new Vector3(v.x, v.y, v.z));
  }
  const hTop = height(holePos[0]);
  for (const p of holePos) if (Math.abs(height(p) - hTop) > TOL) return false;
  for (let i = 0; i < holePos.length; i++) {
    for (let j = i + 1; j < holePos.length; j++) {
      if (holePos[i].distanceTo(holePos[j]) < TOL) return false;
    }
  }
  // The top face must close the hole loop and face the same way as the rim.
  const top = origin.faces.get(topId);
  const topSub = sub.faces.get(topId);
  if (!top || !topSub || top.loops.length !== 1 || topSub.loops.length !== 1) return false;
  if (origin.faceNormal(top).dot(rimNormal) < 0.999) return false;
  if (sub.faceNormal(topSub).dot(rimNormal) < 0.999) return false;
  const topLoop = top.loops[0];
  if (topLoop.length !== hole.length || topLoop.some((id) => !hole.includes(id))) return false;
  for (const id of topSub.loops[0]) {
    const p = pos(id);
    if (!p || Math.abs(height(p) - hTop) > TOL) return false;
  }
  // Heights of the cut box: bottom plane, wall top ring, rim plane.
  let hBot = Infinity;
  for (const v of sub.vertices.values()) {
    hBot = Math.min(hBot, height(new Vector3(v.x, v.y, v.z)));
  }
  let hWallTop = Infinity;
  for (const v of sub.vertices.values()) {
    const hv = height(new Vector3(v.x, v.y, v.z));
    if (hv > hBot + TOL && hv < hWallTop) hWallTop = hv;
  }
  if (!(hTop - hWallTop > EPS) || !(hWallTop - hBot > EPS)) return false;
  for (const v of sub.vertices.values()) {
    const hv = height(new Vector3(v.x, v.y, v.z));
    if (hv <= hBot + TOL) continue;
    if (hv < hWallTop - TOL || hv > hTop + TOL) return false;
  }
  // Lift each wall top corner straight up to its rim hole vertex.
  const rename = new Map<number, number>();
  const spent = new Set<number>();
  for (const id of wallIds) {
    const wall = sub.faces.get(id);
    if (!wall || wall.loops.length !== 1 || wall.loops[0].length !== 4) return false;
    const loop = wall.loops[0];
    const topIds: number[] = [];
    for (const vid of loop) {
      const p = pos(vid);
      if (!p) return false;
      const hv = height(p);
      if (Math.abs(hv - hWallTop) <= TOL) topIds.push(vid);
      else if (Math.abs(hv - hBot) > TOL) return false;
    }
    if (topIds.length !== 2) return false;
    const i0 = loop.indexOf(topIds[0]);
    const i1 = loop.indexOf(topIds[1]);
    if ((i0 + 1) % 4 !== i1 && (i1 + 1) % 4 !== i0) return false;
    const hits: number[] = [];
    for (const vid of topIds) {
      const p = pos(vid)!;
      const at = p.clone().addScaledVector(rimNormal, hTop + hWallTop - 2 * height(p));
      const k = holePos.findIndex((q) => q.distanceTo(at) <= TOL);
      if (k < 0) return false;
      const had = rename.get(vid);
      if (had !== undefined) {
        // A top corner shared with the wall that was checked before.
        if (had !== hole[k]) return false;
      } else {
        if (spent.has(k)) return false;
        spent.add(k);
        rename.set(vid, hole[k]);
      }
      hits.push(k);
    }
    const n = hole.length;
    if ((hits[0] + 1) % n !== hits[1] && (hits[1] + 1) % n !== hits[0]) return false;
  }
  if (rename.size !== hole.length) return false;
  for (const vid of hole) {
    if (sub.vertices.has(vid) && !rename.has(vid)) return false;
  }
  // Apply: mirror all vertices above the bottom, then rename the wall top
  // ring to the original rim hole vertices. Pull the cove rows toward the rim
  // plane by the square of their depth, so the cove leaves the rim edge at a
  // clear slope instead of grazing the wall behind it. The wall top and the
  // lowered top face keep their places.
  const depth = hTop - hWallTop;
  for (const v of sub.vertices.values()) {
    const p = new Vector3(v.x, v.y, v.z);
    const hv = height(p);
    if (hv <= hBot + TOL) continue;
    const q = p.addScaledVector(rimNormal, hTop + hWallTop - 2 * hv);
    const d = hTop - height(q);
    q.addScaledVector(rimNormal, d - (d * d) / depth);
    v.x = q.x;
    v.y = q.y;
    v.z = q.z;
  }
  for (const f of sub.faces.values()) {
    f.loops = f.loops.map((loop) => loop.map((vid) => rename.get(vid) ?? vid));
  }
  for (const vid of rename.keys()) sub.vertices.delete(vid);
  for (const vid of hole) {
    const v = origin.vertices.get(vid);
    if (v) sub.vertices.set(vid, { ...v });
  }
  return true;
}

/**
 * Bevel each given edge by `distance` inches. Connected convex solids use the
 * mitering cut path even when the model also holds other solids. Other solids
 * use the general trim path. Returns true when the model was changed.
 */
/** True when the selected edges cover every edge of the solid. */
function componentFullySelected(model: Model, edges: Array<[number, number]>): boolean {
  const allEdges = new Set<string>();
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        allEdges.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
      }
    }
  }
  const chosen = new Set(edges.map(([a, b]) => edgeKey(a, b)));
  return allEdges.size === chosen.size && [...allEdges].every((k) => chosen.has(k));
}

export function bevelEdges(
  model: Model,
  edges: Array<[number, number]>,
  distance: number,
  options: BevelOptions = {},
): boolean {
  if (!(distance > EPS)) return false;
  const settings = bevelSettings(options);
  if (!settings) return false;

  const seen = new Set<string>();
  const candidates: Array<[number, number]> = [];
  for (const [a, b] of edges) {
    if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) continue;
    const k = edgeKey(a, b);
    if (seen.has(k)) continue;
    seen.add(k);
    candidates.push([a, b]);
  }
  if (candidates.length === 0) return false;

  const { byFace, comps } = modelComponents(model);
  const groups = new Map<number, Array<[number, number]>>();
  for (const [a, b] of candidates) {
    const faces = adjacentFaces(model, a, b);
    if (!faces) continue;
    const ci = byFace.get(faces[0].id);
    if (ci === undefined || ci !== byFace.get(faces[1].id)) continue;
    const list = groups.get(ci);
    if (list) list.push([a, b]);
    else groups.set(ci, [[a, b]]);
  }
  if (groups.size === 0) return false;

  const combined = model.clone();
  let changed = false;
  for (const [ci, groupEdges] of groups) {
    const comp = comps[ci];
    if (!comp) continue;
    const rims = rimFacesOfComponent(model, comp);
    const sub = buildComponentModel(model, comp, combined.nextVertexId, combined.nextFaceId, rims);
    let ok = false;
    const fullSolid = componentFullySelected(sub, groupEdges);
    const convex = isConvexSolid(sub);
    if (convex) {
      if (settings.round && fullSolid) {
        // A full-solid rounded bevel is all or nothing. Do not fall back to
        // independent edge cuts, which can fold when the radius is too large.
        ok = bevelRoundConvexSolid(sub, distance, settings.segments);
      } else {
        const planes: BevelPlane[] = [];
        for (const [a, b] of groupEdges) {
          const edgePlanes = bevelPlanesFor(sub, a, b, distance, settings);
          if (edgePlanes) planes.push(...edgePlanes);
        }
        if (planes.length > 0) ok = bevelConvexEdges(sub, planes);
      }
    } else {
      ok = bevelGeneralComponent(sub, groupEdges, distance, settings);
    }
    if (ok) {
      if (convex) {
        // A bevel of a whole top edge ring under a flat rim would leave the
        // rim hole edge floating over the cut. Flip the cut inside out there
        // instead, so the walls reach the rim again and the cut becomes a cove
        // from the hole edge down to the lowered top face.
        const chosen = new Set(groupEdges.map(([a, b]) => edgeKey(a, b)));
        for (const id of rims) {
          const rimFace = model.faces.get(id);
          if (!rimFace || rimFace.loops.length !== 2) continue;
          const hole = rimFace.loops[1];
          const holeKeys = new Set<string>();
          for (let i = 0; i < hole.length; i++) {
            holeKeys.add(edgeKey(hole[i], hole[(i + 1) % hole.length]));
          }
          if (holeKeys.size !== hole.length || chosen.size !== hole.length) continue;
          if (![...holeKeys].every((k) => chosen.has(k))) continue;
          const rimNormal = model.faceNormal(rimFace);
          let topId = -1;
          const wallIds: number[] = [];
          let ringOK = true;
          for (let i = 0; i < hole.length && ringOK; i++) {
            const pair = adjacentFaces(model, hole[i], hole[(i + 1) % hole.length]);
            if (!pair) {
              ringOK = false;
              break;
            }
            let top: Face | undefined;
            let wall: Face | undefined;
            for (const f of pair) {
              const d = model.faceNormal(f).dot(rimNormal);
              if (d > 0.999) top = f;
              else if (Math.abs(d) < 0.5) wall = f;
            }
            if (!top || !wall) {
              ringOK = false;
              break;
            }
            if (topId < 0) topId = top.id;
            else if (topId !== top.id) ringOK = false;
            if (!wallIds.includes(wall.id)) wallIds.push(wall.id);
          }
          if (!ringOK || topId < 0 || wallIds.length !== hole.length) continue;
          if (recessUnderRim(sub, model, rimFace, hole, topId, wallIds)) break;
        }
      }
      mergeComponent(combined, sub, comp);
      // Rejoin the rim faces unchanged, keeping any vertex they still use.
      for (const id of rims) {
        const face = model.faces.get(id);
        if (!face) continue;
        for (const loop of face.loops) {
          for (const vid of loop) {
            const v = model.vertices.get(vid);
            if (v && !combined.vertices.has(vid)) combined.vertices.set(vid, { ...v });
          }
        }
        const copy: Face = { ...face, loops: face.loops.map((l) => [...l]) };
        if (face.uvTransform) copy.uvTransform = [...face.uvTransform];
        combined.faces.set(id, copy);
      }
      changed = true;
    }
  }
  if (!changed) return false;
  // A beveled part can drop an original corner vertex that a face outside the
  // part still uses, such as a flat sheet joined to it only at corners. Keep
  // those vertices so every face still points at a real vertex.
  for (const face of combined.faces.values()) {
    for (const loop of face.loops) {
      for (const vid of loop) {
        if (combined.vertices.has(vid)) continue;
        const v = model.vertices.get(vid);
        if (v) combined.vertices.set(vid, { ...v });
      }
    }
  }
  replaceModelGeometry(model, combined);
  return true;
}
