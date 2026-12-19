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

/**
 * The two faces next to an edge. The order is stable and independent of face
 * ids: the face normal closest to Z is the angle reference, then Y, then X.
 * Ties fall back to the face id.
 */
function adjacentFaces(model: Model, a: number, b: number): [Face, Face] | null {
  if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) return null;
  const adjacent: Face[] = [];
  for (const f of model.faces.values()) if (faceUsesEdge(f, a, b)) adjacent.push(f);
  if (adjacent.length !== 2) return null;
  const rank = (face: Face): [number, number, number, number] => {
    const n = model.faceNormal(face);
    return [Math.abs(n.z), Math.abs(n.y), Math.abs(n.x), face.id];
  };
  const ra = rank(adjacent[0]);
  const rb = rank(adjacent[1]);
  let cmp = 0;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(ra[i] - rb[i]) > 1e-6) {
      cmp = rb[i] - ra[i];
      break;
    }
  }
  if (cmp === 0) cmp = ra[3] - rb[3];
  return cmp <= 0 ? [adjacent[0], adjacent[1]] : [adjacent[1], adjacent[0]];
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
  const cornersByFace = new Map<number, Map<number, number>>();
  const faceKind = new Map<number, 'orig' | 'bevel' | 'cap'>();
  const facePlanes = new Map<number, { normal: Vector3; c: number }>();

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
    );
    faceKind.set(id, kind);
    return id;
  };

  for (const face of model.faces.values()) {
    const normal = model.faceNormal(face);
    const newLoops: number[][] = [];
    const cornerMap = new Map<number, number>();
    for (const loop of face.loops) {
      const n = loop.length;
      if (n < 3) return false;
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
          const side = plan.f1.id === face.id ? 0 : plan.f2.id === face.id ? 1 : -1;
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
        newLoops.push(loop.map((id) => addWeldedVertex(work, model.position(id))));
        continue;
      }
      const ids: number[] = [];
      for (let k = 0; k < n; k++) {
        const prev = lines[(k - 1 + n) % n];
        const next = lines[k];
        let corner: Vector3;
        if (!prev.selected && !next.selected) {
          corner = model.position(loop[k]);
        } else {
          const denom = new Vector3().crossVectors(prev.dir, next.dir).dot(normal);
          if (Math.abs(denom) < 1e-9) return false;
          const rhs = new Vector3().subVectors(next.point, prev.point);
          const t = new Vector3().crossVectors(rhs, next.dir).dot(normal) / denom;
          if (!Number.isFinite(t)) return false;
          corner = prev.point.clone().addScaledVector(prev.dir, t);
          const pv = model.position(loop[k]);
          for (const neighbor of [loop[(k - 1 + n) % n], loop[(k + 1) % n]]) {
            const d = model.position(neighbor).sub(pv);
            const len = d.length();
            if (len < EPS) return false;
            d.multiplyScalar(1 / len);
            if (corner.clone().sub(pv).dot(d) > len - 1e-5) return false;
          }
        }
        const vid = addWeldedVertex(work, corner);
        ids.push(vid);
        cornerMap.set(loop[k], vid);
      }
      for (let i = 0; i < ids.length; i++) {
        if (work.position(ids[i]).distanceTo(work.position(ids[(i + 1) % ids.length])) < WELD_EPS) {
          return false;
        }
      }
      const pts = ids.map((id) => work.position(id));
      const nrm = newellNormal(pts);
      if (nrm.length() < 1e-8 || nrm.dot(normal) <= 0) return false;
      if (!isSimpleLoop2D(pts, normal)) return false;
      newLoops.push(ids);
    }
    cornersByFace.set(face.id, cornerMap);
    addWorkFace(newLoops, 'orig', face);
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
    const shift =
      (work.position(q1).sub(base).dot(edgeDir) + work.position(q2).sub(base).dot(edgeDir)) * 0.5;
    const center = base.addScaledVector(edgeDir, shift).add(info.centerOffset);
    const ids = [q1];
    for (const dir of info.middleDirs) {
      const p = center.clone().addScaledVector(dir, info.radialSign * info.spread);
      ids.push(addWeldedVertex(work, p));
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
      for (let i = 0; i < plan.round.normals.length; i++) {
        let loop = [profA[i], profB[i], profB[i + 1], profA[i + 1]];
        const pts = loop.map((id) => work.position(id));
        const nrm = newellNormal(pts);
        if (nrm.length() < 1e-9) return false;
        if (nrm.dot(plan.round.normals[i]) < 0) loop = loop.reverse();
        addWorkFace([loop], 'bevel', null, true);
      }
    } else {
      let loop = [q1a, q1b, q2b, q2a];
      const pts = loop.map((id) => work.position(id));
      const nrm = newellNormal(pts);
      if (nrm.length() < 1e-9) return false;
      const outward = plan.n1.clone().add(plan.n2);
      if (nrm.dot(outward) < 0) loop = loop.reverse();
      const bevelId = addWorkFace([loop], 'bevel');
      const planePts = loop.map((id) => work.position(id));
      const planeRaw = newellNormal(planePts);
      if (planeRaw.length() < 1e-9) return false;
      const planeNormal = planeRaw.clone().normalize();
      facePlanes.set(bevelId, { normal: planeNormal, c: planeNormal.dot(planePts[0]) });
    }
  }

  // Insert vertices that lie on another face's edge so shared edges match.
  const usedIds = new Set<number>();
  for (const f of work.faces.values()) {
    for (const loop of f.loops) for (const id of loop) usedIds.add(id);
  }
  const candidates = [...usedIds].map((id) => ({ id, p: work.position(id) }));
  for (const f of work.faces.values()) {
    for (let li = 0; li < f.loops.length; li++) {
      const loop = f.loops[li];
      const out: number[] = [];
      for (let i = 0; i < loop.length; i++) {
        const u = loop[i];
        const v = loop[(i + 1) % loop.length];
        if (out.length === 0 || out[out.length - 1] !== u) out.push(u);
        const pu = work.position(u);
        const pv = work.position(v);
        const d = pv.clone().sub(pu);
        const len = d.length();
        if (len < EPS) continue;
        const unit = d.clone().multiplyScalar(1 / len);
        const mids: Array<{ id: number; t: number }> = [];
        for (const cand of candidates) {
          if (cand.id === u || cand.id === v || cand.id === loop[i]) continue;
          const rel = cand.p.clone().sub(pu);
          const t = rel.dot(unit);
          if (t <= 1e-5 || t >= len - 1e-5) continue;
          if (rel.addScaledVector(unit, -t).length() > 5e-4) continue;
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

  interface EdgeOcc {
    faceId: number;
    loopIndex: number;
    index: number;
    u: number;
    v: number;
  }
  let guard = 0;
  for (;;) {
    if (++guard > 2000) return false;
    const byKey = new Map<string, EdgeOcc[]>();
    for (const face of work.faces.values()) {
      face.loops.forEach((loop, loopIndex) => {
        for (let i = 0; i < loop.length; i++) {
          const u = loop[i];
          const v = loop[(i + 1) % loop.length];
          if (u === v) return;
          const k = edgeKey(u, v);
          const list = byKey.get(k);
          const occ = { faceId: face.id, loopIndex, index: i, u, v };
          if (list) list.push(occ);
          else byKey.set(k, [occ]);
        }
      });
    }
    const boundary: EdgeOcc[] = [];
    for (const list of byKey.values()) {
      if (list.length === 1) {
        boundary.push(list[0]);
      } else if (list.length === 2) {
        const [x, y] = list;
        if (x.u === y.u && x.v === y.v) return false;
      } else {
        return false;
      }
    }
    if (boundary.length === 0) break;

    const unused = new Set<EdgeOcc>(boundary);
    const start = boundary[0];
    const chain: EdgeOcc[] = [start];
    unused.delete(start);
    let cur = start;
    let closed = cur.v === start.u;
    while (!closed) {
      const next = [...unused].find((o) => o.u === cur.v);
      if (!next) return false;
      chain.push(next);
      unused.delete(next);
      cur = next;
      if (chain.length > boundary.length) return false;
      closed = cur.v === start.u;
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
      loop.splice(foundIndex, 1, ...insert);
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
          const nearExisting = chainPoints.some((p) => p.distanceTo(miter) < WELD_EPS);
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
            const mid = addWeldedVertex(work, miter);
            for (const ins of inserts) ins.loop.splice(ins.edgeIndex + 1, 0, mid);
            continue;
          }
        }
      }
    }

    const capLoop = chain.map((o) => o.u).reverse();
    if (capLoop.length < 3) return false;
    const pts = capLoop.map((id) => work.position(id));
    const capNormal = newellNormal(pts);
    if (capNormal.length() < 1e-9) return false;
    const capSmooth = chain.some((o) => work.faces.get(o.faceId)?.smooth === true);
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

  if (!closedManifold(work)) return false;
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
        }
        out.push(currId);
      } else if (pin) {
        const id = cutVertex(model, prevId, currId, sp, sc);
        if (id === null) return false;
        out.push(id);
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
        if (seen.has(id)) continue;
        if (Math.abs(normal.dot(model.position(id)) - c) <= 1e-5) {
          seen.add(id);
          onPlane.push(id);
        }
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

function closedManifold(model: Model): boolean {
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
  for (const count of counts.values()) if (count !== 2) return false;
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
): Model {
  const sub = new Model();
  for (const id of comp.vertexIds) {
    const v = model.vertices.get(id);
    if (v) sub.vertices.set(id, { ...v });
  }
  for (const id of comp.faceIds) {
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

function mergeComponent(target: Model, source: Model, comp: ModelComponent): void {
  for (const id of comp.faceIds) target.faces.delete(id);
  for (const id of comp.vertexIds) target.vertices.delete(id);
  for (const [id, v] of source.vertices) target.vertices.set(id, { ...v });
  for (const [id, f] of source.faces) target.faces.set(id, f);
  target.nextVertexId = Math.max(target.nextVertexId, source.nextVertexId);
  target.nextFaceId = Math.max(target.nextFaceId, source.nextFaceId);
}

/**
 * Bevel each given edge by `distance` inches. Connected convex solids use the
 * mitering cut path even when the model also holds other solids. Other solids
 * use the general trim path. Returns true when the model was changed.
 */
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
    const sub = buildComponentModel(model, comp, combined.nextVertexId, combined.nextFaceId);
    let ok = false;
    if (isConvexSolid(sub)) {
      const planes: BevelPlane[] = [];
      for (const [a, b] of groupEdges) {
        const edgePlanes = bevelPlanesFor(sub, a, b, distance, settings);
        if (edgePlanes) planes.push(...edgePlanes);
      }
      if (planes.length > 0) ok = bevelConvexEdges(sub, planes);
    } else {
      ok = bevelGeneralEdges(sub, groupEdges, distance, settings);
      if (!ok) {
        let changedSub = false;
        for (const [a, b] of groupEdges) {
          if (bevelGeneralEdges(sub, [[a, b]], distance, settings)) changedSub = true;
        }
        ok = changedSub;
      }
    }
    if (ok) {
      mergeComponent(combined, sub, comp);
      changed = true;
    }
  }
  if (!changed) return false;
  replaceModelGeometry(model, combined);
  return true;
}
