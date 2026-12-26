import type { Vector3 } from 'three';
import {
  arrange,
  pointInLoops,
  pointInPoly,
  signedArea,
  type Pt,
  type Region,
  type Seg,
} from './arrange2d';
import {
  collapseDuplicates,
  to2D,
  to3D,
  type Face,
  type Model,
  type PlaneFrame,
} from './model';

const AREA_EPS = 1e-5;
const MATCH_EPS = 1e-3;
const PLANE_EPS = 1e-3;
const SAME_DOT = 1 - 1e-6;

/** Cached bounds and normal of a face, used to skip far faces quickly. */
export interface FaceBox {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  normal?: Vector3;
}

export function faceBox(model: Model, cache: Map<number, FaceBox>, face: Face): FaceBox {
  const known = cache.get(face.id);
  if (known) return known;
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (const loop of face.loops) {
    for (const id of loop) {
      const v = model.vertices.get(id);
      if (!v) continue;
      if (v.x < minX) minX = v.x;
      if (v.y < minY) minY = v.y;
      if (v.z < minZ) minZ = v.z;
      if (v.x > maxX) maxX = v.x;
      if (v.y > maxY) maxY = v.y;
      if (v.z > maxZ) maxZ = v.z;
    }
  }
  const box: FaceBox = { minX, minY, minZ, maxX, maxY, maxZ };
  cache.set(face.id, box);
  return box;
}

export function faceNormalCached(model: Model, cache: Map<number, FaceBox>, face: Face): Vector3 {
  const box = faceBox(model, cache, face);
  if (!box.normal) box.normal = model.faceNormal(face);
  return box.normal;
}

export function boxesOverlap(a: FaceBox, b: FaceBox, eps = 1e-3): boolean {
  return (
    a.minX <= b.maxX + eps &&
    a.maxX >= b.minX - eps &&
    a.minY <= b.maxY + eps &&
    a.maxY >= b.minY - eps &&
    a.minZ <= b.maxZ + eps &&
    a.maxZ >= b.minZ - eps
  );
}

export function toPt(frame: PlaneFrame, p: Vector3): Pt {
  const v = to2D(frame, p);
  return { x: v.x, y: v.y };
}

/** Closest existing vertex within eps, or null. */
function findVertexAt(
  model: Model,
  p: { x: number; y: number; z: number },
  eps = MATCH_EPS,
): number | null {
  let best: number | null = null;
  let bestD = eps;
  for (const v of model.vertices.values()) {
    const dx = v.x - p.x;
    const dy = v.y - p.y;
    const dz = v.z - p.z;
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (d <= bestD) {
      bestD = d;
      best = v.id;
    }
  }
  return best;
}

export function makeVertexFor(model: Model, frame: PlaneFrame): (pt: Pt) => number {
  const known = new Map<Pt, number>();
  return (pt) => {
    const cached = known.get(pt);
    if (cached !== undefined) return cached;
    const p3 = to3D(frame, pt.x, pt.y);
    let id = findVertexAt(model, p3);
    if (id === null) id = model.addVertex(p3);
    known.set(pt, id);
    return id;
  };
}

export function pushLoopSegs(loop: Pt[], out: Seg[]): void {
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i];
    const b = loop[(i + 1) % loop.length];
    if (Math.hypot(b.x - a.x, b.y - a.y) > 1e-7) out.push({ a, b });
  }
}

export function loopsToSegs(loops: Pt[][]): Seg[] {
  const out: Seg[] = [];
  for (const loop of loops) pushLoopSegs(loop, out);
  return out;
}

export function loopsArea2D(loops: Pt[][]): number {
  if (loops.length === 0) return 0;
  let a = Math.abs(signedArea(loops[0]));
  for (let i = 1; i < loops.length; i++) a -= Math.abs(signedArea(loops[i]));
  return a;
}

export function sampleRegion2D(outer: Pt[], holes: Pt[][]): Pt | null {
  if (outer.length < 3) return null;
  const loops = [outer, ...holes];
  let a = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < outer.length; i++) {
    const p = outer[i];
    const q = outer[(i + 1) % outer.length];
    const cr = p.x * q.y - q.x * p.y;
    a += cr;
    cx += (p.x + q.x) * cr;
    cy += (p.y + q.y) * cr;
  }
  if (Math.abs(a) > 1e-12) {
    const c = { x: cx / (3 * a), y: cy / (3 * a) };
    if (pointInLoops(c, loops)) return c;
  }
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      const p = loop[i];
      const q = loop[(i + 1) % loop.length];
      const dx = q.x - p.x;
      const dy = q.y - p.y;
      const len = Math.hypot(dx, dy);
      if (len < 1e-9) continue;
      const off = Math.min(1e-2, Math.max(1e-6, len * 1e-3));
      const c = { x: (p.x + q.x) / 2 - (dy / len) * off, y: (p.y + q.y) / 2 + (dx / len) * off };
      if (pointInLoops(c, loops)) return c;
    }
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of outer) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const N = 40;
  for (let i = 1; i < N; i++) {
    for (let j = 1; j < N; j++) {
      const c = { x: minX + ((maxX - minX) * i) / N, y: minY + ((maxY - minY) * j) / N };
      if (pointInLoops(c, loops)) return c;
    }
  }
  return null;
}

export function regionsInside(regions: Region[], accept: (s: Pt) => boolean): Region[] {
  const out: Region[] = [];
  for (const region of regions) {
    if (loopsArea2D([region.outer, ...region.holes]) < 1e-6) continue;
    const s = sampleRegion2D(region.outer, region.holes);
    if (s && accept(s)) out.push(region);
  }
  return out;
}

/** Drop extra points on a straight run unless another face or loose line needs the vertex. */
function cleanupMergedLoop(model: Model, loop: number[], protectedIds: Set<number>): number[] {
  const cur = loop.slice();
  let guard = 0;
  while (cur.length > 3 && guard++ < 1000) {
    let removed = false;
    const n = cur.length;
    for (let i = 0; i < n; i++) {
      const id = cur[i];
      if (protectedIds.has(id)) continue;
      const a = model.position(cur[(i - 1 + n) % n]);
      const p = model.position(id);
      const b = model.position(cur[(i + 1) % n]);
      const v1 = p.clone().sub(a);
      const v2 = b.clone().sub(p);
      const l1 = v1.length();
      const l2 = v2.length();
      if (l1 < 1e-9 || l2 < 1e-9) {
        cur.splice(i, 1);
        removed = true;
        break;
      }
      const cross = v1.clone().cross(v2).length();
      if (cross <= 1e-5 * l1 * l2 && v1.dot(v2) > 0) {
        cur.splice(i, 1);
        removed = true;
        break;
      }
    }
    if (!removed) break;
  }
  return cur;
}

function faceOnPlane(model: Model, frame: PlaneFrame, face: Face): boolean {
  for (const loop of face.loops) {
    for (const id of loop) {
      if (Math.abs(model.position(id).sub(frame.origin).dot(frame.normal)) > PLANE_EPS) return false;
    }
  }
  return true;
}

/** True when two faces are coplanar and face the same way. */
export function coplanarSameFacing(model: Model, a: Face, b: Face): boolean {
  if (model.faceNormal(a).dot(model.faceNormal(b)) < SAME_DOT) return false;
  return faceOnPlane(model, model.faceFrame(a), b);
}

/** True when an edge of `a` and an edge of `b` are collinear and overlap in length. */
function loopsShareEdge2D(a: Pt[][], b: Pt[][]): boolean {
  for (const la of a) {
    for (let i = 0; i < la.length; i++) {
      const p = la[i];
      const q = la[(i + 1) % la.length];
      const dx = q.x - p.x;
      const dy = q.y - p.y;
      const len = Math.hypot(dx, dy);
      if (len < 1e-6) continue;
      const ux = dx / len;
      const uy = dy / len;
      for (const lb of b) {
        for (let j = 0; j < lb.length; j++) {
          const c = lb[j];
          const d = lb[(j + 1) % lb.length];
          if (Math.abs((c.x - p.x) * uy - (c.y - p.y) * ux) > 5e-3) continue;
          if (Math.abs((d.x - p.x) * uy - (d.y - p.y) * ux) > 5e-3) continue;
          const tc = (c.x - p.x) * ux + (c.y - p.y) * uy;
          const td = (d.x - p.x) * ux + (d.y - p.y) * uy;
          const lo = Math.max(0, Math.min(tc, td));
          const hi = Math.min(len, Math.max(tc, td));
          if (hi - lo > 1e-3) return true;
        }
      }
    }
  }
  return false;
}

/**
 * Replace a group of coplanar, same-facing faces with their union.
 * Internal seams vanish, holes stay holes, and vertices used by other faces
 * or loose edges are kept.
 */
export function mergeCoplanarFaces(model: Model, ids: number[]): number[] {
  const cluster = ids.map((id) => model.faces.get(id)).filter((f): f is Face => !!f);
  if (cluster.length < 2) return [];
  const frame = model.faceFrame(cluster[0]);
  const cluster2D: Pt[][][] = cluster.map((face) =>
    face.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id)))),
  );

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const loops of cluster2D) {
    for (const loop of loops) {
      for (const p of loop) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
    }
  }
  const margin = Math.max(1, 0.05 * Math.max(maxX - minX, maxY - minY));
  const big: Pt[] = [
    { x: minX - margin, y: minY - margin },
    { x: maxX + margin, y: minY - margin },
    { x: maxX + margin, y: maxY + margin },
    { x: minX - margin, y: maxY + margin },
  ];
  const extras: Seg[] = loopsToSegs([big]);
  for (const loops of cluster2D) for (const loop of loops) pushLoopSegs(loop, extras);
  const res = arrange([big], extras);
  const kept = regionsInside(res.regions, (s) => cluster2D.some((loops) => pointInLoops(s, loops)));
  if (kept.length === 0) return [];

  const nodes: Pt[] = [];
  const nodeIndex = new Map<Pt, number>();
  const nodeAt = (pt: Pt): number => {
    const known = nodeIndex.get(pt);
    if (known !== undefined) return known;
    const i = nodes.length;
    nodes.push(pt);
    nodeIndex.set(pt, i);
    return i;
  };
  const counts = new Map<string, number>();
  for (const region of kept) {
    for (const loop of [region.outer, ...region.holes]) {
      for (let i = 0; i < loop.length; i++) {
        const u = nodeAt(loop[i]);
        const v = nodeAt(loop[(i + 1) % loop.length]);
        if (u === v) continue;
        const key = `${u}>${v}`;
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }
  const boundary: Array<[number, number]> = [];
  const done = new Set<string>();
  for (const key of [...counts.keys()]) {
    const [u, v] = key.split('>').map(Number);
    const pk = u < v ? `${u}-${v}` : `${v}-${u}`;
    if (done.has(pk)) continue;
    done.add(pk);
    const net = (counts.get(`${u}>${v}`) ?? 0) - (counts.get(`${v}>${u}`) ?? 0);
    if (net > 0) for (let k = 0; k < net; k++) boundary.push([u, v]);
    else for (let k = 0; k < -net; k++) boundary.push([v, u]);
  }
  if (boundary.length < 3) return [];

  const edgeAngle = (u: number, v: number) =>
    Math.atan2(nodes[v].y - nodes[u].y, nodes[v].x - nodes[u].x);
  const outgoing = new Map<number, number[]>();
  boundary.forEach(([u], i) => {
    const list = outgoing.get(u);
    if (list) list.push(i);
    else outgoing.set(u, [i]);
  });
  for (const [u, list] of outgoing) {
    list.sort((e1, e2) => edgeAngle(u, boundary[e1][1]) - edgeAngle(u, boundary[e2][1]));
  }

  const used = new Array<boolean>(boundary.length).fill(false);
  const cycles: Array<{ pts: Pt[]; area: number }> = [];
  for (let s = 0; s < boundary.length; s++) {
    if (used[s]) continue;
    const loop: number[] = [];
    let cur = s;
    let guard = 0;
    while (!used[cur] && guard++ <= boundary.length + 2) {
      used[cur] = true;
      const [u, v] = boundary[cur];
      loop.push(u);
      const list = outgoing.get(v)!;
      const twin = edgeAngle(v, u);
      let idx = 0;
      while (idx < list.length && edgeAngle(v, boundary[list[idx]][1]) < twin - 1e-12) idx++;
      cur = list[(idx - 1 + list.length) % list.length];
    }
    if (loop.length < 3) continue;
    const pts = loop.map((i) => nodes[i]);
    const area = signedArea(pts);
    if (Math.abs(area) > AREA_EPS) cycles.push({ pts, area });
  }
  const outers = cycles.filter((c) => c.area > 0);
  const holes = cycles.filter((c) => c.area < 0);
  if (outers.length === 0) return [];

  const merged: Array<{ outer: Pt[]; holes: Pt[][]; area: number }> = outers.map((o) => ({
    outer: o.pts,
    holes: [],
    area: o.area,
  }));
  for (const hole of holes) {
    const a = hole.pts[0];
    const b = hole.pts[1 % hole.pts.length];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    const probe = {
      x: (a.x + b.x) / 2 - (dy / len) * 1e-3,
      y: (a.y + b.y) / 2 + (dx / len) * 1e-3,
    };
    let best = -1;
    let bestArea = Infinity;
    for (let i = 0; i < merged.length; i++) {
      if (merged[i].area < bestArea && pointInPoly(probe, merged[i].outer)) {
        best = i;
        bestArea = merged[i].area;
      }
    }
    if (best >= 0) merged[best].holes.push(hole.pts);
  }

  const idSet = new Set(cluster.map((f) => f.id));
  const protectedIds = new Set<number>();
  for (const f of model.faces.values()) {
    if (idSet.has(f.id)) continue;
    for (const loop of f.loops) for (const v of loop) protectedIds.add(v);
  }
  for (const [a, b] of model.looseEdges) {
    protectedIds.add(a);
    protectedIds.add(b);
  }

  const vertexFor = makeVertexFor(model, frame);
  const newLoops: number[][][] = [];
  for (const m of merged) {
    const outer = cleanupMergedLoop(
      model,
      collapseDuplicates(m.outer.map(vertexFor)),
      protectedIds,
    );
    if (outer.length < 3) continue;
    const holeLoops: number[][] = [];
    for (const h of m.holes) {
      const hl = cleanupMergedLoop(model, collapseDuplicates(h.map(vertexFor)), protectedIds);
      if (hl.length >= 3) holeLoops.push(hl);
    }
    newLoops.push([outer, ...holeLoops]);
  }
  if (newLoops.length === 0) return [];

  const smooth = cluster.every((f) => f.smooth === true);
  const smoothness = smooth
    ? cluster.reduce((sum, f) => sum + f.smoothness, 0) / cluster.length
    : 1;
  const materialId = cluster.every((f) => f.materialId === cluster[0].materialId)
    ? cluster[0].materialId
    : null;
  let uvTransform: number[] | null = null;
  const firstUv = cluster[0].uvTransform;
  if (firstUv && firstUv.length >= 9) {
    const base = firstUv;
    const sameUv = cluster.every((f) => {
      const uv = f.uvTransform;
      return (
        !!uv &&
        uv.length >= 9 &&
        uv.every((value, index) => Math.abs(value - base[index]) < 1e-9)
      );
    });
    if (sameUv) uvTransform = [...base];
  }
  const uvProjected = cluster.every((f) => f.uvProjected === true);
  const uvAuto = uvTransform !== null && cluster.every((f) => f.uvAuto === true);
  for (const f of cluster) model.removeFace(f.id);
  const created: number[] = [];
  for (const loops of newLoops) {
    created.push(
      model.addFace(
        loops,
        smooth,
        smoothness,
        materialId,
        uvTransform ? [...uvTransform] : null,
        uvProjected,
        uvAuto,
      ),
    );
  }
  return created;
}

/**
 * Merge a face with the coplanar, same-facing neighbours that share an edge with it
 * into unified faces (shared seams are removed; holes are kept).
 */
export function mergeCoplanarWithSeed(
  model: Model,
  seedId: number,
  boxes?: Map<number, FaceBox>,
  candidateIds?: Iterable<number>,
): number[] {
  const seed = model.faces.get(seedId);
  if (!seed) return [];
  const n = boxes ? faceNormalCached(model, boxes, seed) : model.faceNormal(seed);
  const seedBox = boxes ? faceBox(model, boxes, seed) : null;
  const frame = model.faceFrame(seed);
  const seed2D = seed.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
  const cluster: number[] = [seedId];
  for (const id of candidateIds ?? model.faces.keys()) {
    const g = model.faces.get(id);
    if (!g || g.id === seedId) continue;
    if (seedBox && boxes) {
      if (!boxesOverlap(seedBox, faceBox(model, boxes, g), 1e-4)) continue;
      if (faceNormalCached(model, boxes, g).dot(n) < SAME_DOT) continue;
    } else if (model.faceNormal(g).dot(n) < SAME_DOT) {
      continue;
    }
    if (!faceOnPlane(model, frame, g)) continue;
    const g2D = g.loops.map((loop) => loop.map((id) => toPt(frame, model.position(id))));
    if (!loopsShareEdge2D(seed2D, g2D)) continue;
    cluster.push(g.id);
  }
  if (cluster.length < 2) return [];
  const created = mergeCoplanarFaces(model, cluster);
  for (const id of created) boxes?.delete(id);
  return created;
}
