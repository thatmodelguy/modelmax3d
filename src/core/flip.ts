import { Matrix4, PerspectiveCamera, Ray, Vector3 } from 'three';
import { ModelIndex, raycastFaces, type Tri } from './indexing';
import { WELD_EPS, edgeKey, type Model } from './model';
import { splitEdgesAtVertices } from './scene';
import { selectionBounds, selectionVertexIds, type AxisName } from './transform';

/** Mirror transform around a pivot in the chosen axis's space. */
export function flipAround(center: Vector3, axis: AxisName): Matrix4 {
  const sx = axis === 'x' ? -1 : 1;
  const sy = axis === 'y' ? -1 : 1;
  const sz = axis === 'z' ? -1 : 1;
  return new Matrix4()
    .makeTranslation(center.x, center.y, center.z)
    .multiply(new Matrix4().makeScale(sx, sy, sz))
    .multiply(new Matrix4().makeTranslation(-center.x, -center.y, -center.z));
}

function dedupeLoop(loop: number[]): number[] {
  const out: number[] = [];
  for (const id of loop) {
    if (out.length === 0 || out[out.length - 1] !== id) out.push(id);
  }
  while (out.length > 1 && out[0] === out[out.length - 1]) out.pop();
  return out;
}

/**
 * Mirror selected raw vertices, reverse the loops of selected faces, and weld
 * moved boundary vertices onto existing geometry when they overlap.
 */
export function flipRawGeometry(
  model: Model,
  selection: { faces: readonly number[]; edges: readonly (readonly [number, number])[] },
  axis: AxisName,
): boolean {
  const ids = selectionVertexIds(model, selection);
  if (ids.length === 0) return false;
  const bounds = selectionBounds(model, selection);
  if (!bounds) return false;
  const moved = new Set(ids);
  const selectedFaces = new Set(selection.faces);
  const facesToReverse: number[] = [];
  for (const face of model.faces.values()) {
    const whollyMoved = face.loops.every((loop) => loop.every((id) => moved.has(id)));
    if (whollyMoved || selectedFaces.has(face.id)) facesToReverse.push(face.id);
  }
  const c = bounds.center;
  for (const id of ids) {
    const v = model.vertices.get(id);
    if (!v) continue;
    if (axis === 'x') v.x = 2 * c.x - v.x;
    else if (axis === 'y') v.y = 2 * c.y - v.y;
    else v.z = 2 * c.z - v.z;
  }

  // If a moved vertex lands on a stationary vertex, weld it to that vertex.
  const remap = new Map<number, number>();
  for (const id of ids) {
    const v = model.vertices.get(id);
    if (!v) continue;
    for (const other of model.vertices.values()) {
      if (other.id === id || moved.has(other.id)) continue;
      if (
        Math.abs(other.x - v.x) <= WELD_EPS &&
        Math.abs(other.y - v.y) <= WELD_EPS &&
        Math.abs(other.z - v.z) <= WELD_EPS
      ) {
        remap.set(id, other.id);
        break;
      }
    }
  }
  if (remap.size > 0) {
    for (const face of model.faces.values()) {
      face.loops = face.loops.map((loop) => dedupeLoop(loop.map((id) => remap.get(id) ?? id)));
    }
    model.looseEdges = model.looseEdges
      .map(([a, b]) => [remap.get(a) ?? a, remap.get(b) ?? b] as [number, number])
      .filter(([a, b]) => a !== b);
    for (const oldId of remap.keys()) model.vertices.delete(oldId);
  }

  for (const faceId of facesToReverse) {
    const face = model.faces.get(faceId);
    if (face) face.loops = face.loops.map((loop) => [...loop].reverse());
  }
  model.prune();
  splitEdgesAtVertices(model);
  return true;
}

/** Reverse a face's loops so its front and back sides swap. */
export function flipFace(model: Model, faceId: number): boolean {
  const face = model.faces.get(faceId);
  if (!face) return false;
  face.loops = face.loops.map((loop) => [...loop].reverse());
  return true;
}

/** +1 when the face loop runs a -> b, -1 when it runs b -> a. */
function edgeDirection(model: Model, faceId: number, a: number, b: number): number {
  const face = model.faces.get(faceId);
  if (!face) return 0;
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      const u = loop[i];
      const v = loop[(i + 1) % loop.length];
      if (u === a && v === b) return 1;
      if (u === b && v === a) return -1;
    }
  }
  return 0;
}

interface ClosedShell {
  faces: Set<number>;
  flip: Map<number, boolean>;
  tris: Tri[];
}

function signedVolume(tris: Tri[], flip: Map<number, boolean>): number {
  const origin = tris[0].a;
  let volume = 0;
  for (const tri of tris) {
    const a = tri.a.clone().sub(origin);
    const b = tri.b.clone().sub(origin);
    const c = tri.c.clone().sub(origin);
    const part = a.dot(b.clone().cross(c)) / 6;
    volume += flip.get(tri.faceId) ? -part : part;
  }
  return volume;
}

/** True when a point lies inside a closed triangle shell. */
function pointInShell(point: Vector3, tris: Tri[], flip: Map<number, boolean>): boolean {
  let angle = 0;
  for (const tri of tris) {
    const a = tri.a.clone().sub(point);
    const b = tri.b.clone().sub(point);
    const c = tri.c.clone().sub(point);
    const la = a.length();
    const lb = b.length();
    const lc = c.length();
    if (la < 1e-12 || lb < 1e-12 || lc < 1e-12) return false;
    const num = a.dot(b.clone().cross(c));
    const den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    const part = 2 * Math.atan2(num, den);
    angle += flip.get(tri.faceId) ? -part : part;
  }
  return Math.abs(angle) > 2 * Math.PI;
}

/**
 * Make the outer faces of each closed solid point outward and the faces around
 * each inner cavity point into that cavity. Open surfaces are left alone.
 * Returns the number of faces that were flipped.
 */
export function orientClosedSolidsOutward(model: Model): number {
  const index = new ModelIndex(model);
  const adj = new Map<number, Array<{ other: number; a: number; b: number }>>();
  for (const e of index.edgeList) {
    if (e.faces.length !== 2) continue;
    const [a, b] = e.faces;
    if (!adj.has(a)) adj.set(a, []);
    if (!adj.has(b)) adj.set(b, []);
    adj.get(a)!.push({ other: b, a: e.a, b: e.b });
    adj.get(b)!.push({ other: a, a: e.a, b: e.b });
  }

  const visited = new Set<number>();
  const shells: ClosedShell[] = [];
  for (const faceId of model.faces.keys()) {
    if (visited.has(faceId)) continue;
    const comp = new Set<number>();
    const stack = [faceId];
    visited.add(faceId);
    while (stack.length > 0) {
      const cur = stack.pop()!;
      comp.add(cur);
      for (const { other } of adj.get(cur) ?? []) {
        if (!visited.has(other)) {
          visited.add(other);
          stack.push(other);
        }
      }
    }

    let closed = true;
    for (const id of comp) {
      const face = model.faces.get(id);
      if (!face) {
        closed = false;
        break;
      }
      for (const loop of face.loops) {
        for (let i = 0; i < loop.length; i++) {
          const e = index.edges.get(edgeKey(loop[i], loop[(i + 1) % loop.length]));
          if (!e || e.faces.length !== 2) {
            closed = false;
            break;
          }
        }
        if (!closed) break;
      }
      if (!closed) break;
    }
    if (!closed) continue;

    const flip = new Map<number, boolean>();
    const seed = comp.values().next().value as number;
    flip.set(seed, false);
    const queue = [seed];
    let orientable = true;
    for (let qi = 0; qi < queue.length && orientable; qi++) {
      const cur = queue[qi];
      const curFlip = flip.get(cur)!;
      for (const { other, a, b } of adj.get(cur) ?? []) {
        if (!comp.has(other)) continue;
        const dirCur = edgeDirection(model, cur, a, b);
        const dirOther = edgeDirection(model, other, a, b);
        if (dirCur === 0 || dirOther === 0) {
          orientable = false;
          break;
        }
        const needFlip = dirCur === dirOther ? !curFlip : curFlip;
        if (!flip.has(other)) {
          flip.set(other, needFlip);
          queue.push(other);
        } else if (flip.get(other) !== needFlip) {
          orientable = false;
          break;
        }
      }
    }
    if (!orientable) continue;

    const tris = index.tris.filter((t) => comp.has(t.faceId));
    if (tris.length === 0) continue;
    if (signedVolume(tris, flip) < 0) {
      for (const id of comp) flip.set(id, !flip.get(id));
    }
    shells.push({ faces: comp, flip, tris });
  }

  const samples = shells.map((shell) => {
    const tri = shell.tris[0];
    return tri.a.clone().add(tri.b).add(tri.c).multiplyScalar(1 / 3);
  });
  const depth = shells.map((_, i) => {
    let count = 0;
    for (let j = 0; j < shells.length; j++) {
      if (i !== j && pointInShell(samples[i], shells[j].tris, shells[j].flip)) count++;
    }
    return count;
  });

  let flipped = 0;
  for (let i = 0; i < shells.length; i++) {
    const shell = shells[i];
    if (depth[i] % 2 === 1) {
      for (const id of shell.faces) shell.flip.set(id, !shell.flip.get(id));
    }
    for (const [id, doFlip] of shell.flip) {
      if (doFlip && flipFace(model, id)) flipped++;
    }
  }
  return flipped;
}

function backFacing(normal: Vector3, point: Vector3, camPos: Vector3): boolean {
  return normal.dot(camPos.clone().sub(point)) < -1e-9;
}

/** True when the camera sees the back side of the face. */
export function isBackFacing(index: ModelIndex, faceId: number, camera: PerspectiveCamera): boolean {
  const fi = index.faces.get(faceId);
  if (!fi) return false;
  return backFacing(fi.normal, fi.centroid, camera.getWorldPosition(new Vector3()));
}

const SAMPLES: ReadonlyArray<[number, number, number]> = [
  [1 / 3, 1 / 3, 1 / 3],
  [0.6, 0.2, 0.2],
  [0.2, 0.6, 0.2],
  [0.2, 0.2, 0.6],
];

/**
 * Faces whose back side is visible from the camera. Hidden back faces on the far
 * side of a closed solid are not included.
 */
export function visibleBackFaceIds(index: ModelIndex, camera: PerspectiveCamera): number[] {
  const camPos = camera.getWorldPosition(new Vector3());
  const back = new Set<number>();
  for (const fi of index.faces.values()) {
    if (backFacing(fi.normal, fi.centroid, camPos)) back.add(fi.face.id);
  }
  if (back.size === 0) return [];

  const ray = new Ray();
  const out = new Set<number>();
  for (const tri of index.tris) {
    if (!back.has(tri.faceId) || out.has(tri.faceId)) continue;
    for (const [wa, wb, wc] of SAMPLES) {
      const p = tri.a
        .clone()
        .multiplyScalar(wa)
        .addScaledVector(tri.b, wb)
        .addScaledVector(tri.c, wc);
      const dir = p.sub(camPos);
      const dist = dir.length();
      if (dist < 1e-9) continue;
      ray.origin.copy(camPos);
      ray.direction.copy(dir).multiplyScalar(1 / dist);
      const hit = raycastFaces(index, ray);
      if (hit && hit.faceId === tri.faceId) {
        out.add(tri.faceId);
        break;
      }
    }
  }
  return [...out];
}
