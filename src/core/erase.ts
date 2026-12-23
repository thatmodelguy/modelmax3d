import type { Vector3 } from 'three';
import { edgeKey, Model, type Face, type LooseEdge } from './model';
import { coplanarSameFacing, mergeCoplanarFaces } from './merge';

const SEAM_EPS = 1e-4;

export interface EraseTargets {
  faces?: Iterable<number>;
  edges?: Iterable<[number, number]>;
}

function parseEdgeKey(key: string): [number, number] {
  const [a, b] = key.split('-').map(Number);
  return [a, b];
}

function faceEdgeKeys(face: Face): string[] {
  const keys: string[] = [];
  const seen = new Set<string>();
  for (const loop of face.loops) {
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % loop.length];
      if (a === b) continue;
      const key = edgeKey(a, b);
      if (seen.has(key)) continue;
      seen.add(key);
      keys.push(key);
    }
  }
  return keys;
}

function facesByEdge(model: Model): Map<string, number[]> {
  const out = new Map<string, number[]>();
  for (const face of model.faces.values()) {
    for (const key of faceEdgeKeys(face)) {
      const list = out.get(key);
      if (list) list.push(face.id);
      else out.set(key, [face.id]);
    }
  }
  return out;
}

function samePosition(a: Vector3, b: Vector3): boolean {
  return (
    Math.abs(a.x - b.x) <= SEAM_EPS &&
    Math.abs(a.y - b.y) <= SEAM_EPS &&
    Math.abs(a.z - b.z) <= SEAM_EPS
  );
}

/** Edges of other faces that cover the same line segment as (a, b) with different vertices. */
function coincidentEdgeKeys(
  model: Model,
  byEdge: Map<string, number[]>,
  a: number,
  b: number,
): string[] {
  const pa = model.position(a);
  const pb = model.position(b);
  const own = edgeKey(a, b);
  const out: string[] = [];
  for (const other of byEdge.keys()) {
    if (other === own) continue;
    const [c, d] = parseEdgeKey(other);
    const pc = model.position(c);
    const pd = model.position(d);
    if (
      (samePosition(pa, pc) && samePosition(pb, pd)) ||
      (samePosition(pa, pd) && samePosition(pb, pc))
    ) {
      out.push(other);
    }
  }
  return out;
}

/** True when two simple faces lie on the same plane, face opposite ways and have the same outline. */
function coincidentOppositeFaces(model: Model, f: Face, g: Face): boolean {
  if (f.loops.length !== 1 || g.loops.length !== 1) return false;
  const nf = model.faceNormal(f);
  const ng = model.faceNormal(g);
  if (nf.dot(ng) > -0.99) return false;
  const a = f.loops[0];
  const b = g.loops[0];
  if (a.length < 3 || a.length !== b.length) return false;
  const origin = model.position(a[0]);
  for (const id of b) {
    if (Math.abs(model.position(id).clone().sub(origin).dot(nf)) > SEAM_EPS) return false;
  }
  const used = new Set<number>();
  for (const id of a) {
    const p = model.position(id);
    let found = -1;
    for (let i = 0; i < b.length; i++) {
      if (!used.has(i) && samePosition(p, model.position(b[i]))) {
        found = i;
        break;
      }
    }
    if (found < 0) return false;
    used.add(found);
  }
  return true;
}

/**
 * Weld every vertex that shares a position with a vertex of `face` into one vertex id.
 * The remap is applied to all faces and loose edges. Return the local remap.
 */
function weldVerticesOf(model: Model, face: Face): Map<number, number> {
  const remap = new Map<number, number>();
  const allVerts = [...model.vertices.values()];
  const seen = new Set<number>();
  for (const loop of face.loops) {
    for (const id of loop) {
      if (seen.has(id)) continue;
      seen.add(id);
      const p = model.position(id);
      const same = allVerts.filter((v) => samePosition(p, model.position(v.id)));
      if (same.length < 2) continue;
      const canonical = Math.min(...same.map((v) => v.id));
      for (const v of same) remap.set(v.id, canonical);
    }
  }
  if (remap.size === 0) return remap;
  for (const f of model.faces.values()) {
    f.loops = f.loops.map((loop) => loop.map((id) => remap.get(id) ?? id));
  }
  model.looseEdges = model.looseEdges
    .map(([a, b]): LooseEdge => [remap.get(a) ?? a, remap.get(b) ?? b])
    .filter(([a, b]) => a !== b);
  return remap;
}

function combineRemap(target: Map<number, number>, local: Map<number, number>): void {
  const resolve = (id: number): number => {
    let cur = id;
    let guard = 0;
    while (target.has(cur) && target.get(cur) !== cur && guard++ < 1000) cur = target.get(cur)!;
    return cur;
  };
  for (const [from, to] of local) target.set(from, resolve(to));
}

/**
 * Erase an edge that is the seam between two solids that touch face to face.
 * The edge belongs to a pair of coincident, opposite-facing contact walls. Weld the
 * contact corners, drop the two hidden contact walls, then merge each coplanar face
 * pair that now shares a boundary edge across the seam. Return true when it welds.
 */
function weldSeam(
  model: Model,
  byEdge: Map<string, number[]>,
  a: number,
  b: number,
  targetRemap: Map<number, number>,
): boolean {
  const own = edgeKey(a, b);
  const partners = coincidentEdgeKeys(model, byEdge, a, b);
  const ownFaces = byEdge.get(own) ?? [];
  // Opposite contact walls can use different vertex ids (copied parts) or the
  // same vertex ids (parts already welded together), so look in both sets.
  const nearbyFaces = new Set<number>(ownFaces);
  for (const key of partners) for (const id of byEdge.get(key) ?? []) nearbyFaces.add(id);

  let contact: [Face, Face] | null = null;
  for (const idF of ownFaces) {
    const f = model.faces.get(idF);
    if (!f) continue;
    for (const idG of nearbyFaces) {
      if (idG === idF) continue;
      const g = model.faces.get(idG);
      if (!g) continue;
      if (coincidentOppositeFaces(model, f, g)) {
        contact = [f, g];
        break;
      }
    }
    if (contact) break;
  }
  if (!contact) return false;

  const [f, g] = contact;
  const local = weldVerticesOf(model, f);
  combineRemap(targetRemap, local);
  const boundaryKeys = faceEdgeKeys(f);
  const hasOuterFace = boundaryKeys.some((key) =>
    (byEdge.get(key) ?? []).some((id) => id !== f.id && id !== g.id),
  );
  if (!hasOuterFace) return false;
  model.removeFace(f.id);
  model.removeFace(g.id);

  const after = facesByEdge(model);
  for (const key of boundaryKeys) {
    const incident = after.get(key) ?? [];
    if (incident.length < 2) continue;
    const groups: number[][] = [];
    for (const id of incident) {
      const face = model.faces.get(id);
      if (!face) continue;
      let placed = false;
      for (const group of groups) {
        const rep = model.faces.get(group[0]);
        if (rep && coplanarSameFacing(model, rep, face)) {
          group.push(id);
          placed = true;
          break;
        }
      }
      if (!placed) groups.push([id]);
    }
    for (const group of groups) {
      if (group.length >= 2) mergeCoplanarFaces(model, group);
    }
  }
  return true;
}

/**
 * Erase geometry without ever removing a face through an edge.
 *
 * - A loose edge is removed.
 * - An edge whose seam joins two solids that touch face to face welds the solids:
 *   the contact walls are dropped and the coplanar faces on both sides are merged,
 *   so the seam line disappears and every outer face stays.
 * - An edge shared by coplanar, same-facing faces removes that seam and merges the
 *   coplanar group into one face (for example a line drawn across a flat face).
 * - Any other edge (a real corner between faces that are not coplanar) is left
 *   alone. Faces are only removed when they are listed in `faces`.
 */
export function eraseGeometry(model: Model, targets: EraseTargets): void {
  const explicitFaces = new Set<number>();
  for (const id of targets.faces ?? []) {
    if (model.faces.has(id)) explicitFaces.add(id);
  }
  const targetEdges: Array<[number, number]> = [];
  const seen = new Set<string>();
  for (const [a, b] of targets.edges ?? []) {
    if (a === b) continue;
    const key = edgeKey(a, b);
    if (seen.has(key)) continue;
    seen.add(key);
    targetEdges.push([a, b]);
  }
  if (explicitFaces.size === 0 && targetEdges.length === 0) return;

  const remap = new Map<number, number>();
  const resolve = (id: number): number => {
    let cur = id;
    let guard = 0;
    while (remap.has(cur) && remap.get(cur) !== cur && guard++ < 1000) cur = remap.get(cur)!;
    return cur;
  };

  for (const [rawA, rawB] of targetEdges) {
    const a = resolve(rawA);
    const b = resolve(rawB);
    if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) continue;
    const byEdge = facesByEdge(model);
    const incident = byEdge.get(edgeKey(a, b)) ?? [];
    if (incident.length === 0) continue;

    if (weldSeam(model, byEdge, a, b, remap)) continue;

    const groups: number[][] = [];
    for (const id of incident) {
      const face = model.faces.get(id);
      if (!face) continue;
      let placed = false;
      for (const group of groups) {
        const rep = model.faces.get(group[0]);
        if (rep && coplanarSameFacing(model, rep, face)) {
          group.push(id);
          placed = true;
          break;
        }
      }
      if (!placed) groups.push([id]);
    }
    for (const group of groups) {
      if (group.length >= 2) mergeCoplanarFaces(model, group);
    }
  }

  const looseKeys = new Set<string>();
  for (const [rawA, rawB] of targetEdges) {
    const a = resolve(rawA);
    const b = resolve(rawB);
    if (a !== b) looseKeys.add(edgeKey(a, b));
  }
  if (looseKeys.size > 0) {
    model.looseEdges = model.looseEdges.filter(
      ([a, b]) => !looseKeys.has(edgeKey(resolve(a), resolve(b))),
    );
  }
  for (const id of explicitFaces) model.removeFace(id);
  model.prune();
}
