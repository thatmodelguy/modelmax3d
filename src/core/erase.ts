import type { Vector3 } from 'three';
import { ModelIndex, pointOnFace, type FaceInfo } from './indexing';
import {
  distPointToSegment2D,
  edgeKey,
  Model,
  to2D,
  type Face,
  type LooseEdge,
} from './model';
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

function edgeKeysAt(
  model: Model,
  byEdge: Map<string, number[]>,
  a: number,
  b: number,
): Set<string> {
  const keys = new Set<string>([edgeKey(a, b)]);
  for (const key of coincidentEdgeKeys(model, byEdge, a, b)) keys.add(key);
  return keys;
}

function incidentFaces(
  model: Model,
  byEdge: Map<string, number[]>,
  edgeKeys: Set<string>,
): number[] {
  const ids = new Set<number>();
  for (const key of edgeKeys) {
    for (const id of byEdge.get(key) ?? []) {
      if (model.faces.has(id)) ids.add(id);
    }
  }
  return [...ids];
}

function coplanarGroups(model: Model, ids: number[]): number[][] {
  const groups: number[][] = [];
  for (const id of ids) {
    const face = model.faces.get(id);
    if (!face) continue;
    const group = groups.find((g) => {
      const rep = model.faces.get(g[0]);
      return rep !== undefined && coplanarSameFacing(model, rep, face);
    });
    if (group) group.push(id);
    else groups.push([id]);
  }
  return groups;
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

function resolveRemap(remap: Map<number, number>, id: number): number {
  let cur = id;
  let guard = 0;
  while (remap.has(cur) && remap.get(cur) !== cur && guard++ < 1000) cur = remap.get(cur)!;
  return cur;
}

function combineRemap(target: Map<number, number>, local: Map<number, number>): void {
  for (const [from, to] of local) target.set(from, resolveRemap(target, to));
}

function pointInsideFace(info: FaceInfo, p: Vector3): boolean {
  if (!pointOnFace(info, p, 0.01)) return false;
  const p2 = to2D(info.frame, p);
  for (const loop of info.loops2D) {
    for (let i = 0; i < loop.length; i++) {
      if (distPointToSegment2D(p2, loop[i], loop[(i + 1) % loop.length]) <= 0.01) return false;
    }
  }
  return true;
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
  const ownFaces = byEdge.get(own) ?? [];
  // Opposite contact walls can use different vertex ids (copied parts) or the
  // same vertex ids (parts already welded together), so look in both sets.
  const nearbyFaces = new Set<number>(ownFaces);
  for (const key of edgeKeysAt(model, byEdge, a, b)) {
    for (const id of byEdge.get(key) ?? []) nearbyFaces.add(id);
  }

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
    const groups = coplanarGroups(model, after.get(key) ?? []);
    for (const group of groups) {
      if (group.length >= 2) mergeCoplanarFaces(model, group);
    }
  }
  return true;
}

/**
 * Erase edges and faces. Every target edge goes away.
 *
 * - A loose edge is removed.
 * - An edge whose seam joins two solids that touch face to face welds the solids:
 *   the contact walls are dropped and the coplanar faces on both sides are merged,
 *   so the seam line disappears and every outer face stays.
 * - Coplanar, same-facing faces that share the edge are merged into one face
 *   (for example a line drawn across a flat face).
 * - Any other face that uses the erased edge is removed, so a hard corner or a
 *   boundary line always erases even when that makes geometry disappear.
 *   Other edges of a removed face stay as loose edges when they are not covered
 *   by a remaining face.
 * - Faces listed in `faces` are removed too. Unused vertices are pruned.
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
  const resolve = (id: number): number => resolveRemap(remap, id);
  const removeLooseKeys = (keys: Set<string>): void => {
    if (keys.size === 0) return;
    model.looseEdges = model.looseEdges.filter(
      ([a, b]) => !keys.has(edgeKey(resolve(a), resolve(b))),
    );
  };

  for (const [rawA, rawB] of targetEdges) {
    let a = resolve(rawA);
    let b = resolve(rawB);
    if (a === b || !model.vertices.has(a) || !model.vertices.has(b)) continue;
    let byEdge = facesByEdge(model);
    let edgeKeys = edgeKeysAt(model, byEdge, a, b);
    const initialIncident = incidentFaces(model, byEdge, edgeKeys);
    if (initialIncident.length === 0) {
      removeLooseKeys(edgeKeys);
      continue;
    }
    if (initialIncident.some((id) => explicitFaces.has(id))) {
      removeLooseKeys(edgeKeys);
      continue;
    }

    if (weldSeam(model, byEdge, a, b, remap)) {
      a = resolve(a);
      b = resolve(b);
      if (a === b) {
        removeLooseKeys(edgeKeys);
        continue;
      }
      byEdge = facesByEdge(model);
      edgeKeys = edgeKeysAt(model, byEdge, a, b);
    }

    const incident = incidentFaces(model, byEdge, edgeKeys);
    if (incident.length === 0) {
      removeLooseKeys(edgeKeys);
      continue;
    }

    const groups = coplanarGroups(model, incident);
    const doomed = new Set<number>();
    const mergeGroups: number[][] = [];
    for (const group of groups) {
      if (group.length >= 2) mergeGroups.push(group);
      else for (const id of group) doomed.add(id);
    }

    // Keep the other edges of removed faces as loose lines unless a remaining
    // face covers them.
    const doomedEdgeFaces = new Map<string, { count: number; edge: [number, number] }>();
    for (const id of doomed) {
      const face = model.faces.get(id);
      if (!face) continue;
      for (const key of faceEdgeKeys(face)) {
        if (edgeKeys.has(key)) continue;
        const entry = doomedEdgeFaces.get(key);
        if (entry) entry.count++;
        else doomedEdgeFaces.set(key, { count: 1, edge: parseEdgeKey(key) });
      }
    }
    const keepEdges: Array<[number, number]> = [];
    for (const entry of doomedEdgeFaces.values()) {
      if (entry.count === 1) keepEdges.push(entry.edge);
    }

    for (const id of doomed) model.removeFace(id);
    for (const group of mergeGroups) {
      if (!group.some((id) => doomed.has(id))) mergeCoplanarFaces(model, group);
    }

    // A merge can leave the edge in a face when the union is unusual. Drop any
    // face that still uses the erased edge so the line is always gone.
    const stillUsing: number[] = [];
    const usedKeys = new Set<string>();
    for (const face of model.faces.values()) {
      const keys = faceEdgeKeys(face);
      for (const key of keys) usedKeys.add(key);
      if (keys.some((key) => edgeKeys.has(key))) stillUsing.push(face.id);
    }
    for (const id of stillUsing) model.removeFace(id);
    const faceInfos = keepEdges.length > 0 ? [...new ModelIndex(model).faces.values()] : [];
    for (const [x, y] of keepEdges) {
      const key = edgeKey(x, y);
      if (usedKeys.has(key) || edgeKeys.has(key)) continue;
      if (!model.vertices.has(x) || !model.vertices.has(y)) continue;
      const pa = model.position(x);
      const pb = model.position(y);
      const mid = pa.clone().add(pb).multiplyScalar(0.5);
      if (
        faceInfos.some(
          (info) =>
            pointInsideFace(info, pa) ||
            pointInsideFace(info, pb) ||
            pointInsideFace(info, mid),
        )
      ) {
        continue;
      }
      model.addLooseEdge(x, y);
    }
    removeLooseKeys(edgeKeys);
  }

  const looseKeys = new Set<string>();
  for (const [rawA, rawB] of targetEdges) {
    const a = resolve(rawA);
    const b = resolve(rawB);
    if (a !== b) looseKeys.add(edgeKey(a, b));
  }
  removeLooseKeys(looseKeys);
  for (const id of explicitFaces) model.removeFace(id);
  model.prune();
}
