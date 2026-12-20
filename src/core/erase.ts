import { edgeKey, Model } from './model';
import { coplanarSameFacing, mergeCoplanarFaces } from './merge';

export interface EraseTargets {
  faces?: Iterable<number>;
  edges?: Iterable<[number, number]>;
}

function collectEdgeFaces(model: Model): Map<string, number[]> {
  const out = new Map<string, number[]>();
  for (const face of model.faces.values()) {
    const seen = new Set<string>();
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const key = edgeKey(loop[i], loop[(i + 1) % loop.length]);
        if (seen.has(key)) continue;
        seen.add(key);
        const list = out.get(key);
        if (list) list.push(face.id);
        else out.set(key, [face.id]);
      }
    }
  }
  return out;
}

/**
 * Erase faces and edges cleanly.
 *
 * - A loose edge is removed.
 * - An edge shared by two coplanar, same-facing faces removes that seam and
 *   merges the faces into one.
 * - Any other edge removes every face that uses it. If only one removed face
 *   used an edge, that edge stays as a loose edge; shared edges are cleaned up.
 * - A clicked face is removed on its own.
 * - Faces that can no longer exist are removed whole; unused vertices are pruned.
 */
export function eraseGeometry(model: Model, targets: EraseTargets): void {
  const explicitFaces = new Set<number>();
  for (const id of targets.faces ?? []) {
    if (model.faces.has(id)) explicitFaces.add(id);
  }
  const edges = new Map<string, [number, number]>();
  for (const [a, b] of targets.edges ?? []) {
    if (a !== b) edges.set(edgeKey(a, b), [a, b]);
  }
  if (explicitFaces.size === 0 && edges.size === 0) return;

  const edgeFaces = collectEdgeFaces(model);
  const doomed = new Set<number>(explicitFaces);
  const healing: Array<{ f1: number; f2: number }> = [];

  for (const key of edges.keys()) {
    const incident = edgeFaces.get(key) ?? [];
    if (incident.length === 0) continue;
    if (
      incident.length === 2 &&
      !explicitFaces.has(incident[0]) &&
      !explicitFaces.has(incident[1])
    ) {
      const f1 = model.faces.get(incident[0])!;
      const f2 = model.faces.get(incident[1])!;
      if (coplanarSameFacing(model, f1, f2)) {
        healing.push({ f1: f1.id, f2: f2.id });
        continue;
      }
    }
    for (const id of incident) doomed.add(id);
  }

  // A seam that touches a face that is already doomed cannot merge; remove both sides.
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = healing.length - 1; i >= 0; i--) {
      const h = healing[i];
      if (doomed.has(h.f1) || doomed.has(h.f2)) {
        doomed.add(h.f1);
        doomed.add(h.f2);
        healing.splice(i, 1);
        changed = true;
      }
    }
  }

  const parent = new Map<number, number>();
  const find = (x: number): number => {
    let root = x;
    while (parent.get(root) !== root) root = parent.get(root)!;
    let cur = x;
    while (parent.get(cur) !== root) {
      const next = parent.get(cur)!;
      parent.set(cur, root);
      cur = next;
    }
    return root;
  };
  const add = (id: number) => {
    if (!parent.has(id)) parent.set(id, id);
  };
  for (const h of healing) {
    add(h.f1);
    add(h.f2);
    const r1 = find(h.f1);
    const r2 = find(h.f2);
    if (r1 !== r2) parent.set(r2, r1);
  }
  const groups = new Map<number, number[]>();
  for (const id of parent.keys()) {
    const root = find(id);
    const list = groups.get(root);
    if (list) list.push(id);
    else groups.set(root, [id]);
  }

  // When an erased edge removes a face, keep that face's other edges as loose
  // edges if only that face used them. For example, erasing one corner line of
  // a face bounded by an arc keeps the arc in the model. Edges shared by two
  // doomed faces are cleaned up with the group instead.
  const doomedEdgeFaces = new Map<string, { count: number; edge: [number, number] }>();
  for (const id of doomed) {
    if (explicitFaces.has(id)) continue;
    const face = model.faces.get(id);
    if (!face) continue;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % loop.length];
        const key = edgeKey(a, b);
        if (a === b || edges.has(key)) continue;
        const entry = doomedEdgeFaces.get(key);
        if (entry) entry.count++;
        else doomedEdgeFaces.set(key, { count: 1, edge: [a, b] });
      }
    }
  }
  const keepEdges = new Map<string, [number, number]>();
  for (const [key, entry] of doomedEdgeFaces) {
    if (entry.count === 1) keepEdges.set(key, entry.edge);
  }

  for (const id of doomed) model.removeFace(id);
  for (const group of groups.values()) {
    if (group.length >= 2) mergeCoplanarFaces(model, group);
  }
  const usedKeys = new Set<string>();
  for (const face of model.faces.values()) {
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        usedKeys.add(edgeKey(loop[i], loop[(i + 1) % loop.length]));
      }
    }
  }
  for (const [key, [a, b]] of keepEdges) {
    if (usedKeys.has(key) || edges.has(key)) continue;
    if (!model.vertices.has(a) || !model.vertices.has(b)) continue;
    model.addLooseEdge(a, b);
  }
  if (edges.size > 0) {
    model.looseEdges = model.looseEdges.filter(([a, b]) => !edges.has(edgeKey(a, b)));
  }
  model.prune();
}
