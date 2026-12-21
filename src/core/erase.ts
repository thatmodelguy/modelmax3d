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
 * - An edge shared by coplanar, same-facing faces removes that seam and merges
 *   each coplanar group into one face. This also handles an intersection edge
 *   shared by split faces on two different surfaces.
 * - Any remaining single face that uses an erased edge is removed. If only one
 *   removed face used another edge, that edge stays as a loose edge; shared
 *   edges are cleaned up.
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
  const healing: number[][] = [];

  for (const key of edges.keys()) {
    const incident = edgeFaces.get(key) ?? [];
    if (incident.length === 0) continue;
    if (incident.some((id) => explicitFaces.has(id))) {
      for (const id of incident) doomed.add(id);
      continue;
    }
    const coplanarGroups: number[][] = [];
    for (const id of incident) {
      const face = model.faces.get(id);
      if (!face) continue;
      let group: number[] | null = null;
      for (const candidate of coplanarGroups) {
        const rep = model.faces.get(candidate[0]);
        if (rep && coplanarSameFacing(model, face, rep)) {
          group = candidate;
          break;
        }
      }
      if (group) group.push(id);
      else coplanarGroups.push([id]);
    }
    for (const group of coplanarGroups) {
      if (group.length >= 2) healing.push(group);
      else for (const id of group) doomed.add(id);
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
  for (const group of healing) {
    for (const id of group) add(id);
    for (let i = 1; i < group.length; i++) {
      const r1 = find(group[0]);
      const r2 = find(group[i]);
      if (r1 !== r2) parent.set(r2, r1);
    }
  }
  const groups = new Map<number, number[]>();
  for (const id of parent.keys()) {
    const root = find(id);
    const list = groups.get(root);
    if (list) list.push(id);
    else groups.set(root, [id]);
  }
  // A seam group that touches a face that is already doomed cannot merge; remove every face in it.
  for (const group of groups.values()) {
    if (!group.some((id) => doomed.has(id))) continue;
    for (const id of group) doomed.add(id);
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
    if (group.length >= 2 && !group.some((id) => doomed.has(id))) {
      mergeCoplanarFaces(model, group);
    }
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
