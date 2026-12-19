import { ModelIndex } from './indexing';
import { Model, edgeKey } from './model';
import type { Scene, SceneNode } from './scene';

/** True when the node has hidden faces or edges in its own mesh. */
export function nodeHasHiddenGeometry(node: SceneNode): boolean {
  return node.hiddenFaces.size > 0 || node.hiddenEdges.size > 0;
}

/**
 * Mesh used for drawing and picking. Hidden faces and loose edges are left out,
 * and vertices used only by hidden geometry are dropped. Face and edge ids match
 * the node's full mesh so selection and tools keep working.
 */
export function visibleMeshForNode(node: SceneNode): {
  model: Model;
  hiddenEdgeKeys: Set<string>;
} {
  if (!nodeHasHiddenGeometry(node)) {
    return { model: node.mesh, hiddenEdgeKeys: new Set<string>() };
  }
  const visibleFaces = [...node.mesh.faces.values()].filter(
    (face) => !node.hiddenFaces.has(face.id),
  );
  const looseEdges = node.mesh.looseEdges.filter(
    ([a, b]) => !node.hiddenEdges.has(edgeKey(a, b)),
  );
  const usedVertices = new Set<number>();
  for (const face of visibleFaces) {
    for (const loop of face.loops) for (const id of loop) usedVertices.add(id);
  }
  for (const [a, b] of looseEdges) {
    usedVertices.add(a);
    usedVertices.add(b);
  }
  const model = new Model();
  for (const id of usedVertices) {
    const vertex = node.mesh.vertices.get(id);
    if (vertex) model.vertices.set(id, { ...vertex });
  }
  model.faces = new Map(visibleFaces.map((face) => [face.id, face]));
  model.looseEdges = looseEdges.map(([a, b]) => [a, b]);
  model.nextVertexId = node.mesh.nextVertexId;
  model.nextFaceId = node.mesh.nextFaceId;
  return { model, hiddenEdgeKeys: new Set(node.hiddenEdges) };
}

/** Remove hidden edges from an index so they are neither drawn nor picked. */
export function filterHiddenEdgesFromIndex(
  index: ModelIndex,
  hiddenEdgeKeys: Iterable<string>,
): void {
  for (const key of hiddenEdgeKeys) {
    const rec = index.edges.get(key);
    if (!rec) continue;
    index.edges.delete(key);
    const at = index.edgeList.indexOf(rec);
    if (at >= 0) index.edgeList.splice(at, 1);
  }
}

/** Add face ids and edge keys to a node's hidden sets. */
export function hideNodeGeometry(
  node: SceneNode,
  faces: Iterable<number>,
  edges: readonly [number, number][],
): void {
  for (const id of faces) {
    if (node.mesh.faces.has(id)) node.hiddenFaces.add(id);
  }
  for (const [a, b] of edges) {
    if (a === b) continue;
    const key = edgeKey(a, b);
    const faceUses = [...node.mesh.faces.values()].some((face) =>
      face.loops.some((loop) =>
        loop.some((v, i) => {
          const w = loop[(i + 1) % loop.length];
          return (v === a && w === b) || (v === b && w === a);
        }),
      ),
    );
    if (faceUses || node.mesh.looseEdgeExists(a, b)) node.hiddenEdges.add(key);
  }
}

/** Count hidden groups, faces, and edges in the whole scene. */
export function hiddenSceneItemCount(scene: Scene): number {
  let count = 0;
  const visit = (node: SceneNode): void => {
    if (node !== scene.root && !node.visible) count++;
    count += node.hiddenFaces.size + node.hiddenEdges.size;
    for (const child of node.children) visit(child);
  };
  visit(scene.root);
  return count;
}

/** Show every hidden group and all hidden faces and edges in the scene. */
export function unhideAllScene(scene: Scene): void {
  const visit = (node: SceneNode): void => {
    node.visible = true;
    node.hiddenFaces.clear();
    node.hiddenEdges.clear();
    for (const child of node.children) visit(child);
  };
  visit(scene.root);
}
