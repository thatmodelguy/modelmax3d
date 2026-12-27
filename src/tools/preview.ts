import type { App } from '../app';
import { ModelIndex } from '../core/indexing';
import { Model } from '../core/model';
import { selectionVertexIds } from '../core/transform';

/** Models with at least this many faces preview only their changed geometry. */
const DEFERRED_PREVIEW_FACES = 1500;

/** Original face ids that touch any of the given vertices. */
function touchedFaceIds(index: ModelIndex, vertexIds: readonly number[]): Set<number> {
  const ids = new Set<number>();
  for (const vertexId of vertexIds) {
    const slots = index.vertexFaceSlots[vertexId];
    if (!slots) continue;
    for (const slot of slots) {
      const face = index.faceList[slot]?.face;
      if (face) ids.add(face.id);
    }
  }
  return ids;
}

/**
 * Copy only the faces and vertices that a transform can change. Other faces and
 * vertices are shared read-only, so the real model stays untouched.
 */
function cloneForPreview(
  original: Model,
  touchedFaces: ReadonlySet<number>,
  movedVertices: readonly number[],
): Model {
  const clone = new Model();
  clone.nextVertexId = original.nextVertexId;
  clone.nextFaceId = original.nextFaceId;
  clone.vertices = new Map(original.vertices);
  for (const id of movedVertices) {
    const vertex = original.vertices.get(id);
    if (!vertex) continue;
    clone.vertices.set(id, { id: vertex.id, x: vertex.x, y: vertex.y, z: vertex.z });
  }
  clone.faces = new Map(original.faces);
  for (const id of touchedFaces) {
    const face = original.faces.get(id);
    if (face) clone.faces.set(id, { ...face });
  }
  clone.looseEdges = original.looseEdges.slice();
  return clone;
}

/** Small model holding only the preview faces and edges that changed. */
function partialPreviewIndex(
  clone: Model,
  original: Model,
  touchedFaces: ReadonlySet<number>,
  movedVertices: readonly number[],
  copy: boolean,
): ModelIndex | null {
  const faceIds = new Set<number>();
  if (!copy) {
    for (const id of touchedFaces) {
      if (clone.faces.has(id)) faceIds.add(id);
    }
  }
  for (let id = original.nextFaceId; id < clone.nextFaceId; id++) {
    if (clone.faces.has(id)) faceIds.add(id);
  }

  const moved = new Set(movedVertices);
  const looseEdges: [number, number][] = [];
  const usedVertices = new Set<number>();
  const preview = new Model();
  preview.nextVertexId = clone.nextVertexId;
  preview.nextFaceId = clone.nextFaceId;
  for (const id of faceIds) {
    const face = clone.faces.get(id);
    if (!face) continue;
    preview.faces.set(id, face);
    for (const loop of face.loops) for (const vertexId of loop) usedVertices.add(vertexId);
  }
  for (const [a, b] of clone.looseEdges) {
    const changed = copy
      ? !original.vertices.has(a) || !original.vertices.has(b)
      : moved.has(a) || moved.has(b);
    if (!changed) continue;
    looseEdges.push([a, b]);
    usedVertices.add(a);
    usedVertices.add(b);
  }
  preview.looseEdges = looseEdges;
  for (const id of usedVertices) {
    const vertex = clone.vertices.get(id);
    if (vertex) preview.vertices.set(id, vertex);
  }
  if (preview.faces.size === 0 && preview.looseEdges.length === 0) return null;
  return new ModelIndex(preview);
}

/** Shared ghost mesh preview and size tip for tools. */
export class GhostPreview {
  private key = '';
  private pendingFrame: number | null = null;
  private pendingShow: (() => void) | null = null;

  private cancelPending(): void {
    if (this.pendingFrame !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.pendingFrame);
    }
    this.pendingFrame = null;
    this.pendingShow = null;
  }

  private runPending(): void {
    const show = this.pendingShow;
    this.pendingShow = null;
    if (show) show();
  }

  private schedule(run: () => void): void {
    this.pendingShow = run;
    if (this.pendingFrame !== null) return;
    if (typeof requestAnimationFrame !== 'function') {
      this.runPending();
      return;
    }
    this.pendingFrame = requestAnimationFrame(() => {
      this.pendingFrame = null;
      this.runPending();
    });
  }

  resetKey(): void {
    this.cancelPending();
    this.key = '';
  }

  reset(app: App): void {
    this.cancelPending();
    this.key = '';
    app.view.setGhost(null);
    app.hideTip();
  }

  clear(app: App): void {
    this.cancelPending();
    if (this.key === 'zero') return;
    this.key = 'zero';
    app.view.setGhost(null);
    app.hideTip();
  }

  showIndex(app: App, key: string, text: string, index: ModelIndex | null): void {
    this.cancelPending();
    if (key === this.key) {
      if (index) app.showTip(text);
      return;
    }
    if (!index) {
      this.key = 'failed';
      app.view.setGhost(null);
      app.hideTip();
      return;
    }
    this.key = key;
    app.view.setGhost(index);
    app.showTip(text);
  }

  show(app: App, key: string, text: string, apply: (model: Model) => boolean): void {
    this.cancelPending();
    if (key === this.key) {
      app.showTip(text);
      return;
    }
    const clone = app.model.clone();
    if (!apply(clone)) {
      this.key = 'failed';
      app.view.setGhost(null);
      app.hideTip();
      return;
    }
    this.key = key;
    app.view.setGhost(new ModelIndex(clone));
    app.showTip(text);
  }

  /**
   * Preview a Move, Rotate or Scale edit. On large models, build only the changed
   * faces and draw the result once per frame so drags stay smooth.
   */
  showTransform(
    app: App,
    key: string,
    text: string,
    apply: (model: Model) => boolean,
    options: { copy?: boolean } = {},
  ): void {
    if (key === this.key) {
      this.cancelPending();
      app.showTip(text);
      return;
    }
    if (app.model.faces.size < DEFERRED_PREVIEW_FACES) {
      this.show(app, key, text, apply);
      return;
    }
    const copy = options.copy === true;
    this.schedule(() => this.showPartial(app, key, text, apply, copy));
  }

  private showPartial(
    app: App,
    key: string,
    text: string,
    apply: (model: Model) => boolean,
    copy: boolean,
  ): void {
    const original = app.model;
    const movedVertices = copy ? [] : selectionVertexIds(original, app.selection);
    const touchedFaces = copy ? new Set<number>() : touchedFaceIds(app.index, movedVertices);
    const clone = cloneForPreview(original, touchedFaces, movedVertices);
    if (!apply(clone)) {
      this.key = 'failed';
      app.view.setGhost(null);
      app.hideTip();
      return;
    }
    const index =
      partialPreviewIndex(clone, original, touchedFaces, movedVertices, copy) ?? new ModelIndex(clone);
    this.key = key;
    app.view.setGhost(index);
    app.showTip(text);
  }
}
