import { Vector3 } from 'three';
import type { App } from '../app';
import { closestLineToRay, ModelIndex, raycastFaces } from '../core/indexing';
import { Model } from '../core/model';
import { acceptsAlignmentSnap } from '../core/inference';
import {
  clampPushDistance,
  pushPull,
  pushPullSnap,
  snapPushPullDistance,
  type PushSnapResult,
} from '../core/pushpull';
import { formatLength, parseLength } from '../core/units';
import { CopyModifier } from './copy-modifier';
import type { Tool } from './types';

interface Drag {
  faceId: number;
  base: Vector3;
  normal: Vector3;
  startX: number;
  startY: number;
  startedAt: number;
  moved: boolean;
}

/** Pointer travel (pixels) after which a press counts as a drag. */
const DRAG_PIXELS = 4;
/** Two presses closer than this (milliseconds) on a face repeat the last distance. */
const DOUBLE_CLICK_MS = 450;
/** Models with at least this many faces build the preview ghost once per frame at most. */
const DEFERRED_PREVIEW_FACES = 1500;

/** A small model with only the given faces and their vertices. */
function changedModel(model: Model, faceIds: ReadonlySet<number>): Model {
  const out = new Model();
  out.nextVertexId = model.nextVertexId;
  out.nextFaceId = model.nextFaceId;
  for (const id of faceIds) {
    const face = model.faces.get(id);
    if (!face) continue;
    out.faces.set(id, face);
    for (const loop of face.loops) {
      for (const v of loop) {
        if (out.vertices.has(v)) continue;
        const vertex = model.vertices.get(v);
        if (vertex) out.vertices.set(v, vertex);
      }
    }
  }
  return out;
}

export class PushPullTool implements Tool {
  readonly id = 'pushpull';
  readonly name = 'Push/Pull';
  readonly measurementLabel = 'Distance';
  readonly placeholder = '12" or -6"';
  readonly metricPlaceholder = '30 cm or -15 cm';
  readonly hint =
    'Click a face, move the mouse to push or pull it, then click again (or drag the face). Hover over other geometry to snap to its height or plane. Double-click a face to repeat the last distance. Hold or tap Ctrl (or Alt) to keep the original face when pulling out; tap again to turn it off. Esc cancels.';

  private hoverFaceId: number | null = null;
  private drag: Drag | null = null;
  private readonly copy = new CopyModifier();
  private lastDistance: number | null = null;
  /** Key of the preview shape on screen, so the ghost is only rebuilt when it changes. */
  private previewKey = '';
  /** Pending animation frame for a deferred preview ghost. */
  private pendingFrame: number | null = null;

  activate(): void {
    this.cancelPendingPreview();
    this.hoverFaceId = null;
    this.drag = null;
    this.copy.reset();
    this.previewKey = '';
  }

  isDragging(): boolean {
    return this.drag !== null;
  }

  deactivate(app: App): void {
    this.reset(app);
    this.copy.reset();
    this.copy.refresh(app);
  }

  private reset(app: App): void {
    this.cancelPendingPreview();
    this.drag = null;
    this.hoverFaceId = null;
    this.previewKey = '';
    app.view.setGhost(null);
    app.view.setHoverFace(app.index, null);
    app.hideSnap();
    app.hideTip();
  }

  /** Project the mouse ray onto the face normal, then snap to the grid or other geometry. */
  private resolvePull(app: App, drag: Drag): { distance: number; snap: PushSnapResult | null } {
    const raw = closestLineToRay(drag.base, drag.normal, app.ray);
    if (app.gridSnap) {
      return { distance: snapPushPullDistance(raw, app.gridStep), snap: null };
    }
    const aligned = app.inferAlignmentSnap?.(null, drag.normal) ?? null;
    const alignedDistance = aligned ? aligned.point.clone().sub(drag.base).dot(drag.normal) : 0;
    const alignedPull =
      aligned && Math.abs(alignedDistance) > 1e-6 && alignedDistance * raw > 0
        ? { distance: alignedDistance, snap: aligned }
        : null;
    const snap = pushPullSnap(
      app.model,
      app.index,
      app.localCamera,
      app.vp,
      app.ray,
      app.mouse.x,
      app.mouse.y,
      drag.faceId,
      drag.base,
      drag.normal,
      raw,
    );
    if (acceptsAlignmentSnap(alignedPull?.snap ?? null, snap?.snap.kind ?? null, app.gridSnap)) {
      const distance = alignedPull!.distance;
      return { distance, snap: { distance, snap: alignedPull!.snap } };
    }
    return { distance: snap ? snap.distance : raw, snap };
  }

  private showSnap(app: App, snap: PushSnapResult | null): void {
    if (snap) {
      app.showSnap(snap.snap);
      app.view.setHoverFace(app.index, snap.snap.faceId);
    } else {
      app.hideSnap();
      app.view.setHoverFace(app.index, null);
    }
  }

  onMove(app: App): void {
    if (!this.drag) {
      const hit = raycastFaces(app.index, app.ray);
      const id = hit ? hit.faceId : null;
      if (id !== this.hoverFaceId) {
        this.hoverFaceId = id;
        app.view.setHoverFace(app.index, id);
      }
      return;
    }
    if (!this.drag.moved) {
      const dx = app.mouse.x - this.drag.startX;
      const dy = app.mouse.y - this.drag.startY;
      if (Math.hypot(dx, dy) > DRAG_PIXELS) this.drag.moved = true;
    }
    if (app.model.faces.size >= DEFERRED_PREVIEW_FACES) {
      // Big model: resolve the snap and rebuild the preview once per frame only.
      this.schedulePreview(app);
      return;
    }
    const pull = this.resolvePull(app, this.drag);
    this.showSnap(app, pull.snap);
    this.showPreview(app, pull.distance, pull.snap !== null);
  }

  private cancelPendingPreview(): void {
    if (this.pendingFrame !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.pendingFrame);
    }
    this.pendingFrame = null;
  }

  /** Index of the unmodified model, or undefined when hidden faces make it incomplete. */
  private previewIndex(app: App): ModelIndex | undefined {
    const group = app.scene?.activeGroup;
    if (!group) return app.index;
    return group.hiddenFaces.size === 0 && group.hiddenEdges.size === 0 ? app.index : undefined;
  }

  private previewFor(app: App, rawH: number, snapped: boolean): { eff: number; copy: boolean; key: string; text: string } {
    const eff = clampPushDistance(app.model, this.drag!.faceId, rawH, this.previewIndex(app));
    const copy = this.copyActive && eff > 0;
    const key = `${eff.toFixed(4)}|${copy ? 1 : 0}`;
    const lengthText = formatLength(eff, 2, app.unitSystem);
    const baseText = copy ? `${lengthText} · copy` : lengthText;
    const text = snapped ? `${baseText} · snap` : baseText;
    return { eff, copy, key, text };
  }

  private showPreview(app: App, rawH: number, snapped: boolean): void {
    if (!this.drag) return;
    const preview = this.previewFor(app, rawH, snapped);
    if (Math.abs(preview.eff) < 1e-6) {
      this.cancelPendingPreview();
      if (this.previewKey !== 'zero') {
        this.previewKey = 'zero';
        app.view.setGhost(null);
        app.hideTip();
      }
      return;
    }
    app.showTip(preview.text);
    if (preview.key === this.previewKey) {
      // Same shape: only move the tip with the cursor.
      this.cancelPendingPreview();
      return;
    }
    if (app.model.faces.size >= DEFERRED_PREVIEW_FACES) {
      // Big model: paint the ghost once per frame with the latest mouse position,
      // so quick drags do not queue up one full rebuild for every mouse move.
      this.schedulePreview(app);
      return;
    }
    this.buildGhost(app, preview.eff, preview.copy, preview.key);
  }

  private schedulePreview(app: App): void {
    if (this.pendingFrame !== null) return;
    if (typeof requestAnimationFrame !== 'function') {
      this.refreshDeferredPreview(app);
      return;
    }
    this.pendingFrame = requestAnimationFrame(() => {
      this.pendingFrame = null;
      this.refreshDeferredPreview(app);
    });
  }

  private refreshDeferredPreview(app: App): void {
    const drag = this.drag;
    if (!drag) return;
    const pull = this.resolvePull(app, drag);
    this.showSnap(app, pull.snap);
    const preview = this.previewFor(app, pull.distance, pull.snap !== null);
    if (Math.abs(preview.eff) < 1e-6) {
      this.previewKey = 'zero';
      app.view.setGhost(null);
      app.hideTip();
      return;
    }
    app.showTip(preview.text);
    if (preview.key === this.previewKey) return;
    this.buildGhost(app, preview.eff, preview.copy, preview.key);
  }

  private buildGhost(app: App, eff: number, copy: boolean, key: string): void {
    const drag = this.drag;
    if (!drag) return;
    const big = app.model.faces.size >= DEFERRED_PREVIEW_FACES;
    const changed = big ? new Set<number>() : undefined;
    const clone = big ? app.model.cloneShared() : app.model.clone();
    if (
      !pushPull(clone, drag.faceId, eff, {
        copy,
        changed,
        index: big ? this.previewIndex(app) : undefined,
        prune: !big,
      })
    ) {
      this.previewKey = 'failed';
      app.view.setGhost(null);
      app.hideTip();
      this.showSnap(app, null);
      return;
    }
    this.previewKey = key;
    // On a big model the solid model already shows the untouched faces.
    // Ghost only the changed faces, so the preview stays small and fast.
    app.view.setGhost(new ModelIndex(changed ? changedModel(clone, changed) : clone));
  }

  onPointerDown(app: App, e: PointerEvent): void {
    this.copy.press(app, e, () => this.refreshCopyMode(app));
    if (!this.drag) {
      const hit = raycastFaces(app.index, app.ray);
      if (!hit) return;
      const fi = app.index.faces.get(hit.faceId);
      if (!fi) return;
      this.drag = {
        faceId: hit.faceId,
        base: hit.point.clone(),
        normal: fi.normal.clone(),
        startX: app.mouse.x,
        startY: app.mouse.y,
        startedAt: performance.now(),
        moved: false,
      };
      this.hoverFaceId = hit.faceId;
      app.view.setHoverFace(app.index, null);
      return;
    }
    // A quick second press close to the first one is a double-click: repeat the last
    // distance on the face under the cursor (hand jitter of a few pixels is ignored).
    const jitter = Math.hypot(app.mouse.x - this.drag.startX, app.mouse.y - this.drag.startY);
    if (
      !this.drag.moved &&
      jitter <= DRAG_PIXELS &&
      this.lastDistance !== null &&
      performance.now() - this.drag.startedAt < DOUBLE_CLICK_MS
    ) {
      const hit = raycastFaces(app.index, app.ray);
      const target = hit ? hit.faceId : this.drag.faceId;
      this.commitPull(app, target, this.lastDistance, this.copyActive);
      return;
    }
    const pull = this.resolvePull(app, this.drag);
    if (Math.abs(pull.distance) < 1e-6) return;
    this.commitPull(app, this.drag.faceId, pull.distance, this.copyActive);
  }

  onPointerUp(app: App): void {
    this.copy.markUsed();
    // A drag finishes when the button is released. A plain click stays in click-move-click mode.
    if (!this.drag || !this.drag.moved) return;
    const pull = this.resolvePull(app, this.drag);
    if (Math.abs(pull.distance) < 1e-6) {
      this.reset(app);
      this.onMove(app);
      return;
    }
    this.commitPull(app, this.drag.faceId, pull.distance, this.copyActive);
  }

  private commitPull(app: App, faceId: number, rawH: number, copyMode: boolean): void {
    this.copy.markUsed();
    const index = this.previewIndex(app);
    const eff = clampPushDistance(app.model, faceId, rawH, index);
    if (Math.abs(eff) < 1e-6) return;
    const ok = app.commit('Push/Pull', (m) => {
      pushPull(m, faceId, eff, { copy: copyMode, index });
    });
    if (ok) this.lastDistance = eff;
    this.reset(app);
    this.onMove(app);
  }

  onSubmit(app: App, text: string): boolean {
    if (!this.drag) return false;
    const len = parseLength(text, app.unitSystem);
    if (len === null) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a distance like 30 cm or -15 cm.'
          : 'Enter a distance like 12" or -6".',
      );
      return false;
    }
    if (Math.abs(len) < 1e-6) return false;
    this.commitPull(app, this.drag.faceId, len, this.copyActive);
    return false;
  }

  private get copyActive(): boolean {
    return this.copy.active;
  }

  private refreshCopyMode(app: App): void {
    this.copy.refresh(app, () => {
      if (!this.drag) return;
      const pull = this.resolvePull(app, this.drag);
      this.showSnap(app, pull.snap);
      this.showPreview(app, pull.distance, pull.snap !== null);
    });
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    return this.copy.onKeyDown(app, e, () => this.refreshCopyMode(app));
  }

  onKeyUp(app: App, e: KeyboardEvent): void {
    this.copy.onKeyUp(app, e, () => this.refreshCopyMode(app));
  }

  onModifierChord(app: App): void {
    this.copy.onChord(app, () => this.refreshCopyMode(app));
  }

  onBlur(app: App): void {
    // The window lost focus, so modifier keys may have been released unseen.
    if (this.copy.held) {
      this.copy.clearHeld();
      this.refreshCopyMode(app);
    }
  }

  onCancel(app: App): void {
    if (this.drag) {
      this.reset(app);
      this.onMove(app);
      return;
    }
    // Clear the cached hover so the next move shows the highlight again after
    // an undo or another rebuild cleared the view hover.
    if (this.hoverFaceId !== null) {
      this.hoverFaceId = null;
      app.view.setHoverFace(app.index, null);
    }
  }
}
