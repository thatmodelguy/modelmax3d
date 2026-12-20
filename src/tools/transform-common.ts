import { Matrix4, Vector3 } from 'three';
import type { App } from '../app';
import { ModelIndex } from '../core/indexing';
import { buildGroupPreview } from '../core/scene';
import { selectionVertexIds } from '../core/transform';
import { GhostPreview } from './preview';
import type { Tool } from './types';

/** Mouse travel in pixels before a press becomes a drag. */
const DRAG_THRESHOLD = 4;

export interface DragState {
  startX: number;
  startY: number;
  moved: boolean;
}

/** Mark a drag as moved once the cursor passes the threshold. */
export function trackDrag(app: App, drag: DragState): void {
  if (!drag.moved && Math.hypot(app.mouse.x - drag.startX, app.mouse.y - drag.startY) > DRAG_THRESHOLD) {
    drag.moved = true;
  }
}

/** Shared preview, selection checks, pivot resolution and reset logic. */
export abstract class TransformTool implements Tool {
  abstract readonly id: string;
  abstract readonly name: string;
  abstract readonly measurementLabel: string;
  abstract readonly placeholder: string;
  readonly metricPlaceholder?: string;
  abstract readonly hint: string;

  protected readonly preview = new GhostPreview();

  /** Clear tool-specific state (point, drag or selection state). */
  protected abstract resetState(): void;

  activate(): void {
    this.resetState();
    this.preview.resetKey();
  }

  deactivate(app: App): void {
    this.reset(app);
  }

  protected reset(app: App): void {
    this.resetState();
    this.preview.reset(app);
    app.hideSnap();
  }

  protected hasSelection(app: App): boolean {
    return app.selectedGroupId !== null || selectionVertexIds(app.model, app.selection).length > 0;
  }

  protected requireSelection(app: App): boolean {
    if (!this.hasSelection(app)) {
      app.flash('Select faces, edges or a group first.');
      return false;
    }
    const group = app.selectedGroup;
    if (group?.isLocked) {
      app.flash('This group is locked. Unlock it in the Groups panel.');
      return false;
    }
    return true;
  }

  /** Preview a selected child group with an extra active-local transform. */
  protected showGroupPreview(app: App, key: string, text: string, delta: Matrix4): void {
    const group = app.selectedGroup;
    if (!group) {
      this.preview.clear(app);
      return;
    }
    const model = buildGroupPreview(group, delta.clone().multiply(group.localTransform));
    const index =
      model.faces.size > 0 || model.looseEdges.length > 0 ? new ModelIndex(model) : null;
    this.preview.showIndex(app, key, text, index);
  }

  protected requirePivot(app: App): Vector3 | null {
    const pivot = app.resolveCurrentPivot();
    if (!pivot) app.flash('Pick a pivot point first, or choose another pivot.');
    return pivot;
  }

  abstract onMove(app: App): void;
  abstract onPointerDown(app: App, e: PointerEvent): void;

  onCancel(app: App): void {
    this.reset(app);
  }

  onBlur(app: App): void {
    this.reset(app);
  }
}
