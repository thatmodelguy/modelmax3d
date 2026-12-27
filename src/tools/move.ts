import { Matrix4, Vector3 } from 'three';
import type { App } from '../app';
import {
  copySelectionTranslated,
  translateSelection,
  type CopiedSelection,
} from '../core/transform';
import { formatLength, parseLength } from '../core/units';
import { CopyModifier } from './copy-modifier';
import { TransformTool } from './transform-common';

export class MoveTool extends TransformTool {
  readonly id = 'move';
  readonly name = 'Move';
  readonly measurementLabel = 'Distance';
  readonly placeholder = '12" or 2\'';
  readonly metricPlaceholder = '30 cm or 1 m';
  readonly hint =
    'Select faces, edges or a group first. Click a start point, move the mouse, then click again to move. Hold or tap Ctrl (or Alt) to move a copy instead. Or type a distance and press Enter. Esc cancels.';

  private base: Vector3 | null = null;
  private readonly copy = new CopyModifier();

  protected resetState(): void {
    this.base = null;
    this.copy.reset();
  }

  protected reset(app: App): void {
    const hadCopy = this.copy.active;
    super.reset(app);
    if (hadCopy) app.hideModifierBadge();
  }

  private targetPoint(app: App): Vector3 | null {
    const snap = app.snap();
    app.showSnap(snap);
    return snap ? snap.point.clone() : null;
  }

  onMove(app: App): void {
    if (!this.base) {
      this.targetPoint(app);
      return;
    }
    const target = this.targetPoint(app);
    this.showPreview(app, target ? target.sub(this.base) : new Vector3());
  }

  private showPreview(app: App, offset: Vector3): void {
    if (offset.length() < 1e-4) {
      this.preview.clear(app);
      return;
    }
    const copy = this.copy.active;
    const lengthText = formatLength(offset.length(), 2, app.unitSystem);
    const text = copy ? `${lengthText} \u00b7 copy` : lengthText;
    if (app.selectedGroupId !== null) {
      const key = `g${app.selectedGroupId}|${offset.x.toFixed(4)}|${offset.y.toFixed(4)}|${offset.z.toFixed(4)}`;
      this.showGroupPreview(
        app,
        key,
        text,
        new Matrix4().makeTranslation(offset.x, offset.y, offset.z),
      );
      return;
    }
    // Copy and move have different ghost geometry at the same offset, so key both.
    const key = `${copy ? 'c' : 'm'}|${offset.x.toFixed(4)}|${offset.y.toFixed(4)}|${offset.z.toFixed(4)}`;
    this.preview.showTransform(
      app,
      key,
      text,
      (m) =>
        copy
          ? copySelectionTranslated(m, app.selection, offset) !== null
          : translateSelection(m, app.selection, offset),
      { copy },
    );
  }

  onPointerDown(app: App, e?: PointerEvent): void {
    this.copy.press(app, e, () => this.refreshCopyPreview(app));
    if (!this.requireSelection(app)) return;
    if (!this.base) {
      const snap = app.snap();
      if (!snap) return;
      this.base = snap.point.clone();
      this.preview.reset(app);
      app.hideSnap();
      return;
    }
    const target = this.targetPoint(app);
    if (!target) return;
    const offset = target.sub(this.base);
    if (offset.length() < 1e-4) return;
    this.commitMove(app, offset);
  }

  private commitMove(app: App, offset: Vector3): void {
    const copy = this.copy.active;
    const groupId = app.selectedGroupId;
    if (groupId !== null) {
      const changed = copy
        ? app.copyGroupAtOffset(groupId, offset)
        : app.moveGroup(groupId, offset);
      this.reset(app);
      if (!changed) app.flash(copy ? 'Could not copy the group.' : 'Could not move the group.');
      return;
    }
    const selection = app.selection;
    let copied: CopiedSelection | null = null;
    const changed = app.commit(copy ? 'Copy Move' : 'Move', (m) => {
      if (copy) copied = copySelectionTranslated(m, selection, offset);
      else translateSelection(m, selection, offset);
    });
    this.reset(app);
    if (changed) {
      const nextSelection = copy && copied ? copied : selection;
      // Keep the moved or copied faces and edges selected so they can be moved again.
      app.setSelection({
        faces: [...nextSelection.faces],
        edges: [...nextSelection.edges],
      });
    } else {
      app.flash(copy ? 'Could not copy the selection.' : 'Could not move the selection.');
    }
  }

  onSubmit(app: App, text: string): boolean {
    const len = parseLength(text, app.unitSystem);
    if (len === null) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a distance like 30 cm or -15 cm.'
          : 'Enter a distance like 12" or -6".',
      );
      return false;
    }
    if (!this.requireSelection(app)) return false;
    if (!this.base) {
      app.flash('Click a start point first.');
      return false;
    }
    const target = this.targetPoint(app);
    if (!target) return false;
    const dir = target.sub(this.base);
    if (dir.length() < 1e-6) {
      app.flash('Move the mouse in the direction you want first.');
      return false;
    }
    if (Math.abs(len) < 1e-6) return false;
    dir.normalize().multiplyScalar(len);
    this.commitMove(app, dir);
    return false;
  }

  private refreshCopyPreview(app: App): void {
    if (this.base) this.onMove(app);
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    return this.copy.onKeyDown(app, e, () => this.refreshCopyPreview(app));
  }

  onKeyUp(app: App, e: KeyboardEvent): void {
    this.copy.onKeyUp(app, e, () => this.refreshCopyPreview(app));
  }

  onModifierChord(app: App): void {
    this.copy.onChord(app, () => this.refreshCopyPreview(app));
  }
}
