import { Vector3 } from 'three';
import type { App } from '../app';
import { cloneArrayModifier, type ArrayModifier } from '../core/scene';
import type { Tool } from './types';

interface ArrayDrag {
  groupId: number;
  start: Vector3;
  end: Vector3 | null;
  count: number;
  original: ArrayModifier | undefined;
}

function parseArrayCount(text: string): number | null {
  const trimmed = text.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  return Number.isInteger(value) && value >= 2 ? value : null;
}

/** Drag an object to a destination, then scroll or type to fill copies in between. */
export class ArrayTool implements Tool {
  readonly id = 'array';
  readonly name = 'Array';
  readonly measurementLabel = 'Count';
  readonly placeholder = '2 or more';
  readonly hint =
    'Select a group or component first. Click a start point, move the mouse to the end point, scroll the mouse wheel to add or remove copies, then click again. Type a count and press Enter. Esc cancels.';

  private drag: ArrayDrag | null = null;

  activate(): void {
    this.drag = null;
  }

  deactivate(app: App): void {
    this.cancel(app);
  }

  currentCount(app: App): number {
    if (this.drag) return this.drag.count;
    const modifier = app.selectedGroup?.array_modifier;
    return modifier?.count ?? 2;
  }

  onMove(app: App): void {
    const snap = app.snap();
    app.showSnap(snap);
    const drag = this.drag;
    if (!drag) return;
    if (!app.scene.findGroup(drag.groupId)) {
      this.cancel(app);
      return;
    }
    if (snap) drag.end = snap.point.clone();
    this.updatePreview(app, drag);
  }

  private updatePreview(app: App, drag: ArrayDrag): void {
    const group = app.scene.findGroup(drag.groupId);
    if (!group) return;
    const offset = drag.end ? drag.end.clone().sub(drag.start) : null;
    if (!offset || offset.lengthSq() < 1e-12) {
      if (group.array_modifier) delete group.array_modifier;
    } else {
      group.array_modifier = {
        enabled: true,
        count: drag.count,
        end_offset: offset,
      };
    }
    app.rebuild();
    app.showTip(`${drag.count} copies`);
  }

  onPointerDown(app: App): void {
    const drag = this.drag;
    if (!drag) {
      const group = app.selectedGroup;
      if (!group || !group.parent) {
        app.flash('Select a group or component first.');
        return;
      }
      if (group.isLocked) {
        app.flash('This group is locked. Unlock it in the Groups panel.');
        return;
      }
      const snap = app.snap();
      if (!snap) {
        app.flash('Click a start point in the view.');
        return;
      }
      const original = cloneArrayModifier(group.array_modifier);
      this.drag = {
        groupId: group.id,
        start: snap.point.clone(),
        end: null,
        count: 2,
        original,
      };
      app.setCameraZoomLock(true);
      app.hideSnap();
      app.showTip('2 copies');
      return;
    }
    if (!app.scene.findGroup(drag.groupId)) {
      this.cancel(app);
      return;
    }
    const snap = app.snap();
    if (snap) drag.end = snap.point.clone();
    if (!drag.end) return;
    const offset = drag.end.clone().sub(drag.start);
    if (offset.lengthSq() < 1e-12) {
      app.flash('Drag to a destination point first.');
      return;
    }
    const modifier: ArrayModifier = {
      enabled: true,
      count: drag.count,
      end_offset: offset,
    };
    const groupId = drag.groupId;
    const group = app.scene.findGroup(groupId);
    if (group) {
      if (drag.original) group.array_modifier = cloneArrayModifier(drag.original);
      else delete group.array_modifier;
    }
    this.drag = null;
    app.setCameraZoomLock(false);
    app.hideSnap();
    app.hideTip();
    const changed = app.setArrayModifier(groupId, modifier);
    if (changed) {
      app.flash(`Array set to ${modifier.count} copies.`);
    } else {
      app.rebuild();
      app.flash('Array did not change.');
    }
  }

  onWheel(app: App, e: WheelEvent): boolean {
    const drag = this.drag;
    if (!drag) return false;
    const direction = e.deltaY < 0 ? 1 : e.deltaY > 0 ? -1 : 0;
    const next = Math.max(2, drag.count + direction);
    if (next !== drag.count) {
      drag.count = next;
      this.updatePreview(app, drag);
    }
    return true;
  }

  setCount(app: App, count: number): boolean {
    if (!Number.isFinite(count)) return false;
    const next = Math.max(2, Math.round(count));
    if (this.drag) {
      if (next === this.drag.count) return true;
      this.drag.count = next;
      this.updatePreview(app, this.drag);
      return true;
    }
    const group = app.selectedGroup;
    if (!group?.array_modifier?.enabled) return false;
    return app.setArrayModifier(group.id, {
      ...cloneArrayModifier(group.array_modifier)!,
      count: next,
    });
  }

  onInput(app: App, text: string): void {
    if (!this.drag || !text.trim()) return;
    const count = parseArrayCount(text);
    if (count !== null) this.setCount(app, count);
  }

  onSubmit(app: App, text: string): boolean {
    const count = parseArrayCount(text);
    if (count === null) {
      app.flash('Enter a whole number of 2 or more.');
      return false;
    }
    if (!this.drag) {
      if (!this.setCount(app, count)) {
        app.flash('Click a start point first.');
      }
      return false;
    }
    this.setCount(app, count);
    return false;
  }

  onCancel(app: App): void {
    this.cancel(app);
  }

  onBlur(app: App): void {
    this.cancel(app);
  }

  private cancel(app: App): void {
    const drag = this.drag;
    this.drag = null;
    if (drag) {
      const group = app.scene.findGroup(drag.groupId);
      if (group) {
        if (drag.original) group.array_modifier = cloneArrayModifier(drag.original);
        else delete group.array_modifier;
      }
    }
    app.setCameraZoomLock(false);
    app.hideSnap();
    app.hideTip();
    if (drag) app.rebuild();
  }
}
