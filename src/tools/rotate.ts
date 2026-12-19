import { Matrix4, Vector3 } from 'three';
import type { App } from '../app';
import { rayPlane } from '../core/indexing';
import { aroundMatrix, axisVector, parseAngleDegrees, rotateSelection } from '../core/transform';
import { TransformTool, trackDrag, type DragState } from './transform-common';

interface RotateState extends DragState {
  pivot: Vector3;
  axis: Vector3;
  reference: Vector3;
  angle: number;
}

function formatDegrees(rad: number): string {
  const deg = (rad * 180) / Math.PI;
  return `${Number(deg.toFixed(1))}\u00b0`;
}

function fallbackReference(axis: Vector3): Vector3 {
  const preferred = Math.abs(axis.z) > 0.9 ? new Vector3(1, 0, 0) : new Vector3(0, 0, 1);
  preferred.addScaledVector(axis, -preferred.dot(axis));
  return preferred.lengthSq() > 1e-12 ? preferred.normalize() : new Vector3(1, 0, 0);
}

export class RotateTool extends TransformTool {
  readonly id = 'rotate';
  readonly name = 'Rotate';
  readonly measurementLabel = 'Angle';
  readonly placeholder = '45 or -30';
  readonly hint =
    'Select faces, edges or a group first. Choose an axis and pivot, then drag or click twice around the pivot to set the angle. Or type an angle and press Enter. Esc cancels.';

  private state: RotateState | null = null;

  protected resetState(): void {
    this.state = null;
  }

  /** Cursor point on the plane through pivot with the given normal. */
  private planePoint(app: App, pivot: Vector3, axis: Vector3): Vector3 | null {
    const hit = rayPlane(app.ray, pivot, axis);
    return hit ? hit.point : null;
  }

  private updateAngle(app: App, state: RotateState): void {
    const point = this.planePoint(app, state.pivot, state.axis);
    if (!point) return;
    const current = point.sub(state.pivot);
    if (current.lengthSq() < 1e-12) return;
    const ref = state.reference;
    const cross = new Vector3().crossVectors(ref, current);
    state.angle = Math.atan2(state.axis.dot(cross), ref.dot(current));
  }

  onMove(app: App): void {
    const state = this.state;
    if (!state) return;
    trackDrag(app, state);
    this.updateAngle(app, state);
    this.showPreview(app, state);
  }

  private showPreview(app: App, state: RotateState): void {
    if (Math.abs(state.angle) < 1e-5) {
      this.preview.clear(app);
      return;
    }
    if (app.selectedGroupId !== null) {
      const key = `g${app.selectedGroupId}|${state.angle.toFixed(5)}`;
      const rotation = new Matrix4().makeRotationAxis(state.axis.clone().normalize(), state.angle);
      this.showGroupPreview(
        app,
        key,
        formatDegrees(state.angle),
        aroundMatrix(state.pivot, rotation),
      );
      return;
    }
    const key = state.angle.toFixed(5);
    this.preview.show(app, key, formatDegrees(state.angle), (m) =>
      rotateSelection(m, app.selection, state.pivot, state.axis, state.angle),
    );
  }

  onPointerDown(app: App): void {
    if (!this.requireSelection(app)) return;
    if (!this.state) {
      const pivot = this.requirePivot(app);
      if (!pivot) return;
      const axis = axisVector(app.rotateAxis);
      const point = this.planePoint(app, pivot, axis);
      let reference: Vector3 | null = point ? point.sub(pivot) : null;
      if (!reference || reference.lengthSq() < 1e-8) reference = fallbackReference(axis);
      this.state = {
        startX: app.mouse.x,
        startY: app.mouse.y,
        moved: false,
        pivot,
        axis,
        reference,
        angle: 0,
      };
      this.preview.reset(app);
      return;
    }
    const state = this.state;
    this.updateAngle(app, state);
    if (Math.abs(state.angle) < 1e-5) {
      this.reset(app);
      return;
    }
    this.commitRotate(app, state.pivot, state.axis, state.angle);
  }

  onPointerUp(app: App): void {
    const state = this.state;
    if (!state || !state.moved) return;
    this.updateAngle(app, state);
    if (Math.abs(state.angle) < 1e-5) {
      this.reset(app);
      return;
    }
    this.commitRotate(app, state.pivot, state.axis, state.angle);
  }

  private commitRotate(app: App, pivot: Vector3, axis: Vector3, angleRad: number): void {
    const groupId = app.selectedGroupId;
    if (groupId !== null) {
      const changed = app.rotateGroup(groupId, pivot, axis, angleRad);
      this.reset(app);
      if (!changed) app.flash('Could not rotate the group.');
      return;
    }
    const selection = app.selection;
    const changed = app.commit('Rotate', (m) => {
      rotateSelection(m, selection, pivot, axis, angleRad);
    });
    this.reset(app);
    if (changed) {
      // Keep the rotated faces and edges selected so they can be rotated again.
      app.setSelection(selection);
    } else {
      app.flash('Could not rotate the selection.');
    }
  }

  onSubmit(app: App, text: string): boolean {
    const deg = parseAngleDegrees(text);
    if (deg === null) {
      app.flash('Enter an angle like 45 or -30.');
      return false;
    }
    if (!this.requireSelection(app)) return false;
    if (Math.abs(deg) < 1e-6) return false;
    const pivot = this.requirePivot(app);
    if (!pivot) return false;
    this.commitRotate(app, pivot, axisVector(app.rotateAxis), (deg * Math.PI) / 180);
    return false;
  }
}
