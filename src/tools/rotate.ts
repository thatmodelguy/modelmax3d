import { Matrix4, Vector3 } from 'three';
import type { App } from '../app';
import { raycastFaces } from '../core/indexing';
import { aroundMatrix, axisVector, parseAngleDegrees, rotateSelection } from '../core/transform';
import { pointOnAnchor, type PlaneAnchor } from './plane';
import { TransformTool } from './transform-common';

interface RotateState {
  pivot: Vector3;
  axis: Vector3;
  anchor: PlaneAnchor;
  /** Start-of-rotation direction from the pivot, set by the second click. */
  reference: Vector3 | null;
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

/** Rotation plane through the pivot, with the rotation axis as its normal. */
function rotationAnchor(pivot: Vector3, axis: Vector3): PlaneAnchor {
  const n = axis.clone().normalize();
  const u = fallbackReference(n);
  const v = new Vector3().crossVectors(n, u).normalize();
  return { point: pivot.clone(), u, v, n, faceId: null };
}

function cameraPosition(app: App): Vector3 {
  return new Vector3().setFromMatrixPosition(app.localCamera.matrixWorld);
}

/** Axis normal to the face under the cursor, flipped to point toward the viewer. */
function hoveredFaceAxis(app: App, pivot: Vector3): Vector3 | null {
  const hit = raycastFaces(app.snapIndex, app.ray);
  const fi = hit ? app.snapIndex.faces.get(hit.faceId) : undefined;
  if (!fi) return null;
  const axis = fi.normal.clone().normalize();
  const toCamera = cameraPosition(app).sub(pivot);
  if (toCamera.lengthSq() > 1e-12 && axis.dot(toCamera) < 0) axis.negate();
  return axis;
}

/** Rotation axis for the clicked pivot: chosen axis, hovered face normal, or the view direction. */
function rotationAxis(app: App, pivot: Vector3): Vector3 {
  if (app.rotateAxis !== 'auto') return axisVector(app.rotateAxis);
  const face = hoveredFaceAxis(app, pivot);
  if (face) return face;
  const toCamera = cameraPosition(app).sub(pivot);
  if (toCamera.lengthSq() > 1e-12) return toCamera.normalize();
  return new Vector3(0, 0, 1);
}

export class RotateTool extends TransformTool {
  readonly id = 'rotate';
  readonly name = 'Rotate';
  readonly measurementLabel = 'Angle';
  readonly placeholder = '45 or -30';
  readonly hint =
    'Select faces, edges or a group first. Click a point for the pivot, then click a second point for the start of the rotation. Move the cursor and click to finish. Hover a face to rotate in its plane, or leave Axis on Auto to rotate in the view plane. Or type an angle and press Enter. Esc cancels.';

  private state: RotateState | null = null;

  protected resetState(): void {
    this.state = null;
  }

  protected reset(app: App): void {
    super.reset(app);
    app.setToolPivot(null);
  }

  private updateAngle(app: App, state: RotateState): void {
    const ref = state.reference;
    if (!ref) return;
    const hit = pointOnAnchor(app, state.anchor);
    if (!hit) return;
    app.showSnap(hit.snap);
    const current = hit.point.clone().sub(state.pivot);
    if (current.lengthSq() < 1e-12) return;
    const cross = new Vector3().crossVectors(ref, current);
    state.angle = Math.atan2(state.axis.dot(cross), ref.dot(current));
  }

  onMove(app: App): void {
    const state = this.state;
    if (!state) {
      app.showSnap(app.snap());
      return;
    }
    if (!state.reference) {
      const hit = pointOnAnchor(app, state.anchor);
      if (hit) app.showSnap(hit.snap);
      return;
    }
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
    this.preview.showTransform(app, key, formatDegrees(state.angle), (m) =>
      rotateSelection(m, app.selection, state.pivot, state.axis, state.angle),
    );
  }

  onPointerDown(app: App): void {
    if (!this.requireSelection(app)) return;
    const state = this.state;
    if (!state) {
      const snap = app.snap();
      if (!snap) {
        app.flash('Click a point in the view to set the pivot.');
        return;
      }
      const pivot = snap.point.clone();
      const axis = rotationAxis(app, pivot);
      this.state = {
        pivot,
        axis,
        anchor: rotationAnchor(pivot, axis),
        reference: null,
        angle: 0,
      };
      this.preview.reset(app);
      app.setToolPivot(pivot);
      app.showSnap(snap);
      return;
    }
    if (!state.reference) {
      const hit = pointOnAnchor(app, state.anchor);
      if (!hit) return;
      app.showSnap(hit.snap);
      const reference = hit.point.clone().sub(state.pivot);
      if (reference.lengthSq() < 1e-8) return;
      state.reference = reference;
      state.angle = 0;
      return;
    }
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
    const state = this.state;
    const pivot = state ? state.pivot : this.requirePivot(app);
    if (!pivot) return false;
    const axis = state ? state.axis : rotationAxis(app, pivot);
    this.commitRotate(app, pivot, axis, (deg * Math.PI) / 180);
    return false;
  }
}
