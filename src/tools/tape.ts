import { Vector3 } from 'three';
import type { App } from '../app';
import { projectToScreen } from '../core/infer';
import { formatLength } from '../core/units';
import type { Tool } from './types';

export class TapeMeasureTool implements Tool {
  readonly id = 'tape';
  readonly name = 'Tape Measure';
  readonly measurementLabel = null;
  readonly hint =
    'Click a start point, then an end point to measure the distance. Click again to start a new measurement. Esc clears the measurement.';

  private start: Vector3 | null = null;
  private end: Vector3 | null = null;

  activate(): void {
    this.clear();
  }

  deactivate(app: App): void {
    this.clear();
    app.view.setPreviewLines(null);
    app.hideTip();
    app.hideSnap();
  }

  private clear(): void {
    this.start = null;
    this.end = null;
  }

  private showResult(app: App): void {
    if (!this.start || !this.end) return;
    app.view.setPreviewLines([this.start.x, this.start.y, this.start.z, this.end.x, this.end.y, this.end.z]);
    const mid = this.start.clone().add(this.end).multiplyScalar(0.5);
    const screen = projectToScreen(mid, app.localCamera, app.vp);
    app.showTipAt(
      formatLength(this.start.distanceTo(this.end), 2, app.unitSystem),
      screen.x,
      screen.y,
    );
  }

  onMove(app: App): void {
    if (this.start && this.end) return;
    const snap = app.snap();
    app.showSnap(snap);
    if (!this.start) {
      app.view.setPreviewLines(null);
      app.hideTip();
      return;
    }
    if (!snap) {
      app.view.setPreviewLines(null);
      app.hideTip();
      return;
    }
    app.view.setPreviewLines([this.start.x, this.start.y, this.start.z, snap.point.x, snap.point.y, snap.point.z]);
    app.showTip(formatLength(this.start.distanceTo(snap.point), 2, app.unitSystem));
  }

  onPointerDown(app: App): void {
    const snap = app.snap();
    if (!snap) return;
    if (this.start && this.end) {
      this.start = snap.point.clone();
      this.end = null;
      app.view.setPreviewLines(null);
      app.hideTip();
      app.showSnap(snap);
      return;
    }
    if (!this.start) {
      this.start = snap.point.clone();
      this.end = null;
      app.showSnap(snap);
      return;
    }
    if (snap.point.distanceTo(this.start) < 1e-4) return;
    this.end = snap.point.clone();
    this.showResult(app);
    app.showSnap(snap);
  }

  onCancel(app: App): void {
    this.clear();
    app.view.setPreviewLines(null);
    app.hideTip();
    app.hideSnap();
  }

  onBlur(app: App): void {
    app.hideSnap();
    if (!(this.start && this.end)) app.hideTip();
  }
}
