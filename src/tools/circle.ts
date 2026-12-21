import { Vector3 } from 'three';
import type { App } from '../app';
import type { SnapResult } from '../core/infer';
import {
  addCircleFace,
  circlePoints,
  clampCircleSegments,
  drawCircleOnFace,
} from '../core/ops';
import { formatLength, parseLength } from '../core/units';
import { makePlaneAnchor, pointOnAnchor, type PlaneAnchor } from './plane';
import type { Tool } from './types';

type Stage = 'idle' | 'center';

export class CircleTool implements Tool {
  readonly id = 'circle';
  readonly name = 'Circle';
  readonly measurementLabel = 'Radius';
  readonly placeholder = "12\" or 1'";
  readonly metricPlaceholder = '30 cm or 1 m';
  readonly hint =
    'Click the center, then click a point on the circle. Or type a radius and press Enter.';

  private stage: Stage = 'idle';
  private anchor: PlaneAnchor | null = null;
  private hover: SnapResult | null = null;

  activate(): void {
    this.stage = 'idle';
    this.anchor = null;
    this.hover = null;
  }

  deactivate(app: App): void {
    this.reset(app);
  }

  private reset(app: App): void {
    this.stage = 'idle';
    this.anchor = null;
    app.view.setPreviewPolygon(null);
    app.hideTip();
  }

  private segments(app: App): number {
    return clampCircleSegments(app.circleSegments);
  }

  /** Radius and start angle from the cursor point on the circle plane. */
  private circleAt(
    app: App,
    anchor: PlaneAnchor,
  ): { radius: number; angle: number; snap: SnapResult | null } | null {
    const hit = pointOnAnchor(app, anchor);
    if (!hit) return null;
    const rel = hit.point.clone().sub(anchor.point);
    const radius = rel.length();
    if (radius < 1e-4) return null;
    return {
      radius,
      angle: Math.atan2(rel.dot(anchor.v), rel.dot(anchor.u)),
      snap: hit.snap,
    };
  }

  onMove(app: App): void {
    if (this.stage === 'idle') {
      this.hover = app.snap();
      app.showSnap(this.hover);
      app.view.setPreviewPolygon(null);
      app.hideTip();
      return;
    }
    const anchor = this.anchor;
    if (!anchor) return;
    const circle = this.circleAt(app, anchor);
    if (!circle) {
      app.hideSnap();
      app.view.setPreviewPolygon(null);
      app.hideTip();
      return;
    }
    app.showSnap(circle.snap);
    const points = circlePoints(
      anchor.point,
      anchor.u,
      anchor.v,
      circle.radius,
      this.segments(app),
      circle.angle,
    );
    app.view.setPreviewPolygon(points);
    app.showTip(formatLength(circle.radius, 2, app.unitSystem));
  }

  onPointerDown(app: App): void {
    if (this.stage === 'idle') {
      if (!this.hover) return;
      this.anchor = makePlaneAnchor(app, this.hover);
      this.stage = 'center';
      app.view.setPreviewPolygon(null);
      app.hideTip();
      return;
    }
    const anchor = this.anchor;
    if (!anchor) return;
    const circle = this.circleAt(app, anchor);
    if (!circle) return;
    this.commitCircle(app, anchor, circle.radius, circle.angle);
  }

  private commitCircle(app: App, anchor: PlaneAnchor, radius: number, angle: number): void {
    const viewDir = app.localCamera.getWorldDirection(new Vector3());
    const localFaceId = anchor.faceId !== null ? app.activeFaceIdForSnap(anchor.faceId) : null;
    const segments = this.segments(app);
    app.commit('Circle', (m) => {
      if (localFaceId !== null && m.faces.has(localFaceId)) {
        drawCircleOnFace(m, localFaceId, anchor.point, anchor.u, anchor.v, radius, segments, angle);
      } else {
        addCircleFace(m, anchor.point, anchor.u, anchor.v, radius, viewDir, segments, angle);
      }
    });
    this.reset(app);
    this.onMove(app);
  }

  onSubmit(app: App, text: string): boolean {
    if (this.stage === 'idle' || !this.anchor) return false;
    const radius = parseLength(text, app.unitSystem);
    if (radius === null || radius <= 1e-6) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a radius like 30 cm or 1 m.'
          : 'Enter a radius like 12" or 1\'.',
      );
      return false;
    }
    const circle = this.circleAt(app, this.anchor);
    this.commitCircle(app, this.anchor, radius, circle?.angle ?? 0);
    return false;
  }

  onCancel(app: App): void {
    if (this.stage !== 'idle') {
      this.reset(app);
      this.onMove(app);
    }
  }
}
