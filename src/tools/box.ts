import { Vector3 } from 'three';
import type { App } from '../app';
import type { SnapResult } from '../core/infer';
import { pointOnFace } from '../core/indexing';
import { addRectFace, drawRectOnFace } from '../core/ops';
import { formatLength, parseLengthList } from '../core/units';
import {
  axisAnchor,
  axisForKey,
  faceAnchor,
  faceUnderCursor,
  isGeometrySnap,
  planeThroughSnap,
  pointOnAnchor,
  snapPlaneAnchor,
  type PlaneAnchor,
  type PlaneAxis,
} from './plane';
import type { Tool } from './types';

interface Footprint {
  w: number;
  d: number;
  snap: SnapResult | null;
}

interface DragResult extends Footprint {
  anchor: PlaneAnchor;
}

type Stage = 'idle' | 'base';

export class BoxTool implements Tool {
  readonly id = 'box';
  readonly name = 'Box';
  readonly measurementLabel = 'Size';
  readonly placeholder = '24, 36';
  readonly metricPlaceholder = '60, 90';
  readonly hint =
    'Click a corner, then click the opposite corner to draw a rectangle. Arrow keys lock the drawing plane (Right: Y-Z, Left: X-Z, Up/Down: X-Y). Use Push/Pull afterward to give it height. Or type sizes like 24,36 and press Enter.';

  private stage: Stage = 'idle';
  private anchor: PlaneAnchor | null = null;
  private hover: SnapResult | null = null;
  private axis: PlaneAxis | null = null;

  activate(): void {
    this.stage = 'idle';
    this.anchor = null;
    this.hover = null;
    this.axis = null;
  }

  deactivate(app: App): void {
    this.reset(app);
  }

  private reset(app: App): void {
    this.stage = 'idle';
    this.anchor = null;
    this.axis = null;
    app.view.setPreviewPolygon(null);
    app.hideTip();
  }

  /** The anchor plane, overridden by an arrow-key axis lock when set. */
  private currentAnchor(): PlaneAnchor | null {
    if (!this.anchor) return null;
    return this.axis ? axisAnchor(this.anchor.point, this.axis) : this.anchor;
  }

  private activeAnchor(app: App, anchor: PlaneAnchor): PlaneAnchor {
    if (anchor.faceId === null) return anchor;
    const faceId = faceUnderCursor(app, anchor.point, anchor.faceId);
    if (faceId === anchor.faceId) return anchor;
    const fi = faceId !== null ? app.snapIndex.faces.get(faceId) : undefined;
    return fi ? faceAnchor(anchor.point, fi) : anchor;
  }

  /** Opposite corner of the rectangle on the anchor plane. */
  private footprintAt(app: App, anchor: PlaneAnchor): Footprint | null {
    const hit = pointOnAnchor(app, anchor);
    if (!hit) return null;
    const rel = hit.point.clone().sub(anchor.point);
    return { w: rel.dot(anchor.u), d: rel.dot(anchor.v), snap: hit.snap };
  }

  /**
   * Rectangle on the anchor plane for the cursor. A key point or edge under the
   * cursor snaps the opposite corner in 3D: onto a start-face plane that holds
   * the point, or onto the plane through the start point and that edge.
   */
  private dragAt(app: App): DragResult | null {
    const base = this.anchor;
    if (!base) return null;
    if (this.axis) {
      const anchor = axisAnchor(base.point, this.axis);
      const fp = this.footprintAt(app, anchor);
      return fp ? { anchor, ...fp } : null;
    }
    const active = this.activeAnchor(app, base);
    const raw = app.gridSnap ? null : app.snap();
    if (isGeometrySnap(raw) && raw.point.distanceTo(base.point) > 1e-6) {
      const anchor = planeThroughSnap(app, active, raw);
      if (anchor) {
        const rel = raw.point.clone().sub(anchor.point);
        return { anchor, w: rel.dot(anchor.u), d: rel.dot(anchor.v), snap: raw };
      }
    }
    const fp = this.footprintAt(app, active);
    return fp ? { anchor: active, ...fp } : null;
  }

  private previewRect(app: App, anchor: PlaneAnchor, w: number, d: number): void {
    const p = anchor.point;
    const corners = [
      p.clone(),
      p.clone().addScaledVector(anchor.u, w),
      p.clone().addScaledVector(anchor.u, w).addScaledVector(anchor.v, d),
      p.clone().addScaledVector(anchor.v, d),
    ];
    if (Math.abs(w) < 1e-4 || Math.abs(d) < 1e-4) {
      app.view.setPreviewPolygon(null);
      return;
    }
    app.view.setPreviewPolygon(corners);
  }

  onMove(app: App): void {
    if (this.stage === 'idle') {
      this.hover = app.snap();
      app.showSnap(this.hover);
      app.view.setPreviewPolygon(null);
      app.hideTip();
      return;
    }
    const res = this.dragAt(app);
    if (!res) {
      app.hideSnap();
      app.view.setPreviewPolygon(null);
      app.hideTip();
      return;
    }
    app.showSnap(res.snap);
    this.previewRect(app, res.anchor, res.w, res.d);
    if (Math.abs(res.w) >= 1e-4 && Math.abs(res.d) >= 1e-4) {
      app.showTip(
        `${formatLength(Math.abs(res.w), 2, app.unitSystem)} × ${formatLength(Math.abs(res.d), 2, app.unitSystem)}`,
      );
    } else {
      app.hideTip();
    }
  }

  onPointerDown(app: App): void {
    if (this.stage === 'idle') {
      if (!this.hover) return;
      this.anchor = snapPlaneAnchor(app, this.hover);
      this.stage = 'base';
      app.view.setPreviewPolygon(null);
      app.hideTip();
      return;
    }
    const res = this.dragAt(app);
    if (!res || Math.abs(res.w) < 1e-4 || Math.abs(res.d) < 1e-4) return;
    this.commitRect(app, res.anchor, res.w, res.d);
  }

  private commitRect(app: App, anchor: PlaneAnchor, w: number, d: number): void {
    const viewDir = app.localCamera.getWorldDirection(new Vector3());
    const localFaceId = anchor.faceId !== null ? app.activeFaceIdForSnap(anchor.faceId) : null;
    const faceInfo = anchor.faceId !== null ? app.snapIndex.faces.get(anchor.faceId) : undefined;
    const corners = [
      anchor.point.clone(),
      anchor.point.clone().addScaledVector(anchor.u, w),
      anchor.point.clone().addScaledVector(anchor.u, w).addScaledVector(anchor.v, d),
      anchor.point.clone().addScaledVector(anchor.v, d),
    ];
    const insideFace = !!faceInfo && corners.every((c) => pointOnFace(faceInfo, c));
    app.commit('Rectangle', (m) => {
      if (insideFace && localFaceId !== null && m.faces.has(localFaceId)) {
        drawRectOnFace(m, localFaceId, anchor.point, anchor.u, anchor.v, w, d);
      } else {
        addRectFace(m, anchor.point, anchor.u, anchor.v, w, d, viewDir);
      }
    });
    this.reset(app);
    this.onMove(app);
  }

  onSubmit(app: App, text: string): boolean {
    const anchor = this.currentAnchor();
    if (this.stage === 'idle' || !anchor) return false;
    const vals = parseLengthList(text, app.unitSystem);
    if (!vals || vals.length === 0 || vals.length > 2) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter sizes like 60, 90 (width, depth).'
          : 'Enter sizes like 24,36 (width, depth).',
      );
      return false;
    }
    if (vals.some((v) => Math.abs(v) < 1e-6)) {
      app.flash('Sizes must not be zero.');
      return false;
    }
    const w = vals[0];
    const d = vals.length === 2 ? vals[1] : vals[0];
    this.commitRect(app, anchor, w, d);
    return false;
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    const axis = axisForKey(e.key);
    if (!axis) return false;
    this.axis = this.axis === axis ? null : axis;
    if (this.stage === 'base') this.onMove(app);
    return true;
  }

  onCancel(app: App): void {
    if (this.axis) {
      this.axis = null;
      if (this.stage === 'base') this.onMove(app);
      return;
    }
    if (this.stage !== 'idle') {
      this.reset(app);
      this.onMove(app);
    }
  }
}
