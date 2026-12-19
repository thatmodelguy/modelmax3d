import { Vector3 } from 'three';
import type { App } from '../app';
import type { SnapResult } from '../core/infer';
import { pointOnFace } from '../core/indexing';
import { WELD_EPS } from '../core/model';
import { addRectFace, drawRectOnFace } from '../core/ops';
import { formatLength, parseLengthList } from '../core/units';
import {
  axisAnchor,
  axisForKey,
  faceAnchor,
  faceUnderCursor,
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

  /** Edge direction at a snapped end point, used to pick a plane through both corners. */
  private endpointDirection(app: App, raw: SnapResult, anchor: PlaneAnchor): Vector3 | null {
    const index = app.snapIndex;
    const vertex = index.model.findVertexNear(raw.point, WELD_EPS);
    if (vertex === null) return null;
    const rel = raw.point.clone().sub(anchor.point);
    let best: Vector3 | null = null;
    let bestScore = Infinity;
    for (const e of index.edgeList) {
      if (e.a !== vertex && e.b !== vertex) continue;
      const other = e.a === vertex ? e.b : e.a;
      const dir = index.model.position(other).sub(raw.point);
      if (dir.length() < 1e-9) continue;
      dir.normalize();
      const score = Math.abs(new Vector3().crossVectors(dir, rel).dot(anchor.n));
      if (score < bestScore - 1e-9) {
        bestScore = score;
        best = dir;
      }
    }
    return best;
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
    const raw = app.gridSnap ? null : app.snap();
    if (
      raw &&
      raw.kind !== 'face' &&
      raw.kind !== 'ground' &&
      raw.kind !== 'grid' &&
      raw.point.distanceTo(base.point) > 1e-6
    ) {
      const index = app.snapIndex;
      const candidates: PlaneAnchor[] = [this.activeAnchor(app, base)];
      for (const fi of index.faces.values()) {
        if (candidates.some((c) => c.faceId === fi.face.id)) continue;
        if (!pointOnFace(fi, base.point)) continue;
        candidates.push(faceAnchor(base.point, fi));
      }
      for (const anchor of candidates) {
        const rel = raw.point.clone().sub(anchor.point);
        if (Math.abs(rel.dot(anchor.n)) > 0.01) continue;
        return { anchor, w: rel.dot(anchor.u), d: rel.dot(anchor.v), snap: raw };
      }
      const edgeDir =
        raw.edgeDirection?.clone().normalize() ??
        (raw.kind === 'endpoint' ? this.endpointDirection(app, raw, base) : null);
      if (edgeDir) {
        const u = edgeDir;
        const rel = raw.point.clone().sub(base.point);
        const perp = rel.clone().addScaledVector(u, -rel.dot(u));
        if (perp.length() > 1e-4) {
          const n = new Vector3().crossVectors(u, perp).normalize();
          const v = new Vector3().crossVectors(n, u).normalize();
          return {
            anchor: { point: base.point.clone(), u, v, n, faceId: null },
            w: rel.dot(u),
            d: rel.dot(v),
            snap: raw,
          };
        }
      }
    }
    const anchor = this.activeAnchor(app, base);
    const fp = this.footprintAt(app, anchor);
    return fp ? { anchor, ...fp } : null;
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
      app.showTip(`${formatLength(Math.abs(res.w), 2)} × ${formatLength(Math.abs(res.d), 2)}`);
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
    const vals = parseLengthList(text);
    if (!vals || vals.length === 0 || vals.length > 2) {
      app.flash('Enter sizes like 24,36 (width, depth).');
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
