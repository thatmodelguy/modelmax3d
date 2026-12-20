import { Vector3 } from 'three';
import type { App } from '../app';
import { gridPointOnPlane, gridSnapAt, snapOnPlane, type SnapResult } from '../core/infer';
import { acceptsAlignmentSnap } from '../core/inference';
import {
  clipSegmentToFace,
  closestLineToRay,
  faceForPoint,
  pointOnFace,
  raycastFaces,
  rayHorizontalPlane,
  rayPlane,
} from '../core/indexing';
import { addLooseEdge, drawLineOnFace, tryCloseLooseFace, vertexNearOrAdd } from '../core/ops';
import { formatLength, parseLength } from '../core/units';
import { axisForKey, faceUnderCursor, gridPointOnFace, snapPlaneAnchor, type PlaneAxis } from './plane';
import type { Tool } from './types';

interface StartRef {
  point: Vector3;
  faceId: number | null;
}

const AXIS_VECTORS: Record<PlaneAxis, Vector3> = {
  x: new Vector3(1, 0, 0),
  y: new Vector3(0, 1, 0),
  z: new Vector3(0, 0, 1),
};

export class LineTool implements Tool {
  readonly id = 'line';
  readonly name = 'Line';
  readonly measurementLabel = 'Length';
  readonly placeholder = '24" or 2\'';
  readonly metricPlaceholder = '60 cm or 1 m';
  readonly hint =
    'Click a start point, then an end point. Continue Lines keeps drawing from the last end point; turn it off for one line at a time. Arrow keys lock an axis (Right X, Left Y, Up/Down Z). Esc ends the line.';

  private start: StartRef | null = null;
  private hover: SnapResult | null = null;
  private axis: PlaneAxis | null = null;

  activate(): void {
    this.start = null;
    this.hover = null;
    this.axis = null;
  }

  deactivate(app: App): void {
    this.start = null;
    this.hover = null;
    this.axis = null;
    app.view.setPreviewLines(null);
  }

  onMove(app: App): void {
    if (!this.start) {
      this.hover = app.snap();
      app.showSnap(this.hover);
      app.view.setPreviewLines(null);
      app.hideTip();
      return;
    }
    this.refreshPreview(app);
  }

  private refreshPreview(app: App): void {
    if (!this.start) return;
    const res = this.computeEnd(app);
    if (!res) {
      app.view.setPreviewLines(null);
      app.hideTip();
      app.hideSnap();
      return;
    }
    const s = this.start.point;
    const e = res.point;
    app.view.setPreviewLines([s.x, s.y, s.z, e.x, e.y, e.z]);
    app.showTip(formatLength(s.distanceTo(e), 2, app.unitSystem));
    app.showSnap(res.snap);
  }

  /**
   * Find the end point of the line being drawn: an axis-locked point, a key point or
   * edge on any visible model part, the cursor point on the drawing plane, or the
   * face outline (clipped).
   */
  private computeEnd(app: App): { point: Vector3; snap: SnapResult | null; faceId: number | null } | null {
    const s = this.start;
    if (!s) return null;
    const ray = app.ray;
    const vp = app.vp;
    const cam = app.localCamera;
    const index = app.snapIndex;

    if (this.axis) {
      const t = closestLineToRay(s.point, AXIS_VECTORS[this.axis], ray);
      return { point: s.point.clone().addScaledVector(AXIS_VECTORS[this.axis], t), snap: null, faceId: s.faceId };
    }

    const hit = raycastFaces(index, ray);
    const hitT = hit ? hit.t : null;
    const faceId = faceUnderCursor(app, s.point, s.faceId);
    const fi = faceId !== null ? index.faces.get(faceId) ?? null : null;

    if (app.gridSnap) {
      if (faceId !== null) {
        if (!fi) return null;
        const g = gridPointOnFace(app, fi, fi.frame.origin, fi.frame.normal);
        if (!g) return null;
        const clipped = clipSegmentToFace(fi, s.point, g.point);
        if (!clipped) return null;
        if (g.snap && clipped.distanceTo(g.point) < 0.02) {
          return { point: g.point, faceId, snap: g.snap };
        }
        return { point: clipped, snap: null, faceId };
      }
      const gp = gridPointOnPlane(ray, new Vector3(0, 0, s.point.z), AXIS_VECTORS.z, app.gridStep);
      if (!gp) return null;
      return {
        point: gp,
        faceId: null,
        snap: gridSnapAt(index, cam, vp, gp, hit ? hit.faceId : null),
      };
    }

    const drawingFaceFor = (p: Vector3): number | null => {
      if (fi && pointOnFace(fi, s.point) && pointOnFace(fi, p)) return faceId;
      if (hit && hit.faceId !== faceId) {
        const gi = index.faces.get(hit.faceId);
        if (gi && pointOnFace(gi, s.point) && pointOnFace(gi, p)) return hit.faceId;
      }
      return null;
    };

    const away = (p: Vector3): boolean => p.distanceTo(s.point) > 1e-6;
    // Key points and edges on any visible part are 3D snap targets for the end point.
    const free = snapOnPlane(
      index.model,
      index,
      cam,
      vp,
      ray,
      app.mouse.x,
      app.mouse.y,
      hitT,
      away,
      hit ? hit.faceId : null,
    );
    const aligned = app.inferAlignmentSnap?.(faceId, fi?.frame.normal ?? null) ?? null;
    const alignedAllowed =
      acceptsAlignmentSnap(aligned, free?.snap.kind ?? null, app.gridSnap) &&
      (faceId === null || (!!fi && pointOnFace(fi, aligned!.point)));
    if (aligned && alignedAllowed) {
      return { point: aligned.point.clone(), faceId: drawingFaceFor(aligned.point), snap: aligned };
    }
    if (free) {
      return { point: free.point.clone(), faceId: drawingFaceFor(free.point), snap: free.snap };
    }

    if (faceId !== null && fi) {
      const frame = fi.frame;
      const matches = (p: Vector3): boolean =>
        Math.abs(p.clone().sub(frame.origin).dot(frame.normal)) < 0.01 && p.distanceTo(s.point) > 1e-6;
      const cand = snapOnPlane(
        index.model,
        index,
        cam,
        vp,
        ray,
        app.mouse.x,
        app.mouse.y,
        hitT,
        matches,
        faceId,
        { origin: frame.origin, normal: frame.normal },
      );
      let target: Vector3;
      if (cand) {
        target = cand.point;
      } else {
        const pl = rayPlane(ray, frame.origin, frame.normal);
        if (!pl) return null;
        target = pl.point;
      }
      const clipped = clipSegmentToFace(fi, s.point, target);
      if (!clipped) return null;
      if (cand && clipped.distanceTo(cand.point) < 0.02) {
        return { point: cand.point.clone(), faceId, snap: cand.snap };
      }
      return { point: clipped, snap: null, faceId };
    }

    // Start on the ground or in free space: use the horizontal plane at start height.
    const g = rayHorizontalPlane(ray, s.point.z);
    if (!g) return null;
    return { point: g.point, snap: null, faceId: null };
  }

  onPointerDown(app: App): void {
    if (!this.start) {
      if (!this.hover) return;
      const anchor = snapPlaneAnchor(app, this.hover);
      this.start = { point: anchor.point.clone(), faceId: anchor.faceId };
      app.view.setPreviewLines(null);
      return;
    }
    const res = this.computeEnd(app);
    if (!res) return;
    const endPoint = res.point.clone();
    const startRef: StartRef = { point: this.start.point.clone(), faceId: res.faceId };
    if (startRef.point.distanceTo(endPoint) < 1e-4) return;
    this.commitSegment(app, startRef, endPoint);
    this.continueOrStop(app, endPoint);
    this.onMove(app);
  }

  /** Start the next line at the end point when chaining is on; otherwise end the line. */
  private continueOrStop(app: App, endPoint: Vector3): void {
    this.start = app.lineChain
      ? { point: endPoint, faceId: this.nextStartFace(app, endPoint) }
      : null;
    app.view.setPreviewLines(null);
  }

  private nextStartFace(app: App, point: Vector3): number | null {
    const index = app.snapIndex;
    const hit = raycastFaces(index, app.ray);
    const fid = faceForPoint(index, point, hit ? hit.faceId : null);
    if (fid !== null) {
      const fi = index.faces.get(fid);
      if (fi) {
        // On the ground, a downward face (for example the bottom of a box) must not win.
        if (Math.abs(point.z) < 1e-4 && fi.normal.z < -0.5) return null;
        return fid;
      }
    }
    return null;
  }

  private commitSegment(app: App, startRef: StartRef, endPoint: Vector3): void {
    const viewDir = app.localCamera.getWorldDirection(new Vector3());
    const oldIndex = app.snapIndex;
    const localFaceId = startRef.faceId !== null ? app.activeFaceIdForSnap(startRef.faceId) : null;
    app.commit('Line', (m) => {
      let done = false;
      if (startRef.faceId !== null) {
        const fi = oldIndex.faces.get(startRef.faceId);
        if (
          localFaceId !== null &&
          m.faces.has(localFaceId) &&
          fi &&
          Math.abs(endPoint.clone().sub(fi.frame.origin).dot(fi.normal)) < 0.01
        ) {
          const res = drawLineOnFace(m, localFaceId, startRef.point, endPoint);
          done = res.changed;
        }
      }
      if (!done) {
        const a = vertexNearOrAdd(m, startRef.point);
        const b = vertexNearOrAdd(m, endPoint);
        if (addLooseEdge(m, a, b)) {
          tryCloseLooseFace(m, a, b, viewDir);
        }
      }
    });
  }

  onSubmit(app: App, text: string): boolean {
    const len = parseLength(text, app.unitSystem);
    if (len === null) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a length like 60 cm or 1 m.'
          : 'Enter a length like 24" or 2\'.',
      );
      return false;
    }
    if (!this.start || Math.abs(len) < 1e-6) return false;
    const res = this.computeEnd(app);
    if (!res) {
      app.flash('Move the mouse in the direction you want first.');
      return false;
    }
    const startRef: StartRef = { point: this.start.point.clone(), faceId: res.faceId };
    const dir = res.point.clone().sub(startRef.point);
    if (dir.length() < 1e-6) return false;
    dir.normalize();
    const endPoint = startRef.point.clone().addScaledVector(dir, len);
    this.commitSegment(app, startRef, endPoint);
    this.continueOrStop(app, endPoint);
    app.hideTip();
    app.hideSnap();
    return false;
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    const axis = axisForKey(e.key);
    if (!axis) return false;
    this.axis = this.axis === axis ? null : axis;
    if (this.start) this.refreshPreview(app);
    return true;
  }

  onCancel(app: App): void {
    if (this.axis) {
      this.axis = null;
      if (this.start) this.refreshPreview(app);
      return;
    }
    if (this.start) {
      this.start = null;
      app.view.setPreviewLines(null);
      app.hideTip();
      app.hideSnap();
    }
  }
}
