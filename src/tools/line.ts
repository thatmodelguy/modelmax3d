import { Vector3 } from 'three';
import type { App } from '../app';
import {
  SNAP_LABELS,
  edgeSnap,
  gridPointOnPlane,
  gridSnapAt,
  projectToScreen,
  snapOnPlane,
  snapResultAt,
  type SnapResult,
} from '../core/infer';
import { acceptsAlignmentSnap, AXIS_COLORS } from '../core/inference';
import {
  clipSegmentToFace,
  closestLineToRay,
  faceForPoint,
  pointOnFace,
  raycastFaces,
  rayHorizontalPlane,
  rayPlane,
  type FaceInfo,
} from '../core/indexing';
import { addLooseEdge, drawLineOnFace, tryCloseLooseFace, vertexNearOrAdd } from '../core/ops';
import { formatLength, parseLength } from '../core/units';
import { axisForKey, faceUnderCursor, gridPointOnFace, snapPlaneAnchor, type PlaneAxis } from './plane';
import type { Tool } from './types';

interface StartRef {
  point: Vector3;
  faceId: number | null;
  /** Faces that contain the start point; built only if shared-edge fallback is needed. */
  startFaces?: FaceInfo[];
}

const AXIS_VECTORS: Record<PlaneAxis, Vector3> = {
  x: new Vector3(1, 0, 0),
  y: new Vector3(0, 1, 0),
  z: new Vector3(0, 0, 1),
};

const AXIS_LABELS: Record<PlaneAxis, string> = {
  x: 'On Red Axis',
  y: 'On Green Axis',
  z: 'On Blue Axis',
};

/** Soft axis inference when the cursor direction is within this screen angle of an axis. */
const AXIS_INFERENCE_COS = Math.cos((8 * Math.PI) / 180);
const MIN_AXIS_CURSOR_PX = 6;
/** Maximum gap between a followed axis and the edge it pins to. */
const AXIS_SNAP_TOLERANCE = 0.02;
/** Maximum distance from a followed axis for an exact point, edge or grid point. */
const AXIS_ON_LINE_TOLERANCE = 1e-3;
/** Screen distance from the cursor for snapping to an edge that crosses a followed axis. */
const AXIS_EDGE_CROSSING_PX = 16;

/**
 * Point where the line through `origin` along `axis` crosses the edge from `a`
 * to `b`, or null when they are parallel or miss by more than AXIS_SNAP_TOLERANCE.
 */
function axisEdgeCrossing(origin: Vector3, axis: Vector3, a: Vector3, b: Vector3): Vector3 | null {
  const edge = b.clone().sub(a);
  const len = edge.length();
  if (len < 1e-9) return null;
  const dir = edge.multiplyScalar(1 / len);
  const normal = new Vector3().crossVectors(axis, dir);
  const denom = normal.lengthSq();
  if (denom < 1e-9) return null;
  const alongAxis = a.clone().sub(origin).cross(dir).dot(normal) / denom;
  if (Math.abs(alongAxis) < 1e-6) return null;
  const onAxis = origin.clone().addScaledVector(axis, alongAxis);
  const alongEdge = onAxis.clone().sub(a).dot(dir);
  if (alongEdge < -1e-6 || alongEdge > len + 1e-6) return null;
  const onEdge = a.clone().addScaledVector(dir, Math.min(len, Math.max(0, alongEdge)));
  if (onAxis.distanceTo(onEdge) > AXIS_SNAP_TOLERANCE) return null;
  return onAxis;
}

/** True when p lies on the axis line through origin, away from origin. */
function pointOnAxisLine(origin: Vector3, axis: Vector3, p: Vector3): boolean {
  const delta = p.clone().sub(origin);
  return delta.lengthSq() > 1e-12 && delta.cross(axis).length() <= AXIS_ON_LINE_TOLERANCE;
}

/** Add the dotted axis guide from the line start to its end point. */
function addAxisGuide(start: Vector3, axis: PlaneAxis, point: Vector3, snap: SnapResult): SnapResult {
  const color = AXIS_COLORS[axis];
  snap.inference = {
    kind: 'axis',
    color,
    guides: [{ from: start.clone(), to: point.clone(), color }],
  };
  return snap;
}

export class LineTool implements Tool {
  readonly id = 'line';
  readonly name = 'Line';
  readonly measurementLabel = 'Length';
  readonly placeholder = '24" or 2\'';
  readonly metricPlaceholder = '60 cm or 1 m';
  readonly hint =
    'Click a start point, then an end point. Continue Lines keeps drawing from the last end point; turn it off for one line at a time. Lines align to the nearest X, Y, or Z axis when close. Arrow keys lock an axis (Right X, Left Y, Up/Down Z); press the same arrow or Esc to unlock. Esc ends the line.';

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
   * Nearest world axis to the cursor direction on screen, with the point on that
   * axis closest to the cursor ray. Only axes in the drawing plane are considered
   * while drawing on a face; free space allows all three axes.
   */
  private inferAxis(
    app: App,
    faceNormal: Vector3 | null,
  ): { axis: PlaneAxis; point: Vector3 } | null {
    const s = this.start;
    if (!s) return null;
    const cam = app.localCamera;
    const vp = app.vp;
    const startScreen = projectToScreen(s.point, cam, vp);
    const cursorX = app.mouse.x - startScreen.x;
    const cursorY = app.mouse.y - startScreen.y;
    const cursorLength = Math.hypot(cursorX, cursorY);
    if (cursorLength < MIN_AXIS_CURSOR_PX) return null;
    const ux = cursorX / cursorLength;
    const uy = cursorY / cursorLength;
    const reach = Math.max(1, cam.position.distanceTo(s.point) * 0.25);
    let best: { axis: PlaneAxis; dot: number } | null = null;
    for (const axis of ['x', 'y', 'z'] as const) {
      const vec = AXIS_VECTORS[axis];
      if (faceNormal && Math.abs(vec.dot(faceNormal)) > 0.01) continue;
      const end = projectToScreen(s.point.clone().addScaledVector(vec, reach), cam, vp);
      if (end.z < -1 || end.z > 1) continue;
      const axisX = end.x - startScreen.x;
      const axisY = end.y - startScreen.y;
      const axisLength = Math.hypot(axisX, axisY);
      if (axisLength < 1) continue;
      const dot = Math.abs((ux * axisX + uy * axisY) / axisLength);
      if (dot < AXIS_INFERENCE_COS) continue;
      if (!best || dot > best.dot) best = { axis, dot };
    }
    if (!best) return null;
    const vec = AXIS_VECTORS[best.axis];
    const t = closestLineToRay(s.point, vec, app.ray);
    if (Math.abs(t) < 1e-6) return null;
    return { axis: best.axis, point: s.point.clone().addScaledVector(vec, t) };
  }

  /**
   * Find the end point of the line being drawn. Priority: arrow-key locked axis,
   * then (with Snap Grid off) key points/edges and alignment guides, then soft
   * axis inference (with on-axis points, edges and crossings, plus grid points on
   * the axis), then grid snapping, free key points/edges, and the face or ground
   * plane.
   */
  private computeEnd(app: App): { point: Vector3; snap: SnapResult | null; faceId: number | null } | null {
    const s = this.start;
    if (!s) return null;
    const ray = app.ray;
    const vp = app.vp;
    const cam = app.localCamera;
    const index = app.snapIndex;
    const hit = raycastFaces(index, ray);
    const hitT = hit ? hit.t : null;
    const faceId = faceUnderCursor(app, s.point, s.faceId);
    const fi = faceId !== null ? index.faces.get(faceId) ?? null : null;

    const drawingFaceFor = (p: Vector3): number | null => {
      if (fi && pointOnFace(fi, s.point) && pointOnFace(fi, p)) return faceId;
      if (hit && hit.faceId !== faceId) {
        const gi = index.faces.get(hit.faceId);
        if (gi && pointOnFace(gi, s.point) && pointOnFace(gi, p)) return hit.faceId;
      }
      // Endpoints on shared edges can belong to a face other than the start
      // anchor and the face under the cursor (for example, a line down a side
      // that starts on the top edge). Use the smallest face that holds both ends,
      // and cache the faces at the start point so moving the cursor stays cheap.
      if (!s.startFaces) {
        s.startFaces = [];
        for (const cand of index.faces.values()) {
          if (pointOnFace(cand, s.point)) s.startFaces.push(cand);
        }
      }
      let best: FaceInfo | null = null;
      for (const cand of s.startFaces) {
        if (!pointOnFace(cand, p)) continue;
        if (!best || cand.area < best.area) best = cand;
      }
      return best ? best.face.id : null;
    };

    type GridEnd = { point: Vector3; faceId: number | null; snap: SnapResult | null };
    type InferredAxisEnd = { point: Vector3; snap: SnapResult; faceId: number | null };

    /**
     * Soft axis inference: when the cursor heads along a world axis, keep the end
     * on that axis. Key points and edges on the axis still snap, and an edge that
     * crosses the axis pins the end to the crossing. Other snaps lose to the axis
     * so the dotted guide stays steady until the click or until the cursor leaves it.
     */
    const softAxisEnd = (
      targetFaceId: number | null,
      clipFace: FaceInfo | null,
      grid: GridEnd | null,
    ): InferredAxisEnd | null => {
      const inferred = this.inferAxis(app, clipFace ? clipFace.frame.normal : null);
      if (!inferred) return null;
      const axis = inferred.axis;
      const axisVec = AXIS_VECTORS[axis];
      const finish = (point: Vector3, snap: SnapResult, endFaceId: number | null): InferredAxisEnd => ({
        point,
        snap: addAxisGuide(s.point, axis, point, snap),
        faceId: endFaceId,
      });

      // Exact key points and edges on the axis win over the plain axis point.
      const snapped = snapOnPlane(
        index.model,
        index,
        cam,
        vp,
        ray,
        app.mouse.x,
        app.mouse.y,
        hitT,
        (p) => pointOnAxisLine(s.point, axisVec, p),
        hit ? hit.faceId : targetFaceId,
      );
      if (snapped) {
        return finish(snapped.point.clone(), snapped.snap, drawingFaceFor(snapped.point));
      }

      // An edge near the cursor that crosses the axis pins the end to the crossing,
      // so the line stays on the axis all the way to the edge it is aimed at.
      const edge = edgeSnap(index.model, index, cam, vp, ray, app.mouse.x, app.mouse.y, hitT);
      if (edge) {
        const a = index.model.position(edge.edge.a);
        const b = index.model.position(edge.edge.b);
        const crossing = axisEdgeCrossing(s.point, axisVec, a, b);
        if (crossing) {
          const screen = projectToScreen(crossing, cam, vp);
          if (
            screen.z >= -1 &&
            screen.z <= 1 &&
            Math.hypot(screen.x - app.mouse.x, screen.y - app.mouse.y) <= AXIS_EDGE_CROSSING_PX
          ) {
            const result = snapResultAt(
              index,
              cam,
              vp,
              crossing,
              'edge',
              SNAP_LABELS.edge,
              hit ? hit.faceId : targetFaceId,
            );
            const dir = b.clone().sub(a);
            const len = dir.length();
            if (len > 1e-9) result.edgeDirection = dir.multiplyScalar(1 / len);
            return finish(crossing.clone(), result, drawingFaceFor(crossing));
          }
        }
      }

      // Keep grid stepping on the followed axis while the dotted guide stays visible.
      if (grid?.snap && pointOnAxisLine(s.point, axisVec, grid.point)) {
        return finish(grid.point.clone(), grid.snap, grid.faceId);
      }

      // Otherwise follow the axis. An in-plane axis stays on the face it starts on.
      let point = inferred.point.clone();
      if (clipFace && Math.abs(axisVec.dot(clipFace.frame.normal)) < 0.01) {
        const clipped = clipSegmentToFace(clipFace, s.point, point);
        if (!clipped || clipped.distanceTo(s.point) < 1e-6) return null;
        point = clipped;
      }
      const result = snapResultAt(index, cam, vp, point, 'axis', AXIS_LABELS[axis], targetFaceId);
      return finish(point.clone(), result, drawingFaceFor(point));
    };

    if (this.axis) {
      const axisVec = AXIS_VECTORS[this.axis];
      const t = closestLineToRay(s.point, axisVec, ray);
      let axisPoint = s.point.clone().addScaledVector(axisVec, t);
      const snapped = snapOnPlane(
        index.model,
        index,
        cam,
        vp,
        ray,
        app.mouse.x,
        app.mouse.y,
        hitT,
        (p) => pointOnAxisLine(s.point, axisVec, p),
        hit ? hit.faceId : faceId,
      );
      if (snapped) {
        return { point: snapped.point.clone(), faceId: drawingFaceFor(snapped.point), snap: snapped.snap };
      }
      // An in-plane locked axis stays on the start face; a normal axis leaves the face.
      if (fi && pointOnFace(fi, s.point) && Math.abs(axisVec.dot(fi.frame.normal)) < 0.01) {
        const clipped = clipSegmentToFace(fi, s.point, axisPoint);
        if (!clipped) return null;
        axisPoint = clipped;
      }
      return { point: axisPoint, snap: null, faceId: drawingFaceFor(axisPoint) };
    }

    // Key points/edges and alignment guides only compete when Snap Grid is off.
    let free: { point: Vector3; snap: SnapResult } | null = null;
    if (!app.gridSnap) {
      const away = (p: Vector3): boolean => p.distanceTo(s.point) > 1e-6;
      free = snapOnPlane(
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
      if (
        aligned &&
        acceptsAlignmentSnap(aligned, free?.snap.kind ?? null) &&
        (faceId === null || (!!fi && pointOnFace(fi, aligned.point)))
      ) {
        return { point: aligned.point.clone(), faceId: drawingFaceFor(aligned.point), snap: aligned };
      }
    }

    // Grid candidate: a grid point on the drawing face, or on the ground plane
    // at start height. Soft axis inference runs after this and can keep the end
    // on the axis (with a grid point on the axis keeping its grid snap).
    let grid: GridEnd | null = null;
    if (app.gridSnap) {
      if (faceId !== null) {
        if (!fi) return null;
        const g = gridPointOnFace(app, fi, fi.frame.origin, fi.frame.normal);
        if (!g) return null;
        const clipped = clipSegmentToFace(fi, s.point, g.point);
        if (!clipped) return null;
        grid =
          g.snap && clipped.distanceTo(g.point) < 0.02
            ? { point: g.point, faceId, snap: g.snap }
            : { point: clipped, faceId, snap: null };
      } else {
        const gp = gridPointOnPlane(ray, new Vector3(0, 0, s.point.z), AXIS_VECTORS.z, app.gridStep);
        if (!gp) return null;
        grid = {
          point: gp,
          faceId: null,
          snap: gridSnapAt(index, cam, vp, gp, hit ? hit.faceId : null),
        };
      }
    }

    // While the cursor follows a world axis, keep the end on that axis even near
    // edges, points or grid points. Off-axis snaps wait until the cursor leaves it.
    const clipFace = fi && pointOnFace(fi, s.point) ? fi : null;
    const axisEnd = softAxisEnd(faceId, clipFace, grid);
    if (axisEnd) return axisEnd;

    if (grid) return grid;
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
      return { point: clipped, faceId, snap: null };
    }

    // Start on the ground or in free space: use the horizontal plane at start height.
    const g = rayHorizontalPlane(ray, s.point.z);
    if (!g) return null;
    return { point: g.point, faceId: null, snap: null };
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
    if (!e.repeat) this.axis = this.axis === axis ? null : axis;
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
