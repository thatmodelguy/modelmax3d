import { Vector3 } from 'three';
import type { App } from '../app';
import { addArcEdges, arcPoints, clampArcSegments, drawArcOnFace } from '../core/arc';
import type { SnapResult } from '../core/infer';
import { faceForPoint } from '../core/indexing';
import { formatLength, parseLength } from '../core/units';
import {
  axisAnchor,
  axisForKey,
  isGeometrySnap,
  makePlaneAnchor,
  planeThroughSnap,
  pointOnAnchor,
  type PlaneAnchor,
  type PlaneAxis,
} from './plane';
import type { Tool } from './types';

type Stage = 'idle' | 'end' | 'arc';

interface Chord {
  start: Vector3;
  end: Vector3;
}

function linePositions(pts: Vector3[]): number[] {
  const out: number[] = [];
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    out.push(a.x, a.y, a.z, b.x, b.y, b.z);
  }
  return out;
}

export class ArcTool implements Tool {
  readonly id = 'arc';
  readonly name = '2 Point Arc';
  readonly measurementLabel = 'Bulge';
  readonly placeholder = '12" or 1\'';
  readonly metricPlaceholder = '30 cm or 1 m';
  readonly hint =
    'Click the start point, then the end point. Move the cursor away from the chord to set the bulge, then click. Arrow keys lock the drawing plane (Right: Y-Z, Left: X-Z, Up/Down: X-Y). Or type a bulge distance and press Enter. Press Esc to cancel.';

  private stage: Stage = 'idle';
  private anchor: PlaneAnchor | null = null;
  private chord: Chord | null = null;
  private hover: SnapResult | null = null;
  private axis: PlaneAxis | null = null;

  activate(): void {
    this.stage = 'idle';
    this.anchor = null;
    this.chord = null;
    this.hover = null;
    this.axis = null;
  }

  deactivate(app: App): void {
    this.reset(app);
  }

  private clearPreview(app: App): void {
    app.view.setPreviewLines(null);
    app.hideTip();
  }

  private reset(app: App): void {
    this.stage = 'idle';
    this.anchor = null;
    this.chord = null;
    this.hover = null;
    this.axis = null;
    this.clearPreview(app);
  }

  /** The start plane, overridden by an arrow-key axis lock when set. */
  private currentAnchor(): PlaneAnchor | null {
    if (!this.anchor) return null;
    return this.axis ? axisAnchor(this.anchor.point, this.axis) : this.anchor;
  }

  /** Keep an existing chord end on the current drawing plane. */
  private fitChordToAnchor(anchor: PlaneAnchor): void {
    const chord = this.chord;
    if (!chord) return;
    const d = chord.end.clone().sub(anchor.point).dot(anchor.n);
    if (Math.abs(d) > 1e-9) chord.end.addScaledVector(anchor.n, -d);
    if (chord.end.distanceTo(chord.start) < 1e-6) {
      this.chord = null;
      if (this.stage === 'arc') this.stage = 'end';
    }
  }

  /** Use the hovered face plane, or find a face through the snapped point. */
  private startAnchor(app: App, hover: SnapResult): PlaneAnchor {
    if (hover.faceId !== null) return makePlaneAnchor(app, hover);
    const index = app.snapIndex;
    let faceId = faceForPoint(index, hover.point, null);
    if (faceId !== null && Math.abs(hover.point.z) < 1e-4) {
      const fi = index.faces.get(faceId);
      if (fi && fi.normal.z < -0.5) faceId = null;
    }
    return makePlaneAnchor(app, { ...hover, faceId });
  }

  /**
   * End point for the chord. A snapped key point or line in 3D wins over the
   * start plane and moves the drawing plane to hold it. Arrow-key locks keep
   * the point on the locked plane.
   */
  private endAt(
    app: App,
    anchor: PlaneAnchor,
  ): { anchor: PlaneAnchor; point: Vector3; snap: SnapResult | null } | null {
    if (!this.axis && !app.gridSnap) {
      const raw = app.snap();
      if (isGeometrySnap(raw) && raw.point.distanceTo(anchor.point) > 1e-4) {
        const plane = planeThroughSnap(app, anchor, raw);
        if (plane) return { anchor: plane, point: raw.point.clone(), snap: raw };
      }
    }
    const hit = pointOnAnchor(app, anchor);
    if (!hit || hit.point.distanceTo(anchor.point) < 1e-4) return null;
    return { anchor, point: hit.point, snap: hit.snap };
  }

  private segments(app: App): number {
    return clampArcSegments(app.arcSegments);
  }

  /** Signed bulge distance from the cursor point to the chord midpoint. */
  private bulgeAt(
    app: App,
    anchor: PlaneAnchor,
    chord: Chord,
  ): { snap: SnapResult | null; signed: number } | null {
    const hit = pointOnAnchor(app, anchor);
    if (!hit) return null;
    const chordVec = chord.end.clone().sub(chord.start);
    const len = chordVec.length();
    if (len < 1e-6) return null;
    const ex = chordVec.multiplyScalar(1 / len);
    const ey = new Vector3().crossVectors(anchor.n, ex);
    if (ey.lengthSq() < 1e-12) return null;
    ey.normalize();
    const mid = chord.start.clone().add(chord.end).multiplyScalar(0.5);
    const rel = hit.point.clone().sub(mid);
    return { snap: hit.snap, signed: rel.dot(ey) };
  }

  onMove(app: App): void {
    if (this.stage === 'idle') {
      this.hover = app.snap();
      app.showSnap(this.hover);
      this.clearPreview(app);
      return;
    }
    const anchor = this.currentAnchor();
    if (!anchor) return;

    if (this.stage === 'end') {
      const hit = this.endAt(app, anchor);
      if (!hit) {
        app.hideSnap();
        this.clearPreview(app);
        return;
      }
      app.showSnap(hit.snap);
      const s = anchor.point;
      const e = hit.point;
      app.view.setPreviewLines([s.x, s.y, s.z, e.x, e.y, e.z]);
      app.showTip(formatLength(s.distanceTo(e), 2, app.unitSystem));
      return;
    }

    const chord = this.chord;
    if (!chord) return;
    const info = this.bulgeAt(app, anchor, chord);
    if (!info) {
      app.hideSnap();
      this.clearPreview(app);
      return;
    }
    app.showSnap(info.snap);
    const mag = Math.abs(info.signed);
    if (mag < 1e-4) {
      this.clearPreview(app);
      return;
    }
    const pts = arcPoints(chord.start, chord.end, info.signed, anchor.n, this.segments(app));
    if (pts.length < 2) {
      this.clearPreview(app);
      return;
    }
    app.view.setPreviewLines(linePositions(pts));
    app.showTip(formatLength(mag, 2, app.unitSystem));
  }

  onPointerDown(app: App): void {
    if (this.stage === 'idle') {
      if (!this.hover) return;
      this.anchor = this.startAnchor(app, this.hover);
      this.stage = 'end';
      this.clearPreview(app);
      return;
    }
    const anchor = this.currentAnchor();
    if (!anchor) return;

    if (this.stage === 'end') {
      const hit = this.endAt(app, anchor);
      if (!hit) return;
      if (!this.axis) this.anchor = hit.anchor;
      this.chord = { start: anchor.point.clone(), end: hit.point.clone() };
      this.stage = 'arc';
      this.clearPreview(app);
      this.onMove(app);
      return;
    }

    const chord = this.chord;
    if (!chord) return;
    const info = this.bulgeAt(app, anchor, chord);
    if (!info || Math.abs(info.signed) < 1e-4) return;
    this.commitArc(app, anchor, chord, info.signed);
  }

  private commitArc(app: App, anchor: PlaneAnchor, chord: Chord, signedBulge: number): void {
    const viewDir = app.localCamera.getWorldDirection(new Vector3());
    const localFaceId = anchor.faceId !== null ? app.activeFaceIdForSnap(anchor.faceId) : null;
    const segments = this.segments(app);
    app.commit('Arc', (m) => {
      if (localFaceId !== null && m.faces.has(localFaceId)) {
        drawArcOnFace(m, localFaceId, chord.start, chord.end, signedBulge, anchor.n, segments);
      } else {
        addArcEdges(m, chord.start, chord.end, signedBulge, anchor.n, viewDir, segments);
      }
    });
    this.reset(app);
    this.onMove(app);
  }

  onSubmit(app: App, text: string): boolean {
    const anchor = this.currentAnchor();
    if (this.stage !== 'arc' || !anchor || !this.chord) return false;
    const parsed = parseLength(text, app.unitSystem);
    if (parsed === null || Math.abs(parsed) < 1e-6) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a bulge distance like 30 cm or 1 m.'
          : 'Enter a bulge distance like 12" or 1\'.',
      );
      return false;
    }
    const info = this.bulgeAt(app, anchor, this.chord);
    const side = info && Math.abs(info.signed) > 1e-6 ? Math.sign(info.signed) : 1;
    this.commitArc(app, anchor, this.chord, parsed * side);
    return false;
  }

  private setAxis(app: App, axis: PlaneAxis | null): void {
    this.axis = axis;
    const anchor = this.currentAnchor();
    if (anchor) this.fitChordToAnchor(anchor);
    if (this.stage !== 'idle') this.onMove(app);
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    const axis = axisForKey(e.key);
    if (!axis) return false;
    this.setAxis(app, this.axis === axis ? null : axis);
    return true;
  }

  onCancel(app: App): void {
    if (this.axis) {
      this.setAxis(app, null);
      return;
    }
    if (this.stage !== 'idle') {
      this.reset(app);
      this.onMove(app);
    }
  }
}
