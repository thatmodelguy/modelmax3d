import type { App } from '../app';
import { raycastFaces, rayPlane } from '../core/indexing';
import { snapLengthToGrid } from '../core/infer';
import { edgeKey } from '../core/model';
import { prepareOffset, type OffsetTarget } from '../core/offset';
import { selectionVertexIds } from '../core/transform';
import { formatLength, parseLength } from '../core/units';
import { TransformTool } from './transform-common';

interface FaceSession {
  faceId: number;
  target: OffsetTarget;
}

export class OffsetTool extends TransformTool {
  readonly id = 'offset';
  readonly name = 'Offset';
  readonly measurementLabel = 'Distance';
  readonly placeholder = '6" or -6"';
  readonly metricPlaceholder = '15 cm or -15 cm';
  readonly hint =
    'Hover over a face and click it to start an offset. Move the cursor inside or outside, then click again to finish, or type a distance and press Enter. With selected edges, click once or type a distance. A negative value goes the other way. Esc cancels.';

  private signature = '';
  private target: OffsetTarget | null = null;
  private error: string | null = null;
  private session: FaceSession | null = null;
  private down = false;

  protected hasSelection(app: App): boolean {
    return selectionVertexIds(app.model, app.selection).length > 0;
  }

  protected resetState(): void {
    this.signature = '';
    this.target = null;
    this.error = null;
    this.session = null;
    this.down = false;
  }

  protected reset(app: App): void {
    super.reset(app);
    app.view.setHoverFace(app.index, null);
  }

  private selectionSignature(app: App): string {
    const sel = app.selection;
    return `${sel.faces.join(',')}|${sel.edges
      .map(([a, b]) => edgeKey(a, b))
      .sort()
      .join(',')}`;
  }

  private ensureSelectionTarget(app: App): OffsetTarget | null {
    const sig = this.selectionSignature(app);
    if (sig !== this.signature) {
      this.signature = sig;
      const prep = prepareOffset(app.model, app.index, app.selection);
      if ('error' in prep) {
        this.target = null;
        this.error = prep.error;
      } else {
        this.target = prep.target;
        this.error = null;
      }
    }
    return this.target;
  }

  /** Target for a typed offset: an active face session or the current selection. */
  private typedTarget(app: App): OffsetTarget | null {
    if (this.session) return this.session.target;
    if (this.hasSelection(app)) return this.ensureSelectionTarget(app);
    return null;
  }

  private previewSignature(app: App): string {
    return this.session ? `face:${this.session.faceId}` : this.selectionSignature(app);
  }

  private startFaceSession(app: App, faceId: number): void {
    const prep = prepareOffset(app.model, app.index, { faces: [faceId], edges: [] });
    if ('error' in prep) {
      app.flash(prep.error);
      return;
    }
    this.session = { faceId, target: prep.target };
    app.view.setHoverFace(app.index, null);
    this.preview.clear(app);
  }

  private cursorDistance(app: App, target: OffsetTarget): number | null {
    const hit = rayPlane(app.ray, target.frame.origin, target.frame.normal);
    if (!hit) return null;
    const d = target.signedDistanceAt(hit.point);
    if (!Number.isFinite(d)) return null;
    return Math.abs(d) < 1e-4 ? 0 : d;
  }

  /** Cursor distance for previews and clicks, snapped to the grid step when Snap Grid is on. */
  private snappedCursorDistance(app: App, target: OffsetTarget): number | null {
    const d = this.cursorDistance(app, target);
    if (d === null || !app.gridSnap) return d;
    return snapLengthToGrid(d, app.gridStep);
  }

  private typedDistance(app: App, target: OffsetTarget, length: number): number {
    const side = this.cursorDistance(app, target);
    const sign = side === null || Math.abs(side) < 1e-4 ? 1 : Math.sign(side);
    return sign * length;
  }

  private showPreview(app: App, target: OffsetTarget, distance: number): void {
    if (Math.abs(distance) < 1e-4) {
      this.preview.clear(app);
      return;
    }
    const key = `${distance.toFixed(4)}|${this.previewSignature(app)}`;
    this.preview.show(app, key, formatLength(Math.abs(distance), 2, app.unitSystem), (m) =>
      target.apply(m, distance),
    );
  }

  private previewAtCursor(app: App, target: OffsetTarget): void {
    const d = this.snappedCursorDistance(app, target);
    if (d === null || Math.abs(d) < 1e-4) {
      this.preview.clear(app);
      return;
    }
    this.showPreview(app, target, d);
  }

  onMove(app: App): void {
    if (this.session) {
      this.previewAtCursor(app, this.session.target);
      return;
    }
    if (this.hasSelection(app)) {
      app.view.setHoverFace(app.index, null);
      const target = this.ensureSelectionTarget(app);
      if (!target) {
        this.preview.clear(app);
        return;
      }
      this.previewAtCursor(app, target);
      return;
    }
    const hit = raycastFaces(app.index, app.ray);
    app.view.setHoverFace(app.index, hit ? hit.faceId : null);
    this.preview.clear(app);
  }

  onPointerDown(app: App): void {
    if (this.session) {
      const target = this.session.target;
      const d = this.snappedCursorDistance(app, target);
      if (d === null || Math.abs(d) < 1e-4) return;
      this.commitOffset(app, target, d);
      return;
    }

    if (this.hasSelection(app)) {
      const target = this.ensureSelectionTarget(app);
      if (!target) {
        app.flash(this.error ?? 'Select one face or two or more connected edges first.');
        return;
      }
      this.down = true;
      this.onMove(app);
      return;
    }

    const hit = raycastFaces(app.index, app.ray);
    if (hit) this.startFaceSession(app, hit.faceId);
  }

  onPointerUp(app: App): void {
    if (!this.down) return;
    this.down = false;
    const target = this.ensureSelectionTarget(app);
    if (!target) return;
    const d = this.snappedCursorDistance(app, target);
    if (d === null || Math.abs(d) < 1e-4) {
      this.preview.clear(app);
      return;
    }
    this.commitOffset(app, target, d);
  }

  onInput(app: App, text: string): void {
    const len = parseLength(text, app.unitSystem);
    if (len === null || Math.abs(len) < 1e-6) {
      this.preview.clear(app);
      return;
    }
    const target = this.typedTarget(app);
    if (!target) {
      this.preview.clear(app);
      return;
    }
    this.showPreview(app, target, this.typedDistance(app, target, len));
  }

  onSubmit(app: App, text: string): boolean {
    const len = parseLength(text, app.unitSystem);
    if (len === null || Math.abs(len) < 1e-6) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a distance like 15 cm or -15 cm.'
          : 'Enter a distance like 6" or -6".',
      );
      return false;
    }
    const target = this.typedTarget(app);
    if (!target) {
      app.flash(
        !this.session && !this.hasSelection(app)
          ? 'Hover over a face and click it first.'
          : this.error ?? 'Select one face or two or more connected edges first.',
      );
      return false;
    }
    const d = this.typedDistance(app, target, len);
    if (Math.abs(d) < 1e-4) return false;
    this.commitOffset(app, target, d);
    return false;
  }

  private commitOffset(app: App, target: OffsetTarget, distance: number): void {
    let applied = false;
    const changed = app.commit('Offset', (m) => {
      applied = target.apply(m, distance);
    });
    this.reset(app);
    if (!changed || !applied) app.flash('Could not offset the selection at that distance.');
  }
}
