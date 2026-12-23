import { Vector3 } from 'three';
import type { App } from '../app';
import { bevelEdges, type BevelOptions } from '../core/bevel';
import { raycastFaces } from '../core/indexing';
import { rayFromClient, snapLengthToGrid } from '../core/infer';
import { edgeKey } from '../core/model';
import { pickEdge } from '../core/selection';
import { formatLength, parseLength } from '../core/units';
import { TransformTool } from './transform-common';

interface BevelSession {
  startX: number;
  startY: number;
  /** World inches per screen pixel at the selected edge. */
  unit: number;
  edges: [number, number][];
}

/** Models with at least this many faces build the bevel preview once per frame at most. */
const DEFERRED_PREVIEW_FACES = 1500;

type HoverTarget =
  | { kind: 'edge'; edge: [number, number] }
  | { kind: 'face'; faceId: number };

export class BevelTool extends TransformTool {
  readonly id = 'bevel';
  readonly name = 'Bevel';
  readonly measurementLabel = 'Distance';
  readonly placeholder = '6" or 3';
  readonly metricPlaceholder = '15 cm or 1 m';
  readonly hint =
    'Select one or more faces or edges with Select (hold Shift to add more), or hover over a face or edge with nothing selected. Selected faces bevel all their edges. Choose an angle or Round, then click in the view, move the mouse to set the size, and click again. Or type a size and press Enter. Esc cancels.';

  private session: BevelSession | null = null;
  private hoverTarget: HoverTarget | null = null;
  /** Pending animation frame for a deferred preview ghost. */
  private pendingFrame: number | null = null;

  protected resetState(): void {
    this.cancelPendingPreview();
    this.session = null;
    this.hoverTarget = null;
  }

  protected reset(app: App): void {
    super.reset(app);
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
  }

  private addEdge(
    app: App,
    a: number,
    b: number,
    seen: Set<string>,
    out: [number, number][],
  ): void {
    const key = edgeKey(a, b);
    if (seen.has(key)) return;
    const rec = app.index.edges.get(key);
    if (!rec) return;
    seen.add(key);
    out.push([a, b]);
  }

  private addFaceEdges(
    app: App,
    faceId: number,
    seen: Set<string>,
    out: [number, number][],
  ): void {
    const face = app.model.faces.get(faceId);
    if (!face) return;
    for (const loop of face.loops) {
      for (let i = 0; i < loop.length; i++) {
        this.addEdge(app, loop[i], loop[(i + 1) % loop.length], seen, out);
      }
    }
  }

  /** Solid edges from the selected edges and from every loop of each selected face. */
  private selectedEdges(app: App): [number, number][] {
    const out: [number, number][] = [];
    const seen = new Set<string>();
    for (const [a, b] of app.selection.edges) this.addEdge(app, a, b, seen, out);
    for (const faceId of app.selection.faces) this.addFaceEdges(app, faceId, seen, out);
    return out;
  }

  private hoverEdges(app: App): [number, number][] {
    const target = this.hoverTarget;
    if (!target) return [];
    const out: [number, number][] = [];
    const seen = new Set<string>();
    if (target.kind === 'edge') this.addEdge(app, target.edge[0], target.edge[1], seen, out);
    else this.addFaceEdges(app, target.faceId, seen, out);
    return out;
  }

  /** Selection wins; with nothing selected, use the hovered face or edge. */
  private targetEdges(app: App): [number, number][] {
    const selected = this.selectedEdges(app);
    return selected.length > 0 ? selected : this.hoverEdges(app);
  }

  /** Flash text when there is nothing to bevel. */
  private emptyMessage(app: App): string {
    const hasTarget =
      app.selection.faces.length > 0 || app.selection.edges.length > 0 || this.hoverTarget !== null;
    return hasTarget
      ? 'Bevel needs an edge on a face. Choose a face or a face edge.'
      : 'Hover over a face or edge, or select faces or edges with the Select tool first.';
  }

  /** Warning text when some edges have more or fewer than two faces. */
  private riskWarning(app: App, edges: [number, number][]): string | null {
    for (const [a, b] of edges) {
      const rec = app.index.edges.get(edgeKey(a, b));
      if (!rec || rec.faces.length !== 2) {
        return 'Warning: some bevel edges have more or fewer than two faces. The bevel may break.';
      }
    }
    return null;
  }

  private updateHover(app: App): void {
    const edge = pickEdge(app.model, app.index, app.localCamera, app.vp, app.mouse.x, app.mouse.y);
    if (edge) {
      this.hoverTarget = { kind: 'edge', edge };
      app.view.setHoverEdge(app.index, edge);
      app.view.setHoverFace(app.index, null);
      return;
    }
    const ray = rayFromClient(app.mouse.x, app.mouse.y, app.localCamera, app.vp);
    const hit = raycastFaces(app.index, ray);
    this.hoverTarget = hit ? { kind: 'face', faceId: hit.faceId } : null;
    app.view.setHoverEdge(app.index, null);
    app.view.setHoverFace(app.index, hit ? hit.faceId : null);
  }

  /** Distance from the click point in any direction. */
  private sessionDistance(app: App, session: BevelSession): number {
    const travel = Math.hypot(app.mouse.x - session.startX, app.mouse.y - session.startY);
    const raw = travel * session.unit;
    return app.gridSnap ? Math.max(0, snapLengthToGrid(raw, app.gridStep)) : raw;
  }

  private unitsPerPixel(app: App, edges: [number, number][]): number {
    const [a, b] = edges[0];
    const mid = app.model.position(a).add(app.model.position(b)).multiplyScalar(0.5);
    const cam = app.localCamera;
    const camPos = cam.getWorldPosition(new Vector3());
    const viewDir = cam.getWorldDirection(new Vector3());
    const depth = Math.max(1e-3, mid.sub(camPos).dot(viewDir));
    const worldHeight = 2 * depth * Math.tan((cam.fov * Math.PI) / 360);
    return worldHeight / Math.max(1, app.vp.height);
  }

  private options(app: App): BevelOptions {
    return { angle: app.bevelAngle, round: app.bevelRound, segments: app.bevelSegments };
  }

  private cancelPendingPreview(): void {
    if (this.pendingFrame !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.pendingFrame);
    }
    this.pendingFrame = null;
  }

  private previewFor(app: App, dist: number): { key: string; text: string; options: BevelOptions } {
    const options = this.options(app);
    const mode = options.round ? `r${options.segments}` : `a${options.angle}`;
    return {
      key: `${dist.toFixed(4)}|${mode}`,
      text: formatLength(dist, 2, app.unitSystem),
      options,
    };
  }

  private showPreview(app: App, edges: [number, number][], dist: number): void {
    if (dist < 1e-4) {
      this.cancelPendingPreview();
      this.preview.clear(app);
      return;
    }
    const preview = this.previewFor(app, dist);
    if (app.model.faces.size >= DEFERRED_PREVIEW_FACES) {
      // Big model: paint the ghost once per frame with the latest mouse position,
      // so quick drags do not queue up one full rebuild for every mouse move.
      app.showTip(preview.text);
      this.schedulePreview(app);
      return;
    }
    this.preview.show(app, preview.key, preview.text, (clone) =>
      bevelEdges(clone, edges, dist, preview.options),
    );
  }

  private schedulePreview(app: App): void {
    if (this.pendingFrame !== null) return;
    if (typeof requestAnimationFrame !== 'function') {
      this.refreshDeferredPreview(app);
      return;
    }
    this.pendingFrame = requestAnimationFrame(() => {
      this.pendingFrame = null;
      this.refreshDeferredPreview(app);
    });
  }

  private refreshDeferredPreview(app: App): void {
    const session = this.session;
    if (!session) return;
    const dist = this.sessionDistance(app, session);
    if (dist < 1e-4) {
      this.preview.clear(app);
      return;
    }
    const preview = this.previewFor(app, dist);
    this.preview.show(app, preview.key, preview.text, (clone) =>
      bevelEdges(clone, session.edges, dist, preview.options),
    );
  }

  onMove(app: App): void {
    const session = this.session;
    if (session) {
      this.showPreview(app, session.edges, this.sessionDistance(app, session));
      return;
    }
    if (this.selectedEdges(app).length > 0) {
      this.hoverTarget = null;
      app.view.setHoverFace(app.index, null);
      app.view.setHoverEdge(app.index, null);
      return;
    }
    this.updateHover(app);
  }

  onPointerDown(app: App): void {
    const session = this.session;
    if (session) {
      // The second click finishes the bevel. A click at the start point keeps it open.
      const dist = this.sessionDistance(app, session);
      if (dist < 1e-4) return;
      this.commitBevel(app, session.edges, dist);
      return;
    }
    const edges = this.targetEdges(app);
    if (edges.length === 0) {
      app.flash(this.emptyMessage(app));
      return;
    }
    this.cancelPendingPreview();
    this.session = {
      startX: app.mouse.x,
      startY: app.mouse.y,
      unit: this.unitsPerPixel(app, edges),
      edges,
    };
    this.preview.reset(app);
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
  }

  private commitBevel(app: App, edges: [number, number][], dist: number): void {
    const warning = this.riskWarning(app, edges);
    const changed = app.commit('Bevel', (m) => {
      bevelEdges(m, edges, dist, this.options(app));
    });
    this.reset(app);
    if (changed) {
      app.showHint(this.hint);
      if (warning) app.flash(warning);
      return;
    }
    app.flash(
      warning
        ? 'Could not bevel. Some edges have more or fewer than two faces.'
        : 'Could not bevel the selection at that distance.',
    );
    // Keep the edge or face under the cursor ready for a smaller size.
    if (this.selectedEdges(app).length === 0) this.updateHover(app);
  }

  onSubmit(app: App, text: string): boolean {
    const len = parseLength(text, app.unitSystem);
    if (len === null || len <= 1e-6) {
      app.flash(
        app.unitSystem === 'metric'
          ? 'Enter a bevel distance like 15 cm or 1 m.'
          : 'Enter a bevel distance like 6" or 3.',
      );
      return false;
    }
    const edges = this.session?.edges ?? this.targetEdges(app);
    if (edges.length === 0) {
      app.flash(this.emptyMessage(app));
      return false;
    }
    this.commitBevel(app, edges, len);
    return false;
  }
}
