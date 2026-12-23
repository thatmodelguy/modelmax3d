import type { App } from '../app';
import { eraseGeometry } from '../core/erase';
import { edgeKey, type LooseEdge } from '../core/model';
import { pickEdge } from '../core/selection';
import type { SelectionView } from '../view/view';
import type { Tool } from './types';

const SAMPLE_STEP = 4;

interface Stroke {
  x: number;
  y: number;
  edges: Map<string, LooseEdge>;
}

export class EraserTool implements Tool {
  readonly id = 'eraser';
  readonly name = 'Eraser';
  readonly measurementLabel = null;
  readonly hint =
    'Click an edge or a seam line to erase it. Drag across edges to erase them together. Blue edges erase when you release the mouse button. To erase a face, select it and press Delete. Press Esc to cancel a drag.';

  private stroke: Stroke | null = null;

  private setCursor(app: App, onModel: boolean): void {
    app.view.canvas?.classList.toggle('cursor-eraser', onModel);
  }

  activate(app: App): void {
    this.stroke = null;
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
  }

  deactivate(app: App): void {
    if (this.stroke) {
      this.stroke = null;
      app.view.setSelection(app.index, app.selection);
    }
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
    this.setCursor(app, false);
  }

  private showPending(app: App, stroke: Stroke): void {
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
    if (stroke.edges.size > 0) {
      const pending: SelectionView = { faces: [], edges: [...stroke.edges.values()] };
      app.view.setSelection(app.index, pending);
    } else {
      app.view.setSelection(app.index, app.selection);
    }
  }

  private updateHover(app: App): void {
    const edge = pickEdge(app.model, app.index, app.localCamera, app.vp, app.mouse.x, app.mouse.y);
    app.view.setHoverEdge(app.index, edge);
    app.view.setHoverFace(app.index, null);
    this.setCursor(app, !!edge);
  }

  /** Add the visible edge under one screen point. Return true when it is new. */
  private pickAt(app: App, x: number, y: number, stroke: Stroke): boolean {
    const edge = pickEdge(app.model, app.index, app.localCamera, app.vp, x, y);
    if (!edge) return false;
    const key = edgeKey(edge[0], edge[1]);
    if (stroke.edges.has(key)) return false;
    stroke.edges.set(key, edge);
    return true;
  }

  /** Sample points along the drag path so fast strokes do not skip thin edges. */
  private sampleTo(app: App, stroke: Stroke, x: number, y: number): boolean {
    const dx = x - stroke.x;
    const dy = y - stroke.y;
    const dist = Math.hypot(dx, dy);
    const count = Math.max(1, Math.ceil(dist / SAMPLE_STEP));
    let added = false;
    for (let i = 1; i <= count; i++) {
      const t = i / count;
      if (this.pickAt(app, stroke.x + dx * t, stroke.y + dy * t, stroke)) added = true;
    }
    stroke.x = x;
    stroke.y = y;
    return added;
  }

  onMove(app: App): void {
    const stroke = this.stroke;
    if (!stroke) {
      this.updateHover(app);
      return;
    }
    if (this.sampleTo(app, stroke, app.mouse.x, app.mouse.y)) {
      this.showPending(app, stroke);
      this.setCursor(app, true);
    }
  }

  onPointerDown(app: App): void {
    const stroke: Stroke = {
      x: app.mouse.x,
      y: app.mouse.y,
      edges: new Map<string, LooseEdge>(),
    };
    this.setCursor(app, this.pickAt(app, app.mouse.x, app.mouse.y, stroke));
    this.stroke = stroke;
    this.showPending(app, stroke);
  }

  onPointerUp(app: App): void {
    const stroke = this.stroke;
    if (!stroke) return;
    this.stroke = null;
    this.sampleTo(app, stroke, app.mouse.x, app.mouse.y);
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);

    if (stroke.edges.size === 0) {
      app.view.setSelection(app.index, app.selection);
      this.updateHover(app);
      return;
    }

    const edges = [...stroke.edges.values()];
    const changed = app.commit('Erase', (m) => eraseGeometry(m, { edges }));
    if (!changed) app.view.setSelection(app.index, app.selection);
    this.updateHover(app);
  }

  onCancel(app: App): void {
    if (this.stroke) {
      this.stroke = null;
      app.view.setSelection(app.index, app.selection);
    }
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
    this.setCursor(app, false);
  }

  onBlur(app: App): void {
    this.onCancel(app);
  }
}
