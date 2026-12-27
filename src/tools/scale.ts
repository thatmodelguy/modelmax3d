import { Matrix4, Vector3 } from 'three';
import type { App } from '../app';
import { snapLengthToGrid } from '../core/infer';
import type { Model } from '../core/model';
import {
  aroundMatrix,
  parseScaleFactor,
  parseScaleFactors,
  scaleSelection,
  scaleSelectionByFactors,
  selectionVertexIds,
  type ScaleAxes,
  type ScaleFactors,
} from '../core/transform';
import { TransformTool, trackDrag, type DragState } from './transform-common';

interface ScaleState extends DragState {
  pivot: Vector3;
  axes: ScaleAxes;
  gridSize: number;
}

/** Scale change per pixel of mouse travel. */
const SCALE_PER_PIXEL = 0.005;

/** Largest selection extent along the axes that scale. */
function activeExtent(app: App, axes: ScaleAxes): number {
  const group = app.selectedGroupId !== null ? app.selectedGroup : null;
  if (group) {
    const bounds = app.groupBoundsInActive(group);
    if (!bounds) return 0;
    let extent = 0;
    if (axes.x) extent = Math.max(extent, bounds.size.x);
    if (axes.y) extent = Math.max(extent, bounds.size.y);
    if (axes.z) extent = Math.max(extent, bounds.size.z);
    return extent;
  }
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const id of selectionVertexIds(app.model, app.selection)) {
    const p = app.model.position(id);
    const values = [p.x, p.y, p.z];
    for (let i = 0; i < 3; i++) {
      if (values[i] < min[i]) min[i] = values[i];
      if (values[i] > max[i]) max[i] = values[i];
    }
  }
  if (!Number.isFinite(min[0])) return 0;
  let extent = 0;
  if (axes.x) extent = Math.max(extent, max[0] - min[0]);
  if (axes.y) extent = Math.max(extent, max[1] - min[1]);
  if (axes.z) extent = Math.max(extent, max[2] - min[2]);
  return extent;
}

function axesText(axes: ScaleAxes): string {
  const names: string[] = [];
  if (axes.x) names.push('X');
  if (axes.y) names.push('Y');
  if (axes.z) names.push('Z');
  return names.length === 3 ? '' : ` ${names.join(', ')}`;
}

function axesKey(axes: ScaleAxes): string {
  return `${Number(axes.x)}${Number(axes.y)}${Number(axes.z)}`;
}

function isIdentityScale(factors: ScaleFactors): boolean {
  return (
    Math.abs(factors.x - 1) < 1e-9 &&
    Math.abs(factors.y - 1) < 1e-9 &&
    Math.abs(factors.z - 1) < 1e-9
  );
}

function factorsText(factors: ScaleFactors): string {
  return `X ${factors.x.toFixed(2)}\u00d7, Y ${factors.y.toFixed(2)}\u00d7, Z ${factors.z.toFixed(2)}\u00d7`;
}

export class ScaleTool extends TransformTool {
  readonly id = 'scale';
  readonly name = 'Scale';
  readonly measurementLabel = 'Factor';
  readonly placeholder = '2 or -1, 1, 1';
  readonly hint =
    'Select faces, edges or a group first. Choose a pivot, then drag or click twice to scale on the chosen axes. Type one factor like 2 or 150%, or three X, Y, Z factors like 2, 1, 0.5, and press Enter. Use a negative factor on a group or component to mirror it. Esc cancels.';

  private state: ScaleState | null = null;

  protected resetState(): void {
    this.state = null;
  }

  private allowsMirror(app: App): boolean {
    return app.selectedGroupId !== null;
  }

  private factorsAllowed(app: App, factors: ScaleFactors): boolean {
    if (this.allowsMirror(app)) return true;
    return factors.x > 0 && factors.y > 0 && factors.z > 0;
  }

  private requireAxes(app: App): ScaleAxes | null {
    const axes = app.scaleAxes;
    if (axes.x || axes.y || axes.z) return axes;
    app.flash('Choose at least one scale axis.');
    return null;
  }

  private factorAt(app: App, state: ScaleState): number {
    const travel = app.mouse.x - state.startX - (app.mouse.y - state.startY);
    const raw = Math.max(0.01, 1 + travel * SCALE_PER_PIXEL);
    if (!app.gridSnap || state.gridSize < 1e-6) return raw;
    const delta = snapLengthToGrid((raw - 1) * state.gridSize, app.gridStep);
    return Math.max(0.01, 1 + delta / state.gridSize);
  }

  onMove(app: App): void {
    const state = this.state;
    if (!state) return;
    trackDrag(app, state);
    this.showPreview(app, this.factorAt(app, state), state);
  }

  onInput(app: App, text: string): void {
    if (this.state) return;
    const factors = parseScaleFactors(text);
    if (!factors || isIdentityScale(factors) || !this.hasSelection(app)) {
      this.preview.clear(app);
      return;
    }
    const pivot = app.resolveCurrentPivot();
    if (!pivot) {
      this.preview.clear(app);
      return;
    }
    if (!this.factorsAllowed(app, factors)) {
      this.preview.clear(app);
      return;
    }
    if (app.selectedGroupId !== null) {
      const key = `gf${app.selectedGroupId}|${factors.x.toFixed(5)}|${factors.y.toFixed(5)}|${factors.z.toFixed(5)}`;
      const scale = new Matrix4().makeScale(factors.x, factors.y, factors.z);
      this.showGroupPreview(app, key, factorsText(factors), aroundMatrix(pivot, scale));
      return;
    }
    const key = `f|${factors.x.toFixed(5)}|${factors.y.toFixed(5)}|${factors.z.toFixed(5)}`;
    this.preview.showTransform(app, key, factorsText(factors), (m) =>
      scaleSelectionByFactors(m, app.selection, pivot, factors),
    );
  }

  private showPreview(app: App, factor: number, state: ScaleState): void {
    if (Math.abs(factor - 1) < 1e-4) {
      this.preview.clear(app);
      return;
    }
    const text = `${factor.toFixed(2)}\u00d7${axesText(state.axes)}`;
    if (app.selectedGroupId !== null) {
      const factors = this.factorsFor(factor, state.axes);
      const key = `g${app.selectedGroupId}|${factor.toFixed(5)}|${axesKey(state.axes)}`;
      const scale = new Matrix4().makeScale(factors.x, factors.y, factors.z);
      this.showGroupPreview(app, key, text, aroundMatrix(state.pivot, scale));
      return;
    }
    const key = `${factor.toFixed(5)}|${axesKey(state.axes)}`;
    this.preview.showTransform(app, key, text, (m) =>
      scaleSelection(m, app.selection, state.pivot, factor, state.axes),
    );
  }

  private factorsFor(factor: number, axes: ScaleAxes): ScaleFactors {
    return {
      x: axes.x ? factor : 1,
      y: axes.y ? factor : 1,
      z: axes.z ? factor : 1,
    };
  }

  onPointerDown(app: App): void {
    if (!this.requireSelection(app)) return;
    if (!this.state) {
      const pivot = this.requirePivot(app);
      if (!pivot) return;
      const axes = this.requireAxes(app);
      if (!axes) return;
      this.state = {
        startX: app.mouse.x,
        startY: app.mouse.y,
        moved: false,
        pivot,
        axes,
        gridSize: activeExtent(app, axes),
      };
      this.preview.reset(app);
      return;
    }
    const state = this.state;
    const factor = this.factorAt(app, state);
    if (Math.abs(factor - 1) < 1e-3) {
      this.reset(app);
      return;
    }
    this.commitScale(
      app,
      (m) => scaleSelection(m, app.selection, state.pivot, factor, state.axes),
      this.factorsFor(factor, state.axes),
      state.pivot,
    );
  }

  onPointerUp(app: App): void {
    const state = this.state;
    if (!state || !state.moved) return;
    const factor = this.factorAt(app, state);
    if (Math.abs(factor - 1) < 1e-3) {
      this.reset(app);
      return;
    }
    this.commitScale(
      app,
      (m) => scaleSelection(m, app.selection, state.pivot, factor, state.axes),
      this.factorsFor(factor, state.axes),
      state.pivot,
    );
  }

  private commitScale(
    app: App,
    apply: (model: Model) => boolean,
    factors?: ScaleFactors,
    pivot?: Vector3,
  ): void {
    const groupId = app.selectedGroupId;
    if (groupId !== null && factors && pivot) {
      const changed = app.scaleGroup(groupId, pivot, factors);
      this.reset(app);
      if (!changed) app.flash('Could not scale the group.');
      return;
    }
    const selection = app.selection;
    let applied = false;
    const changed = app.commit('Scale', (m) => {
      applied = apply(m);
    });
    this.reset(app);
    if (changed) {
      // Keep the scaled faces and edges selected so they can be scaled again.
      app.setSelection(selection);
    } else {
      app.flash(applied ? 'Could not scale the selection.' : 'The selection has no size along the chosen axes.');
    }
  }

  onSubmit(app: App, text: string): boolean {
    const factors = parseScaleFactors(text);
    if (factors) {
      if (!this.requireSelection(app)) return false;
      if (isIdentityScale(factors)) return false;
      if (!this.factorsAllowed(app, factors)) {
        app.flash('Negative scale factors only apply to groups and components.');
        return false;
      }
      const pivot = this.requirePivot(app);
      if (!pivot) return false;
      this.commitScale(app, (m) => scaleSelectionByFactors(m, app.selection, pivot, factors), factors, pivot);
      return false;
    }
    const factor = parseScaleFactor(text);
    if (factor === null) {
      app.flash('Enter a factor like 2 or 150%, or X, Y, Z factors like 2, 1, 0.5.');
      return false;
    }
    if (!this.requireSelection(app)) return false;
    if (Math.abs(factor - 1) < 1e-9) return false;
    if (factor < 0 && !this.allowsMirror(app)) {
      app.flash('Negative scale factors only apply to groups and components.');
      return false;
    }
    const pivot = this.requirePivot(app);
    if (!pivot) return false;
    const axes = this.requireAxes(app);
    if (!axes) return false;
    this.commitScale(
      app,
      (m) => scaleSelection(m, app.selection, pivot, factor, axes),
      this.factorsFor(factor, axes),
      pivot,
    );
    return false;
  }
}
