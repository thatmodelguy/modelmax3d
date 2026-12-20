import type { App } from '../app';
import type { Tool } from './types';

export class ScaleFigureTool implements Tool {
  readonly id = 'scaleFigure';
  readonly name = 'Place Scale Figure';
  readonly measurementLabel = null;
  readonly hint =
    'Move over the model or ground, then click to place the scale figure (6 ft or 1.83 m). Esc cancels.';

  onMove(app: App): void {
    const snap = app.snap();
    app.showSnap(snap);
    if (snap) app.previewScaleFigureAt(snap.point);
  }

  onPointerDown(app: App): void {
    const snap = app.snap();
    if (!snap) {
      app.flash('Click the model or ground to place the scale figure.');
      return;
    }
    app.commitScaleFigurePlacement(snap.point);
  }

  onCancel(app: App): void {
    app.cancelScaleFigurePlacement();
  }

  onBlur(app: App): void {
    app.hideSnap();
  }
}
