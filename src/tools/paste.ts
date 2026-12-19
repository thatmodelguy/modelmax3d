import type { App } from '../app';
import type { Tool } from './types';

export class PasteTool implements Tool {
  readonly id = 'paste';
  readonly name = 'Paste';
  readonly measurementLabel = null;
  readonly hint =
    'Move the mouse to position the pasted copy, then click to place it. Esc cancels.';

  deactivate(app: App): void {
    app.clearPastePreview();
  }

  onMove(app: App): void {
    app.updatePastePreview();
  }

  onPointerDown(app: App): void {
    app.commitPasteAtCursor();
  }

  onCancel(app: App): void {
    app.cancelPastePlacement();
  }
}
