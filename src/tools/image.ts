import type { App } from '../app';
import type { Tool } from './types';

export class ImageTool implements Tool {
  readonly id = 'image';
  readonly name = 'Import Image';
  readonly measurementLabel = null;
  readonly hint =
    'Move over the model or ground to position the image plane. Click to place it. Use the options bar to set the orientation, width, opacity or cutout. Esc cancels.';

  deactivate(app: App): void {
    app.clearImagePreview();
  }

  onMove(app: App): void {
    app.updateImagePreview();
  }

  onPointerDown(app: App): void {
    app.commitImageAtCursor();
  }

  onCancel(app: App): void {
    app.cancelImagePlacement();
  }

  onBlur(app: App): void {
    app.clearImagePreview();
    app.hideSnap();
  }
}
