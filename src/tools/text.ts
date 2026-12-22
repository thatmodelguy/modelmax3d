import type { App } from '../app';
import type { Tool } from './types';

export class TextTool implements Tool {
  readonly id = 'text';
  readonly name = 'Text';
  readonly measurementLabel = null;
  readonly hint =
    'Create flat or 3D text as an editable group. Click the Text button on the left to open the text dialog.';

  onMove(): void {}

  onPointerDown(): void {}

  onCancel(app: App): void {
    app.closeTextDialog();
  }
}
