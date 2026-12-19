import type { App } from '../app';
import { ModelIndex } from '../core/indexing';
import type { Model } from '../core/model';

/** Shared ghost mesh preview and size tip for tools. */
export class GhostPreview {
  private key = '';

  resetKey(): void {
    this.key = '';
  }

  reset(app: App): void {
    this.key = '';
    app.view.setGhost(null);
    app.hideTip();
  }

  clear(app: App): void {
    if (this.key === 'zero') return;
    this.key = 'zero';
    app.view.setGhost(null);
    app.hideTip();
  }

  showIndex(app: App, key: string, text: string, index: ModelIndex | null): void {
    if (key === this.key) {
      if (index) app.showTip(text);
      return;
    }
    if (!index) {
      this.key = 'failed';
      app.view.setGhost(null);
      app.hideTip();
      return;
    }
    this.key = key;
    app.view.setGhost(index);
    app.showTip(text);
  }

  show(app: App, key: string, text: string, apply: (model: Model) => boolean): void {
    if (key === this.key) {
      app.showTip(text);
      return;
    }
    const clone = app.model.clone();
    if (!apply(clone)) {
      this.key = 'failed';
      app.view.setGhost(null);
      app.hideTip();
      return;
    }
    this.key = key;
    app.view.setGhost(new ModelIndex(clone));
    app.showTip(text);
  }
}
