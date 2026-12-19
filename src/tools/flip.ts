import type { App } from '../app';
import { flipFace } from '../core/flip';
import { raycastFaces } from '../core/indexing';
import type { Tool } from './types';

export class FlipTool implements Tool {
  readonly id = 'flip';
  readonly name = 'Flip Faces';
  readonly measurementLabel = null;
  readonly hint =
    'Click a face to flip its front and back. Red faces show their back side. Use Flip All Backwards to flip every red face that is visible from this view. Use Orient Outward to make every face of a closed solid point outward, including hidden faces.';

  private clearHover(app: App): void {
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
  }

  private updateHover(app: App): void {
    const hit = raycastFaces(app.index, app.ray);
    app.view.setHoverFace(app.index, hit ? hit.faceId : null);
    app.view.setHoverEdge(app.index, null);
  }

  onMove(app: App): void {
    this.updateHover(app);
  }

  onPointerDown(app: App): void {
    const hit = raycastFaces(app.index, app.ray);
    if (!hit) return;
    app.commit('Flip Face', (m) => {
      flipFace(m, hit.faceId);
    });
    this.updateHover(app);
  }

  onCancel(app: App): void {
    this.clearHover(app);
  }

  onBlur(app: App): void {
    this.clearHover(app);
  }
}
