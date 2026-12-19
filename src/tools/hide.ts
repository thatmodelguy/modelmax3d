import type { App } from '../app';
import { raycastFaces } from '../core/indexing';
import { pickEdge } from '../core/selection';
import type { Tool } from './types';

export class HideTool implements Tool {
  readonly id = 'hide';
  readonly name = 'Hide';
  readonly measurementLabel = null;
  readonly hint =
    'Click a face, edge, or group to hide it. Select geometry first and click Hide to hide the selection. Use Unhide All to show hidden items again.';

  private hoverGroupId: number | null = null;

  private clearHover(app: App): void {
    this.hoverGroupId = null;
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
    app.previewGroupBox(null);
  }

  /** Top child group, edge, or face under the cursor: groups win over edges and faces. */
  private pickUnderCursor(app: App) {
    const group = app.pickChildGroup(app.mouse.x, app.mouse.y);
    if (group) return { group, edge: null, faceId: null };
    const edge = pickEdge(app.model, app.index, app.localCamera, app.vp, app.mouse.x, app.mouse.y);
    const hit = edge ? null : raycastFaces(app.index, app.ray);
    return { group: null, edge, faceId: hit ? hit.faceId : null };
  }

  activate(app: App): void {
    this.clearHover(app);
    if (!app.scene.activeGroup.isLocked && app.hasHideSelection()) {
      app.hideSelection();
    }
  }

  deactivate(app: App): void {
    this.clearHover(app);
  }

  private updateHover(app: App): void {
    const { group, edge, faceId } = this.pickUnderCursor(app);
    if (group) {
      app.view.setHoverFace(app.index, null);
      app.view.setHoverEdge(app.index, null);
      if (this.hoverGroupId !== group.id) {
        this.hoverGroupId = group.id;
        app.previewGroupBox(group);
      }
      return;
    }
    if (this.hoverGroupId !== null) {
      this.hoverGroupId = null;
      app.previewGroupBox(null);
    }
    app.view.setHoverEdge(app.index, edge);
    app.view.setHoverFace(app.index, faceId);
  }

  onMove(app: App): void {
    this.updateHover(app);
  }

  onPointerDown(app: App): void {
    const { group, edge, faceId } = this.pickUnderCursor(app);
    if (group) {
      app.setGroupVisible(group.id, false);
      this.clearHover(app);
      this.updateHover(app);
      return;
    }
    if (edge) app.hideActiveGeometry([], [edge]);
    else if (faceId !== null) app.hideActiveGeometry([faceId], []);
    this.updateHover(app);
  }

  onCancel(app: App): void {
    this.clearHover(app);
  }

  onBlur(app: App): void {
    this.clearHover(app);
  }
}
