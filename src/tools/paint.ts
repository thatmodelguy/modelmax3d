import type { App } from '../app';
import { raycastFaces } from '../core/indexing';
import type { Tool } from './types';

export class PaintTool implements Tool {
  readonly id = 'paint';
  readonly name = 'Paint Bucket';
  readonly measurementLabel = null;
  readonly hint =
    'Pick a texture or color in the Texture Palette, set the Texture angle if needed, then click or drag over faces to paint them. Click a group or a selected group to paint the whole group. Alt-click or Alt-drag to clear.';

  private painting = false;
  private materialId: string | null = null;
  private painted = new Set<number>();

  activate(app: App): void {
    app.view.setHoverFace(app.index, null);
  }

  deactivate(app: App): void {
    this.finishStroke(app);
    app.view.setHoverFace(app.index, null);
  }

  onMove(app: App): void {
    if (!this.painting && app.pickChildGroup(app.mouse.x, app.mouse.y)) {
      app.view.setHoverFace(app.index, null);
      return;
    }
    const hit = raycastFaces(app.index, app.ray);
    if (this.painting && hit) this.paintAt(app, hit.faceId);
    app.view.setHoverFace(app.index, hit ? hit.faceId : null);
  }

  onPointerDown(app: App, e: PointerEvent): void {
    const materialId = e.altKey ? null : app.activeMaterialId;
    const selectedGroupIds =
      app.selectedGroupIds.length > 0
        ? app.selectedGroupIds
        : app.selectedGroupId !== null
          ? [app.selectedGroupId]
          : [];
    const child = app.pickChildGroup(app.mouse.x, app.mouse.y);
    if (child) {
      // Clicking one of the selected groups paints all selected groups together.
      // Any other group (or face) is painted by itself, even while a group
      // selection is still active from an earlier action.
      if (selectedGroupIds.includes(child.id)) app.paintGroups(selectedGroupIds, materialId);
      else app.paintGroup(child.id, materialId);
      return;
    }
    const hit = raycastFaces(app.index, app.ray);
    if (!hit) return;
    if (app.selection.faces.length > 0 && app.selection.faces.includes(hit.faceId)) {
      const selectedFaces = [...app.selection.faces];
      this.painting = true;
      this.materialId = materialId;
      this.painted.clear();
      for (const faceId of selectedFaces) this.painted.add(faceId);
      app.paintFaces(selectedFaces, materialId);
      app.view.setHoverFace(app.index, hit.faceId);
      return;
    }
    this.painting = true;
    this.materialId = materialId;
    this.painted.clear();
    this.paintAt(app, hit.faceId);
    app.view.setHoverFace(app.index, hit.faceId);
  }

  onPointerUp(app: App): void {
    this.finishStroke(app);
    this.onMove(app);
  }

  private paintAt(app: App, faceId: number): void {
    if (this.painted.has(faceId)) return;
    this.painted.add(faceId);
    app.paintFace(faceId, this.materialId);
  }

  private finishStroke(app: App): void {
    if (!this.painting) return;
    this.painting = false;
    this.painted.clear();
    app.endPaintStroke();
  }

  onCancel(app: App): void {
    this.finishStroke(app);
    app.view.setHoverFace(app.index, null);
  }

  onBlur(app: App): void {
    this.finishStroke(app);
    app.view.setHoverFace(app.index, null);
  }
}
