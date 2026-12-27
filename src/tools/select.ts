import type { App } from '../app';
import { raycastFaces } from '../core/indexing';
import { edgeKey } from '../core/model';
import { connectedEdgeSelection, pickEdge, selectInRect } from '../core/selection';
import { emptySelection, type SelectionView } from '../view/view';
import type { Tool } from './types';

interface PressState {
  x0: number;
  y0: number;
  dragging: boolean;
}

const DRAG_THRESHOLD = 4;

function mergeSelection(base: SelectionView, add: SelectionView): SelectionView {
  const faces = [...base.faces];
  for (const id of add.faces) if (!faces.includes(id)) faces.push(id);
  const edges = [...base.edges];
  const keys = new Set(edges.map(([a, b]) => edgeKey(a, b)));
  for (const edge of add.edges) {
    const key = edgeKey(edge[0], edge[1]);
    if (!keys.has(key)) {
      keys.add(key);
      edges.push(edge);
    }
  }
  return { faces, edges };
}

export class SelectTool implements Tool {
  readonly id = 'select';
  readonly name = 'Select';
  readonly measurementLabel = null;
  readonly hint =
    'Click a face, edge or group to select it. Ctrl-click an edge to select its connected boundary loop or flat face outline; Ctrl+Shift+click adds that loop. Press D or click Fill to close selected loops with a flat face. Double-click a group to edit inside it. Shift-click adds or removes items; Shift-drag makes a box selection. Drag left to right to select only what is fully inside the box; drag right to left to also select what the box touches. Escape or click outside a group to leave it. Delete removes selected faces and loose lines.';

  private press: PressState | null = null;
  private ctrlHeld = false;

  activate(): void {
    this.press = null;
    this.ctrlHeld = false;
  }

  deactivate(app: App): void {
    app.hideSelectBox();
    app.view.setHoverFace(app.index, null);
    app.view.setHoverEdge(app.index, null);
    this.press = null;
    this.ctrlHeld = false;
  }

  onMove(app: App, e?: PointerEvent): void {
    if (e) this.ctrlHeld = e.ctrlKey || e.metaKey;
    const press = this.press;
    if (press) {
      if (!press.dragging) {
        if (Math.hypot(app.mouse.x - press.x0, app.mouse.y - press.y0) < DRAG_THRESHOLD) return;
        press.dragging = true;
        app.view.setHoverFace(app.index, null);
        app.view.setHoverEdge(app.index, null);
      }
      app.showSelectBox(press.x0, press.y0, app.mouse.x, app.mouse.y, app.mouse.x < press.x0);
      return;
    }
    this.updateHover(app);
  }

  /** Hover follows the click rule: a child group wins, then an edge, then a face. */
  private updateHover(app: App): void {
    if (app.pickChildGroup(app.mouse.x, app.mouse.y)) {
      app.view.setHoverEdge(app.index, null);
      app.view.setHoverFace(app.index, null);
      return;
    }
    const edge = pickEdge(app.model, app.index, app.localCamera, app.vp, app.mouse.x, app.mouse.y);
    if (edge && this.ctrlHeld) {
      app.view.setHoverEdges(app.index, connectedEdgeSelection(app.index, edge, app.localCamera));
      app.view.setHoverFace(app.index, null);
      return;
    }
    app.view.setHoverEdge(app.index, edge);
    const hit = edge ? null : raycastFaces(app.index, app.ray);
    app.view.setHoverFace(app.index, hit ? hit.faceId : null);
  }

  onPointerDown(app: App, e?: PointerEvent): void {
    if (e) this.ctrlHeld = e.ctrlKey || e.metaKey;
    this.press = { x0: app.mouse.x, y0: app.mouse.y, dragging: false };
  }

  onPointerUp(app: App, e: PointerEvent): void {
    const press = this.press;
    this.press = null;
    app.hideSelectBox();
    if (!press) return;
    const additive = e.shiftKey;
    const connected = e.ctrlKey || e.metaKey;
    this.ctrlHeld = connected;
    const dragged =
      press.dragging || Math.hypot(app.mouse.x - press.x0, app.mouse.y - press.y0) >= DRAG_THRESHOLD;
    if (dragged) {
      const group = app.childGroupInSelectionRect(press.x0, press.y0, app.mouse.x, app.mouse.y);
      if (group) {
        app.selectGroupNode(group.id);
      } else {
        const rect = selectInRect(
          app.model,
          app.index,
          app.localCamera,
          app.vp,
          press.x0,
          press.y0,
          app.mouse.x,
          app.mouse.y,
        );
        app.setSelection(additive ? mergeSelection(app.selection, rect) : rect);
      }
    } else {
      this.clickSelect(app, additive, connected);
    }
    this.updateHover(app);
  }

  private clickSelect(app: App, additive: boolean, connected = false): void {
    const sceneHit = app.pickSceneAt(app.mouse.x, app.mouse.y);
    if (sceneHit.kind === 'child' && sceneHit.group) {
      app.selectGroupNode(sceneHit.group.id, additive);
      return;
    }
    if (sceneHit.kind === 'outside' || sceneHit.kind === 'none') {
      if (app.scene.activeContextPath.length > 1) {
        if (sceneHit.kind === 'outside' || app.isOutsideActiveGroupAt(app.mouse.x, app.mouse.y)) {
          app.exitActiveContext();
        } else if (!additive) {
          app.setSelection(emptySelection());
        }
      } else if (!additive) {
        app.setSelection(emptySelection());
      }
      return;
    }
    const edge = pickEdge(app.model, app.index, app.localCamera, app.vp, app.mouse.x, app.mouse.y);
    if (edge) {
      if (connected) {
        const loop = connectedEdgeSelection(app.index, edge, app.localCamera);
        if (!additive) {
          app.setSelection({ faces: [], edges: loop });
          return;
        }
        app.setSelection(mergeSelection(app.selection, { faces: [], edges: loop }));
        return;
      }
      if (!additive) {
        app.setSelection({ faces: [], edges: [edge] });
        return;
      }
      const key = edgeKey(edge[0], edge[1]);
      const present = app.selection.edges.some(([a, b]) => edgeKey(a, b) === key);
      const edges = present
        ? app.selection.edges.filter(([a, b]) => edgeKey(a, b) !== key)
        : [...app.selection.edges, edge];
      app.setSelection({ faces: [...app.selection.faces], edges });
      return;
    }
    const hit = raycastFaces(app.index, app.ray);
    if (hit) {
      if (!additive) {
        app.setSelection({ faces: [hit.faceId], edges: [] });
        return;
      }
      const present = app.selection.faces.includes(hit.faceId);
      const faces = present
        ? app.selection.faces.filter((id) => id !== hit.faceId)
        : [...app.selection.faces, hit.faceId];
      app.setSelection({ faces, edges: [...app.selection.edges] });
      return;
    }
    if (!additive) app.setSelection(emptySelection());
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    if (e.key === 'Control' || e.key === 'Meta') {
      if (!this.ctrlHeld) {
        this.ctrlHeld = true;
        if (!this.press) this.updateHover(app);
      }
      return false;
    }
    if (e.key !== 'Delete' && e.key !== 'Backspace') return false;
    const sel = app.selection;
    const keys = new Set(sel.edges.map(([a, b]) => edgeKey(a, b)));
    const hasLoose = app.model.looseEdges.some(([a, b]) => keys.has(edgeKey(a, b)));
    if (sel.faces.length === 0 && !hasLoose) return false;
    app.commit('Delete', (m) => {
      for (const id of sel.faces) m.removeFace(id);
      m.looseEdges = m.looseEdges.filter(([a, b]) => !keys.has(edgeKey(a, b)));
    });
    return true;
  }

  onKeyUp(app: App, e: KeyboardEvent): void {
    if (e.key !== 'Control' && e.key !== 'Meta') return;
    if (!this.ctrlHeld) return;
    this.ctrlHeld = false;
    if (!this.press) this.updateHover(app);
  }

  onCancel(app: App): void {
    this.press = null;
    app.hideSelectBox();
    app.setSelection(emptySelection());
  }

  onBlur(app: App): void {
    this.press = null;
    this.ctrlHeld = false;
    app.hideSelectBox();
  }
}
