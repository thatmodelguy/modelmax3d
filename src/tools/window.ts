import type { App } from '../app';
import { ModelIndex } from '../core/indexing';
import { Model } from '../core/model';
import { mergeModelInto, type SceneNode } from '../core/scene';
import {
  DEFAULT_WINDOW_PARAMS,
  buildWindowModel,
  clampWindowParams,
  insertWindowComponent,
  resolveWindowComponent,
  resolveWindowFace,
  updateWindowComponent,
  windowParamsFromNode,
  type WindowBasis,
  type WindowParams,
} from '../core/window';
import type { Tool } from './types';

type WindowTarget =
  | { mode: 'create'; contextId: number; faceId: number; basis: WindowBasis }
  | { mode: 'edit'; contextId: number; nodeId: number; basis: WindowBasis };

/** Place a parametric window component on a face, or edit a placed window component. */
export class WindowTool implements Tool {
  readonly id = 'window';
  readonly name = 'Window';
  readonly measurementLabel = null;
  readonly hint =
    'Select a rectangular face or a placed window component, or click one in the model. Change the settings in the Window panel, then click Apply. Esc cancels.';

  private params: WindowParams = { ...DEFAULT_WINDOW_PARAMS };
  private target: WindowTarget | null = null;

  get currentParams(): WindowParams {
    return { ...this.params };
  }

  activate(app: App): void {
    this.target = null;
    app.view.setHoverFace(app.index, null);
  }

  deactivate(app: App): void {
    this.resetTarget(app);
  }

  /** Start from a selected face, or from a selected placed window component. */
  beginFromSelection(app: App): void {
    if (this.target) return;
    if (app.scene.activeGroup.isLocked) {
      app.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    const selectedId = app.selectedGroupId;
    if (typeof selectedId === 'number') {
      const node = app.scene.findGroup(selectedId);
      if (node && windowParamsFromNode(node)) {
        this.beginEdit(app, node.id);
        return;
      }
    }
    const faces = app.selection.faces;
    if (faces.length > 1) {
      app.flash('Select one rectangular face for the window.');
      return;
    }
    if (faces.length !== 1) return;
    const faceId = faces[0];
    const resolved = resolveWindowFace(app.scene.activeGroup.mesh, faceId);
    if (!resolved.ok) {
      app.flash(resolved.error);
      return;
    }
    this.beginTarget(app, faceId, resolved.basis);
  }

  private beginTarget(app: App, faceId: number, basis: WindowBasis): void {
    this.target = { mode: 'create', contextId: app.scene.activeGroup.id, faceId, basis };
    this.params = clampWindowParams(this.params, basis.width, basis.height);
    app.setSelection({ faces: [], edges: [] });
    app.view.setHoverFace(app.index, null);
    app.hideSnap();
    app.hideTip();
    app.showWindowPanel(this.params, basis.width, basis.height);
    this.refreshPreview(app);
    app.showHint('Change the window settings, then click Apply. Esc cancels.');
  }

  /** Reopen the Window panel for an existing placed window component. */
  private beginEdit(app: App, nodeId: number): void {
    if (this.target) return;
    const active = app.scene.activeGroup;
    const node = app.scene.findGroup(nodeId);
    if (!node || node.parent?.id !== active.id) return;
    const raw = windowParamsFromNode(node);
    if (!raw) return;
    if (active.isLocked) {
      app.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    if (node.isLocked) {
      app.flash('This component is locked. Unlock it in the Groups panel.');
      return;
    }
    const resolved = resolveWindowComponent(node);
    if (!resolved) {
      app.flash('This component cannot be edited as a window.');
      return;
    }
    const { basis } = resolved;
    this.target = { mode: 'edit', contextId: active.id, nodeId, basis };
    this.params = clampWindowParams(raw, basis.width, basis.height);
    app.view.setHoverFace(app.index, null);
    app.hideSnap();
    app.hideTip();
    app.showWindowPanel(this.params, basis.width, basis.height, true);
    this.refreshPreview(app);
    app.showHint('Edit the window settings, then click Apply. Esc cancels.');
  }

  private resetTarget(app: App): void {
    this.target = null;
    app.view.setGhost(null);
    app.view.setHoverFace(app.index, null);
    app.hideWindowPanel();
    app.hideSnap();
    app.hideTip();
  }

  private refreshPreview(app: App): void {
    const target = this.target;
    if (!target) return;
    const active = app.scene.activeGroup;
    if (active.id !== target.contextId) {
      this.resetTarget(app);
      return;
    }
    let transform = target.basis.transform;
    if (target.mode === 'create') {
      if (!active.mesh.faces.has(target.faceId)) {
        this.resetTarget(app);
        return;
      }
    } else {
      const node = app.scene.findGroup(target.nodeId);
      if (!node || node.parent?.id !== active.id || !windowParamsFromNode(node)) {
        this.resetTarget(app);
        return;
      }
      transform = node.localTransform;
    }
    const preview = new Model();
    mergeModelInto(
      preview,
      buildWindowModel(this.params, target.basis.width, target.basis.height),
      transform,
    );
    preview.prune();
    app.view.setGhost(new ModelIndex(preview));
  }

  /** Update the live parameters from the panel. */
  setParams(app: App, raw: Partial<WindowParams>, syncDisplay: boolean): void {
    const basis = this.target?.basis ?? null;
    this.params = clampWindowParams(raw, basis?.width ?? 48, basis?.height ?? 48);
    if (syncDisplay) app.syncWindowPanelValues(this.params);
    if (basis) this.refreshPreview(app);
  }

  /** Finalize the window in one atomic scene command. */
  commit(app: App): number | null {
    const target = this.target;
    if (!target) return null;
    if (app.scene.activeGroup.id !== target.contextId) {
      this.resetTarget(app);
      return null;
    }
    const params = clampWindowParams(this.params, target.basis.width, target.basis.height);
    if (target.mode === 'create') {
      let nodeId: number | null = null;
      const faceId = target.faceId;
      const contextId = target.contextId;
      const changed = app.commitScene('Window', (scene) => {
        const parent = scene.findGroup(contextId);
        if (!parent || parent.isLocked || !parent.visible || !parent.mesh.faces.has(faceId)) return;
        const result = insertWindowComponent(scene, parent, faceId, params);
        if (result) nodeId = result.node.id;
      });
      this.resetTarget(app);
      if (!changed || nodeId === null) return null;
      return nodeId;
    }
    let editedId: number | null = null;
    const nodeId = target.nodeId;
    const contextId = target.contextId;
    app.commitScene('Edit Window', (scene) => {
      const parent = scene.findGroup(contextId);
      const node = scene.findGroup(nodeId);
      if (!parent || !node || node.parent?.id !== parent.id) return;
      if (parent.isLocked || !parent.visible || node.isLocked) return;
      const result = updateWindowComponent(scene, nodeId, params);
      if (result) editedId = result.node.id;
    });
    this.resetTarget(app);
    return editedId;
  }

  cancelPreview(app: App): void {
    this.resetTarget(app);
    app.showHint(this.hint);
  }

  private pickWindowChild(app: App): SceneNode | null {
    if (!app.mouse || typeof app.pickChildGroup !== 'function') return null;
    const child = app.pickChildGroup(app.mouse.x, app.mouse.y);
    return child && windowParamsFromNode(child) ? child : null;
  }

  onMove(app: App): void {
    if (this.target) return;
    if (this.pickWindowChild(app)) {
      app.view.setHoverFace(app.index, null);
      app.hideSnap();
      return;
    }
    const snap = app.snap();
    const localFaceId =
      snap && snap.faceId !== null ? app.activeFaceIdForSnap(snap.faceId) : null;
    app.view.setHoverFace(app.index, localFaceId);
    app.showSnap(snap);
  }

  onPointerDown(app: App): void {
    if (this.target) return;
    if (app.scene.activeGroup.isLocked) {
      app.flash('This group is locked. Unlock it in the Groups panel.');
      return;
    }
    const windowNode = this.pickWindowChild(app);
    if (windowNode) {
      this.beginEdit(app, windowNode.id);
      return;
    }
    const snap = app.snap();
    if (!snap || snap.faceId === null) {
      app.flash('Click a rectangular face or a window.');
      return;
    }
    const faceId = app.activeFaceIdForSnap(snap.faceId);
    if (faceId === null) {
      app.flash('Click a rectangular face or a window.');
      return;
    }
    const resolved = resolveWindowFace(app.scene.activeGroup.mesh, faceId);
    if (!resolved.ok) {
      app.flash(resolved.error);
      return;
    }
    this.beginTarget(app, faceId, resolved.basis);
  }

  onCancel(app: App): void {
    this.cancelPreview(app);
  }
}
