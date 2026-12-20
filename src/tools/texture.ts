import { Vector3 } from 'three';
import type { App } from '../app';
import { projectToScreen } from '../core/infer';
import { rayPlane } from '../core/indexing';
import { faceMaterial } from '../core/scene';
import {
  faceUvCenter,
  initialUvTransform,
  mapTexturePoint,
  moveUvTransform,
  rotateUvTransform,
  scaleUvTransformAlongAxes,
  skpUvBasis,
  unmapPlanePoint,
  type Vec2,
} from '../core/meshGeometry';
import type { Tool } from './types';

type HandleKind = 'corner' | 'edge' | 'rotate';

interface DragHandle {
  kind: HandleKind;
  point2: Vec2;
  color: string;
  pivotU: number;
  pivotV: number;
  dU: number;
  dV: number;
}

type DragState =
  | {
      kind: 'move';
      startTransform: number[];
      startPlane: Vec2;
    }
  | {
      kind: 'rotate';
      startTransform: number[];
      pivot: Vec2;
      startAngle: number;
    }
  | {
      kind: 'scale';
      startTransform: number[];
      pivotPlane: Vec2;
      dU: number;
      dV: number;
      axisU: Vec2;
      axisV: Vec2;
      pointerOffset: Vec2;
    };

const CORNER_COLOR = '#f59e0b';
const EDGE_COLOR = '#38bdf8';
const ROTATE_COLOR = '#22c55e';
const HANDLE_HIT_RADIUS = 12;
const ROTATE_SNAP_STEP = Math.PI / 12;
const ROTATE_SNAP_TOLERANCE = (Math.PI / 180) * 3;

export class TextureTool implements Tool {
  readonly id = 'texture';
  readonly name = 'Position Texture';
  readonly measurementLabel = null;
  readonly hint =
    'Drag a corner handle to scale the texture, or an edge midpoint to stretch it. Drag inside the tile to move it. Drag the green handle to rotate. Press Enter to keep the new position, or Esc to cancel.';

  private faceId: number | null = null;
  private materialId: string | null = null;
  private returnTool = 'select';
  private tileWidth = 1;
  private tileHeight = 1;
  private normal = new Vector3(0, 0, 1);
  private origin = new Vector3();
  private basis = skpUvBasis(new Vector3(0, 0, 1));
  private tileMinU = 0;
  private tileMaxU = 1;
  private tileMinV = 0;
  private tileMaxV = 1;
  private initial: number[] = [];
  private current: number[] | null = null;
  private drag: DragState | null = null;
  private label = '';

  activate(): void {
    this.resetState();
  }

  deactivate(app: App): void {
    this.resetState();
    this.clearPreview(app);
    app.view.canvas.style.cursor = '';
  }

  /** Start positioning the texture on a face. Returns false if it has none. */
  begin(app: App, faceId: number, returnTool: string): boolean {
    this.clearPreview(app);
    const face = app.model.faces.get(faceId);
    if (!face) return false;
    const materialId = faceMaterial(face, app.scene.activeGroup);
    const entry = materialId ? app.palette.entries.get(materialId) : null;
    if (!entry || entry.kind !== 'texture') return false;
    const normal = app.model.faceNormal(face);
    if (normal.lengthSq() < 1e-12) return false;
    this.faceId = faceId;
    this.materialId = materialId;
    this.returnTool = returnTool && returnTool !== 'texture' ? returnTool : 'select';
    this.normal = normal.clone().normalize();
    this.basis = skpUvBasis(this.normal);
    const outer = face.loops[0] ?? [];
    this.origin = outer.length > 0 ? app.model.position(outer[0]) : new Vector3();
    this.tileWidth = Math.max(entry.tileWidth, 1e-6);
    this.tileHeight = Math.max(entry.tileHeight, 1e-6);
    const center = faceUvCenter(app.model, face, this.normal);
    this.current = initialUvTransform(face, this.normal);
    this.initial = this.current.slice();
    const tex = unmapPlanePoint(this.current, center.x, center.y);
    // Center one texture tile on the face center so its handles start around
    // the face instead of sitting on a grid corner.
    this.tileMinU = tex.x - this.tileWidth / 2;
    this.tileMaxU = tex.x + this.tileWidth / 2;
    this.tileMinV = tex.y - this.tileHeight / 2;
    this.tileMaxV = tex.y + this.tileHeight / 2;
    this.drag = null;
    this.label = '';
    this.applyPreview(app);
    return true;
  }

  private resetState(): void {
    this.faceId = null;
    this.materialId = null;
    this.returnTool = 'select';
    this.current = null;
    this.initial = [];
    this.drag = null;
    this.label = '';
  }

  private clearPreview(app: App): void {
    app.view.clearTexturePreview();
    app.hideTip();
  }

  private pointerPlane(app: App): Vec2 | null {
    if (this.faceId === null) return null;
    const hit = rayPlane(app.ray, this.origin, this.normal);
    if (!hit) return null;
    return { x: hit.point.dot(this.basis.xr), y: hit.point.dot(this.basis.yr) };
  }

  private planeToLocal(p: Vec2): Vector3 {
    const ox = this.origin.dot(this.basis.xr);
    const oy = this.origin.dot(this.basis.yr);
    return this.origin
      .clone()
      .addScaledVector(this.basis.xr, p.x - ox)
      .addScaledVector(this.basis.yr, p.y - oy);
  }

  private tileCorners(transform: number[]): { p00: Vec2; p10: Vec2; p11: Vec2; p01: Vec2 } {
    const { tileMinU: u0, tileMaxU: u1, tileMinV: v0, tileMaxV: v1 } = this;
    return {
      p00: mapTexturePoint(transform, u0, v0),
      p10: mapTexturePoint(transform, u1, v0),
      p11: mapTexturePoint(transform, u1, v1),
      p01: mapTexturePoint(transform, u0, v1),
    };
  }

  private buildHandles(transform: number[]): DragHandle[] {
    const { tileMinU: u0, tileMaxU: u1, tileMinV: v0, tileMaxV: v1 } = this;
    const w = u1 - u0;
    const h = v1 - v0;
    const midU = (u0 + u1) / 2;
    const midV = (v0 + v1) / 2;
    const handle = (
      kind: HandleKind,
      tu: number,
      tv: number,
      pivotU: number,
      pivotV: number,
      dU: number,
      dV: number,
      color: string,
    ): DragHandle => ({
      kind,
      point2: mapTexturePoint(transform, tu, tv),
      color,
      pivotU,
      pivotV,
      dU,
      dV,
    });
    const handles: DragHandle[] = [
      handle('corner', u0, v0, u1, v1, -w, -h, CORNER_COLOR),
      handle('corner', u1, v0, u0, v1, w, -h, CORNER_COLOR),
      handle('corner', u1, v1, u0, v0, w, h, CORNER_COLOR),
      handle('corner', u0, v1, u1, v0, -w, h, CORNER_COLOR),
      handle('edge', u1, midV, u0, midV, w, 0, EDGE_COLOR),
      handle('edge', u0, midV, u1, midV, -w, 0, EDGE_COLOR),
      handle('edge', midU, v1, midU, v0, 0, h, EDGE_COLOR),
      handle('edge', midU, v0, midU, v1, 0, -h, EDGE_COLOR),
    ];
    const center = mapTexturePoint(transform, midU, midV);
    const topMid = mapTexturePoint(transform, midU, v1);
    const bottomMid = mapTexturePoint(transform, midU, v0);
    const leftMid = mapTexturePoint(transform, u0, midV);
    const rightMid = mapTexturePoint(transform, u1, midV);
    const heightPlane = Math.hypot(topMid.x - bottomMid.x, topMid.y - bottomMid.y);
    const widthPlane = Math.hypot(rightMid.x - leftMid.x, rightMid.y - leftMid.y);
    let dirX = topMid.x - center.x;
    let dirY = topMid.y - center.y;
    const dirLen = Math.hypot(dirX, dirY);
    if (dirLen < 1e-9) {
      dirX = 0;
      dirY = 1;
    } else {
      dirX /= dirLen;
      dirY /= dirLen;
    }
    const offset = Math.max(1e-4, Math.min(widthPlane, heightPlane) * 0.3);
    handles.push({
      kind: 'rotate',
      point2: { x: center.x + dirX * offset, y: center.y + dirY * offset },
      color: ROTATE_COLOR,
      pivotU: center.x,
      pivotV: center.y,
      dU: 0,
      dV: 0,
    });
    return handles;
  }

  private applyPreview(app: App): void {
    if (this.faceId === null || !this.current) {
      app.view.clearTexturePreview();
      return;
    }
    const transform = this.current;
    app.view.setTexturePreview(
      app.index,
      this.faceId,
      transform,
      this.tileWidth,
      this.tileHeight,
      this.materialId,
    );
    const handles = this.buildHandles(transform);
    const corners = this.tileCorners(transform);
    const line: number[] = [];
    const pushLine = (a: Vec2, b: Vec2) => {
      const pa = this.planeToLocal(a);
      const pb = this.planeToLocal(b);
      line.push(pa.x, pa.y, pa.z, pb.x, pb.y, pb.z);
    };
    pushLine(corners.p00, corners.p10);
    pushLine(corners.p10, corners.p11);
    pushLine(corners.p11, corners.p01);
    pushLine(corners.p01, corners.p00);
    const rotateHandle = handles[handles.length - 1];
    const topMid = mapTexturePoint(
      transform,
      (this.tileMinU + this.tileMaxU) / 2,
      this.tileMaxV,
    );
    pushLine(topMid, rotateHandle.point2);
    app.view.setPreviewLines(line);
    app.view.setTextureHandles(
      handles.map((h) => ({ point: this.planeToLocal(h.point2), color: h.color })),
    );
  }

  private hitHandle(app: App): DragHandle | null {
    if (!this.current) return null;
    const handles = this.buildHandles(this.current);
    let best: DragHandle | null = null;
    let bestDistance = HANDLE_HIT_RADIUS;
    for (const handle of handles) {
      const world = this.planeToLocal(handle.point2);
      const screen = projectToScreen(world, app.localCamera, app.vp);
      if (!Number.isFinite(screen.x) || !Number.isFinite(screen.y)) continue;
      const distance = Math.hypot(screen.x - app.mouse.x, screen.y - app.mouse.y);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = handle;
      }
    }
    return best;
  }

  private updateCursor(app: App, plane: Vec2 | null): void {
    if (!plane) {
      app.view.canvas.style.cursor = '';
      return;
    }
    const handle = this.hitHandle(app);
    app.view.canvas.style.cursor = handle ? 'grab' : 'move';
  }

  onMove(app: App): void {
    if (this.faceId === null || !this.current) return;
    const plane = this.pointerPlane(app);
    if (this.drag) {
      if (plane) this.updateDrag(app, plane);
      return;
    }
    this.updateCursor(app, plane);
  }

  onPointerDown(app: App): void {
    if (this.faceId === null || !this.current) return;
    const plane = this.pointerPlane(app);
    if (!plane) return;
    const handle = this.hitHandle(app);
    const startTransform = this.current.slice();
    if (!handle) {
      this.drag = { kind: 'move', startTransform, startPlane: plane };
      this.label = '';
    } else if (handle.kind === 'rotate') {
      const pivot = mapTexturePoint(
        startTransform,
        (this.tileMinU + this.tileMaxU) / 2,
        (this.tileMinV + this.tileMaxV) / 2,
      );
      this.drag = {
        kind: 'rotate',
        startTransform,
        pivot,
        startAngle: Math.atan2(plane.y - pivot.y, plane.x - pivot.x),
      };
      this.label = '';
    } else {
      const corners = this.tileCorners(startTransform);
      const axisU = {
        x: (corners.p10.x - corners.p00.x) / this.tileWidth,
        y: (corners.p10.y - corners.p00.y) / this.tileWidth,
      };
      const axisV = {
        x: (corners.p01.x - corners.p00.x) / this.tileHeight,
        y: (corners.p01.y - corners.p00.y) / this.tileHeight,
      };
      const pivotPlane = mapTexturePoint(startTransform, handle.pivotU, handle.pivotV);
      this.drag = {
        kind: 'scale',
        startTransform,
        pivotPlane,
        dU: handle.dU,
        dV: handle.dV,
        axisU,
        axisV,
        pointerOffset: { x: plane.x - handle.point2.x, y: plane.y - handle.point2.y },
      };
      this.label = '';
    }
    app.view.canvas.style.cursor = 'grabbing';
  }

  private updateDrag(app: App, plane: Vec2): void {
    const drag = this.drag;
    if (!drag) return;
    if (drag.kind === 'move') {
      const dx = plane.x - drag.startPlane.x;
      const dy = plane.y - drag.startPlane.y;
      this.current = moveUvTransform(drag.startTransform, dx, dy);
      this.label = '';
    } else if (drag.kind === 'rotate') {
      let angle =
        Math.atan2(plane.y - drag.pivot.y, plane.x - drag.pivot.x) - drag.startAngle;
      angle = Math.atan2(Math.sin(angle), Math.cos(angle));
      const snapped = Math.round(angle / ROTATE_SNAP_STEP) * ROTATE_SNAP_STEP;
      if (Math.abs(angle - snapped) < ROTATE_SNAP_TOLERANCE) angle = snapped;
      this.current = rotateUvTransform(drag.startTransform, angle, drag.pivot.x, drag.pivot.y);
      const degrees = Math.round((angle * 180) / Math.PI);
      this.label = `Rotate ${degrees}°`;
    } else {
      const qx = plane.x - drag.pointerOffset.x;
      const qy = plane.y - drag.pointerOffset.y;
      const dx = qx - drag.pivotPlane.x;
      const dy = qy - drag.pivotPlane.y;
      const { axisU: u, axisV: v } = drag;
      const det = u.x * v.y - v.x * u.y;
      if (Math.abs(det) < 1e-12) return;
      const a = (dx * v.y - dy * v.x) / det;
      const b = (u.x * dy - u.y * dx) / det;
      let scaleU = 1;
      let scaleV = 1;
      if (drag.dV === 0 && drag.dU !== 0) {
        scaleU = a / drag.dU;
      } else if (drag.dU === 0 && drag.dV !== 0) {
        scaleV = b / drag.dV;
      } else {
        const denom = drag.dU * drag.dU + drag.dV * drag.dV;
        const uniform = denom > 1e-12 ? (a * drag.dU + b * drag.dV) / denom : 1;
        scaleU = uniform;
        scaleV = uniform;
      }
      const clampScale = (value: number) =>
        Math.max(0.05, Math.min(50, Number.isFinite(value) ? value : 1));
      scaleU = clampScale(scaleU);
      scaleV = clampScale(scaleV);
      this.current = scaleUvTransformAlongAxes(
        drag.startTransform,
        scaleU,
        scaleV,
        drag.pivotPlane.x,
        drag.pivotPlane.y,
        u,
        v,
      );
      if (drag.dV === 0) this.label = `Width ${Math.round(scaleU * 100)}%`;
      else if (drag.dU === 0) this.label = `Height ${Math.round(scaleV * 100)}%`;
      else this.label = `Scale ${Math.round(scaleU * 100)}%`;
    }
    this.applyPreview(app);
    if (this.label) app.showTip(this.label);
    else app.hideTip();
  }

  onPointerUp(app: App): void {
    if (!this.drag) return;
    this.drag = null;
    this.label = '';
    app.hideTip();
    const plane = this.pointerPlane(app);
    this.updateCursor(app, plane);
  }

  private sameTransform(a: readonly number[], b: readonly number[]): boolean {
    if (a.length < 9 || b.length < 9) return false;
    for (let i = 0; i < 9; i++) {
      if (Math.abs(a[i] - b[i]) > 1e-7) return false;
    }
    return true;
  }

  private finish(app: App): void {
    const faceId = this.faceId;
    const transform = this.current;
    if (faceId === null || transform === null) return;
    const changed = !this.sameTransform(this.initial, transform);
    const returnTool = this.returnTool;
    this.resetState();
    this.clearPreview(app);
    app.view.canvas.style.cursor = '';
    if (changed) {
      app.commit('Position Texture', (model) => {
        const face = model.faces.get(faceId);
        if (face) {
          face.uvTransform = transform.slice();
          face.uvAuto = false;
        }
      });
    }
    app.setTool(returnTool && app.tools[returnTool] ? returnTool : 'select');
  }

  onKeyDown(app: App, e: KeyboardEvent): boolean {
    if (e.key === 'Enter') {
      this.finish(app);
      return true;
    }
    if (e.key === 'Escape') {
      this.onCancel(app);
      return true;
    }
    return false;
  }

  onCancel(app: App): void {
    if (this.faceId === null) return;
    const returnTool = this.returnTool;
    this.resetState();
    this.clearPreview(app);
    app.view.canvas.style.cursor = '';
    app.setTool(returnTool && app.tools[returnTool] ? returnTool : 'select');
  }

  onBlur(app: App): void {
    this.drag = null;
    this.label = '';
    app.hideTip();
  }
}
