import { Vector3 } from 'three';
import type { App } from '../app';
import { followMe } from '../core/follow';
import { edgeHidden, ModelIndex, raycastFaces, type EdgeRec } from '../core/indexing';
import { edgeKey } from '../core/model';
import { pickEdge } from '../core/selection';
import type { Tool } from './types';

type EdgePair = [number, number];

const MAX_GAP_EDGES = 64;
const SMOOTH_TURN_COS = 0.9;

export class FollowTool implements Tool {
  readonly id = 'follow';
  readonly name = 'Follow Me';
  readonly measurementLabel = null;
  readonly hint =
    'Click a profile face, then move the mouse along connected edge lines to preview the sweep. Click again to finish. You can also drag along edges or select path edges first and click the profile face. Esc cancels.';

  private hoverFaceId: number | null = null;
  private profileId: number | null = null;
  private hoverEdgeKey: string | null = null;
  private pathEdges: EdgePair[] = [];
  private pathVertices: number[] = [];
  private pathKeys = new Set<string>();
  private pathClosed = false;

  activate(app: App): void {
    this.reset(app);
    const sel = app.selection;
    if (
      sel.edges.length === 0 &&
      sel.faces.length === 1 &&
      app.model.faces.has(sel.faces[0])
    ) {
      this.profileId = sel.faces[0];
    }
  }

  deactivate(app: App): void {
    this.reset(app);
  }

  private reset(app: App): void {
    this.profileId = null;
    this.hoverFaceId = null;
    this.clearPath();
    this.clearPathPreview(app);
    app.view.setHoverFace(app.index, null);
  }

  private clearPath(): void {
    this.pathEdges = [];
    this.pathVertices = [];
    this.pathKeys.clear();
    this.pathClosed = false;
  }

  private isProfileEdge(index: ModelIndex, edge: EdgePair): boolean {
    const rec = index.edges.get(edgeKey(edge[0], edge[1]));
    return !!rec && this.profileId !== null && rec.faces.includes(this.profileId);
  }

  private edgeUnderCursor(app: App): EdgePair | null {
    return pickEdge(app.model, app.index, app.localCamera, app.vp, app.mouse.x, app.mouse.y);
  }

  /** Run one trial sweep on a clone; the original model does not change. */
  private preflight(app: App, profileId: number, edges: EdgePair[]) {
    const trial = app.model.clone();
    const check = followMe(trial, profileId, edges);
    return check.ok ? { trial, error: null } : { trial, error: check.error };
  }

  /** Preflight one sweep and show its ghost preview. */
  private showPreview(app: App, profileId: number, edges: EdgePair[]): void {
    app.view.setGhost(null);
    const { trial, error } = this.preflight(app, profileId, edges);
    if (error) return;
    app.view.setGhost(new ModelIndex(trial));
  }

  /**
   * Add one edge to the traced path. The edge must touch an end of the path.
   * When it joins both ends, the path closes. Returns false when it does not fit.
   */
  private addPathEdge(edge: EdgePair): boolean {
    const key = edgeKey(edge[0], edge[1]);
    if (this.pathKeys.has(key) || this.pathClosed) return false;
    if (this.pathEdges.length === 0) {
      this.pathEdges.push(edge);
      this.pathVertices = [edge[0], edge[1]];
      this.pathKeys.add(key);
      return true;
    }
    const [a, b] = edge;
    const start = this.pathVertices[0];
    const end = this.pathVertices[this.pathVertices.length - 1];
    const hasA = this.pathVertices.includes(a);
    const hasB = this.pathVertices.includes(b);
    if ((a === end && b === start) || (a === start && b === end)) {
      this.pathEdges.push(edge);
      this.pathKeys.add(key);
      this.pathClosed = true;
      return true;
    }
    if (a === end && !hasB) {
      this.pathVertices.push(b);
    } else if (b === end && !hasA) {
      this.pathVertices.push(a);
    } else if (a === start && !hasB) {
      this.pathVertices.unshift(b);
    } else if (b === start && !hasA) {
      this.pathVertices.unshift(a);
    } else {
      return false;
    }
    this.pathEdges.push(edge);
    this.pathKeys.add(key);
    return true;
  }

  private clearPathPreview(app: App): void {
    this.hoverEdgeKey = null;
    app.view.setGhost(null);
    app.view.setHoverEdge(app.index, null);
  }

  private updateFaceHover(app: App): void {
    const hit = raycastFaces(app.index, app.ray);
    const id = hit ? hit.faceId : null;
    if (id !== this.hoverFaceId) {
      this.hoverFaceId = id;
      app.view.setHoverFace(app.index, id);
    }
  }

  /**
   * On a simple chain or closed loop of edges, fill the short gap between the
   * path end and the hovered edge. This keeps the trace going when the mouse
   * skips edges, such as the small segments of an arc.
   */
  private extendPathToEdge(app: App, edge: EdgePair): boolean {
    const profileId = this.profileId;
    if (profileId === null || this.pathEdges.length === 0 || this.pathClosed) return false;
    const key = edgeKey(edge[0], edge[1]);
    if (this.pathKeys.has(key)) return false;
    const edges = app.index.edgeList.filter(
      (e) => !edgeHidden(app.index, e) && !e.faces.includes(profileId),
    );
    const hovered = edges.find((e) => e.key === key);
    if (!hovered) return false;
    const adj = new Map<number, EdgeRec[]>();
    const add = (v: number, e: EdgeRec): void => {
      const list = adj.get(v);
      if (list) list.push(e);
      else adj.set(v, [e]);
    };
    for (const e of edges) {
      add(e.a, e);
      add(e.b, e);
    }
    const component = new Set<string>([key]);
    const seen = new Set<number>([hovered.a, hovered.b]);
    const stack = [hovered.a, hovered.b];
    while (stack.length > 0) {
      const v = stack.pop()!;
      for (const e of adj.get(v) ?? []) {
        component.add(e.key);
        const other = e.a === v ? e.b : e.a;
        if (!seen.has(other)) {
          seen.add(other);
          stack.push(other);
        }
      }
    }
    const degrees = [...seen].map((v) => adj.get(v)?.length ?? 0);
    if (degrees.some((d) => d < 1)) return false;
    const path = this.pathVertices;
    if (path.length < 2) return false;
    const targets = new Set([hovered.a, hovered.b]);
    let best: EdgePair[] | null = null;

    if (degrees.every((d) => d === 2)) {
      // Simple closed loop: fill the gap in either direction.
      for (const start of [path[path.length - 1], path[0]]) {
        const prev = new Map<number, { from: number; edge: EdgePair }>();
        prev.set(start, { from: -1, edge: [-1, -1] });
        const queue = [start];
        let found: number | null = null;
        for (let qi = 0; qi < queue.length && found === null; qi++) {
          const cur = queue[qi];
          if (cur !== start && targets.has(cur)) {
            found = cur;
            break;
          }
          for (const e of adj.get(cur) ?? []) {
            if (!component.has(e.key) || this.pathKeys.has(e.key)) continue;
            const other = e.a === cur ? e.b : e.a;
            if (prev.has(other)) continue;
            prev.set(other, { from: cur, edge: [e.a, e.b] });
            queue.push(other);
          }
        }
        if (found === null) continue;
        const chain: EdgePair[] = [];
        let cur = found;
        while (cur !== start) {
          const p = prev.get(cur)!;
          chain.push(p.edge);
          cur = p.from;
        }
        chain.reverse();
        if (chain.length <= MAX_GAP_EDGES && (!best || chain.length < best.length)) best = chain;
      }
    } else {
      // Open path, possibly with branches at arc corners: follow only smooth
      // turns from a path end. Do not jump across a sharp corner to a far edge.
      const starts = [
        {
          vertex: path[path.length - 1],
          dir: app.model.position(path[path.length - 1]).sub(app.model.position(path[path.length - 2])),
        },
        {
          vertex: path[0],
          dir: app.model.position(path[0]).sub(app.model.position(path[1])),
        },
      ];
      for (const spec of starts) {
        if (spec.dir.lengthSq() < 1e-12) continue;
        spec.dir.normalize();
        const seenDirected = new Set<string>();
        const queue: Array<{ vertex: number; dir: Vector3; chain: EdgePair[]; visited: Set<number> }> = [
          { vertex: spec.vertex, dir: spec.dir, chain: [], visited: new Set([spec.vertex]) },
        ];
        let found: EdgePair[] | null = null;
        for (let qi = 0; qi < queue.length && !found; qi++) {
          const cur = queue[qi];
          if (cur.chain.length > 0 && targets.has(cur.vertex)) {
            found = cur.chain;
            break;
          }
          if (cur.chain.length >= MAX_GAP_EDGES) continue;
          for (const e of adj.get(cur.vertex) ?? []) {
            if (!component.has(e.key) || this.pathKeys.has(e.key)) continue;
            const other = e.a === cur.vertex ? e.b : e.a;
            if (cur.visited.has(other)) continue;
            const step = app.model.position(other).sub(app.model.position(cur.vertex));
            const len = step.length();
            if (len < 1e-9) continue;
            step.multiplyScalar(1 / len);
            if (step.dot(cur.dir) < SMOOTH_TURN_COS) continue;
            const directedKey = `${cur.vertex}>${other}`;
            if (seenDirected.has(directedKey)) continue;
            seenDirected.add(directedKey);
            const visited = new Set(cur.visited);
            visited.add(other);
            queue.push({ vertex: other, dir: step, chain: [...cur.chain, [e.a, e.b]], visited });
          }
        }
        if (found && (!best || found.length < best.length)) best = found;
      }
    }
    if (!best) return false;
    let added = false;
    for (const e of best) if (this.addPathEdge(e)) added = true;
    if (this.addPathEdge(edge)) added = true;
    return added;
  }

  /** Trace the hovered edge onto the path and update its preview. */
  private updatePathHover(app: App): void {
    if (this.hoverFaceId !== null) {
      this.hoverFaceId = null;
      app.view.setHoverFace(app.index, null);
    }
    const profileId = this.profileId;
    if (profileId === null) return;
    const edge = this.edgeUnderCursor(app);
    const key = edge ? edgeKey(edge[0], edge[1]) : null;
    if (key === this.hoverEdgeKey) return;
    this.hoverEdgeKey = key;
    if (!edge) {
      app.view.setHoverEdge(app.index, null);
      return;
    }
    const profileEdge = this.isProfileEdge(app.index, edge);
    app.view.setHoverEdge(app.index, profileEdge ? null : edge);
    if (profileEdge) return;
    if (!this.addPathEdge(edge) && !this.extendPathToEdge(app, edge)) return;
    this.showPreview(app, profileId, this.pathEdges);
  }

  onMove(app: App): void {
    if (this.profileId !== null && !app.model.faces.has(this.profileId)) {
      this.profileId = null;
      this.clearPath();
    }
    if (this.profileId !== null) {
      this.updatePathHover(app);
      return;
    }
    this.clearPathPreview(app);
    this.updateFaceHover(app);
  }

  /** Preflight and commit one sweep. */
  private sweep(app: App, faceId: number, edges: EdgePair[]): boolean {
    const { error } = this.preflight(app, faceId, edges);
    if (error) {
      app.flash(error);
      return false;
    }
    const changed = app.commit('Follow Me', (m) => {
      followMe(m, faceId, edges);
    });
    if (!changed) app.flash('Could not sweep the profile along the path.');
    return changed;
  }

  onPointerDown(app: App): void {
    const profileId = this.profileId;
    if (profileId !== null) {
      this.updatePathHover(app);
      if (this.pathEdges.length === 0) {
        app.flash('Hover over a connected line or loop first.');
      }
      return;
    }

    const selectedEdges = app.selection.edges;
    if (selectedEdges.length > 0) {
      const hit = raycastFaces(app.index, app.ray);
      if (!hit) {
        app.flash('Click the profile face.');
        return;
      }
      if (this.sweep(app, hit.faceId, selectedEdges)) {
        this.reset(app);
        return;
      }
      this.hoverFaceId = null;
      app.view.setHoverFace(app.index, null);
      return;
    }

    // No path edges are selected yet: click the profile face first.
    const hit = raycastFaces(app.index, app.ray);
    if (!hit) {
      app.flash('Click a profile face, or select path edges with Select first.');
      return;
    }
    this.profileId = hit.faceId;
    this.hoverFaceId = null;
    app.view.setHoverFace(app.index, null);
    app.setSelection({ faces: [hit.faceId], edges: [] });
    this.clearPathPreview(app);
  }

  onPointerUp(app: App): void {
    const profileId = this.profileId;
    if (profileId === null || this.pathEdges.length === 0) return;
    const edges = this.pathEdges.map(([a, b]): EdgePair => [a, b]);
    if (this.sweep(app, profileId, edges)) {
      this.reset(app);
      return;
    }
    this.clearPath();
    this.clearPathPreview(app);
  }

  onCancel(app: App): void {
    this.reset(app);
  }

  onBlur(app: App): void {
    this.hoverFaceId = null;
    this.clearPath();
    app.view.setHoverFace(app.index, null);
    this.clearPathPreview(app);
  }
}
