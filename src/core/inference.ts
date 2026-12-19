import { PerspectiveCamera, Ray, Vector3 } from 'three';
import {
  isKeyPointSnap,
  projectToScreen,
  type SnapGuideLine,
  type SnapKind,
  type SnapResult,
  type Viewport,
} from './infer';
import { closestLineToRay } from './indexing';

/** Time in milliseconds that a hovered key point must stay still to wake an anchor. */
export const HOVER_ANCHOR_MS = 450;
/** Maximum number of remembered inference anchors (oldest is dropped first). */
export const MAX_INFERENCE_ANCHORS = 3;
/** Screen distance in pixels for snapping to an alignment line. */
export const ALIGNMENT_SNAP_PX = 10;
/** Screen distance in pixels for snapping to a two-anchor intersection. */
export const INTERSECTION_SNAP_PX = 12;

/** True when an alignment snap wins over a base snap. Grid and key points win over axis guides. */
export function acceptsAlignmentSnap(
  aligned: SnapResult | null | undefined,
  baseKind: SnapKind | null,
  gridSnap = false,
): aligned is SnapResult {
  if (!aligned || gridSnap) return false;
  return aligned.kind === 'intersection' || baseKind === null || !isKeyPointSnap(baseKind);
}

export const AXIS_COLORS = {
  x: '#ef4444',
  y: '#22c55e',
  z: '#3b82f6',
  edge: '#ec4899',
} as const;

export type AnchorKind = 'endpoint' | 'midpoint' | 'intersection';
export type AlignmentAxis = 'x' | 'y' | 'z' | 'local-x' | 'local-y' | 'local-z' | 'edge';

export interface AxisDirections {
  x: Vector3;
  y: Vector3;
  z: Vector3;
}

export interface InferenceAnchor {
  id: number;
  /** Anchor point in world space. */
  point: Vector3;
  kind: AnchorKind;
  /** Active container local axes in world space when inside a group or component. */
  localAxes: AxisDirections | null;
  /** Direction of the hovered edge in world space, if any. */
  edgeDirection: Vector3 | null;
}

export interface HoverObservation {
  point: Vector3;
  kind: AnchorKind;
  localAxes?: AxisDirections | null;
  edgeDirection?: Vector3 | null;
}

export interface HoverTarget {
  point: Vector3;
  kind: AnchorKind;
  localAxes: AxisDirections | null;
  edgeDirection: Vector3 | null;
  startedAt: number;
}

export type ObserveResult = 'started' | 'same' | 'cleared';

function cloneAxes(axes: AxisDirections | null | undefined): AxisDirections | null {
  if (!axes) return null;
  return {
    x: axes.x.clone().normalize(),
    y: axes.y.clone().normalize(),
    z: axes.z.clone().normalize(),
  };
}

/** Remember up to three recently hovered points and detect when one wakes up. */
export class InferenceState {
  readonly anchors: InferenceAnchor[] = [];
  hover: HoverTarget | null = null;
  private nextId = 1;

  observe(observation: HoverObservation | null, now: number): ObserveResult {
    if (!observation) {
      if (!this.hover) return 'same';
      this.hover = null;
      return 'cleared';
    }
    const point = observation.point.clone();
    if (this.anchors.some((anchor) => anchor.point.distanceTo(point) < 1e-3)) {
      if (!this.hover) return 'same';
      this.hover = null;
      return 'cleared';
    }
    if (this.hover && this.hover.point.distanceTo(point) < 1e-3) return 'same';
    this.hover = {
      point,
      kind: observation.kind,
      localAxes: cloneAxes(observation.localAxes),
      edgeDirection: observation.edgeDirection ? observation.edgeDirection.clone().normalize() : null,
      startedAt: now,
    };
    return 'started';
  }

  /** Lock the current hover target once it has stayed still for the full delay. */
  poll(now: number): InferenceAnchor | null {
    const hover = this.hover;
    if (!hover) return null;
    if (now - hover.startedAt < HOVER_ANCHOR_MS) return null;
    this.hover = null;
    if (this.anchors.some((anchor) => anchor.point.distanceTo(hover.point) < 1e-3)) return null;
    const anchor: InferenceAnchor = {
      id: this.nextId++,
      point: hover.point.clone(),
      kind: hover.kind,
      localAxes: cloneAxes(hover.localAxes),
      edgeDirection: hover.edgeDirection ? hover.edgeDirection.clone().normalize() : null,
    };
    this.anchors.push(anchor);
    while (this.anchors.length > MAX_INFERENCE_ANCHORS) this.anchors.shift();
    return anchor;
  }

  clear(): void {
    this.anchors.length = 0;
    this.hover = null;
  }
}

export interface AlignmentLineInput {
  point: Vector3;
  /** World axis directions expressed in the calculation space. */
  worldAxes: AxisDirections;
  /** Active container local axis directions in the calculation space. */
  localAxes?: AxisDirections | null;
  /** Hovered edge direction in the calculation space. */
  edgeDirection?: Vector3 | null;
}

export interface AlignmentLine {
  origin: Vector3;
  direction: Vector3;
  color: string;
  label: string;
  axis: AlignmentAxis;
}

export interface AlignmentSnapResult {
  point: Vector3;
  kind: 'axis' | 'intersection';
  label: string;
  color: string;
  guides: SnapGuideLine[];
  axis?: AlignmentAxis;
}

function validDirection(direction: Vector3 | null | undefined): Vector3 | null {
  if (!direction) return null;
  const length = direction.length();
  if (!Number.isFinite(length) || length < 1e-9) return null;
  return direction.clone().multiplyScalar(1 / length);
}

function parallel(a: Vector3, b: Vector3, threshold = 0.9995): boolean {
  return Math.abs(a.dot(b)) >= threshold;
}

/** Build the infinite alignment lines through one anchor. */
export function buildAlignmentLines(input: AlignmentLineInput): AlignmentLine[] {
  const lines: AlignmentLine[] = [];
  const add = (
    direction: Vector3 | null | undefined,
    axis: AlignmentAxis,
    color: string,
    label: string,
  ): void => {
    const dir = validDirection(direction);
    if (!dir) return;
    if (lines.some((line) => parallel(line.direction, dir))) return;
    lines.push({
      origin: input.point.clone(),
      direction: dir,
      color,
      label,
      axis,
    });
  };

  add(input.worldAxes.x, 'x', AXIS_COLORS.x, 'On Red Axis');
  add(input.worldAxes.y, 'y', AXIS_COLORS.y, 'On Green Axis');
  add(input.worldAxes.z, 'z', AXIS_COLORS.z, 'On Blue Axis');

  if (input.localAxes) {
    add(input.localAxes.x, 'local-x', AXIS_COLORS.x, 'On Local Red Axis');
    add(input.localAxes.y, 'local-y', AXIS_COLORS.y, 'On Local Green Axis');
    add(input.localAxes.z, 'local-z', AXIS_COLORS.z, 'On Local Blue Axis');
  }
  if (input.edgeDirection) {
    add(input.edgeDirection, 'edge', AXIS_COLORS.edge, 'On Edge Extension');
  }
  return lines;
}

/** Closest 3D intersection of two non-parallel, coplanar lines, or null. */
export function intersectAlignmentLines(
  a: AlignmentLine,
  b: AlignmentLine,
  tolerance = 1e-3,
): Vector3 | null {
  const u = a.direction;
  const v = b.direction;
  const w = b.origin.clone().sub(a.origin);
  const uu = u.dot(u);
  const uv = u.dot(v);
  const vv = v.dot(v);
  const denom = uu * vv - uv * uv;
  if (Math.abs(denom) < 1e-9) return null;
  const uw = u.dot(w);
  const vw = v.dot(w);
  const s = (vv * uw - uv * vw) / denom;
  const t = (uv * uw - uu * vw) / denom;
  const pA = a.origin.clone().addScaledVector(u, s);
  const pB = b.origin.clone().addScaledVector(v, t);
  if (pA.distanceTo(pB) > tolerance) return null;
  return pA.add(pB).multiplyScalar(0.5);
}

/**
 * Snap to the nearest alignment line or two-anchor 3D intersection around the
 * cursor. All inputs and the result use the same coordinate space as camera/ray.
 */
export function findAlignmentSnap(
  anchors: AlignmentLineInput[],
  camera: PerspectiveCamera,
  vp: Viewport,
  ray: Ray,
  clientX: number,
  clientY: number,
  options: { snapPixels?: number; intersectionPixels?: number } = {},
): AlignmentSnapResult | null {
  if (anchors.length === 0) return null;
  const snapPixels = options.snapPixels ?? ALIGNMENT_SNAP_PX;
  const intersectionPixels = options.intersectionPixels ?? INTERSECTION_SNAP_PX;
  const linesByAnchor = anchors.map((anchor) => buildAlignmentLines(anchor));

  let bestIntersection:
    | {
        point: Vector3;
        dist: number;
        color: string;
        guides: SnapGuideLine[];
      }
    | null = null;

  for (let i = 0; i < anchors.length; i++) {
    for (let j = i + 1; j < anchors.length; j++) {
      for (const lineA of linesByAnchor[i]) {
        for (const lineB of linesByAnchor[j]) {
          const point = intersectAlignmentLines(lineA, lineB);
          if (!point) continue;
          if (
            point.distanceTo(anchors[i].point) < 1e-3 ||
            point.distanceTo(anchors[j].point) < 1e-3
          ) {
            continue;
          }
          const screen = projectToScreen(point, camera, vp);
          if (screen.z < -1 || screen.z > 1) continue;
          const dist = Math.hypot(screen.x - clientX, screen.y - clientY);
          if (dist > intersectionPixels) continue;
          if (bestIntersection && dist >= bestIntersection.dist) continue;
          const guides: SnapGuideLine[] = [
            { from: anchors[i].point.clone(), to: point.clone(), color: lineA.color },
            { from: anchors[j].point.clone(), to: point.clone(), color: lineB.color },
          ];
          bestIntersection = {
            point,
            dist,
            color: lineA.color,
            guides,
          };
        }
      }
    }
  }
  if (bestIntersection) {
    return {
      point: bestIntersection.point,
      kind: 'intersection',
      label: 'Intersection',
      color: bestIntersection.color,
      guides: bestIntersection.guides,
    };
  }

  let bestLine:
    | {
        point: Vector3;
        dist: number;
        color: string;
        label: string;
        axis: AlignmentAxis;
        guide: SnapGuideLine;
      }
    | null = null;

  for (let i = 0; i < anchors.length; i++) {
    const anchor = anchors[i];
    for (const line of linesByAnchor[i]) {
      const t = closestLineToRay(line.origin, line.direction, ray);
      const point = line.origin.clone().addScaledVector(line.direction, t);
      const screen = projectToScreen(point, camera, vp);
      if (screen.z < -1 || screen.z > 1) continue;
      const dist = Math.hypot(screen.x - clientX, screen.y - clientY);
      if (dist > snapPixels) continue;
      if (bestLine && dist >= bestLine.dist) continue;
      bestLine = {
        point,
        dist,
        color: line.color,
        label: line.label,
        axis: line.axis,
        guide: { from: anchor.point.clone(), to: point.clone(), color: line.color },
      };
    }
  }
  if (!bestLine) return null;
  const snapped = bestLine.point;
  bestLine.guide.to = snapped.clone();
  return {
    point: snapped,
    kind: 'axis',
    label: bestLine.label,
    color: bestLine.color,
    guides: [bestLine.guide],
    axis: bestLine.axis,
  };
}
