import { Vector3 } from 'three';
import type { Model } from './model';
import { addLooseEdge, drawSegmentsOnFace, tryCloseLooseFace, vertexNearOrAdd } from './ops';

/** Number of straight segments used for an arc. */
export const ARC_SEGMENTS = 24;
export const ARC_MIN_SEGMENTS = 2;
export const ARC_MAX_SEGMENTS = 128;

/** Keep an arc segment count in the range that makes a segmented arc. */
export function clampArcSegments(segments: number): number {
  if (!Number.isFinite(segments)) return ARC_SEGMENTS;
  return Math.max(ARC_MIN_SEGMENTS, Math.min(ARC_MAX_SEGMENTS, Math.round(segments)));
}

/**
 * Points along an arc from start to end. The arc bulges toward
 * normal × (end - start) when bulge is positive, and the other way when it is
 * negative. The size of bulge is the midpoint distance from the chord.
 */
export function arcPoints(
  start: Vector3,
  end: Vector3,
  bulge: number,
  normal: Vector3,
  segments = ARC_SEGMENTS,
): Vector3[] {
  const count = Math.max(1, Math.floor(segments));
  if (!Number.isFinite(bulge) || Math.abs(bulge) < 1e-6) return [];
  const chord = end.clone().sub(start);
  const len = chord.length();
  if (len < 1e-6 || normal.lengthSq() < 1e-12) return [];
  const ex = chord.multiplyScalar(1 / len);
  const ey = new Vector3().crossVectors(normal, ex);
  if (ey.lengthSq() < 1e-12) return [];
  ey.normalize().multiplyScalar(bulge < 0 ? -1 : 1);
  const b = Math.abs(bulge);
  const a = len / 2;
  const radius = (a * a + b * b) / (2 * b);
  const offset = radius - b;
  const mid = start.clone().add(end).multiplyScalar(0.5);
  const center = mid.clone().addScaledVector(ey, -offset);
  const rS = start.clone().sub(center);
  const rE = end.clone().sub(center);
  const angS = Math.atan2(rS.dot(ey), rS.dot(ex));
  const angE = Math.atan2(rE.dot(ey), rE.dot(ex));
  const twoPi = Math.PI * 2;
  const sweep = (((angS - angE) % twoPi) + twoPi) % twoPi;
  if (sweep < 1e-9) return [];

  const pts: Vector3[] = [];
  for (let i = 0; i <= count; i++) {
    if (i === 0) {
      pts.push(start.clone());
      continue;
    }
    if (i === count) {
      pts.push(end.clone());
      continue;
    }
    const angle = angS - (sweep * i) / count;
    pts.push(
      center
        .clone()
        .addScaledVector(ex, Math.cos(angle) * radius)
        .addScaledVector(ey, Math.sin(angle) * radius),
    );
  }
  return pts;
}

/** Draw a segmented arc on a flat face. */
export function drawArcOnFace(
  model: Model,
  faceId: number,
  start: Vector3,
  end: Vector3,
  bulge: number,
  normal: Vector3,
  segments = ARC_SEGMENTS,
): boolean {
  const pts = arcPoints(start, end, bulge, normal, segments);
  if (pts.length < 2) return false;
  const lines: Array<[Vector3, Vector3]> = [];
  for (let i = 1; i < pts.length; i++) lines.push([pts[i - 1], pts[i]]);
  return drawSegmentsOnFace(model, faceId, lines).changed;
}

/** Draw a segmented arc in free space as loose edges. */
export function addArcEdges(
  model: Model,
  start: Vector3,
  end: Vector3,
  bulge: number,
  normal: Vector3,
  viewDir: Vector3,
  segments = ARC_SEGMENTS,
): boolean {
  const pts = arcPoints(start, end, bulge, normal, segments);
  if (pts.length < 2) return false;
  const ids = pts.map((p) => vertexNearOrAdd(model, p));
  let changed = false;
  for (let i = 0; i + 1 < ids.length; i++) {
    if (ids[i] !== ids[i + 1] && addLooseEdge(model, ids[i], ids[i + 1])) changed = true;
  }
  if (changed) {
    const a = ids[ids.length - 2];
    const b = ids[ids.length - 1];
    if (a !== b) tryCloseLooseFace(model, a, b, viewDir);
  }
  return changed;
}
