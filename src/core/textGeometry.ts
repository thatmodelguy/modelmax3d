import { pointInPoly } from './arrange2d';
import { Model } from './model';

/** A 2D point in raster pixel coordinates (x right, y down). */
export interface TextPoint {
  x: number;
  y: number;
}

/** One filled glyph region: an outer contour and zero or more holes. */
export interface TextRegion {
  outer: TextPoint[];
  holes: TextPoint[][];
}

export interface TraceTextOptions {
  /** Alpha threshold from 0 to 255. Defaults to 127.5. */
  threshold?: number;
  /** Douglas-Peucker tolerance in pixels. Defaults to 0.35. */
  simplifyTolerance?: number;
  /** Drop contours with less absolute area than this in square pixels. */
  minArea?: number;
}

export type TextGeometryMode = 'flat' | '3d';

export interface BuildTextModelOptions {
  regions: readonly TextRegion[];
  /** Model length units per raster pixel. */
  scale: number;
  mode: TextGeometryMode;
  /** Extrusion depth in model units for 3D text. */
  depth?: number;
}

function alphaAt(
  alpha: ArrayLike<number>,
  width: number,
  height: number,
  x: number,
  y: number,
): number {
  if (x < 0 || y < 0 || x >= width || y >= height) return 0;
  const value = alpha[y * width + x];
  return Number.isFinite(value) ? value : 0;
}

function signedArea(points: readonly TextPoint[]): number {
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    const a = points[i];
    const b = points[(i + 1) % points.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum / 2;
}

function cleanClosedContour(points: readonly TextPoint[]): TextPoint[] {
  const out: TextPoint[] = [];
  for (const point of points) {
    if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) continue;
    const last = out[out.length - 1];
    if (last && Math.abs(last.x - point.x) < 1e-9 && Math.abs(last.y - point.y) < 1e-9) {
      continue;
    }
    out.push({ x: point.x, y: point.y });
  }
  while (out.length > 1) {
    const first = out[0];
    const last = out[out.length - 1];
    if (Math.abs(first.x - last.x) < 1e-9 && Math.abs(first.y - last.y) < 1e-9) out.pop();
    else break;
  }
  return out;
}

function pointSegmentDistanceSq(p: TextPoint, a: TextPoint, b: TextPoint): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return (p.x - a.x) ** 2 + (p.y - a.y) ** 2;
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const qx = a.x + dx * t;
  const qy = a.y + dy * t;
  return (p.x - qx) ** 2 + (p.y - qy) ** 2;
}

/** Douglas-Peucker simplification of an open point chain. */
function simplifyOpen(points: readonly TextPoint[], tolerance: number): TextPoint[] {
  const n = points.length;
  if (n <= 2) return points.map((p) => ({ x: p.x, y: p.y }));
  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;
  const tol2 = tolerance * tolerance;
  const stack: Array<[number, number]> = [[0, n - 1]];
  while (stack.length > 0) {
    const [start, end] = stack.pop()!;
    let maxDist = -1;
    let maxIndex = -1;
    const a = points[start];
    const b = points[end];
    for (let i = start + 1; i < end; i++) {
      const d = pointSegmentDistanceSq(points[i], a, b);
      if (d > maxDist) {
        maxDist = d;
        maxIndex = i;
      }
    }
    if (maxIndex > start && maxDist > tol2) {
      keep[maxIndex] = 1;
      stack.push([start, maxIndex], [maxIndex, end]);
    }
  }
  const out: TextPoint[] = [];
  for (let i = 0; i < n; i++) {
    if (keep[i]) out.push({ x: points[i].x, y: points[i].y });
  }
  return out;
}

function simplifyClosedContour(points: readonly TextPoint[], tolerance: number): TextPoint[] {
  const cleaned = cleanClosedContour(points);
  if (tolerance <= 0 || cleaned.length <= 4) return cleaned;
  let farIndex = 0;
  let maxDist = -1;
  const origin = cleaned[0];
  for (let i = 1; i < cleaned.length; i++) {
    const d = (cleaned[i].x - origin.x) ** 2 + (cleaned[i].y - origin.y) ** 2;
    if (d > maxDist) {
      maxDist = d;
      farIndex = i;
    }
  }
  if (farIndex <= 0 || maxDist < 1e-12) return cleaned;
  const first = simplifyOpen(cleaned.slice(0, farIndex + 1), tolerance);
  const second = simplifyOpen(
    [...cleaned.slice(farIndex), { x: cleaned[0].x, y: cleaned[0].y }],
    tolerance,
  );
  return cleanClosedContour([...first.slice(0, -1), ...second.slice(0, -1)]);
}

/**
 * Trace the boundaries of the inside region (alpha >= threshold) with marching
 * squares. Returns closed contours in pixel coordinates, y down.
 */
function traceContours(
  alpha: ArrayLike<number>,
  width: number,
  height: number,
  threshold: number,
  simplifyTolerance: number,
  minArea: number,
): TextPoint[][] {
  if (width <= 0 || height <= 0) return [];
  const pointByEdge = new Map<string, TextPoint>();
  const edgePoint = (key: string, horizontal: boolean, x: number, y: number): TextPoint => {
    const known = pointByEdge.get(key);
    if (known) return known;
    let point: TextPoint;
    if (horizontal) {
      const va = alphaAt(alpha, width, height, x, y);
      const vb = alphaAt(alpha, width, height, x + 1, y);
      const denom = vb - va;
      const t = Math.abs(denom) < 1e-9 ? 0.5 : Math.max(0, Math.min(1, (threshold - va) / denom));
      point = { x: x + 0.5 + t, y: y + 0.5 };
    } else {
      const va = alphaAt(alpha, width, height, x, y);
      const vb = alphaAt(alpha, width, height, x, y + 1);
      const denom = vb - va;
      const t = Math.abs(denom) < 1e-9 ? 0.5 : Math.max(0, Math.min(1, (threshold - va) / denom));
      point = { x: x + 0.5, y: y + 0.5 + t };
    }
    pointByEdge.set(key, point);
    return point;
  };
  const segments: Array<[string, string]> = [];
  for (let y = -1; y < height; y++) {
    for (let x = -1; x < width; x++) {
      const tlv = alphaAt(alpha, width, height, x, y);
      const trv = alphaAt(alpha, width, height, x + 1, y);
      const brv = alphaAt(alpha, width, height, x + 1, y + 1);
      const blv = alphaAt(alpha, width, height, x, y + 1);
      const tl = tlv >= threshold;
      const tr = trv >= threshold;
      const br = brv >= threshold;
      const bl = blv >= threshold;
      if (tl === tr && tr === br && br === bl) continue;
      const crossings: string[] = [];
      if (tl !== tr) {
        const key = `H,${x},${y}`;
        edgePoint(key, true, x, y);
        crossings.push(key);
      }
      if (tr !== br) {
        const key = `V,${x + 1},${y}`;
        edgePoint(key, false, x + 1, y);
        crossings.push(key);
      }
      if (bl !== br) {
        const key = `H,${x},${y + 1}`;
        edgePoint(key, true, x, y + 1);
        crossings.push(key);
      }
      if (tl !== bl) {
        const key = `V,${x},${y}`;
        edgePoint(key, false, x, y);
        crossings.push(key);
      }
      if (crossings.length === 2) {
        segments.push([crossings[0], crossings[1]]);
      } else if (crossings.length === 4) {
        const centerInside = (tlv + trv + brv + blv) / 4 >= threshold;
        if (centerInside === tl) {
          segments.push([crossings[0], crossings[1]], [crossings[2], crossings[3]]);
        } else {
          segments.push([crossings[0], crossings[3]], [crossings[1], crossings[2]]);
        }
      }
    }
  }
  if (segments.length === 0) return [];
  const adjacency = new Map<string, string[]>();
  for (const [a, b] of segments) {
    const listA = adjacency.get(a);
    if (listA) listA.push(b);
    else adjacency.set(a, [b]);
    const listB = adjacency.get(b);
    if (listB) listB.push(a);
    else adjacency.set(b, [a]);
  }
  const visited = new Set<string>();
  const contours: TextPoint[][] = [];
  for (const start of adjacency.keys()) {
    if (visited.has(start)) continue;
    const keys: string[] = [];
    let prev: string | null = null;
    let cur = start;
    while (!visited.has(cur)) {
      visited.add(cur);
      keys.push(cur);
      const neighbors = adjacency.get(cur);
      if (!neighbors || neighbors.length < 2) break;
      const next = neighbors[0] !== prev ? neighbors[0] : neighbors[1];
      prev = cur;
      cur = next;
      if (cur === start) break;
    }
    if (keys.length < 3) continue;
    const raw: TextPoint[] = keys.map((key) => ({
      x: pointByEdge.get(key)!.x,
      y: pointByEdge.get(key)!.y,
    }));
    const simplified = simplifyClosedContour(raw, simplifyTolerance);
    if (simplified.length < 3) continue;
    if (Math.abs(signedArea(simplified)) < minArea) continue;
    contours.push(simplified);
  }
  return contours;
}

/**
 * Trace a text alpha mask into filled regions. Contours nested inside another
 * contour become holes of that region; deeper islands become new regions.
 */
export function traceTextRegions(
  alpha: ArrayLike<number>,
  width: number,
  height: number,
  options: TraceTextOptions = {},
): TextRegion[] {
  const threshold = Number.isFinite(options.threshold)
    ? Math.max(0, Math.min(255, options.threshold as number))
    : 127.5;
  const tolerance =
    Number.isFinite(options.simplifyTolerance) && (options.simplifyTolerance as number) >= 0
      ? (options.simplifyTolerance as number)
      : 0.35;
  const minArea = Number.isFinite(options.minArea) ? Math.max(0, options.minArea as number) : 0.25;
  const contours = traceContours(alpha, width, height, threshold, tolerance, minArea);
  if (contours.length === 0) return [];
  const areas = contours.map((loop) => Math.abs(signedArea(loop)));
  const bounds = contours.map((loop) => {
    let minX = Infinity;
    for (const point of loop) if (point.x < minX) minX = point.x;
    let minY = Infinity;
    for (const point of loop) if (point.y < minY) minY = point.y;
    return { minX, minY };
  });
  const depths = contours.map((loop, i) => {
    let depth = 0;
    for (let j = 0; j < contours.length; j++) {
      if (i === j || areas[j] <= areas[i] + 1e-9) continue;
      if (pointInPoly(loop[0], contours[j])) depth++;
    }
    return depth;
  });
  const evenLoops = contours
    .map((_, i) => i)
    .filter((i) => depths[i] % 2 === 0)
    .sort((a, b) => bounds[a].minX - bounds[b].minX || bounds[a].minY - bounds[b].minY);
  const regionByLoop = new Map<number, TextRegion>();
  const regions: TextRegion[] = [];
  for (const i of evenLoops) {
    const region: TextRegion = { outer: contours[i], holes: [] };
    regionByLoop.set(i, region);
    regions.push(region);
  }
  for (let i = 0; i < contours.length; i++) {
    if (depths[i] % 2 === 0) continue;
    let parent = -1;
    for (let j = 0; j < contours.length; j++) {
      if (depths[j] % 2 !== 0 || areas[j] <= areas[i] + 1e-9) continue;
      if (!pointInPoly(contours[i][0], contours[j])) continue;
      if (parent === -1 || areas[j] < areas[parent]) parent = j;
    }
    const region = regionByLoop.get(parent);
    if (region) region.holes.push(contours[i]);
  }
  return regions;
}

function orientedLoop(points: readonly TextPoint[], wantPositive: boolean): TextPoint[] | null {
  const cleaned = cleanClosedContour(points);
  if (cleaned.length < 3) return null;
  const area = signedArea(cleaned);
  if (Math.abs(area) < 1e-12) return null;
  if (area > 0 !== wantPositive) cleaned.reverse();
  return cleaned;
}

/**
 * Build a flat or extruded text group mesh in local XY with Z up. Outer loops
 * face +Z, holes are cut from them, and 3D text is extruded from z = 0 to depth.
 */
export function buildTextModel(options: BuildTextModelOptions): Model {
  const model = new Model();
  if (options.regions.length === 0) return model;
  const scale = Number.isFinite(options.scale) && options.scale > 0 ? options.scale : 1;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const region of options.regions) {
    for (const loop of [region.outer, ...region.holes]) {
      for (const point of loop) {
        if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) continue;
        if (point.x < minX) minX = point.x;
        if (point.x > maxX) maxX = point.x;
        if (point.y < minY) minY = point.y;
        if (point.y > maxY) maxY = point.y;
      }
    }
  }
  if (!Number.isFinite(minX) || !Number.isFinite(minY)) return model;
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const toLocal = (point: TextPoint): TextPoint => ({
    x: (point.x - centerX) * scale,
    y: (centerY - point.y) * scale,
  });
  const depth =
    options.mode === '3d'
      ? Math.max(
          1e-4,
          typeof options.depth === 'number' && Number.isFinite(options.depth) ? options.depth : 1,
        )
      : 0;

  for (const region of options.regions) {
    const outer = orientedLoop(region.outer.map(toLocal), true);
    if (!outer || outer.length < 3) continue;
    const holes: TextPoint[][] = [];
    for (const hole of region.holes) {
      const loop = orientedLoop(hole.map(toLocal), false);
      if (loop) holes.push(loop);
    }
    const loops = [outer, ...holes];
    if (options.mode === 'flat') {
      const ids = loops.map((loop) =>
        loop.map((point) => model.addVertex({ x: point.x, y: point.y, z: 0 })),
      );
      model.addFace(ids);
      continue;
    }
    const solids = loops.map((loop) => ({
      bottom: loop.map((point) => model.addVertex({ x: point.x, y: point.y, z: 0 })),
      top: loop.map((point) => model.addVertex({ x: point.x, y: point.y, z: depth })),
      length: loop.length,
    }));
    model.addFace(solids.map((solid) => solid.top));
    model.addFace(solids.map((solid) => [...solid.bottom].reverse()));
    for (const solid of solids) {
      for (let i = 0; i < solid.length; i++) {
        const j = (i + 1) % solid.length;
        model.addFace([[solid.bottom[i], solid.bottom[j], solid.top[j], solid.top[i]]]);
      }
    }
  }
  return model;
}
