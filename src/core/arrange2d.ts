/**
 * 2D planar arrangement.
 *
 * Input: boundary loops of a flat face (outer loop first, then holes) and extra line segments.
 * Output: the smaller faces made by those lines (outer loop + holes for each) and the
 * segments that do not divide anything (loose lines inside a face).
 */

export interface Pt {
  x: number;
  y: number;
}

export interface Seg {
  a: Pt;
  b: Pt;
}

export interface Region {
  outer: Pt[];
  holes: Pt[][];
}

export interface ArrangeResult {
  regions: Region[];
  loose: Seg[];
}

const WELD = 1e-5;
const EPS = 1e-9;

export function signedArea(poly: Pt[]): number {
  let s = 0;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    s += p.x * q.y - q.x * p.y;
  }
  return s / 2;
}

export function pointInPoly(p: Pt, poly: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) {
      inside = !inside;
    }
  }
  return inside;
}

export function pointInLoops(p: Pt, loops: Pt[][]): boolean {
  if (loops.length === 0 || !pointInPoly(p, loops[0])) return false;
  for (let i = 1; i < loops.length; i++) if (pointInPoly(p, loops[i])) return false;
  return true;
}

function clamp01(t: number): number {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

function samePoint(a: Pt, b: Pt): boolean {
  return Math.hypot(a.x - b.x, a.y - b.y) < WELD;
}

/**
 * Remove spikes (out-and-back paths) from a closed walk of node ids, then split the walk
 * at repeated nodes into simple cycles.
 */
function simpleCycles(walk: number[]): number[][] {
  const st: number[] = [];
  for (const x of walk) {
    while (st.length >= 2 && st[st.length - 2] === x) st.pop();
    if (st.length === 0 || st[st.length - 1] !== x) st.push(x);
  }
  if (st.length > 1 && st[st.length - 1] === st[0]) st.pop();

  const cycles: number[][] = [];
  const path: number[] = [];
  const pos = new Map<number, number>();
  for (const x of st) {
    const at = pos.get(x);
    if (at !== undefined) {
      const cyc = path.splice(at);
      for (const v of cyc) pos.delete(v);
      if (cyc.length >= 3) cycles.push(cyc);
      pos.set(x, path.length);
      path.push(x);
    } else {
      pos.set(x, path.length);
      path.push(x);
    }
  }
  if (path.length >= 3) cycles.push(path);
  return cycles;
}

export function arrange(loops: Pt[][], extras: Seg[]): ArrangeResult {
  const raw: Array<[Pt, Pt]> = [];
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) raw.push([loop[i], loop[(i + 1) % loop.length]]);
  }
  for (const s of extras) raw.push([s.a, s.b]);
  const segs = raw.filter(([a, b]) => Math.hypot(b.x - a.x, b.y - a.y) > 1e-7);

  // 1. Split parameters on every segment.
  const splits: number[][] = segs.map(() => [0, 1]);
  for (let i = 0; i < segs.length; i++) {
    const [p, p2] = segs[i];
    const rx = p2.x - p.x;
    const ry = p2.y - p.y;
    const len2 = rx * rx + ry * ry;
    for (let j = 0; j < segs.length; j++) {
      if (i === j) continue;
      const [q, q2] = segs[j];
      const sx = q2.x - q.x;
      const sy = q2.y - q.y;
      const rxs = rx * sy - ry * sx;
      const qpx = q.x - p.x;
      const qpy = q.y - p.y;
      if (Math.abs(rxs) > 1e-12) {
        const t = (qpx * sy - qpy * sx) / rxs;
        const u = (qpx * ry - qpy * rx) / rxs;
        if (t > -EPS && t < 1 + EPS && u > -EPS && u < 1 + EPS) splits[i].push(clamp01(t));
      }
      for (const pt of [q, q2]) {
        const t = ((pt.x - p.x) * rx + (pt.y - p.y) * ry) / len2;
        if (t > EPS && t < 1 - EPS) {
          const px = p.x + rx * t;
          const py = p.y + ry * t;
          if (Math.hypot(px - pt.x, py - pt.y) < 1e-6) splits[i].push(t);
        }
      }
    }
  }

  // 2. Build welded nodes and unique edges.
  const nodes: Pt[] = [];
  const nodeIndex = (pt: Pt): number => {
    for (let i = 0; i < nodes.length; i++) {
      if (samePoint(nodes[i], pt)) return i;
    }
    nodes.push({ x: pt.x, y: pt.y });
    return nodes.length - 1;
  };
  const edgeMap = new Map<string, [number, number]>();
  for (let i = 0; i < segs.length; i++) {
    const [p, p2] = segs[i];
    const ts = splits[i].sort((a, b) => a - b);
    const uniq: number[] = [];
    for (const t of ts) {
      if (uniq.length === 0 || t - uniq[uniq.length - 1] > EPS) uniq.push(t);
    }
    for (let k = 0; k + 1 < uniq.length; k++) {
      const t0 = uniq[k];
      const t1 = uniq[k + 1];
      const ax = p.x + (p2.x - p.x) * t0;
      const ay = p.y + (p2.y - p.y) * t0;
      const bx = p.x + (p2.x - p.x) * t1;
      const by = p.y + (p2.y - p.y) * t1;
      if (Math.hypot(bx - ax, by - ay) < 1e-6) continue;
      const u = nodeIndex({ x: ax, y: ay });
      const v = nodeIndex({ x: bx, y: by });
      if (u === v) continue;
      const key = u < v ? `${u}-${v}` : `${v}-${u}`;
      if (!edgeMap.has(key)) edgeMap.set(key, u < v ? [u, v] : [v, u]);
    }
  }

  // 3. Half-edge tracing. Every directed edge keeps the region on its left.
  interface HalfEdge {
    from: number;
    to: number;
    used: boolean;
  }
  const half: HalfEdge[] = [];
  const outgoing: number[][] = nodes.map(() => []);
  for (const [u, v] of edgeMap.values()) {
    const i1 = half.length;
    half.push({ from: u, to: v, used: false });
    const i2 = half.length;
    half.push({ from: v, to: u, used: false });
    outgoing[u].push(i1);
    outgoing[v].push(i2);
  }
  const angleOf = (he: number): number => {
    const h = half[he];
    return Math.atan2(nodes[h.to].y - nodes[h.from].y, nodes[h.to].x - nodes[h.from].x);
  };
  const posInList = new Int32Array(half.length);
  for (const list of outgoing) {
    list.sort((a, b) => angleOf(a) - angleOf(b));
    list.forEach((he, idx) => (posInList[he] = idx));
  }
  const nextHE = (he: number): number => {
    const twin = he ^ 1;
    const v = half[he].to;
    const list = outgoing[v];
    const idx = posInList[twin];
    return list[(idx - 1 + list.length) % list.length];
  };

  const positives: Array<{ cycle: number[]; area: number }> = [];
  const negatives: Array<{ cycle: number[]; area: number }> = [];
  for (let start = 0; start < half.length; start++) {
    if (half[start].used) continue;
    const walk: number[] = [];
    let cur = start;
    let guard = 0;
    while (!half[cur].used && guard++ <= half.length + 2) {
      half[cur].used = true;
      walk.push(half[cur].from);
      cur = nextHE(cur);
    }
    for (const cycle of simpleCycles(walk)) {
      const pts = cycle.map((i) => nodes[i]);
      const area = signedArea(pts);
      if (Math.abs(area) < 1e-6) continue;
      if (area > 0) positives.push({ cycle, area });
      else negatives.push({ cycle, area });
    }
  }

  // 4. Positive cycles are faces. Negative cycles are either the outside boundary
  //    or the inner boundary (hole) of the smallest face that contains them.
  const regions: Region[] = positives.map((p) => ({
    outer: p.cycle.map((i) => nodes[i]),
    holes: [],
  }));
  const usedEdges = new Set<string>();
  const ek = (a: number, b: number) => (a < b ? `${a}-${b}` : `${b}-${a}`);

  for (const neg of negatives) {
    const a = nodes[neg.cycle[0]];
    const b = nodes[neg.cycle[1]];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    // A point just to the left of the edge lies in the face this cycle belongs to.
    const probe = {
      x: (a.x + b.x) / 2 - (dy / len) * 1e-4,
      y: (a.y + b.y) / 2 + (dx / len) * 1e-4,
    };
    let best = -1;
    let bestArea = Infinity;
    for (let i = 0; i < positives.length; i++) {
      if (positives[i].area < bestArea && pointInPoly(probe, regions[i].outer)) {
        best = i;
        bestArea = positives[i].area;
      }
    }
    if (best >= 0) {
      regions[best].holes.push(neg.cycle.map((i) => nodes[i]));
      neg.cycle.forEach((v, k) =>
        usedEdges.add(ek(v, neg.cycle[(k + 1) % neg.cycle.length])),
      );
    }
  }
  for (const p of positives) {
    p.cycle.forEach((v, k) => usedEdges.add(ek(v, p.cycle[(k + 1) % p.cycle.length])));
  }

  const loose: Seg[] = [];
  for (const [key, [u, v]] of edgeMap) {
    if (!usedEdges.has(key)) loose.push({ a: nodes[u], b: nodes[v] });
  }
  return { regions, loose };
}

/**
 * Cut segment s->e against a region (outer loop + holes). Returns the pieces that are
 * inside the region, with their parameter range along the segment.
 */
export function clipSegmentToRegion(
  s: Pt,
  e: Pt,
  loops: Pt[][],
): Array<{ seg: Seg; t0: number; t1: number }> {
  const rx = e.x - s.x;
  const ry = e.y - s.y;
  const len2 = rx * rx + ry * ry;
  if (len2 < 1e-18) return [];
  const ts: number[] = [0, 1];
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % loop.length];
      const sx = b.x - a.x;
      const sy = b.y - a.y;
      const rxs = rx * sy - ry * sx;
      const qpx = a.x - s.x;
      const qpy = a.y - s.y;
      if (Math.abs(rxs) > 1e-12) {
        const t = (qpx * sy - qpy * sx) / rxs;
        const u = (qpx * ry - qpy * rx) / rxs;
        if (t > EPS && t < 1 - EPS && u > -EPS && u < 1 + EPS) ts.push(t);
      }
      for (const pt of [a, b]) {
        const t = ((pt.x - s.x) * rx + (pt.y - s.y) * ry) / len2;
        if (t > EPS && t < 1 - EPS) {
          const px = s.x + rx * t;
          const py = s.y + ry * t;
          if (Math.hypot(px - pt.x, py - pt.y) < 1e-6) ts.push(t);
        }
      }
    }
  }
  ts.sort((a, b) => a - b);
  const uniq: number[] = [];
  for (const t of ts) {
    if (uniq.length === 0 || t - uniq[uniq.length - 1] > EPS) uniq.push(t);
  }
  const out: Array<{ seg: Seg; t0: number; t1: number }> = [];
  const len = Math.sqrt(len2);
  for (let i = 0; i + 1 < uniq.length; i++) {
    const t0 = uniq[i];
    const t1 = uniq[i + 1];
    if ((t1 - t0) * len < 1e-6) continue;
    const mid = { x: s.x + rx * ((t0 + t1) / 2), y: s.y + ry * ((t0 + t1) / 2) };
    if (!pointInLoops(mid, loops)) continue;
    out.push({
      seg: {
        a: { x: s.x + rx * t0, y: s.y + ry * t0 },
        b: { x: s.x + rx * t1, y: s.y + ry * t1 },
      },
      t0,
      t1,
    });
  }
  return out;
}
