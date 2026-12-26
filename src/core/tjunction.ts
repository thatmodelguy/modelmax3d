import type { ModelIndex } from './indexing';
import type { Face, Model } from './model';

interface GridPoint {
  id: number;
  x: number;
  y: number;
  z: number;
}

interface Bounds {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
}

interface PointGrid extends Bounds {
  verts: GridPoint[];
  cell: number;
  nx: number;
  ny: number;
  nz: number;
  cells: Map<number, GridPoint[]>;
}

const GRID_DIVISIONS = 16;
const TOL = 1.1e-3;

function vertexPoint(model: Model, id: number): GridPoint | null {
  const v = model.vertices.get(id);
  return v ? { id: v.id, x: v.x, y: v.y, z: v.z } : null;
}

function boundsOverlap(a: Bounds, b: Bounds): boolean {
  return !(
    a.maxX < b.minX - TOL ||
    a.minX > b.maxX + TOL ||
    a.maxY < b.minY - TOL ||
    a.minY > b.maxY + TOL ||
    a.maxZ < b.minZ - TOL ||
    a.minZ > b.maxZ + TOL
  );
}

function faceBounds(model: Model, face: Face): Bounds | null {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (const loop of face.loops) {
    for (const id of loop) {
      const v = model.vertices.get(id);
      if (!v) continue;
      if (v.x < minX) minX = v.x;
      if (v.y < minY) minY = v.y;
      if (v.z < minZ) minZ = v.z;
      if (v.x > maxX) maxX = v.x;
      if (v.y > maxY) maxY = v.y;
      if (v.z > maxZ) maxZ = v.z;
    }
  }
  return Number.isFinite(minX) ? { minX, minY, minZ, maxX, maxY, maxZ } : null;
}

function buildGrid(points: GridPoint[]): PointGrid | null {
  if (points.length === 0) return null;
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (const v of points) {
    if (v.x < minX) minX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.z < minZ) minZ = v.z;
    if (v.x > maxX) maxX = v.x;
    if (v.y > maxY) maxY = v.y;
    if (v.z > maxZ) maxZ = v.z;
  }
  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  const cell = extent > 1e-9 ? extent / GRID_DIVISIONS : 1;
  const nx = Math.max(1, Math.floor((maxX - minX) / cell) + 1);
  const ny = Math.max(1, Math.floor((maxY - minY) / cell) + 1);
  const nz = Math.max(1, Math.floor((maxZ - minZ) / cell) + 1);
  const cellIndex = (ix: number, iy: number, iz: number): number => ix + nx * (iy + ny * iz);
  const cells = new Map<number, GridPoint[]>();
  for (const v of points) {
    const ix = Math.min(nx - 1, Math.max(0, Math.floor((v.x - minX) / cell)));
    const iy = Math.min(ny - 1, Math.max(0, Math.floor((v.y - minY) / cell)));
    const iz = Math.min(nz - 1, Math.max(0, Math.floor((v.z - minZ) / cell)));
    const key = cellIndex(ix, iy, iz);
    const list = cells.get(key);
    if (list) list.push(v);
    else cells.set(key, [v]);
  }
  return { verts: points, minX, minY, minZ, maxX, maxY, maxZ, cell, nx, ny, nz, cells };
}

function insertOnFace(
  model: Model,
  face: Face,
  bounds: Bounds,
  grid: PointGrid,
  changedFaces?: Set<number>,
): void {
  if (!boundsOverlap(bounds, grid)) return;
  let faceChanged = false;
  const loops: number[][] = [];
  for (const loop of face.loops) {
    const n = loop.length;
    if (n < 3) {
      loops.push(loop);
      continue;
    }
    let inLoop: Set<number> | null = null;
    let out: number[] | null = null;
    for (let i = 0; i < n; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % n];
      const pa = model.vertices.get(a);
      const pb = model.vertices.get(b);
      if (!pa || !pb) {
        if (out) out.push(a);
        continue;
      }
      const dx = pb.x - pa.x;
      const dy = pb.y - pa.y;
      const dz = pb.z - pa.z;
      const len2 = dx * dx + dy * dy + dz * dz;
      if (len2 < 1e-12) {
        if (out) out.push(a);
        continue;
      }
      const eMinX = Math.min(pa.x, pb.x) - TOL;
      const eMaxX = Math.max(pa.x, pb.x) + TOL;
      const eMinY = Math.min(pa.y, pb.y) - TOL;
      const eMaxY = Math.max(pa.y, pb.y) + TOL;
      const eMinZ = Math.min(pa.z, pb.z) - TOL;
      const eMaxZ = Math.max(pa.z, pb.z) + TOL;
      if (
        eMaxX < grid.minX ||
        eMinX > grid.maxX ||
        eMaxY < grid.minY ||
        eMinY > grid.maxY ||
        eMaxZ < grid.minZ ||
        eMinZ > grid.maxZ
      ) {
        if (out) out.push(a);
        continue;
      }
      const items: Array<{ t: number; id: number }> = [];
      const consider = (v: GridPoint): void => {
        inLoop ??= new Set(loop);
        if (inLoop.has(v.id)) return;
        if (
          v.x < eMinX ||
          v.x > eMaxX ||
          v.y < eMinY ||
          v.y > eMaxY ||
          v.z < eMinZ ||
          v.z > eMaxZ
        ) {
          return;
        }
        const rx = v.x - pa.x;
        const ry = v.y - pa.y;
        const rz = v.z - pa.z;
        const t = (rx * dx + ry * dy + rz * dz) / len2;
        if (t <= 1e-4 || t >= 1 - 1e-4) return;
        const px = rx - dx * t;
        const py = ry - dy * t;
        const pz = rz - dz * t;
        if (px * px + py * py + pz * pz > 1e-6) return;
        if (items.some((it) => Math.abs(it.t - t) < 1e-6)) return;
        items.push({ t, id: v.id });
      };
      const ix0 = Math.min(grid.nx - 1, Math.max(0, Math.floor((eMinX - grid.minX) / grid.cell)));
      const ix1 = Math.min(grid.nx - 1, Math.max(0, Math.floor((eMaxX - grid.minX) / grid.cell)));
      const iy0 = Math.min(grid.ny - 1, Math.max(0, Math.floor((eMinY - grid.minY) / grid.cell)));
      const iy1 = Math.min(grid.ny - 1, Math.max(0, Math.floor((eMaxY - grid.minY) / grid.cell)));
      const iz0 = Math.min(grid.nz - 1, Math.max(0, Math.floor((eMinZ - grid.minZ) / grid.cell)));
      const iz1 = Math.min(grid.nz - 1, Math.max(0, Math.floor((eMaxZ - grid.minZ) / grid.cell)));
      const boxCells = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1);
      if (boxCells <= grid.verts.length) {
        for (let iz = iz0; iz <= iz1; iz++) {
          for (let iy = iy0; iy <= iy1; iy++) {
            for (let ix = ix0; ix <= ix1; ix++) {
              const list = grid.cells.get(ix + grid.nx * (iy + grid.ny * iz));
              if (!list) continue;
              for (const v of list) consider(v);
            }
          }
        }
      } else {
        for (const v of grid.verts) consider(v);
      }
      if (items.length === 0) {
        if (out) out.push(a);
        continue;
      }
      if (!out) {
        out = loop.slice(0, i + 1);
        faceChanged = true;
      } else {
        out.push(a);
      }
      items.sort((x, y) => x.t - y.t);
      for (const it of items) out.push(it.id);
    }
    loops.push(out ?? loop);
  }
  if (faceChanged) {
    face.loops = loops;
    changedFaces?.add(face.id);
  }
}

/**
 * Insert candidate vertices that lie strictly inside an edge of a face into that
 * face's loop. Keeps edges shared between faces (manifold welding by vertex id).
 *
 * When `index` is given with `changedFaces`, only changed faces are checked against
 * all candidates. Other faces are checked only against moved or new vertices, which
 * are the only ones that can create a new T-junction, so a big model does not scan
 * every face against every nearby vertex.
 */
export function insertTJunctions(
  model: Model,
  candidates: number[],
  changedFaces?: Set<number>,
  opts?: { index?: ModelIndex; newVertices?: Iterable<number> },
): void {
  const index = opts?.index;
  const seen = new Set<number>();
  const verts: GridPoint[] = [];
  for (const id of candidates) {
    if (seen.has(id)) continue;
    seen.add(id);
    const point = vertexPoint(model, id);
    if (point) verts.push(point);
  }
  const allGrid = buildGrid(verts);
  if (!allGrid) return;

  if (index && changedFaces) {
    const newVerts: GridPoint[] = [];
    const seenOther = new Set<number>();
    for (const vid of opts?.newVertices ?? []) {
      if (seenOther.has(vid)) continue;
      seenOther.add(vid);
      const point = vertexPoint(model, vid);
      if (point) newVerts.push(point);
    }
    const otherGrid = buildGrid(newVerts);

    for (const fid of [...changedFaces]) {
      const face = model.faces.get(fid);
      if (!face) continue;
      const bounds = faceBounds(model, face);
      if (bounds) insertOnFace(model, face, bounds, allGrid, changedFaces);
    }
    if (!otherGrid) return;
    for (const info of index.faces.values()) {
      if (changedFaces.has(info.face.id)) continue;
      const face = model.faces.get(info.face.id);
      if (!face) continue;
      if (!boundsOverlap(info, otherGrid)) continue;
      insertOnFace(model, face, info, otherGrid, changedFaces);
    }
    return;
  }

  for (const face of model.faces.values()) {
    const bounds = faceBounds(model, face);
    if (!bounds) continue;
    insertOnFace(model, face, bounds, allGrid, changedFaces);
  }
}
