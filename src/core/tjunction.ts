import type { Model } from './model';

interface GridPoint {
  id: number;
  x: number;
  y: number;
  z: number;
}

/**
 * Insert candidate vertices that lie strictly inside an edge of a face into that
 * face's loop. Keeps edges shared between faces (manifold welding by vertex id).
 */
export function insertTJunctions(model: Model, candidates: number[]): void {
  const verts: GridPoint[] = [];
  const seen = new Set<number>();
  let cMinX = Infinity;
  let cMinY = Infinity;
  let cMinZ = Infinity;
  let cMaxX = -Infinity;
  let cMaxY = -Infinity;
  let cMaxZ = -Infinity;
  for (const id of candidates) {
    if (seen.has(id)) continue;
    seen.add(id);
    const v = model.vertices.get(id);
    if (!v) continue;
    verts.push({ id: v.id, x: v.x, y: v.y, z: v.z });
    if (v.x < cMinX) cMinX = v.x;
    if (v.y < cMinY) cMinY = v.y;
    if (v.z < cMinZ) cMinZ = v.z;
    if (v.x > cMaxX) cMaxX = v.x;
    if (v.y > cMaxY) cMaxY = v.y;
    if (v.z > cMaxZ) cMaxZ = v.z;
  }
  if (verts.length === 0) return;
  const TOL = 1.1e-3;

  // Uniform grid over the candidate vertices. Each edge only checks the cells
  // inside its own bounding box, so a big model does not scan every vertex.
  const extent = Math.max(cMaxX - cMinX, cMaxY - cMinY, cMaxZ - cMinZ);
  const cell = extent > 1e-9 ? extent / 48 : 1;
  const nx = Math.max(1, Math.floor((cMaxX - cMinX) / cell) + 1);
  const ny = Math.max(1, Math.floor((cMaxY - cMinY) / cell) + 1);
  const nz = Math.max(1, Math.floor((cMaxZ - cMinZ) / cell) + 1);
  const cellIndex = (ix: number, iy: number, iz: number): number => ix + nx * (iy + ny * iz);
  const cells = new Map<number, GridPoint[]>();
  for (const v of verts) {
    const ix = Math.min(nx - 1, Math.max(0, Math.floor((v.x - cMinX) / cell)));
    const iy = Math.min(ny - 1, Math.max(0, Math.floor((v.y - cMinY) / cell)));
    const iz = Math.min(nz - 1, Math.max(0, Math.floor((v.z - cMinZ) / cell)));
    const key = cellIndex(ix, iy, iz);
    const list = cells.get(key);
    if (list) list.push(v);
    else cells.set(key, [v]);
  }

  for (const f of model.faces.values()) {
    f.loops = f.loops.map((loop) => {
      const n = loop.length;
      if (n < 3) return loop;
      const inLoop = new Set(loop);
      const out: number[] = [];
      for (let i = 0; i < n; i++) {
        const a = loop[i];
        const b = loop[(i + 1) % n];
        out.push(a);
        const pa = model.vertices.get(a);
        const pb = model.vertices.get(b);
        if (!pa || !pb) continue;
        const dx = pb.x - pa.x;
        const dy = pb.y - pa.y;
        const dz = pb.z - pa.z;
        const len2 = dx * dx + dy * dy + dz * dz;
        if (len2 < 1e-12) continue;
        // Skip edges whose bounding box holds no candidate vertex.
        const eMinX = Math.min(pa.x, pb.x) - TOL;
        const eMaxX = Math.max(pa.x, pb.x) + TOL;
        const eMinY = Math.min(pa.y, pb.y) - TOL;
        const eMaxY = Math.max(pa.y, pb.y) + TOL;
        const eMinZ = Math.min(pa.z, pb.z) - TOL;
        const eMaxZ = Math.max(pa.z, pb.z) + TOL;
        if (eMaxX < cMinX || eMinX > cMaxX || eMaxY < cMinY || eMinY > cMaxY || eMaxZ < cMinZ || eMinZ > cMaxZ) {
          continue;
        }
        const items: Array<{ t: number; id: number }> = [];
        const consider = (v: GridPoint): void => {
          if (inLoop.has(v.id)) return;
          if (v.x < eMinX || v.x > eMaxX || v.y < eMinY || v.y > eMaxY || v.z < eMinZ || v.z > eMaxZ) return;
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
        const ix0 = Math.min(nx - 1, Math.max(0, Math.floor((eMinX - cMinX) / cell)));
        const ix1 = Math.min(nx - 1, Math.max(0, Math.floor((eMaxX - cMinX) / cell)));
        const iy0 = Math.min(ny - 1, Math.max(0, Math.floor((eMinY - cMinY) / cell)));
        const iy1 = Math.min(ny - 1, Math.max(0, Math.floor((eMaxY - cMinY) / cell)));
        const iz0 = Math.min(nz - 1, Math.max(0, Math.floor((eMinZ - cMinZ) / cell)));
        const iz1 = Math.min(nz - 1, Math.max(0, Math.floor((eMaxZ - cMinZ) / cell)));
        const boxCells = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1);
        if (boxCells <= verts.length) {
          for (let iz = iz0; iz <= iz1; iz++) {
            for (let iy = iy0; iy <= iy1; iy++) {
              for (let ix = ix0; ix <= ix1; ix++) {
                const list = cells.get(cellIndex(ix, iy, iz));
                if (!list) continue;
                for (const v of list) consider(v);
              }
            }
          }
        } else {
          for (const v of verts) consider(v);
        }
        if (items.length === 0) continue;
        items.sort((x, y) => x.t - y.t);
        for (const it of items) out.push(it.id);
      }
      return out;
    });
  }
}
