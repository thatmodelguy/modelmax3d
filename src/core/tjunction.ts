import type { Model } from './model';

/**
 * Insert candidate vertices that lie strictly inside an edge of a face into that
 * face's loop. Keeps edges shared between faces (manifold welding by vertex id).
 */
export function insertTJunctions(model: Model, candidates: number[]): void {
  const verts: Array<{ id: number; x: number; y: number; z: number }> = [];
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
  for (const f of model.faces.values()) {
    const faceVerts = verts;
    if (faceVerts.length === 0) continue;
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
        for (const v of faceVerts) {
          if (inLoop.has(v.id)) continue;
          if (v.x < eMinX || v.x > eMaxX || v.y < eMinY || v.y > eMaxY || v.z < eMinZ || v.z > eMaxZ) continue;
          const rx = v.x - pa.x;
          const ry = v.y - pa.y;
          const rz = v.z - pa.z;
          const t = (rx * dx + ry * dy + rz * dz) / len2;
          if (t <= 1e-4 || t >= 1 - 1e-4) continue;
          const px = rx - dx * t;
          const py = ry - dy * t;
          const pz = rz - dz * t;
          if (px * px + py * py + pz * pz > 1e-6) continue;
          if (items.some((it) => Math.abs(it.t - t) < 1e-6)) continue;
          items.push({ t, id: v.id });
        }
        if (items.length === 0) continue;
        items.sort((x, y) => x.t - y.t);
        for (const it of items) out.push(it.id);
      }
      return out;
    });
  }
}
