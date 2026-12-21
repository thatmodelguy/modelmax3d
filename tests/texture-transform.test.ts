import { describe, expect, it } from 'vitest';
import { Matrix4, Vector3 } from 'three';
import {
  faceUvCenter,
  initialUvTransform,
  mapTexturePoint,
  moveUvTransform,
  remapFaceUvTransform,
  rotateTextureSpaceUvTransform,
  rotateUvTransform,
  scaleUvTransform,
  skpUvBasis,
  triCornerUVs,
} from '../src/core/meshGeometry';
import { Model, frameFromNormal } from '../src/core/model';
import { ModelIndex } from '../src/core/indexing';

function tiltedQuad(materialId: string | null = 'wood') {
  const normal = new Vector3(0.3, 0.8, 0.5).normalize();
  const frame = frameFromNormal(new Vector3(5, -3, 7), normal);
  const p = (a: number, b: number) =>
    frame.origin.clone().addScaledVector(frame.u, a).addScaledVector(frame.v, b);
  const model = new Model();
  const ids = [p(0, 0), p(40, 0), p(40, 30), p(0, 30)].map((point) =>
    model.addVertex(point),
  );
  const faceId = model.addFace([ids], false, 1, materialId);
  const face = model.faces.get(faceId)!;
  return { model, face, normal, frame };
}

describe('Texture UV transforms', () => {
  it('keeps the current default projection when first editing a face', () => {
    const { model, face, normal } = tiltedQuad();
    const beforeIndex = new ModelIndex(model);
    const before = triCornerUVs(beforeIndex, beforeIndex.tris[0], 24, 12);
    face.uvTransform = initialUvTransform(face, normal);
    const afterIndex = new ModelIndex(model);
    const after = triCornerUVs(afterIndex, afterIndex.tris[0], 24, 12);
    expect(after).toHaveLength(before.length);
    for (let i = 0; i < before.length; i++) {
      expect(after[i]).toBeCloseTo(before[i], 6);
    }
  });

  it('reuses an existing transform and starts projected faces at identity', () => {
    const existing = [1, 0, 0, 0, 1, 0, 4, 6, 1];
    const face = {
      uvTransform: existing,
      uvProjected: false,
    };
    expect(initialUvTransform(face, new Vector3(0, 0, 1))).toEqual(existing);
    expect(
      initialUvTransform({ uvTransform: null, uvProjected: true }, new Vector3(0, 0, 1)),
    ).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  });

  it('moves the texture pattern on the face plane', () => {
    const moved = moveUvTransform([1, 0, 0, 0, 1, 0, 0, 0, 1], 10, -5);
    expect(mapTexturePoint(moved, 0, 0)).toEqual({ x: 10, y: -5 });
    expect(mapTexturePoint(moved, 24, 36)).toEqual({ x: 34, y: 31 });
  });

  it('rotates the texture pattern around a face-plane point', () => {
    const rotated = rotateUvTransform([1, 0, 0, 0, 1, 0, 0, 0, 1], Math.PI / 2, 36, 30);
    const center = mapTexturePoint(rotated, 36, 30);
    expect(center.x).toBeCloseTo(36, 6);
    expect(center.y).toBeCloseTo(30, 6);
    const right = mapTexturePoint(rotated, 48, 30);
    expect(right.x).toBeCloseTo(36, 6);
    expect(right.y).toBeCloseTo(42, 6);
    const back = rotateUvTransform(rotated, -Math.PI / 2, 36, 30);
    expect(mapTexturePoint(back, 48, 30).x).toBeCloseTo(48, 6);
    expect(mapTexturePoint(back, 48, 30).y).toBeCloseTo(30, 6);
  });

  it('rotates the texture pattern in texture space around a shared point', () => {
    const rotated = rotateTextureSpaceUvTransform(
      [1, 0, 0, 0, 1, 0, 0, 0, 1],
      Math.PI / 2,
      36,
      30,
    );
    const center = mapTexturePoint(rotated, 36, 30);
    expect(center.x).toBeCloseTo(36, 6);
    expect(center.y).toBeCloseTo(30, 6);
    const right = mapTexturePoint(rotated, 48, 30);
    expect(right.x).toBeCloseTo(36, 6);
    expect(right.y).toBeCloseTo(42, 6);
    const scaled = rotateTextureSpaceUvTransform(
      [2, 0, 0, 0, 2, 0, 0, 0, 1],
      Math.PI / 2,
      20,
      10,
    );
    const fixed = mapTexturePoint(scaled, 20, 10);
    expect(fixed.x).toBeCloseTo(40, 6);
    expect(fixed.y).toBeCloseTo(20, 6);
    const turned = mapTexturePoint(scaled, 30, 10);
    expect(turned.x).toBeCloseTo(40, 6);
    expect(turned.y).toBeCloseTo(40, 6);
  });

  it('scales the texture around a texture-space point, including after rotation', () => {
    const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const scaled = scaleUvTransform(identity, 2, 3, 0, 0);
    expect(mapTexturePoint(scaled, 24, 12)).toEqual({ x: 48, y: 36 });

    const turned = rotateUvTransform(identity, Math.PI / 2, 0, 0);
    const stretched = scaleUvTransform(turned, 2, 3, 0, 0);
    const u = mapTexturePoint(stretched, 12, 0);
    const v = mapTexturePoint(stretched, 0, 6);
    expect(u.x).toBeCloseTo(0, 6);
    expect(u.y).toBeCloseTo(24, 6);
    expect(v.x).toBeCloseTo(-18, 6);
    expect(v.y).toBeCloseTo(0, 6);
  });

  it('remaps a projective texture transform when the face moves rigidly', () => {
    const { model, face } = tiltedQuad();
    const projective = [1, 0, 0.002, 0, 1, 0, 0, 0, 1];
    face.uvTransform = projective.slice();
    const beforeIndex = new ModelIndex(model);
    const before = triCornerUVs(beforeIndex, beforeIndex.tris[0], 24, 12);
    const oldNormal = model.faceNormal(face).clone();
    const move = new Matrix4().makeRotationZ(0.6);
    move.setPosition(50, -20, 10);
    for (const v of model.vertices.values()) {
      const p = new Vector3(v.x, v.y, v.z).applyMatrix4(move);
      v.x = p.x;
      v.y = p.y;
      v.z = p.z;
    }
    const remapped = remapFaceUvTransform(
      projective,
      oldNormal,
      move,
      model.faceNormal(face),
    );
    expect(remapped).not.toBeNull();
    face.uvTransform = remapped!;
    const afterIndex = new ModelIndex(model);
    const after = triCornerUVs(afterIndex, afterIndex.tris[0], 24, 12);
    expect(after).toHaveLength(before.length);
    for (let i = 0; i < before.length; i++) {
      expect(after[i]).toBeCloseTo(before[i], 5);
    }
  });

  it('uses a transform override for previews without changing the face', () => {
    const { model } = tiltedQuad();
    const index = new ModelIndex(model);
    const face = [...model.faces.values()][0];
    const moved = moveUvTransform(initialUvTransform(face, new Vector3(0.3, 0.8, 0.5).normalize()), 10, 5);
    const preview = triCornerUVs(index, index.tris[0], 24, 12, moved);
    const committedModel = model.clone();
    const committedFace = [...committedModel.faces.values()][0];
    committedFace.uvTransform = moved;
    const committedIndex = new ModelIndex(committedModel);
    const expected = triCornerUVs(committedIndex, committedIndex.tris[0], 24, 12);
    expect(preview).toHaveLength(expected.length);
    for (let i = 0; i < expected.length; i++) {
      expect(preview[i]).toBeCloseTo(expected[i], 6);
    }
    expect(face.uvTransform).toBeUndefined();
  });

  it('finds the face center in face-plane coordinates', () => {
    const { model, face, normal, frame } = tiltedQuad();
    const center = faceUvCenter(model, face, normal);
    const point = frame.origin
      .clone()
      .addScaledVector(frame.u, 20)
      .addScaledVector(frame.v, 15);
    const basis = skpUvBasis(normal);
    expect(center.x).toBeCloseTo(point.dot(basis.xr), 6);
    expect(center.y).toBeCloseTo(point.dot(basis.yr), 6);
  });
});
