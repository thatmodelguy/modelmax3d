import { describe, expect, it } from 'vitest';
import { detectTextureSets, guessTextureMapKind } from '../src/core/textureImport';

describe('texture import name guessing', () => {
  it('guesses common PBR map words', () => {
    expect(guessTextureMapKind('Brick_BaseColor.png')).toBe('baseColor');
    expect(guessTextureMapKind('Brick_Base_Color.png')).toBe('baseColor');
    expect(guessTextureMapKind('Brick_Albedo.png')).toBe('baseColor');
    expect(guessTextureMapKind('Brick_Normal.png')).toBe('normal');
    expect(guessTextureMapKind('Brick_nrm.png')).toBe('normal');
    expect(guessTextureMapKind('Brick_Roughness.png')).toBe('roughness');
    expect(guessTextureMapKind('Brick_Metallic.png')).toBe('metalness');
    expect(guessTextureMapKind('Brick_Ambient_Occlusion.png')).toBe('ao');
    expect(guessTextureMapKind('Brick_AO.png')).toBe('ao');
    expect(guessTextureMapKind('Brick_Height.png')).toBe('height');
    expect(guessTextureMapKind('Brick_Bump.png')).toBe('height');
  });

  it('returns null when the name has no map word', () => {
    expect(guessTextureMapKind('Wood.png')).toBeNull();
    expect(guessTextureMapKind('tiling 15 2K.png')).toBeNull();
  });

  it('groups files by base name and assigns map indices', () => {
    const sets = detectTextureSets([
      'Brick_BaseColor.png',
      'Brick_Normal.png',
      'Brick_Roughness.png',
      'Brick_Metalness.png',
      'Brick_AO.png',
      'Brick_Height.png',
      'Wood_diffuse.png',
      'Wall_Base_Color.png',
      'Wall_Ambient_Occlusion.png',
    ]);
    expect(sets).toEqual([
      {
        name: 'Brick',
        maps: {
          baseColor: 0,
          normal: 1,
          roughness: 2,
          metalness: 3,
          ao: 4,
          height: 5,
        },
      },
      { name: 'Wood', maps: { baseColor: 6 } },
      { name: 'Wall', maps: { baseColor: 7, ao: 8 } },
    ]);
  });

  it('groups names regardless of case', () => {
    const sets = detectTextureSets(['Tile_color.png', 'TILE_NORMAL.png']);
    expect(sets).toEqual([{ name: 'Tile', maps: { baseColor: 0, normal: 1 } }]);
  });

  it('treats a name with no map word as the base color', () => {
    const sets = detectTextureSets(['Wood.png']);
    expect(sets).toEqual([{ name: 'Wood', maps: { baseColor: 0 } }]);
  });

  it('splits duplicate maps for the same base name into another set', () => {
    const sets = detectTextureSets(['Brick_color.png', 'Brick_normal.png', 'Brick_color.jpg']);
    expect(sets).toEqual([
      { name: 'Brick', maps: { baseColor: 0, normal: 1 } },
      { name: 'Brick (2)', maps: { baseColor: 2 } },
    ]);
  });
});
