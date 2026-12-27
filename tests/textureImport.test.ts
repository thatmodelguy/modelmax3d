import { describe, expect, it } from 'vitest';
import { detectTextureSet, guessTextureMapKind } from '../src/core/textureImport';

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

  it('puts files with different base names into one set and assigns map indices', () => {
    const set = detectTextureSet([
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
    expect(set).toEqual({
      name: 'Brick',
      maps: {
        baseColor: 0,
        normal: 1,
        roughness: 2,
        metalness: 3,
        ao: 4,
        height: 5,
      },
    });
  });

  it('assigns map names regardless of case', () => {
    const set = detectTextureSet(['Tile_color.png', 'TILE_NORMAL.png']);
    expect(set).toEqual({ name: 'Tile', maps: { baseColor: 0, normal: 1 } });
  });

  it('treats a name with no map word as the base color', () => {
    const set = detectTextureSet(['Wood.png']);
    expect(set).toEqual({ name: 'Wood', maps: { baseColor: 0 } });
  });

  it('keeps duplicate map names in the same set', () => {
    const set = detectTextureSet([
      'Brick_color.png',
      'Brick_normal.png',
      'Brick_color.jpg',
      'Brick_extra.png',
    ]);
    expect(set).toEqual({ name: 'Brick', maps: { baseColor: 0, normal: 1 } });
  });

  it('prefers an explicit base color over a file with no map word', () => {
    const set = detectTextureSet(['Wood.png', 'Brick_BaseColor.png', 'Brick_Normal.png']);
    expect(set).toEqual({ name: 'Wood', maps: { baseColor: 1, normal: 2 } });
  });
});
