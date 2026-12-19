import { describe, expect, it } from 'vitest';
import { Box3 } from 'three';
import { SCALE_FIGURE_HEIGHT, createScaleFigure } from '../src/view/scaleFigure';

describe('scale figure', () => {
  it('is 6 ft tall with its feet at the origin', () => {
    const figure = createScaleFigure();
    figure.updateMatrixWorld(true);
    const box = new Box3().setFromObject(figure);
    expect(SCALE_FIGURE_HEIGHT).toBe(72);
    expect(box.min.z).toBeCloseTo(0, 5);
    expect(box.max.z - box.min.z).toBeCloseTo(72, 5);
  });
});
