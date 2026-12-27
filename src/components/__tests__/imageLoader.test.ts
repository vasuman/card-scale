import { describe, expect, it, vi } from 'vitest';
import { extractLuma, refineCardQuad, sampleBilinear } from '../../geometry/refine';
import type { Quad } from '../../geometry/types';
import { createLazyLumaView, MAX_DIMENSION } from '../imageLoader';

describe('imageLoader', () => {
  it('uses a 3600 px workspace decode cap', () => {
    expect(MAX_DIMENSION).toBe(3600);
  });

  it('defers full-resolution luma allocation when passed into refineCardQuad and sampleBilinear', () => {
    const width = 320;
    const height = 240;
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const inside = x >= 80 && x <= 230 && y >= 65 && y <= 160;
        const p = (y * width + x) * 4;
        rgba[p] = inside ? 32 : 210;
        rgba[p + 1] = inside ? 42 : 204;
        rgba[p + 2] = inside ? 56 : 196;
        rgba[p + 3] = 255;
      }
    }

    const computeSpy = vi.fn(extractLuma);
    const lazyLuma = createLazyLumaView(rgba, width, height, computeSpy);

    expect(lazyLuma instanceof Float32Array).toBe(true);
    expect(computeSpy).not.toHaveBeenCalled();

    const roughQuad: Quad = [
      { x: 83, y: 68 },
      { x: 227, y: 67 },
      { x: 228, y: 158 },
      { x: 82, y: 157 },
    ];
    const fromLazy = refineCardQuad(lazyLuma, width, height, roughQuad);
    const fromRgba = refineCardQuad(rgba, width, height, roughQuad);

    expect(fromLazy.snappedEdges).toBe(4);
    expect(fromLazy.quad).toEqual(fromRgba.quad);
    expect(computeSpy).not.toHaveBeenCalled();

    // Direct bilinear sampling also reads registered RGBA without materializing luma.
    const expectedLuma = extractLuma(rgba, width, height);
    const sampled = sampleBilinear(lazyLuma, width, height, 100.25, 100.75);
    expect(sampled).toBeCloseTo(sampleBilinear(expectedLuma, width, height, 100.25, 100.75), 5);
    expect(computeSpy).not.toHaveBeenCalled();

    // Accessing TypedArray properties lazily materializes once and matches extractLuma.
    expect(lazyLuma.length).toBe(width * height);
    expect(computeSpy).toHaveBeenCalledTimes(1);
    expect(lazyLuma[0]).toBeCloseTo(expectedLuma[0], 5);
    expect(lazyLuma[100 * width + 100]).toBeCloseTo(expectedLuma[100 * width + 100], 5);
    expect(computeSpy).toHaveBeenCalledTimes(1);
  });
});
