import { describe, expect, it } from 'vitest';
import {
  decodeCandidateMaskQuad,
  decodeDetections,
  NUM_ANCHORS,
  NUM_MASK_COEFFS,
  NUM_OUTPUT0_CHANNELS,
  PROTO_SIZE,
} from '../postprocess';
import { computeLetterbox, MODEL_INPUT_SIZE } from '../preprocess';

describe('640x640 LiteRT postprocessing', () => {
  it('rescales [0, 1] normalized LiteRT boxes to 640x640 letterbox and source coordinates', () => {
    expect(MODEL_INPUT_SIZE).toBe(640);
    expect(NUM_ANCHORS).toBe(8400);
    expect(PROTO_SIZE).toBe(160);

    const meta = computeLetterbox(1280, 960);
    expect(meta.scale).toBeCloseTo(0.5, 6);
    expect(meta.padLeft).toBeCloseTo(0, 6);
    expect(meta.padTop).toBe(80);

    const output0 = new Float32Array(NUM_OUTPUT0_CHANNELS * NUM_ANCHORS);

    // Anchor 12: normalized [0, 1] box centered at (0.5, 0.5), size (0.25, 0.15)
    // In 640x640 letterbox: cx=320, cy=320, w=160, h=96 => lx=[240, 400], ly=[272, 368]
    // In 1280x960 source: x=[480, 800], y=[(272-80)/0.5, (368-80)/0.5] = [384, 576]
    const a1 = 12;
    output0[a1] = 0.5;
    output0[NUM_ANCHORS + a1] = 0.5;
    output0[2 * NUM_ANCHORS + a1] = 0.25;
    output0[3 * NUM_ANCHORS + a1] = 0.15;
    output0[4 * NUM_ANCHORS + a1] = 0.87;

    // Anchor 50: overlapping lower-confidence duplicate (should be suppressed by NMS)
    const a2 = 50;
    output0[a2] = 0.505;
    output0[NUM_ANCHORS + a2] = 0.502;
    output0[2 * NUM_ANCHORS + a2] = 0.245;
    output0[3 * NUM_ANCHORS + a2] = 0.148;
    output0[4 * NUM_ANCHORS + a2] = 0.62;

    // Anchor 99: separate valid candidate
    const a3 = 99;
    output0[a3] = 0.2;
    output0[NUM_ANCHORS + a3] = 0.7;
    output0[2 * NUM_ANCHORS + a3] = 0.12;
    output0[3 * NUM_ANCHORS + a3] = 0.08;
    output0[5 * NUM_ANCHORS + a3] = 0.55;

    const cands = decodeDetections(output0, meta, 0.2, 0.45, 5);
    expect(cands.length).toBe(2);
    expect(cands[0].score).toBeCloseTo(0.87, 4);
    expect(cands[0].x1).toBeCloseTo(480, 1);
    expect(cands[0].x2).toBeCloseTo(800, 1);
    expect(cands[0].y1).toBeCloseTo(384, 1);
    expect(cands[0].y2).toBeCloseTo(576, 1);
    expect(cands[1].score).toBeCloseTo(0.55, 4);
  });

  it('decodes 160x160 stride-4 prototypes into a card quad', () => {
    const meta = computeLetterbox(640, 640);
    const output0 = new Float32Array(NUM_OUTPUT0_CHANNELS * NUM_ANCHORS);

    const a = 7;
    output0[a] = 0.5;
    output0[NUM_ANCHORS + a] = 0.5;
    output0[2 * NUM_ANCHORS + a] = 0.4; // 256 px
    output0[3 * NUM_ANCHORS + a] = 0.25; // 160 px
    output0[4 * NUM_ANCHORS + a] = 0.92;
    output0[9 * NUM_ANCHORS + a] = 1.0; // coeff[0] = 1

    const cands = decodeDetections(output0, meta, 0.2, 0.45, 5);
    expect(cands.length).toBe(1);

    // Fill prototype 0 with +4 inside [48..112] x [60..100] (stride-4 => [192..448] x [240..400])
    const output1 = new Float32Array(NUM_MASK_COEFFS * PROTO_SIZE * PROTO_SIZE);
    output1.fill(-4, 0, PROTO_SIZE * PROTO_SIZE);
    for (let y = 60; y <= 100; y++) {
      for (let x = 48; x <= 112; x++) {
        output1[y * PROTO_SIZE + x] = 4;
      }
    }

    const extracted = decodeCandidateMaskQuad(cands[0], output1, meta);
    expect(extracted).not.toBeNull();
    expect(extracted!.fillRatio).toBeGreaterThan(0.95);
  });
});
