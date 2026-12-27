import { describe, expect, it } from 'vitest';
import { createDefaultCenteredQuad } from '../../geometry/homography';
import type { Quad } from '../../geometry/types';
import {
  applyDetectionFallback,
  applyDetectionStage,
  applyDetectionSuccess,
  applyManualQuadEdit,
  applyResnapResult,
  createInitialDetectionState,
  getCardStatusCopy,
  getDetectingCopy,
  isDetectingPhase,
} from '../cardDetectionState';

const SAMPLE_CARD_QUAD: Quad = [
  { x: 120, y: 180 },
  { x: 460, y: 190 },
  { x: 455, y: 405 },
  { x: 115, y: 395 },
];

describe('cardDetectionState', () => {
  it('starts with quad unset (null) while loading or detecting', () => {
    const cold = createInitialDetectionState(false);
    expect(cold.phase).toBe('loading');
    expect(cold.quad).toBeNull();
    expect(isDetectingPhase(cold.phase)).toBe(true);

    const warm = createInitialDetectionState(true);
    expect(warm.phase).toBe('detecting');
    expect(warm.quad).toBeNull();
    expect(isDetectingPhase(warm.phase)).toBe(true);
  });

  it('transitions loading -> detecting without revealing any fallback quad', () => {
    const s0 = createInitialDetectionState(false);
    const s1 = applyDetectionStage(s0, 'detecting');
    expect(s1.phase).toBe('detecting');
    expect(s1.quad).toBeNull();
    expect(isDetectingPhase(s1.phase)).toBe(true);
  });

  it('reveals the detected quad on success and ignores late stage updates', () => {
    const resolved = applyDetectionSuccess(SAMPLE_CARD_QUAD);
    expect(resolved.phase).toBe('found');
    expect(resolved.quad).toEqual(SAMPLE_CARD_QUAD);
    expect(isDetectingPhase(resolved.phase)).toBe(false);

    const afterLateStage = applyDetectionStage(resolved, 'detecting');
    expect(afterLateStage).toEqual(resolved);
  });

  it('reveals the centered starter quad only on failure / no card found', () => {
    const fallback = applyDetectionFallback(1200, 900);
    expect(fallback.phase).toBe('not-found');
    expect(fallback.quad).toEqual(createDefaultCenteredQuad(1200, 900));
    expect(isDetectingPhase(fallback.phase)).toBe(false);
  });

  it('preserves quad in place during manual edits and re-snap without flashing a fallback box', () => {
    const detecting = createInitialDetectionState(true);
    expect(applyManualQuadEdit(detecting, SAMPLE_CARD_QUAD)).toEqual(detecting);
    expect(applyResnapResult(detecting, SAMPLE_CARD_QUAD, 4)).toEqual(detecting);

    const fallback = applyDetectionFallback(1200, 900);
    const edited = applyManualQuadEdit(fallback, SAMPLE_CARD_QUAD);
    expect(edited.phase).toBe('not-found');
    expect(edited.quad).toEqual(SAMPLE_CARD_QUAD);

    const resnappedNoEdges = applyResnapResult(edited, SAMPLE_CARD_QUAD, 0);
    expect(resnappedNoEdges.phase).toBe('not-found');
    expect(resnappedNoEdges.quad).toEqual(SAMPLE_CARD_QUAD);

    const refinedQuad: Quad = [
      { x: 122, y: 181 },
      { x: 459, y: 191 },
      { x: 454, y: 404 },
      { x: 117, y: 394 },
    ];
    const resnappedLocked = applyResnapResult(edited, refinedQuad, 4);
    expect(resnappedLocked.phase).toBe('found');
    expect(resnappedLocked.quad).toEqual(refinedQuad);
  });

  it('uses simple consumer-friendly copy without ML runtime jargon', () => {
    const loadingCopy = getDetectingCopy('loading');
    const detectingCopy = getDetectingCopy('detecting');
    const allStrings = [
      loadingCopy.title,
      loadingCopy.subtitle,
      detectingCopy.title,
      detectingCopy.subtitle,
      getCardStatusCopy('loading', null),
      getCardStatusCopy('detecting', null),
      getCardStatusCopy('found', null),
      getCardStatusCopy('not-found', null),
      getCardStatusCopy('found', 'Edges aligned'),
    ];

    const jargon = /\b(litert|tflite|wasm|onnx|webgpu|640x640|640×640|tensor|worker)\b/i;
    for (const text of allStrings) {
      expect(text).not.toMatch(jargon);
    }

    expect(getCardStatusCopy('not-found', null)).toMatch(/no card detected/i);
    expect(getCardStatusCopy('not-found', null)).toMatch(/drag/i);
  });
});
