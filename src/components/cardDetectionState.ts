import { createDefaultCenteredQuad } from '../geometry/homography';
import type { Quad } from '../geometry/types';
import type { DetectionStage } from '../ml/cardDetector';

export type CardDetectionPhase = 'loading' | 'detecting' | 'found' | 'not-found';

export interface CardDetectionState {
  phase: CardDetectionPhase;
  quad: Quad | null;
}

export interface DetectingCopy {
  title: string;
  subtitle: string;
}

export function isDetectingPhase(phase: CardDetectionPhase): boolean {
  return phase === 'loading' || phase === 'detecting';
}

export function createInitialDetectionState(detectorReady: boolean): CardDetectionState {
  return {
    phase: detectorReady ? 'detecting' : 'loading',
    quad: null,
  };
}

export function applyDetectionStage(
  state: CardDetectionState,
  stage: DetectionStage,
): CardDetectionState {
  if (!isDetectingPhase(state.phase)) {
    return state;
  }
  if (state.phase === stage) {
    return state;
  }
  return {
    phase: stage,
    quad: null,
  };
}

export function applyDetectionSuccess(quad: Quad): CardDetectionState {
  return {
    phase: 'found',
    quad,
  };
}

export function applyDetectionFallback(width: number, height: number): CardDetectionState {
  return {
    phase: 'not-found',
    quad: createDefaultCenteredQuad(width, height),
  };
}

export function applyManualQuadEdit(
  state: CardDetectionState,
  nextQuad: Quad,
): CardDetectionState {
  if (!state.quad || isDetectingPhase(state.phase)) {
    return state;
  }
  return {
    ...state,
    quad: nextQuad,
  };
}

export function applyResnapResult(
  state: CardDetectionState,
  refinedQuad: Quad,
  snappedEdges: number,
): CardDetectionState {
  if (!state.quad || isDetectingPhase(state.phase)) {
    return state;
  }
  return {
    phase: snappedEdges > 0 ? 'found' : state.phase,
    quad: refinedQuad,
  };
}

export function getDetectingCopy(phase: DetectionStage): DetectingCopy {
  if (phase === 'loading') {
    return {
      title: 'Loading detector…',
      subtitle: 'Preparing automatic card detection',
    };
  }
  return {
    title: 'Finding card…',
    subtitle: 'Locating card and snapping edges',
  };
}

export function getCardStatusCopy(
  phase: CardDetectionPhase,
  resnapFeedback: string | null,
): string {
  if (phase === 'loading') return 'Loading detector…';
  if (phase === 'detecting') return 'Finding card…';
  if (resnapFeedback) return resnapFeedback;
  if (phase === 'found') return 'Card locked — drag corners to fine-tune';
  return 'No card detected — drag the corners onto your card';
}
