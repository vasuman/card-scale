export interface Point {
  x: number;
  y: number;
}

export type Quad = [Point, Point, Point, Point];

export type HomographyMatrix = readonly [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

export type Unit = 'cm' | 'mm' | 'in';

export type MeasurementKind = 'planar' | 'height';

export interface Measurement {
  id: string;
  a: Point;
  b: Point;
  kind?: MeasurementKind;
}

export interface CardCalibration {
  quad: Quad;
  pxToMm: HomographyMatrix;
  mmToPx: HomographyMatrix;
  centroidW: number;
}

export interface RefinementResult {
  quad: Quad;
  meanResidualPx: number;
  snappedEdges: number;
}

export function formatDistance(mm: number, unit: Unit): string {
  if (!Number.isFinite(mm) || mm < 0) return '—';
  switch (unit) {
    case 'mm':
      return `${mm < 100 ? mm.toFixed(1) : Math.round(mm)} mm`;
    case 'cm':
      return `${(mm / 10).toFixed(mm < 1000 ? 2 : 1)} cm`;
    case 'in':
      return `${(mm / 25.4).toFixed(2)} in`;
  }
}
