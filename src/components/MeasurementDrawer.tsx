import { useState } from 'react';
import { formatDistance, type Measurement, type Unit } from '../geometry/types';

interface MeasurementDrawerProps {
  measurements: Measurement[];
  distancesMm: Map<string, number | null>;
  selectedId: string | null;
  unit: Unit;
  emptyHint?: string;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onClearAll: () => void;
  onSaveImage: () => void;
}

export function MeasurementDrawer({
  measurements,
  distancesMm,
  selectedId,
  unit,
  emptyHint = 'Tap two points to measure',
  onSelect,
  onDelete,
  onClearAll,
  onSaveImage,
}: MeasurementDrawerProps) {
  const [expanded, setExpanded] = useState(false);

  const activeId = selectedId ?? measurements[measurements.length - 1]?.id ?? null;
  const activeDist = activeId ? distancesMm.get(activeId) ?? null : null;

  const summaryText =
    measurements.length === 0
      ? emptyHint
      : activeDist !== null
        ? `${formatDistance(activeDist, unit)} · ${measurements.length} ${
            measurements.length === 1 ? 'measurement' : 'measurements'
          }`
        : `${measurements.length} ${measurements.length === 1 ? 'measurement' : 'measurements'}`;

  return (
    <div className={`drawer ${expanded ? 'drawer-expanded' : ''}`}>
      <div className="drawer-bar">
        <button
          type="button"
          className="drawer-toggle"
          onClick={() => setExpanded((v) => !v)}
          disabled={measurements.length === 0}
          aria-expanded={expanded}
        >
          <span className="drawer-summary">{summaryText}</span>
          {measurements.length > 0 ? (
            <svg
              className={`drawer-chevron ${expanded ? 'rotated' : ''}`}
              width="16"
              height="16"
              viewBox="0 0 16 16"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M4 10L8 6L12 10"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          ) : null}
        </button>

        <button
          type="button"
          className="btn-secondary btn-compact"
          onClick={onSaveImage}
          title="Save annotated PNG"
        >
          Save image
        </button>
      </div>

      {expanded && measurements.length > 0 ? (
        <div className="drawer-content">
          <ul className="measurement-list">
            {measurements.map((m, idx) => {
              const dist = distancesMm.get(m.id) ?? null;
              const isSelected = m.id === selectedId;
              return (
                <li
                  key={m.id}
                  className={`measurement-row ${isSelected ? 'selected' : ''}`}
                >
                  <button
                    type="button"
                    className="measurement-select"
                    onClick={() => onSelect(m.id)}
                  >
                    <span className="measurement-index">#{idx + 1}</span>
                    {m.kind === 'height' ? (
                      <span className="measurement-kind-badge">Height</span>
                    ) : null}
                    <span className="measurement-value">
                      {dist !== null ? formatDistance(dist, unit) : '—'}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="measurement-delete"
                    onClick={() => onDelete(m.id)}
                    aria-label={`Delete measurement ${idx + 1}`}
                  >
                    ×
                  </button>
                </li>
              );
            })}
          </ul>
          <div className="drawer-footer">
            <button type="button" className="btn-text-danger" onClick={onClearAll}>
              Clear all
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
