import { useEffect, useState } from 'react';
import type { LoadedPhoto } from './imageLoader';
import './UltrawideHint.css';

interface UltrawideHintProps {
  photo: LoadedPhoto;
}

export function UltrawideHint({ photo }: UltrawideHintProps) {
  const [dismissed, setDismissed] = useState(false);

  useEffect(() => {
    setDismissed(false);
  }, [photo]);

  if (!photo.exif?.isUltrawide || dismissed) {
    return null;
  }

  return (
    <div className="ultrawide-hint-wrap">
      <div className="ultrawide-hint-pill" role="note">
        <span>Ultrawide lens detected — try the main 1× camera for tighter accuracy</span>
        <button
          type="button"
          className="ultrawide-hint-dismiss"
          aria-label="Dismiss lens tip"
          onClick={() => setDismissed(true)}
        >
          ×
        </button>
      </div>
    </div>
  );
}
