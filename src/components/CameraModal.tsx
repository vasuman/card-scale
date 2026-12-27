import { useEffect, useRef, useState } from 'react';
import { loadPhotoFromVideo, type LoadedPhoto } from './imageLoader';

interface CameraModalProps {
  onCapture: (photo: LoadedPhoto) => void;
  onFallbackNativeCamera: () => void;
  onClose: () => void;
}

export function CameraModal({
  onCapture,
  onFallbackNativeCamera,
  onClose,
}: CameraModalProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let stream: MediaStream | null = null;

    async function startCamera() {
      if (typeof navigator.mediaDevices?.getUserMedia !== 'function') {
        onFallbackNativeCamera();
        return;
      }

      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        });
        if (!active) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play();
          if (active) setReady(true);
        }
      } catch {
        if (active) {
          setError('Camera access unavailable.');
        }
      }
    }

    startCamera();

    return () => {
      active = false;
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
    };
  }, [onFallbackNativeCamera]);

  const handleShutter = () => {
    const video = videoRef.current;
    if (!video || !ready) return;
    try {
      const photo = loadPhotoFromVideo(video);
      onCapture(photo);
    } catch {
      setError('Could not capture frame.');
    }
  };

  return (
    <div className="camera-modal" role="dialog" aria-modal="true" aria-label="Camera">
      <div className="camera-top-bar">
        <button type="button" className="btn-ghost-dark" onClick={onClose}>
          Cancel
        </button>
        <span className="camera-hint">Keep card and object flat in frame</span>
        <button type="button" className="btn-ghost-dark" onClick={onFallbackNativeCamera}>
          System camera
        </button>
      </div>

      <div className="camera-viewport">
        {error ? (
          <div className="camera-error">
            <p>{error}</p>
            <button type="button" className="btn-primary-light" onClick={onFallbackNativeCamera}>
              Open system camera
            </button>
          </div>
        ) : (
          <video ref={videoRef} playsInline muted className="camera-video" />
        )}
      </div>

      <div className="camera-controls">
        <button
          type="button"
          className="shutter-btn"
          onClick={handleShutter}
          disabled={!ready || Boolean(error)}
          aria-label="Take photo"
        >
          <span className="shutter-inner" />
        </button>
      </div>
    </div>
  );
}
