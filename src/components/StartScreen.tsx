import { useEffect, useRef, useState } from 'react';
import { warmupCardDetector } from '../ml/cardDetector';
import { CameraModal, requestTiltSensorPermission } from './CameraModal';
import { loadPhotoFromBlob, type LoadedPhoto } from './imageLoader';

interface StartScreenProps {
  onPhotoLoaded: (photo: LoadedPhoto) => void;
}

function isMobileDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  const uaData = (navigator as Navigator & { userAgentData?: { mobile?: boolean } })
    .userAgentData;
  if (uaData?.mobile) return true;
  const ua = navigator.userAgent || '';
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return true;
  // iPadOS Safari reports a desktop Macintosh UA while exposing multi-touch.
  if (/Macintosh/i.test(ua) && navigator.maxTouchPoints > 1) return true;
  return false;
}

export function StartScreen({ onPhotoLoaded }: StartScreenProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const captureInputRef = useRef<HTMLInputElement | null>(null);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleBlob = async (blob: Blob) => {
    setError(null);
    setLoading(true);
    try {
      const photo = await loadPhotoFromBlob(blob);
      onPhotoLoaded(photo);
    } catch {
      setError("Couldn't read image.");
      setLoading(false);
    }
  };

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            void handleBlob(file);
            return;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, []);

  // Pre-warm the card detector worker after initial paint so post-photo detection is faster.
  useEffect(() => {
    const win = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (handle: number) => void;
    };
    if (typeof win.requestIdleCallback === 'function') {
      const handle = win.requestIdleCallback(() => {
        void warmupCardDetector();
      }, { timeout: 1000 });
      return () => {
        win.cancelIdleCallback?.(handle);
      };
    }
    const timer = window.setTimeout(() => {
      void warmupCardDetector();
    }, 150);
    return () => window.clearTimeout(timer);
  }, []);

  const mobile = isMobileDevice();
  const hasWebCamera =
    typeof navigator !== 'undefined' &&
    typeof navigator.mediaDevices?.getUserMedia === 'function';

  const handleCaptureExperience = () => {
    setError(null);
    if (!hasWebCamera) {
      captureInputRef.current?.click();
      return;
    }
    void requestTiltSensorPermission();
    setCameraOpen(true);
  };

  const handleSystemCamera = () => {
    setError(null);
    captureInputRef.current?.click();
  };

  const handleFallbackNativeCamera = () => {
    setCameraOpen(false);
    captureInputRef.current?.click();
  };

  return (
    <main
      className={`start-screen ${dragging ? 'is-dragging' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files?.[0];
        if (file && file.type.startsWith('image/')) {
          void handleBlob(file);
        }
      }}
    >
      <div className="start-card">
        <div className="brand-mark" aria-hidden="true">
          <svg width="36" height="36" viewBox="0 0 32 32" fill="none">
            <rect
              x="2.5"
              y="6.5"
              width="27"
              height="19"
              rx="3"
              stroke="currentColor"
              strokeWidth="1.8"
            />
            <line
              x1="7"
              y1="20.5"
              x2="25"
              y2="20.5"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <line
              x1="7"
              y1="18.2"
              x2="7"
              y2="22.8"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <line
              x1="16"
              y1="19"
              x2="16"
              y2="22"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
            <line
              x1="25"
              y1="18.2"
              x2="25"
              y2="22.8"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
          </svg>
        </div>

        <h1 className="start-title">Card Scale</h1>
        <p className="start-subtitle">Place a card next to what you&apos;re measuring.</p>

        <div className="start-actions">
          <button
            type="button"
            className="btn-primary btn-capture"
            onClick={handleCaptureExperience}
            disabled={loading}
          >
            <span className="btn-capture-title">Web Capture</span>
            <span className="btn-capture-subtitle">Supports height</span>
          </button>

          <div className={`start-secondary-actions ${mobile ? 'is-two-col' : ''}`}>
            {mobile ? (
              <button
                type="button"
                className="btn-secondary btn-large"
                onClick={handleSystemCamera}
                disabled={loading}
              >
                System Camera
              </button>
            ) : null}
            <button
              type="button"
              className="btn-secondary btn-large"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
            >
              {loading ? 'Opening…' : 'Upload Photo'}
            </button>
          </div>
        </div>

        {!mobile ? <p className="start-hint">Or drop / paste an image</p> : null}
        {error ? <p className="start-error">{error}</p> : null}
      </div>

      <p className="privacy-line">Private · runs on-device</p>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="visually-hidden"
        aria-label="Choose photo"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (file) void handleBlob(file);
        }}
      />

      <input
        ref={captureInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        className="visually-hidden"
        aria-label="Capture photo with camera"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (file) void handleBlob(file);
        }}
      />

      {cameraOpen ? (
        <CameraModal
          onCapture={(photo) => {
            setCameraOpen(false);
            onPhotoLoaded(photo);
          }}
          onFallbackNativeCamera={handleFallbackNativeCamera}
          onClose={() => setCameraOpen(false)}
        />
      ) : null}
    </main>
  );
}
