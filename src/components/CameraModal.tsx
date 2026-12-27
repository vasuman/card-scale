import { useCallback, useEffect, useRef, useState } from 'react';
import {
  deviceOrientationToCameraGravity,
  deviceUpToCameraGravity,
} from '../geometry/height';
import type { CapturedGravity } from '../types';
import { loadPhotoFromVideo, type LoadedPhoto } from './imageLoader';

interface CameraModalProps {
  onCapture: (photo: LoadedPhoto) => void;
  onFallbackNativeCamera?: () => void;
  onClose: () => void;
}

interface GravitySensorLike {
  x?: number | null;
  y?: number | null;
  z?: number | null;
  start: () => void;
  stop: () => void;
  addEventListener: (type: string, listener: EventListener) => void;
  removeEventListener: (type: string, listener: EventListener) => void;
}

interface GravitySensorCtor {
  new (options?: { frequency?: number }): GravitySensorLike;
}

interface DeviceOrientationEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

function getScreenOrientationAngle(): number {
  if (typeof window === 'undefined') return 0;
  const screenAngle = window.screen?.orientation?.angle;
  if (typeof screenAngle === 'number' && Number.isFinite(screenAngle)) {
    return screenAngle;
  }
  const legacyAngle = (window as Window & { orientation?: number }).orientation;
  if (typeof legacyAngle === 'number' && Number.isFinite(legacyAngle)) {
    return legacyAngle;
  }
  return 0;
}

function needsIosOrientationPermission(): boolean {
  if (typeof window === 'undefined') return false;
  const ctor = window.DeviceOrientationEvent as
    | (typeof DeviceOrientationEvent & DeviceOrientationEventWithPermission)
    | undefined;
  return typeof ctor?.requestPermission === 'function';
}

let cachedTiltPermission: 'unknown' | 'granted' | 'denied' = 'unknown';
let pendingTiltPermission: Promise<'granted' | 'denied' | 'not-needed'> | null = null;

export function requestTiltSensorPermission(): Promise<'granted' | 'denied' | 'not-needed'> {
  if (!needsIosOrientationPermission()) {
    cachedTiltPermission = 'granted';
    return Promise.resolve('not-needed');
  }
  if (cachedTiltPermission === 'granted') {
    return Promise.resolve('granted');
  }
  if (pendingTiltPermission) {
    return pendingTiltPermission;
  }
  const ctor = window.DeviceOrientationEvent as typeof DeviceOrientationEvent &
    DeviceOrientationEventWithPermission;
  pendingTiltPermission = Promise.resolve()
    .then(() => ctor.requestPermission?.())
    .then((res) => {
      const outcome = res === 'granted' ? 'granted' : 'denied';
      cachedTiltPermission = outcome;
      return outcome;
    })
    .catch(() => {
      cachedTiltPermission = 'denied';
      return 'denied' as const;
    })
    .finally(() => {
      pendingTiltPermission = null;
    });
  return pendingTiltPermission;
}

function smoothGravity(
  prev: CapturedGravity | null,
  next: CapturedGravity,
  alpha = 0.25,
): CapturedGravity {
  if (!prev) return next;
  const gx = prev.gx * (1 - alpha) + next.gx * alpha;
  const gy = prev.gy * (1 - alpha) + next.gy * alpha;
  const gz = prev.gz * (1 - alpha) + next.gz * alpha;
  const len = Math.hypot(gx, gy, gz);
  if (!Number.isFinite(len) || len < 1e-6) return next;
  return {
    gx: gx / len,
    gy: gy / len,
    gz: gz / len,
    source: next.source,
  };
}

export function CameraModal({
  onCapture,
  onFallbackNativeCamera,
  onClose,
}: CameraModalProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const smoothedGravityRef = useRef<CapturedGravity | null>(null);

  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [liveTilt, setLiveTilt] = useState<{ elevationDeg: number; rollDeg: number } | null>(null);
  const lastTiltUiUpdateRef = useRef(0);
  const [tiltPermission, setTiltPermission] = useState<'unknown' | 'needed' | 'granted' | 'denied'>(
    () => {
      if (!needsIosOrientationPermission() || cachedTiltPermission === 'granted') return 'granted';
      if (cachedTiltPermission === 'denied') return 'denied';
      return 'needed';
    },
  );

  // Sync if permission request was initiated by the opening user gesture
  useEffect(() => {
    if (!pendingTiltPermission) return;
    let active = true;
    void pendingTiltPermission.then((res) => {
      if (!active) return;
      setTiltPermission(res === 'denied' ? 'denied' : 'granted');
    });
    return () => {
      active = false;
    };
  }, []);

  const pushGravitySample = useCallback((sample: CapturedGravity | null) => {
    if (!sample) return;
    const smoothed = smoothGravity(smoothedGravityRef.current, sample);
    smoothedGravityRef.current = smoothed;
    const now = performance.now();
    if (now - lastTiltUiUpdateRef.current >= 100) {
      lastTiltUiUpdateRef.current = now;
      const elevationDeg = Math.round(
        (Math.asin(Math.max(-1, Math.min(1, smoothed.gz))) * 180) / Math.PI,
      );
      const rollDeg = Math.round((Math.atan2(smoothed.gx, smoothed.gy) * 180) / Math.PI);
      setLiveTilt({ elevationDeg, rollDeg });
    }
  }, []);

  // Start high-resolution rear camera video stream (gracefully falling back on older devices)
  useEffect(() => {
    let active = true;
    let stream: MediaStream | null = null;

    async function startCamera() {
      if (typeof navigator.mediaDevices?.getUserMedia !== 'function') {
        if (onFallbackNativeCamera) {
          onFallbackNativeCamera();
        } else if (active) {
          setError('Camera access unavailable.');
        }
        return;
      }

      try {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: 'environment' },
              width: { ideal: 3840 },
              height: { ideal: 2160 },
            },
            audio: false,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { ideal: 'environment' } },
            audio: false,
          });
        }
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

  // Listen to GravitySensor (when supported) or DeviceOrientationEvent for live tilt capture
  useEffect(() => {
    if (tiltPermission === 'needed' || tiltPermission === 'denied') return;

    let stopped = false;
    let gravitySensor: GravitySensorLike | null = null;
    let usingGravitySensor = false;

    const onOrientation = (e: DeviceOrientationEvent) => {
      if (stopped || usingGravitySensor) return;
      if (typeof e.beta !== 'number' || typeof e.gamma !== 'number') return;
      const sample = deviceOrientationToCameraGravity(
        e.beta,
        e.gamma,
        getScreenOrientationAngle(),
      );
      pushGravitySample(sample);
    };

    const SensorCtor = (window as Window & { GravitySensor?: GravitySensorCtor }).GravitySensor;
    if (typeof SensorCtor === 'function') {
      try {
        const sensor = new SensorCtor({ frequency: 30 });
        const onReading = () => {
          if (stopped) return;
          if (
            typeof sensor.x !== 'number' ||
            typeof sensor.y !== 'number' ||
            typeof sensor.z !== 'number'
          ) {
            return;
          }
          usingGravitySensor = true;
          const sample = deviceUpToCameraGravity(
            sensor.x,
            sensor.y,
            sensor.z,
            getScreenOrientationAngle(),
            'gravity-sensor',
          );
          pushGravitySample(sample);
        };
        const onError = () => {
          usingGravitySensor = false;
        };
        sensor.addEventListener('reading', onReading);
        sensor.addEventListener('error', onError);
        sensor.start();
        gravitySensor = sensor;
      } catch {
        gravitySensor = null;
      }
    }

    window.addEventListener('deviceorientation', onOrientation);

    return () => {
      stopped = true;
      window.removeEventListener('deviceorientation', onOrientation);
      if (gravitySensor) {
        try {
          gravitySensor.stop();
        } catch {
          // Ignore stop errors on unstarted sensors.
        }
      }
    };
  }, [tiltPermission, pushGravitySample]);

  const handleEnableTilt = async () => {
    const res = await requestTiltSensorPermission();
    setTiltPermission(res === 'denied' ? 'denied' : 'granted');
  };

  const handleShutter = async () => {
    const video = videoRef.current;
    if (!video || !ready) return;

    if (tiltPermission === 'needed') {
      const res = await requestTiltSensorPermission();
      setTiltPermission(res === 'denied' ? 'denied' : 'granted');
    }

    try {
      const photo = loadPhotoFromVideo(video);
      const gravity = smoothedGravityRef.current;
      onCapture(gravity ? { ...photo, capturedGravity: gravity } : photo);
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

        <div className="camera-status-group">
          {tiltPermission === 'needed' ? (
            <button type="button" className="camera-tilt-btn" onClick={() => void handleEnableTilt()}>
              Enable tilt sensor
            </button>
          ) : liveTilt ? (
            <span
              className={`camera-tilt-badge ${
                liveTilt.elevationDeg > 65 ? 'is-steep' : ''
              }`}
            >
              <span className="camera-tilt-dot" aria-hidden="true" />
              <span
                className="camera-level-bar"
                style={{ transform: `rotate(${Math.max(-35, Math.min(35, -liveTilt.rollDeg))}deg)` }}
                aria-hidden="true"
              />
              {liveTilt.elevationDeg > 65
                ? `Steep angle · ${liveTilt.elevationDeg}°`
                : `Tilt ready · ${Math.max(0, liveTilt.elevationDeg)}°`}
            </span>
          ) : (
            <span className="camera-hint">Keep card and object in frame</span>
          )}
        </div>

        {onFallbackNativeCamera ? (
          <button type="button" className="btn-ghost-dark" onClick={onFallbackNativeCamera}>
            System camera
          </button>
        ) : (
          <span className="camera-bar-spacer" aria-hidden="true" />
        )}
      </div>

      <div className="camera-viewport">
        {error ? (
          <div className="camera-error">
            <p>{error}</p>
            {onFallbackNativeCamera ? (
              <button type="button" className="btn-primary-light" onClick={onFallbackNativeCamera}>
                Open system camera
              </button>
            ) : null}
          </div>
        ) : (
          <video ref={videoRef} playsInline muted className="camera-video" />
        )}
      </div>

      <div className="camera-controls">
        <button
          type="button"
          className="shutter-btn"
          onClick={() => void handleShutter()}
          disabled={!ready || Boolean(error)}
          aria-label="Take photo"
        >
          <span className="shutter-inner" />
        </button>
      </div>
    </div>
  );
}
