export type GravitySource = 'gravity-sensor' | 'device-orientation' | 'exif-makernote';

/**
 * Unit gravity vector pointing downward (direction of gravitational pull) in
 * decoded image camera coordinates:
 *   +X: right in the decoded image
 *   +Y: down in the decoded image
 *   +Z: forward out of the rear camera lens into the scene
 */
export interface CapturedGravity {
  gx: number;
  gy: number;
  gz: number;
  source: GravitySource;
}
