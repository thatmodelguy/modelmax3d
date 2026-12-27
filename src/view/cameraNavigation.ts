import * as THREE from 'three';

/** Default camera position, far plane, and maximum orbit distance. */
export const DEFAULT_CAMERA_POSITION = [130, -170, 130] as const;
export const DEFAULT_CAMERA_FAR = 20000;
export const DEFAULT_CAMERA_MAX_DISTANCE = 6000;
/** Closest camera distance to its target and camera near clip (inches). */
export const MIN_CAMERA_DISTANCE = 0.05;
/** Near clip as a fraction of the camera distance, to keep depth precision when zoomed out. */
const CAMERA_NEAR_RATIO = 0.01;

/** Near clip for a camera at the given distance from its target (inches). */
export function cameraNearForDistance(distance: number): number {
  if (!Number.isFinite(distance) || distance <= 0) return MIN_CAMERA_DISTANCE;
  return Math.max(MIN_CAMERA_DISTANCE, distance * CAMERA_NEAR_RATIO);
}
/** Lowest and highest wheel zoom speed multipliers. */
export const MIN_ZOOM_SPEED = 0.1;
export const MAX_ZOOM_SPEED = 5;
/** World inches moved per wheel notch at the default view distance. */
const ZOOM_STEP = 12;
/** Distance at which one wheel notch moves ZOOM_STEP inches. */
const ZOOM_REFERENCE_DISTANCE = Math.hypot(...DEFAULT_CAMERA_POSITION);
/** Closest orbit target distance after a wheel zoom (inches). */
const MIN_ZOOM_TARGET_DISTANCE = 24;

/** Keep a zoom speed multiplier inside the supported range. */
export function clampZoomSpeed(speed: number): number {
  return Math.max(MIN_ZOOM_SPEED, Math.min(MAX_ZOOM_SPEED, speed));
}

/** Wheel distance in inches for one notch at the given camera distance and speed. */
export function zoomStepForDistance(distance: number, speed = 1): number {
  const scaled = Math.max(ZOOM_STEP, distance * (ZOOM_STEP / ZOOM_REFERENCE_DISTANCE));
  return scaled * clampZoomSpeed(speed);
}

/** The parts of OrbitControls used by the custom camera navigation. */
export interface CameraControls {
  target: THREE.Vector3;
  maxDistance: number;
  enableZoom: boolean;
  update(): void;
}

function forwardDirection(camera: THREE.PerspectiveCamera): THREE.Vector3 {
  return new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
}

/** Custom wheel zoom and middle-drag orbit around the model under the cursor. */
export function bindCameraNavigation(
  canvas: HTMLCanvasElement,
  camera: THREE.PerspectiveCamera,
  controls: CameraControls,
  pickOrbitPoint: (clientX: number, clientY: number) => THREE.Vector3 | null,
  getZoomSpeed: () => number = () => 1,
): void {
  let orbitDrag: {
    pointerId: number;
    lastX: number;
    lastY: number;
    pivot: THREE.Vector3;
  } | null = null;

  canvas.addEventListener(
    'wheel',
    (event) => {
      // App.setCameraZoomLock toggles enableZoom to pause wheel zoom.
      if (!controls.enableZoom) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      let delta = event.deltaY;
      if (event.deltaMode === 1) delta *= 16;
      else if (event.deltaMode === 2) delta *= 100;
      if (delta === 0) return;
      const notches = Math.max(-3, Math.min(3, delta / 100));
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
      camera.updateMatrixWorld();
      const rayDir = new THREE.Vector3(nx, ny, 0.5)
        .unproject(camera)
        .sub(camera.position)
        .normalize();
      const forward = forwardDirection(camera);
      const oldDistance = camera.position.distanceTo(controls.target);
      const step = -notches * zoomStepForDistance(oldDistance, getZoomSpeed());
      const minDist = Math.min(MIN_ZOOM_TARGET_DISTANCE, oldDistance);
      const maxDist = Math.max(controls.maxDistance, oldDistance);
      const nextDistance = Math.max(minDist, Math.min(maxDist, oldDistance - step));
      camera.position.addScaledVector(rayDir, step);
      controls.target.copy(camera.position).addScaledVector(forward, nextDistance);
      controls.update();
    },
    { capture: true, passive: false },
  );

  canvas.addEventListener(
    'pointerdown',
    (event) => {
      if (event.button !== 1) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      const pivot = pickOrbitPoint(event.clientX, event.clientY) ?? controls.target.clone();
      orbitDrag = {
        pointerId: event.pointerId,
        lastX: event.clientX,
        lastY: event.clientY,
        pivot,
      };
      try {
        canvas.setPointerCapture(event.pointerId);
      } catch {
        // Pointer capture is optional.
      }
    },
    { capture: true },
  );

  canvas.addEventListener('pointermove', (event) => {
    const drag = orbitDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    const dx = event.clientX - drag.lastX;
    const dy = event.clientY - drag.lastY;
    drag.lastX = event.clientX;
    drag.lastY = event.clientY;
    if (dx === 0 && dy === 0) return;
    event.preventDefault();
    const height = Math.max(1, canvas.clientHeight);
    const angleX = (2 * Math.PI * dx) / height;
    const angleY = (2 * Math.PI * dy) / height;
    const upAxis = camera.up.clone().normalize();
    const qH = new THREE.Quaternion().setFromAxisAngle(upAxis, -angleX);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion).normalize();
    const qV = new THREE.Quaternion().setFromAxisAngle(right, -angleY);
    const rotation = new THREE.Quaternion().multiplyQuaternions(qV, qH);
    const keepDistance = Math.max(MIN_CAMERA_DISTANCE, camera.position.distanceTo(controls.target));
    const offset = camera.position.clone().sub(drag.pivot).applyQuaternion(rotation);
    camera.position.copy(drag.pivot).add(offset);
    camera.quaternion.premultiply(rotation).normalize();
    camera.updateMatrixWorld();
    controls.target.copy(camera.position).addScaledVector(forwardDirection(camera), keepDistance);
    controls.update();
  });

  const endOrbit = (event: PointerEvent) => {
    if (!orbitDrag || event.pointerId !== orbitDrag.pointerId) return;
    orbitDrag = null;
    try {
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    } catch {
      // Pointer capture is optional.
    }
  };
  canvas.addEventListener('pointerup', endOrbit);
  canvas.addEventListener('pointercancel', endOrbit);
}
