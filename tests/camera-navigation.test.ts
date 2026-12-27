import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Quaternion, Vector3 } from 'three';
import {
  DEFAULT_CAMERA_POSITION,
  MAX_ZOOM_SPEED,
  MIN_CAMERA_DISTANCE,
  MIN_ZOOM_SPEED,
  bindCameraNavigation,
  cameraNearForDistance,
  zoomStepForDistance,
  type CameraControls,
} from '../src/view/cameraNavigation';

const WIDTH = 800;
const HEIGHT = 600;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;

interface Listener {
  fn: (event: TestEvent) => void;
  options: AddEventListenerOptions | boolean | undefined;
}

interface TestEvent {
  defaultPrevented: boolean;
  propagationStopped: boolean;
  preventDefault(): void;
  stopImmediatePropagation(): void;
}

class FakeCanvas {
  clientHeight = HEIGHT;
  rect = { left: 0, top: 0, width: WIDTH, height: HEIGHT };
  captured = new Set<number>();
  private listeners = new Map<string, Listener[]>();

  getBoundingClientRect() {
    return this.rect;
  }

  addEventListener(
    type: string,
    fn: (event: TestEvent) => void,
    options?: AddEventListenerOptions | boolean,
  ) {
    const list = this.listeners.get(type) ?? [];
    list.push({ fn, options });
    this.listeners.set(type, list);
  }

  setPointerCapture(pointerId: number) {
    this.captured.add(pointerId);
  }

  hasPointerCapture(pointerId: number) {
    return this.captured.has(pointerId);
  }

  releasePointerCapture(pointerId: number) {
    this.captured.delete(pointerId);
  }

  listenerOptions(type: string): Array<AddEventListenerOptions | boolean | undefined> {
    return (this.listeners.get(type) ?? []).map((listener) => listener.options);
  }

  dispatch(type: string, event: TestEvent) {
    for (const listener of this.listeners.get(type) ?? []) listener.fn(event);
  }
}

function baseEvent() {
  return {
    defaultPrevented: false,
    propagationStopped: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
    stopImmediatePropagation() {
      this.propagationStopped = true;
    },
  };
}

function wheelEvent(
  deltaY: number,
  extra: { deltaMode?: number; clientX?: number; clientY?: number } = {},
) {
  return {
    ...baseEvent(),
    deltaY,
    deltaMode: extra.deltaMode ?? 0,
    clientX: extra.clientX ?? CENTER_X,
    clientY: extra.clientY ?? CENTER_Y,
  };
}

function pointerEvent(extra: {
  button?: number;
  pointerId?: number;
  clientX?: number;
  clientY?: number;
} = {}) {
  return {
    ...baseEvent(),
    button: extra.button ?? 1,
    pointerId: extra.pointerId ?? 1,
    clientX: extra.clientX ?? CENTER_X,
    clientY: extra.clientY ?? CENTER_Y,
  };
}

const START = new Vector3(...DEFAULT_CAMERA_POSITION);

interface SetupOptions {
  pick?: (clientX: number, clientY: number) => Vector3 | null;
  configure?: (camera: PerspectiveCamera, controls: CameraControls) => void;
  zoomSpeed?: number;
}

function setup(options: SetupOptions = {}) {
  const canvas = new FakeCanvas();
  const camera = new PerspectiveCamera(45, WIDTH / HEIGHT, MIN_CAMERA_DISTANCE, 20000);
  camera.up.set(0, 0, 1);
  camera.position.copy(START);
  const controls: CameraControls & { updates: number } = {
    target: new Vector3(0, 0, 0),
    maxDistance: 6000,
    enableZoom: true,
    updates: 0,
    update() {
      this.updates++;
    },
  };
  options.configure?.(camera, controls);
  camera.lookAt(controls.target);
  camera.updateMatrixWorld();
  const pickCalls: Array<[number, number]> = [];
  bindCameraNavigation(
    canvas as unknown as HTMLCanvasElement,
    camera,
    controls,
    (x, y) => {
      pickCalls.push([x, y]);
      return options.pick?.(x, y) ?? null;
    },
    () => options.zoomSpeed ?? 1,
  );
  return { canvas, camera, controls, pickCalls };
}

/** Ray direction through a client point, matching the view camera math. */
function rayDirection(camera: PerspectiveCamera, clientX: number, clientY: number): Vector3 {
  camera.updateMatrixWorld();
  const nx = (clientX / WIDTH) * 2 - 1;
  const ny = -((clientY / HEIGHT) * 2 - 1);
  return new Vector3(nx, ny, 0.5).unproject(camera).sub(camera.position).normalize();
}

function forwardOf(camera: PerspectiveCamera): Vector3 {
  return new Vector3(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
}

function expectVectorClose(actual: Vector3, expected: Vector3, digits = 5) {
  expect(actual.x).toBeCloseTo(expected.x, digits);
  expect(actual.y).toBeCloseTo(expected.y, digits);
  expect(actual.z).toBeCloseTo(expected.z, digits);
}

describe('Camera wheel zoom', () => {
  it('registers a non-passive capture wheel listener', () => {
    const { canvas } = setup();
    expect(canvas.listenerOptions('wheel')).toEqual([{ capture: true, passive: false }]);
  });

  it('moves the camera 12 inches per notch along the center ray', () => {
    for (const deltaY of [-100, 100]) {
      const { canvas, camera, controls } = setup();
      const beforePosition = camera.position.clone();
      const beforeForward = forwardOf(camera);
      const oldDistance = camera.position.distanceTo(controls.target);
      const direction = rayDirection(camera, CENTER_X, CENTER_Y);
      const step = deltaY < 0 ? 12 : -12;
      const event = wheelEvent(deltaY);

      canvas.dispatch('wheel', event);

      expect(event.defaultPrevented).toBe(true);
      expect(event.propagationStopped).toBe(true);
      expectVectorClose(camera.position, beforePosition.clone().addScaledVector(direction, step));
      expect(camera.position.distanceTo(controls.target)).toBeCloseTo(oldDistance - step, 5);
      expectVectorClose(controls.target.clone().sub(camera.position).normalize(), beforeForward);
      expect(controls.updates).toBe(1);
    }
  });

  it('scales the zoom step with camera distance and the speed setting', () => {
    expect(zoomStepForDistance(30, 1)).toBeCloseTo(12, 5);
    const farStep = zoomStepForDistance(2500, 1);
    expect(farStep).toBeGreaterThan(100);
    expect(zoomStepForDistance(2500, 2)).toBeCloseTo(farStep * 2, 5);
    expect(zoomStepForDistance(2500, 99)).toBeCloseTo(farStep * MAX_ZOOM_SPEED, 5);
    expect(zoomStepForDistance(2500, 0.01)).toBeCloseTo(farStep * MIN_ZOOM_SPEED, 5);

    const far = (speed: number) =>
      setup({
        zoomSpeed: speed,
        configure: (camera, controls) => {
          camera.position.set(2500, 0, 0);
          controls.target.set(0, 0, 0);
        },
      });
    const normal = far(1);
    const beforeNormal = normal.camera.position.clone();
    normal.canvas.dispatch('wheel', wheelEvent(-100));
    const normalMove = normal.camera.position.distanceTo(beforeNormal);
    expect(normalMove).toBeCloseTo(farStep, 4);

    const fast = far(2);
    const beforeFast = fast.camera.position.clone();
    fast.canvas.dispatch('wheel', wheelEvent(-100));
    const fastMove = fast.camera.position.distanceTo(beforeFast);
    expect(fastMove).toBeCloseTo(normalMove * 2, 4);
  });

  it('zooms along the ray through an off-center cursor', () => {
    const { canvas, camera } = setup();
    const beforePosition = camera.position.clone();
    const expectedDirection = rayDirection(camera, 700, 100);
    expect(expectedDirection.distanceTo(forwardOf(camera))).toBeGreaterThan(0.1);

    canvas.dispatch('wheel', wheelEvent(-100, { clientX: 700, clientY: 100 }));

    expectVectorClose(camera.position, beforePosition.clone().addScaledVector(expectedDirection, 12));
  });

  it('limits one wheel event to three notches', () => {
    for (const deltaY of [-1000, 1000]) {
      const { canvas, camera, controls } = setup();
      const beforePosition = camera.position.clone();
      const oldDistance = camera.position.distanceTo(controls.target);
      const direction = rayDirection(camera, CENTER_X, CENTER_Y);
      const step = deltaY < 0 ? 36 : -36;

      canvas.dispatch('wheel', wheelEvent(deltaY));

      expectVectorClose(camera.position, beforePosition.clone().addScaledVector(direction, step));
      expect(camera.position.distanceTo(controls.target)).toBeCloseTo(oldDistance - step, 5);
    }
  });

  it('scales line and page wheel delta modes', () => {
    const cases = [
      // 10 lines * 16 = 160 -> 1.6 notches -> 19.2 inches.
      { deltaY: -10, deltaMode: 1, step: 19.2 },
      // 1 page * 100 = 100 -> 1 notch -> 12 inches.
      { deltaY: -1, deltaMode: 2, step: 12 },
    ];
    for (const item of cases) {
      const { canvas, camera } = setup();
      const beforePosition = camera.position.clone();
      const direction = rayDirection(camera, CENTER_X, CENTER_Y);

      canvas.dispatch('wheel', wheelEvent(item.deltaY, { deltaMode: item.deltaMode }));

      expectVectorClose(camera.position, beforePosition.clone().addScaledVector(direction, item.step));
    }
  });

  it('clamps the target distance to 24 inches while zooming in', () => {
    const near = setup({
      configure: (camera, controls) => {
        camera.position.set(30, 0, 0);
        controls.target.set(0, 0, 0);
      },
    });
    const beforePosition = near.camera.position.clone();

    near.canvas.dispatch('wheel', wheelEvent(-300));

    // The camera moves 36 inches, but the target stays 24 inches ahead.
    expect(near.camera.position.distanceTo(beforePosition)).toBeCloseTo(36, 5);
    expect(near.camera.position.distanceTo(near.controls.target)).toBeCloseTo(24, 5);
    expectVectorClose(
      near.controls.target.clone().sub(near.camera.position).normalize(),
      forwardOf(near.camera),
    );

    // Already closer than 24 inches: keep the current distance.
    const closer = setup({
      configure: (camera, controls) => {
        camera.position.set(10, 0, 0);
        controls.target.set(0, 0, 0);
      },
    });
    closer.canvas.dispatch('wheel', wheelEvent(-300));
    expect(closer.camera.position.distanceTo(closer.controls.target)).toBeCloseTo(10, 5);
  });

  it('clamps the target distance to the controls max distance while zooming out', () => {
    const { canvas, camera, controls } = setup({
      configure: (cam, ctrl) => {
        cam.position.set(5990, 0, 0);
        ctrl.target.set(0, 0, 0);
      },
    });

    canvas.dispatch('wheel', wheelEvent(300));

    expect(camera.position.distanceTo(controls.target)).toBeCloseTo(6000, 5);
  });

  it('pauses wheel zoom while enableZoom is false', () => {
    const { canvas, camera, controls } = setup({
      configure: (_camera, ctrl) => {
        ctrl.enableZoom = false;
      },
    });
    const before = camera.position.clone();
    const event = wheelEvent(-100);

    canvas.dispatch('wheel', event);

    expect(camera.position.equals(before)).toBe(true);
    expect(event.defaultPrevented).toBe(false);
    expect(controls.updates).toBe(0);
  });

  it('ignores wheel events with zero delta or a zero-size canvas', () => {
    const zeroDelta = setup();
    const beforeZero = zeroDelta.camera.position.clone();
    const zeroEvent = wheelEvent(0);
    zeroDelta.canvas.dispatch('wheel', zeroEvent);
    expect(zeroDelta.camera.position.equals(beforeZero)).toBe(true);
    expect(zeroEvent.defaultPrevented).toBe(true);
    expect(zeroDelta.controls.updates).toBe(0);

    const noSize = setup();
    noSize.canvas.rect = { left: 0, top: 0, width: 0, height: 0 };
    const beforeNoSize = noSize.camera.position.clone();
    noSize.canvas.dispatch('wheel', wheelEvent(-100));
    expect(noSize.camera.position.equals(beforeNoSize)).toBe(true);
    expect(noSize.controls.updates).toBe(0);
  });
});

describe('Camera middle-drag orbit', () => {
  const PIVOT = new Vector3(40, 20, 10);

  it('orbits around the picked point and keeps the camera distance', () => {
    const { canvas, camera, controls, pickCalls } = setup({ pick: () => PIVOT });
    const beforePosition = camera.position.clone();
    const beforePivotDistance = camera.position.distanceTo(PIVOT);
    const beforeTargetDistance = camera.position.distanceTo(controls.target);

    const down = pointerEvent({ clientX: 410, clientY: 320 });
    canvas.dispatch('pointerdown', down);

    expect(down.defaultPrevented).toBe(true);
    expect(down.propagationStopped).toBe(true);
    expect(pickCalls).toEqual([[410, 320]]);
    expect([...canvas.captured]).toEqual([1]);

    const move = pointerEvent({ clientX: 510, clientY: 320 });
    canvas.dispatch('pointermove', move);

    expect(move.defaultPrevented).toBe(true);
    expect(camera.position.distanceTo(PIVOT)).toBeCloseTo(beforePivotDistance, 5);
    expect(camera.position.distanceTo(controls.target)).toBeCloseTo(beforeTargetDistance, 5);
    expectVectorClose(controls.target.clone().sub(camera.position).normalize(), forwardOf(camera));

    // A 100 px horizontal drag turns -200/600 * 2π around the up axis.
    const angle = -(2 * Math.PI * 100) / HEIGHT;
    const rotation = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), angle);
    const expected = PIVOT.clone().add(
      beforePosition.clone().sub(PIVOT).applyQuaternion(rotation),
    );
    expectVectorClose(camera.position, expected);
    expect(controls.updates).toBe(1);
  });

  it('orbits around the camera right axis for a vertical drag', () => {
    const { canvas, camera, controls } = setup({ pick: () => PIVOT });
    const beforePosition = camera.position.clone();
    const beforeTargetDistance = camera.position.distanceTo(controls.target);
    const right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion).normalize();

    canvas.dispatch('pointerdown', pointerEvent({ clientX: 400, clientY: 200 }));
    canvas.dispatch('pointermove', pointerEvent({ clientX: 400, clientY: 260 }));

    const angle = -(2 * Math.PI * 60) / HEIGHT;
    const rotation = new Quaternion().setFromAxisAngle(right, angle);
    const expected = PIVOT.clone().add(
      beforePosition.clone().sub(PIVOT).applyQuaternion(rotation),
    );
    expectVectorClose(camera.position, expected);
    expect(camera.position.distanceTo(controls.target)).toBeCloseTo(beforeTargetDistance, 5);
  });

  it('uses the controls target as the pivot when no point is picked', () => {
    const { canvas, camera, controls } = setup();
    const pivot = controls.target.clone();
    const beforePosition = camera.position.clone();
    const beforeDistance = camera.position.distanceTo(pivot);
    const right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion).normalize();

    canvas.dispatch('pointerdown', pointerEvent());
    canvas.dispatch('pointermove', pointerEvent({ clientX: CENTER_X + 50, clientY: CENTER_Y + 25 }));

    const qH = new Quaternion().setFromAxisAngle(
      new Vector3(0, 0, 1),
      -(2 * Math.PI * 50) / HEIGHT,
    );
    const qV = new Quaternion().setFromAxisAngle(right, -(2 * Math.PI * 25) / HEIGHT);
    const rotation = new Quaternion().multiplyQuaternions(qV, qH);
    const expected = pivot.clone().add(
      beforePosition.clone().sub(pivot).applyQuaternion(rotation),
    );
    expectVectorClose(camera.position, expected);
    expect(camera.position.distanceTo(controls.target)).toBeCloseTo(beforeDistance, 5);
    expectVectorClose(controls.target.clone().sub(camera.position).normalize(), forwardOf(camera));
  });

  it('accumulates horizontal drag across pointer moves', () => {
    const single = setup({ pick: () => PIVOT });
    single.canvas.dispatch('pointerdown', pointerEvent());
    single.canvas.dispatch('pointermove', pointerEvent({ clientX: CENTER_X + 100, clientY: CENTER_Y }));

    const split = setup({ pick: () => PIVOT });
    split.canvas.dispatch('pointerdown', pointerEvent());
    split.canvas.dispatch('pointermove', pointerEvent({ clientX: CENTER_X + 50, clientY: CENTER_Y }));
    split.canvas.dispatch('pointermove', pointerEvent({ clientX: CENTER_X + 100, clientY: CENTER_Y }));

    expectVectorClose(split.camera.position, single.camera.position);
    expectVectorClose(split.controls.target, single.controls.target);
  });

  it('ignores non-middle buttons', () => {
    for (const button of [0, 2]) {
      const { canvas, camera, controls, pickCalls } = setup();
      const before = camera.position.clone();
      const down = pointerEvent({ button });
      canvas.dispatch('pointerdown', down);
      canvas.dispatch('pointermove', pointerEvent({ clientX: CENTER_X + 100, clientY: CENTER_Y }));

      expect(down.defaultPrevented).toBe(false);
      expect(pickCalls).toEqual([]);
      expect(canvas.captured.size).toBe(0);
      expect(camera.position.equals(before)).toBe(true);
      expect(controls.updates).toBe(0);
    }
  });

  it('ignores pointer moves from another pointer and zero-length moves', () => {
    const { canvas, camera, controls } = setup();
    const before = camera.position.clone();
    canvas.dispatch('pointerdown', pointerEvent({ pointerId: 7 }));

    const other = pointerEvent({ pointerId: 8, clientX: CENTER_X + 100, clientY: CENTER_Y });
    canvas.dispatch('pointermove', other);
    expect(other.defaultPrevented).toBe(false);
    expect(camera.position.equals(before)).toBe(true);

    const still = pointerEvent({ pointerId: 7 });
    canvas.dispatch('pointermove', still);
    expect(still.defaultPrevented).toBe(false);
    expect(camera.position.equals(before)).toBe(true);
    expect(controls.updates).toBe(0);
  });

  it('ends the orbit on pointer up or cancel and releases pointer capture', () => {
    for (const endEvent of ['pointerup', 'pointercancel']) {
      const { canvas, camera, controls } = setup();
      canvas.dispatch('pointerdown', pointerEvent({ pointerId: 3 }));
      canvas.dispatch(endEvent, pointerEvent({ pointerId: 3 }));
      expect(canvas.captured.size).toBe(0);
      const before = camera.position.clone();
      canvas.dispatch('pointermove', pointerEvent({ pointerId: 3, clientX: CENTER_X + 100 }));

      expect(camera.position.equals(before)).toBe(true);
      expect(controls.updates).toBe(0);
    }
  });

  it('ignores pointer up for a different pointer id', () => {
    const { canvas, camera } = setup();
    canvas.dispatch('pointerdown', pointerEvent({ pointerId: 3 }));
    canvas.dispatch('pointerup', pointerEvent({ pointerId: 4 }));
    expect(canvas.captured.has(3)).toBe(true);
    const before = camera.position.clone();
    canvas.dispatch('pointermove', pointerEvent({ pointerId: 3, clientX: CENTER_X + 100 }));

    expect(camera.position.equals(before)).toBe(false);
  });

  it('grows the near clip with camera distance to keep depth precision', () => {
    expect(cameraNearForDistance(0)).toBe(MIN_CAMERA_DISTANCE);
    expect(cameraNearForDistance(1)).toBe(MIN_CAMERA_DISTANCE);
    expect(cameraNearForDistance(100)).toBeCloseTo(1, 6);
    expect(cameraNearForDistance(5000)).toBeCloseTo(50, 6);
    expect(cameraNearForDistance(20000)).toBeCloseTo(200, 6);
    // A far target still keeps far/near well under the old 400,000:1 ratio.
    expect(20000 / cameraNearForDistance(10000)).toBeLessThan(5000);
  });

  it('keeps at least the minimum camera distance to the target', () => {
    const { canvas, camera, controls } = setup({
      pick: () => new Vector3(10, 0, 0),
      configure: (cam, ctrl) => {
        cam.position.set(0.01, 0, 0);
        ctrl.target.set(0, 0, 0);
      },
    });

    canvas.dispatch('pointerdown', pointerEvent());
    canvas.dispatch('pointermove', pointerEvent({ clientX: CENTER_X + 10 }));

    expect(camera.position.distanceTo(controls.target)).toBeCloseTo(MIN_CAMERA_DISTANCE, 5);
  });
});
