import * as THREE from 'three';

/** The scale figure is 6 ft (72 in) tall, matching the model units. */
export const SCALE_FIGURE_HEIGHT = 72;

/**
 * Build a view-only ghost figure that stands upright with its feet at the
 * group origin. The figure is not part of the model and is never exported.
 */
export function createScaleFigure(): THREE.Group {
  const group = new THREE.Group();
  group.name = 'ScaleFigure';
  // Build with Y up, then rotate so local +Y points along world +Z (up).
  group.rotation.x = Math.PI / 2;

  const fill = new THREE.MeshLambertMaterial({
    color: 0x60a5fa,
    transparent: true,
    opacity: 0.32,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const outline = new THREE.LineBasicMaterial({
    color: 0x2563eb,
    transparent: true,
    opacity: 0.7,
    depthWrite: false,
  });

  const add = (
    geometry: THREE.BufferGeometry,
    position: [number, number, number],
    rotation: [number, number, number] = [0, 0, 0],
    scale: [number, number, number] = [1, 1, 1],
  ): void => {
    const mesh = new THREE.Mesh(geometry, fill);
    mesh.position.set(position[0], position[1], position[2]);
    mesh.rotation.set(rotation[0], rotation[1], rotation[2]);
    mesh.scale.set(scale[0], scale[1], scale[2]);
    mesh.renderOrder = 3;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 35), outline);
    edges.renderOrder = 4;
    mesh.add(edges);
    group.add(mesh);
  };

  // Head top at 72 in: center 67.5 + radius 4.5.
  add(new THREE.SphereGeometry(4.5, 16, 12), [0, 67.5, 0], [0, 0, 0], [0.88, 1, 0.92]);
  // Neck joins the head to the shoulders.
  add(new THREE.CylinderGeometry(2.1, 2.3, 5, 12), [0, 61.5, 0]);
  // Torso: narrower at the waist, wider at the shoulders.
  add(new THREE.CylinderGeometry(8.2, 5.8, 23, 16), [0, 47.5, 0], [0, 0, 0], [1.05, 1, 0.62]);
  // Arms hang slightly outward from the shoulders.
  const arm = new THREE.CapsuleGeometry(2.1, 20, 4, 10);
  add(arm, [-9.9, 44, 0], [0, 0, -0.09]);
  add(arm, [9.9, 44, 0], [0, 0, 0.09]);
  const hand = new THREE.SphereGeometry(2.2, 10, 8);
  add(hand, [-11.1, 31.3, 0], [0, 0, 0], [0.85, 1.15, 0.72]);
  add(hand, [11.1, 31.3, 0], [0, 0, 0], [0.85, 1.15, 0.72]);
  // Legs run from the shoes to the hips.
  const leg = new THREE.CylinderGeometry(3.6, 2.3, 36, 12);
  add(leg, [-4.5, 20, 0]);
  add(leg, [4.5, 20, 0]);
  // Shoes have their soles on the group origin.
  const shoe = new THREE.BoxGeometry(5.4, 3.2, 10.5);
  add(shoe, [-4.5, 1.6, 2.2]);
  add(shoe, [4.5, 1.6, 2.2]);

  return group;
}
