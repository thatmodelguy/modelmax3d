import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { GRID_STEP, gridStep, type GridUnit } from '../core/infer';
import { ModelIndex } from '../core/indexing';
import { edgeKey } from '../core/model';
import {
  edgePositions,
  SELECTED_EDGE_COLOR,
  selectedEdgePositions,
  themeEdgeRenderData,
  transformTrianglesForRender,
  triNormals,
  triPositions,
  triUVs,
} from './geometry';
import {
  bindCameraNavigation,
  cameraNearForDistance,
  DEFAULT_CAMERA_FAR,
  DEFAULT_CAMERA_MAX_DISTANCE,
  DEFAULT_CAMERA_POSITION,
  MIN_CAMERA_DISTANCE,
} from './cameraNavigation';
import { createScaleFigure } from './scaleFigure';
import type { TexturePalette } from './textures';

export {
  cameraNearForDistance,
  clampZoomSpeed,
  DEFAULT_CAMERA_FAR,
  DEFAULT_CAMERA_MAX_DISTANCE,
  DEFAULT_CAMERA_POSITION,
  MAX_ZOOM_SPEED,
  MIN_CAMERA_DISTANCE,
  MIN_ZOOM_SPEED,
} from './cameraNavigation';

export type ViewTheme = 'light' | 'dark';

export interface SelectionView {
  faces: number[];
  /** Selected edges (face boundary edges and loose edges) as vertex id pairs. */
  edges: [number, number][];
}

export function emptySelection(): SelectionView {
  return { faces: [], edges: [] };
}

function emptyGeometry(): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
  return g;
}

function lineSegments(material: THREE.Material): THREE.LineSegments {
  const obj = new THREE.LineSegments(emptyGeometry(), material);
  obj.frustumCulled = false;
  return obj;
}

/** Screen-space thick line object for hover and selection highlights. */
function thickLineSegments(material: LineMaterial): LineSegments2 {
  const obj = new LineSegments2(new LineSegmentsGeometry(), material);
  obj.frustumCulled = false;
  obj.visible = false;
  return obj;
}

function highlightMaterial(
  color: number,
  linewidth: number,
  width: number,
  height: number,
): LineMaterial {
  return new LineMaterial({
    color: new THREE.Color(color),
    linewidth,
    resolution: new THREE.Vector2(width, height),
    transparent: true,
    depthTest: true,
    depthWrite: false,
  });
}

function meshWith(material: THREE.Material, renderOrder = 0): THREE.Mesh {
  const obj = new THREE.Mesh(emptyGeometry(), material);
  obj.frustumCulled = false;
  obj.renderOrder = renderOrder;
  return obj;
}

const SELECTION_FACE_OPACITY = 0.42;
/** Faint tint while a shading drag previews the face shading. */
const SELECTION_PREVIEW_OPACITY = 0.1;
const HIGHLIGHT_OUTLINE_COLOR = 0x06142e;
const HOVER_EDGE_COLOR = 0x5ee7ff;
/** Widths are in CSS pixels, with a dark outline around a bright blue core. */
const HOVER_EDGE_OUTLINE_WIDTH = 8;
const HOVER_EDGE_WIDTH = 4.5;
const SELECTED_EDGE_OUTLINE_WIDTH = 10;
const SELECTED_EDGE_WIDTH = 6;

/** Three.js scene, camera, guides and all model / overlay meshes. */
function circleTexture(): THREE.Texture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.clearRect(0, 0, 64, 64);
  ctx.beginPath();
  ctx.arc(32, 32, 26, 0, Math.PI * 2);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  return texture;
}

export interface RenderNode {
  index: ModelIndex;
  transform: THREE.Matrix4;
  /** Face materials, or null when every face uses the default material. */
  materials: Map<number, string | null> | null;
  dimmed: boolean;
}

export class View {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  readonly canvas: HTMLCanvasElement;
  /** Pick the world point under the cursor for orbit rotation. Set by App. */
  pickOrbitPoint: ((clientX: number, clientY: number) => THREE.Vector3 | null) | null = null;
  /** Mouse wheel zoom speed multiplier. Set by App from the Zoom slider. */
  zoomSpeed = 1;

  private readonly solidMesh: THREE.Mesh;
  private readonly dimmedMesh: THREE.Mesh;
  private readonly dimmedLines: THREE.LineSegments;
  private readonly groupBoxLines: THREE.LineSegments;
  private readonly inferenceGuideLines: THREE.LineSegments;
  private readonly inferenceAnchorDots: THREE.Points;
  private readonly inferenceAnchorRings: THREE.Points;
  private readonly backFaceMesh: THREE.Mesh;
  private readonly backFaceMaterial: THREE.MeshBasicMaterial;
  private readonly texturedGroup = new THREE.Group();
  private texturedMeshes: Array<{ front: THREE.Mesh; back: THREE.Mesh | null; geometry: THREE.BufferGeometry }> = [];
  private readonly solidLines: THREE.LineSegments;
  private readonly hoverMesh: THREE.Mesh;
  private readonly hoverEdgeOutline: LineSegments2;
  private readonly hoverEdgeLines: LineSegments2;
  private readonly selectionMesh: THREE.Mesh;
  private readonly selectionFaceMaterial: THREE.MeshLambertMaterial;
  private readonly selectionOutline: LineSegments2;
  private readonly selectionLines: LineSegments2;
  private readonly thickLineMaterials: LineMaterial[] = [];
  private readonly ghostMesh: THREE.Mesh;
  private readonly ghostLines: THREE.LineSegments;
  private readonly previewLines: THREE.LineSegments;
  private readonly previewMesh: THREE.Mesh;
  private readonly previewOutline: THREE.LineSegments;
  private readonly texturePreviewMesh: THREE.Mesh;
  private readonly texturePreviewMaterial: THREE.MeshBasicMaterial;
  private readonly textureHandleDots: THREE.Points;
  private readonly pivotMarker: THREE.Group;
  private readonly scaleFigure: THREE.Group;
  private readonly gridGroup = new THREE.Group();
  private gridThemeLines: Array<{ material: THREE.LineBasicMaterial; light: number; dark: number }> = [];
  private gridSpacing = GRID_STEP;
  private readonly themeLines: Array<{ material: THREE.LineBasicMaterial; light: number; dark: number }> = [];
  private theme: ViewTheme = 'light';
  private solidEdgePositions: Float32Array | null = null;
  private solidEdgeLightColors: Float32Array | null = null;
  private solidEdgeDarkColors: Float32Array | null = null;
  private hoverFaceId: number | null = null;
  private hoverEdgeKey: string | null = null;
  private activeTransform = new THREE.Matrix4();
  private needsRender = true;
  private renderRequest: number | null = null;
  private rendering = false;

  constructor(container: HTMLElement, private readonly palette: TexturePalette) {
    const width = window.innerWidth;
    const height = window.innerHeight;

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    container.appendChild(this.renderer.domElement);
    this.canvas = this.renderer.domElement;
    this.palette.setMaxAnisotropy(this.renderer.capabilities.getMaxAnisotropy());

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xeef1f5);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.scene.environment = pmrem.fromScene(room, 0.04).texture;
    room.dispose();
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(
      45,
      width / height,
      MIN_CAMERA_DISTANCE,
      DEFAULT_CAMERA_FAR,
    );
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(...DEFAULT_CAMERA_POSITION);
    this.scene.add(this.camera);

    // Soft ambient light plus a light that travels with the camera.
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xb6c0cd, 1.1));
    const sun = new THREE.DirectionalLight(0xffffff, 1.3);
    sun.position.set(0.55, 1.0, 1.15);
    sun.target = this.camera;
    this.camera.add(sun);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.target.set(0, 0, 0);
    this.controls.enableDamping = false;
    this.controls.screenSpacePanning = true;
    this.controls.minDistance = MIN_CAMERA_DISTANCE;
    this.controls.maxDistance = DEFAULT_CAMERA_MAX_DISTANCE;
    // Left button is for the tools. Right drag pans. The wheel and middle drag
    // use the custom handlers below so zoom keeps its speed and orbits around
    // the point under the cursor.
    (this.controls as unknown as { mouseButtons: Record<string, unknown> }).mouseButtons = {
      LEFT: null,
      MIDDLE: null,
      RIGHT: THREE.MOUSE.PAN,
    };
    this.controls.update();

    bindCameraNavigation(
      this.canvas,
      this.camera,
      this.controls,
      (x, y) => this.pickOrbitPoint?.(x, y) ?? null,
      () => this.zoomSpeed,
    );
    this.buildGuides();

    const faceMaterial = new THREE.MeshLambertMaterial({
      color: 0xf4f1ea,
      side: THREE.FrontSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    this.backFaceMaterial = new THREE.MeshBasicMaterial({
      color: 0xdc2626,
      side: THREE.BackSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    const edgeMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      depthWrite: false,
    });

    this.solidMesh = meshWith(faceMaterial);
    this.backFaceMesh = meshWith(this.backFaceMaterial);
    this.dimmedMesh = meshWith(
      new THREE.MeshBasicMaterial({
        color: 0x94a3b8,
        transparent: true,
        opacity: 0.12,
        depthWrite: false,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
      1,
    );
    this.dimmedLines = lineSegments(
      new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.25, depthWrite: false }),
    );
    this.dimmedLines.renderOrder = 1;
    this.solidLines = lineSegments(edgeMaterial);
    this.groupBoxLines = lineSegments(
      new THREE.LineBasicMaterial({ color: 0xf97316, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    this.groupBoxLines.renderOrder = 7;
    this.inferenceGuideLines = lineSegments(
      new THREE.LineDashedMaterial({
        vertexColors: true,
        dashSize: 5,
        gapSize: 4,
        depthTest: false,
        transparent: true,
        opacity: 0.95,
      }),
    );
    this.inferenceGuideLines.renderOrder = 8;
    const markerTexture = circleTexture();
    const markerGeometry = emptyGeometry();
    this.inferenceAnchorRings = new THREE.Points(
      markerGeometry,
      new THREE.PointsMaterial({
        color: 0xf59e0b,
        size: 18,
        sizeAttenuation: false,
        depthTest: false,
        transparent: true,
        opacity: 0.4,
        map: markerTexture,
        alphaTest: 0.05,
      }),
    );
    this.inferenceAnchorRings.renderOrder = 9;
    this.inferenceAnchorRings.frustumCulled = false;
    this.inferenceAnchorDots = new THREE.Points(
      markerGeometry,
      new THREE.PointsMaterial({
        color: 0xfbbf24,
        size: 7,
        sizeAttenuation: false,
        depthTest: false,
        transparent: true,
        map: markerTexture,
        alphaTest: 0.05,
      }),
    );
    this.inferenceAnchorDots.renderOrder = 10;
    this.inferenceAnchorDots.frustumCulled = false;
    this.inferenceAnchorRings.visible = false;
    this.inferenceAnchorDots.visible = false;
    this.scene.add(
      this.solidMesh,
      this.dimmedMesh,
      this.backFaceMesh,
      this.texturedGroup,
      this.solidLines,
      this.dimmedLines,
      this.groupBoxLines,
      this.inferenceGuideLines,
      this.inferenceAnchorRings,
      this.inferenceAnchorDots,
    );

    this.hoverMesh = meshWith(
      new THREE.MeshBasicMaterial({
        color: 0x3b82f6,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
      2,
    );
    this.hoverEdgeOutline = thickLineSegments(
      highlightMaterial(HIGHLIGHT_OUTLINE_COLOR, HOVER_EDGE_OUTLINE_WIDTH, width, height),
    );
    this.hoverEdgeLines = thickLineSegments(
      highlightMaterial(HOVER_EDGE_COLOR, HOVER_EDGE_WIDTH, width, height),
    );
    this.hoverEdgeOutline.renderOrder = 3;
    this.hoverEdgeLines.renderOrder = 4;
    // Lit with face normals so smooth shading stays visible under the selection tint.
    this.selectionFaceMaterial = new THREE.MeshLambertMaterial({
      color: 0x3b82f6,
      transparent: true,
      opacity: SELECTION_FACE_OPACITY,
      depthWrite: false,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    this.selectionMesh = meshWith(this.selectionFaceMaterial, 2);
    this.selectionOutline = thickLineSegments(
      highlightMaterial(HIGHLIGHT_OUTLINE_COLOR, SELECTED_EDGE_OUTLINE_WIDTH, width, height),
    );
    this.selectionLines = thickLineSegments(
      highlightMaterial(SELECTED_EDGE_COLOR, SELECTED_EDGE_WIDTH, width, height),
    );
    // Draw selected edges above the translucent face tint and keep hidden edges hidden.
    this.selectionOutline.renderOrder = 5;
    this.selectionLines.renderOrder = 6;
    this.thickLineMaterials.push(
      this.hoverEdgeOutline.material as LineMaterial,
      this.hoverEdgeLines.material as LineMaterial,
      this.selectionOutline.material as LineMaterial,
      this.selectionLines.material as LineMaterial,
    );
    this.scene.add(
      this.hoverMesh,
      this.hoverEdgeOutline,
      this.hoverEdgeLines,
      this.selectionMesh,
      this.selectionOutline,
      this.selectionLines,
    );

    this.ghostMesh = meshWith(
      new THREE.MeshLambertMaterial({
        color: 0x60a5fa,
        transparent: true,
        opacity: 0.38,
        depthWrite: false,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
      1,
    );
    this.ghostLines = lineSegments(new THREE.LineBasicMaterial({ color: 0x2563eb }));
    this.scene.add(this.ghostMesh, this.ghostLines);

    this.previewMesh = meshWith(
      new THREE.MeshBasicMaterial({
        color: 0x60a5fa,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
      2,
    );
    this.previewOutline = lineSegments(new THREE.LineBasicMaterial({ color: 0x1d4ed8 }));
    this.previewLines = lineSegments(new THREE.LineBasicMaterial({ color: 0x1d4ed8 }));
    this.scene.add(this.previewMesh, this.previewOutline, this.previewLines);

    this.texturePreviewMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.58,
      depthWrite: false,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    this.texturePreviewMesh = meshWith(this.texturePreviewMaterial, 3);
    this.texturePreviewMesh.visible = false;
    this.textureHandleDots = new THREE.Points(
      emptyGeometry(),
      new THREE.PointsMaterial({
        map: markerTexture,
        size: 14,
        sizeAttenuation: false,
        vertexColors: true,
        depthTest: false,
        transparent: true,
        alphaTest: 0.05,
      }),
    );
    this.textureHandleDots.renderOrder = 11;
    this.textureHandleDots.frustumCulled = false;
    this.textureHandleDots.visible = false;
    this.scene.add(this.texturePreviewMesh, this.textureHandleDots);

    const basicMaterial = (obj: THREE.LineSegments) => obj.material as THREE.LineBasicMaterial;
    this.themeLines.push(
      { material: basicMaterial(this.dimmedLines), light: 0x64748b, dark: 0x94a3b8 },
      { material: basicMaterial(this.ghostLines), light: 0x2563eb, dark: 0x93c5fd },
      { material: basicMaterial(this.previewOutline), light: 0x1d4ed8, dark: 0x93c5fd },
      { material: basicMaterial(this.previewLines), light: 0x1d4ed8, dark: 0x93c5fd },
    );

    this.pivotMarker = new THREE.Group();
    const pivotMaterial = new THREE.MeshBasicMaterial({
      color: 0xf97316,
      depthTest: false,
      transparent: true,
      opacity: 0.95,
    });
    const pivotDot = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), pivotMaterial);
    pivotDot.renderOrder = 6;
    const c = 1.8;
    const crossGeometry = new THREE.BufferGeometry();
    crossGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(
        new Float32Array([-c, 0, 0, c, 0, 0, 0, -c, 0, 0, c, 0, 0, 0, -c, 0, 0, c]),
        3,
      ),
    );
    const pivotCross = new THREE.LineSegments(
      crossGeometry,
      new THREE.LineBasicMaterial({ color: 0xf97316, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    pivotCross.renderOrder = 6;
    this.pivotMarker.add(pivotDot, pivotCross);
    this.pivotMarker.visible = false;
    this.scene.add(this.pivotMarker);

    this.scaleFigure = createScaleFigure();
    this.scaleFigure.visible = false;
    this.scene.add(this.scaleFigure);

    this.palette.onTextureLoad = () => this.requestRender();
    this.controls.addEventListener('change', () => this.requestRender());
    this.requestRender();
  }

  /** Ask the view to draw on the next animation frame. */
  requestRender(): void {
    this.needsRender = true;
    if (this.renderRequest !== null || this.rendering) return;
    if (typeof requestAnimationFrame !== 'function') {
      this.draw();
      return;
    }
    this.renderRequest = requestAnimationFrame(() => {
      this.renderRequest = null;
      if (this.needsRender) this.draw();
    });
  }

  private draw(): void {
    this.rendering = true;
    try {
      this.controls.update();
      this.updateDepthRange();
      if (this.pivotMarker.visible) {
        const dist = this.camera.position.distanceTo(this.pivotMarker.position);
        const height = Math.max(1, this.renderer.domElement.clientHeight);
        const scale = (2 * dist * Math.tan((this.camera.fov * Math.PI) / 360) * 4) / height;
        this.pivotMarker.scale.setScalar(scale);
      }
      this.needsRender = false;
      this.renderer.render(this.scene, this.camera);
    } finally {
      this.rendering = false;
    }
  }

  /** Grow the near clip with the orbit distance so far-away faces keep correct depth. */
  updateDepthRange(): void {
    const camera = this.camera;
    const distance = camera.position.distanceTo(this.controls.target);
    const near = cameraNearForDistance(distance);
    if (Math.abs(camera.near - near) > near * 1e-4) {
      camera.near = near;
      camera.updateProjectionMatrix();
    }
  }

  private buildGuides(): void {
    const ext = 30 * GRID_STEP; // 30 feet each way for the axis lines
    this.scene.add(this.gridGroup);
    this.rebuildGrid(this.gridSpacing);

    const axes = new THREE.Group();
    const axis = (x: number, y: number, z: number, light: number, dark: number, opacity: number) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, x, y, z]), 3));
      const material = new THREE.LineBasicMaterial({ color: light, transparent: opacity < 1, opacity });
      this.themeLines.push({ material, light, dark });
      const line = new THREE.Line(g, material);
      line.frustumCulled = false;
      axes.add(line);
    };
    axis(ext, 0, 0, 0xdc2626, 0xf87171, 0.9);
    axis(0, ext, 0, 0x16a34a, 0x4ade80, 0.9);
    axis(0, 0, 260, 0x2563eb, 0x60a5fa, 0.9);
    axis(-ext, 0, 0, 0xdc2626, 0xf87171, 0.22);
    axis(0, -ext, 0, 0x16a34a, 0x4ade80, 0.22);
    axis(0, 0, -40, 0x2563eb, 0x60a5fa, 0.22);
    this.scene.add(axes);
  }

  /** Build grid lines for a spacing in inches. Every tenth line is stronger. */
  private rebuildGrid(step: number): void {
    for (const child of [...this.gridGroup.children]) {
      if (child instanceof THREE.LineSegments) {
        child.geometry.dispose();
        (child.material as THREE.Material).dispose();
      }
      this.gridGroup.remove(child);
    }
    for (const entry of this.gridThemeLines) {
      const index = this.themeLines.indexOf(entry);
      if (index >= 0) this.themeLines.splice(index, 1);
    }
    this.gridThemeLines = [];
    const makeLines = (arr: number[], light: number, dark: number) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(arr), 3));
      const material = new THREE.LineBasicMaterial({ color: this.theme === 'dark' ? dark : light });
      const entry = { material, light, dark };
      this.themeLines.push(entry);
      this.gridThemeLines.push(entry);
      const obj = new THREE.LineSegments(g, material);
      obj.frustumCulled = false;
      return obj;
    };
    const count = Math.max(8, Math.min(1200, Math.round(360 / step)));
    const ext = count * step;
    const minor: number[] = [];
    const major: number[] = [];
    for (let i = -count; i <= count; i++) {
      if (i === 0) continue;
      const c = i * step;
      const target = i % 10 === 0 ? major : minor;
      target.push(-ext, c, 0, ext, c, 0);
      target.push(c, -ext, 0, c, ext, 0);
    }
    if (minor.length > 0) this.gridGroup.add(makeLines(minor, 0xd6dde7, 0x34404f));
    if (major.length > 0) this.gridGroup.add(makeLines(major, 0xbac5d4, 0x4b5b6e));
  }

  /** Set the grid line spacing in model inches. */
  setGridSpacing(step: number): void {
    if (!Number.isFinite(step) || step <= 0) return;
    if (Math.abs(step - this.gridSpacing) < 1e-9) return;
    this.gridSpacing = step;
    this.rebuildGrid(step);
    this.requestRender();
  }

  /** Show the grid for the chosen unit: feet or inches. */
  setGridUnit(unit: GridUnit): void {
    this.setGridSpacing(gridStep(unit));
  }

  /** Switch the scene background and line colors between light and dark. */
  setTheme(theme: ViewTheme): void {
    this.theme = theme;
    this.scene.background = new THREE.Color(theme === 'dark' ? 0x111827 : 0xeef1f5);
    for (const item of this.themeLines) {
      item.material.color.setHex(theme === 'dark' ? item.dark : item.light);
    }
    this.applySolidEdgeLines();
    this.requestRender();
  }

  /** Rebuild model edge lines with the colors for the current theme. */
  private applySolidEdgeLines(): void {
    const colors = this.theme === 'dark' ? this.solidEdgeDarkColors : this.solidEdgeLightColors;
    this.setLinePositions(this.solidLines, this.solidEdgePositions, colors);
  }

  /** Point the camera at the target from one of the six axis directions. */
  setCameraAxis(axis: string): void {
    const dir = new THREE.Vector3();
    switch (axis) {
      case '+x': dir.set(1, 0, 0); break;
      case '-x': dir.set(-1, 0, 0); break;
      case '+y': dir.set(0, 1, 0); break;
      case '-y': dir.set(0, -1, 0); break;
      case '+z': dir.set(0, 0, 1); break;
      case '-z': dir.set(0, 0, -1); break;
      default: return;
    }
    const target = this.controls.target;
    const dist = Math.max(this.camera.position.distanceTo(target), this.controls.minDistance);
    this.camera.up.set(0, 0, 1);
    if (Math.abs(dir.z) > 0.5) this.camera.up.set(0, 1, 0);
    this.camera.position.copy(target).addScaledVector(dir, dist);
    this.camera.lookAt(target);
    this.controls.update();
    this.requestRender();
  }

  private setLinePositions(
    obj: THREE.LineSegments,
    positions: Float32Array | null,
    colors?: Float32Array | null,
  ): void {
    obj.geometry.dispose();
    const g = new THREE.BufferGeometry();
    if (positions && positions.length > 0) {
      g.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      if (colors && colors.length * 3 === positions.length * 4) {
        g.setAttribute('color', new THREE.BufferAttribute(colors, 4));
      }
    } else {
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    }
    obj.geometry = g;
    obj.visible = !!positions && positions.length > 0;
    this.requestRender();
  }

  /** Thick highlight core and its dark contrast outline share one geometry. */
  private setThickLinePair(
    core: LineSegments2,
    outline: LineSegments2,
    positions: Float32Array | null,
  ): void {
    if (!positions || positions.length === 0) {
      core.visible = false;
      outline.visible = false;
      this.requestRender();
      return;
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(positions);
    core.geometry.dispose();
    core.geometry = g;
    outline.geometry = g;
    core.visible = true;
    outline.visible = true;
    this.requestRender();
  }

  private setTriPositions(
    obj: THREE.Mesh,
    positions: Float32Array | null,
    normals?: Float32Array | null,
  ): void {
    obj.geometry.dispose();
    const g = new THREE.BufferGeometry();
    if (positions && positions.length > 0) {
      g.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      if (normals && normals.length === positions.length) {
        g.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
      } else {
        g.computeVertexNormals();
      }
    } else {
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    }
    obj.geometry = g;
    obj.visible = !!positions && positions.length > 0;
    this.requestRender();
  }

  /** Solid front faces and red back faces share one geometry. */
  private setSolidGeometry(positions: Float32Array | null, normals?: Float32Array | null): void {
    this.setTriPositions(this.solidMesh, positions, normals);
    if (this.backFaceMesh.geometry !== this.solidMesh.geometry) this.backFaceMesh.geometry.dispose();
    this.backFaceMesh.geometry = this.solidMesh.geometry;
    this.backFaceMesh.visible = this.solidMesh.visible;
  }

  private clearTexturedMeshes(): void {
    for (const item of this.texturedMeshes) {
      this.texturedGroup.remove(item.front);
      if (item.back) this.texturedGroup.remove(item.back);
      item.geometry.dispose();
    }
    this.texturedMeshes = [];
  }

  private transformPositions(positions: Float32Array, matrix: THREE.Matrix4): Float32Array {
    const e = matrix.elements;
    if (
      e[0] === 1 && e[1] === 0 && e[2] === 0 && e[3] === 0 &&
      e[4] === 0 && e[5] === 1 && e[6] === 0 && e[7] === 0 &&
      e[8] === 0 && e[9] === 0 && e[10] === 1 && e[11] === 0 &&
      e[12] === 0 && e[13] === 0 && e[14] === 0 && e[15] === 1
    ) {
      return positions;
    }
    const out = new Float32Array(positions.length);
    for (let i = 0; i < positions.length; i += 3) {
      const x = positions[i];
      const y = positions[i + 1];
      const z = positions[i + 2];
      out[i] = e[0] * x + e[4] * y + e[8] * z + e[12];
      out[i + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
      out[i + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
    }
    return out;
  }

  private concatFloat(parts: Float32Array[]): Float32Array | null {
    if (parts.length === 0) return null;
    if (parts.length === 1) return parts[0];
    let total = 0;
    for (const part of parts) total += part.length;
    const out = new Float32Array(total);
    let offset = 0;
    for (const part of parts) {
      out.set(part, offset);
      offset += part.length;
    }
    return out;
  }

  /** Set the active context transform used for hover, selection and preview overlays. */
  setActiveTransform(matrix: THREE.Matrix4): void {
    this.activeTransform.copy(matrix);
    this.requestRender();
  }

  /** Render all visible groups in world space, dimming nodes outside the active context. */
  updateScene(nodes: RenderNode[]): void {
    this.clearTexturedMeshes();
    const solidPositions: Float32Array[] = [];
    const solidNormals: Float32Array[] = [];
    const edgePositionsList: Float32Array[] = [];
    const edgeLightColorsList: Float32Array[] = [];
    const edgeDarkColorsList: Float32Array[] = [];
    const dimPositions: Float32Array[] = [];
    const dimNormals: Float32Array[] = [];
    const dimEdges: Float32Array[] = [];

    for (const node of nodes) {
      const { index, transform, materials, dimmed } = node;
      if (dimmed) {
        if (index.faces.size > 0) {
          const tri = transformTrianglesForRender(
            triPositions(index),
            triNormals(index),
            transform,
          );
          dimPositions.push(tri.positions);
          if (tri.normals) dimNormals.push(tri.normals);
        }
        const edges = themeEdgeRenderData(index);
        if (edges.positions.length > 0) {
          dimEdges.push(this.transformPositions(edges.positions, transform));
        }
        continue;
      }

      let defaultFaces: Set<number> | null = null;
      const groups = new Map<string, Set<number>>();
      if (materials !== null) {
        defaultFaces = new Set<number>();
        for (const fi of index.faces.values()) {
          const id = materials.get(fi.face.id) ?? fi.face.materialId;
          if (id && this.palette.entries.has(id)) {
            let faceIds = groups.get(id);
            if (!faceIds) {
              faceIds = new Set<number>();
              groups.set(id, faceIds);
            }
            faceIds.add(fi.face.id);
          } else {
            defaultFaces.add(fi.face.id);
          }
        }
      }
      if (materials === null || (defaultFaces !== null && defaultFaces.size > 0)) {
        const allDefault =
          materials === null || (groups.size === 0 && defaultFaces!.size === index.faces.size);
        const faceIds = allDefault ? undefined : defaultFaces!;
        const tri = transformTrianglesForRender(
          triPositions(index, faceIds),
          triNormals(index, faceIds),
          transform,
        );
        solidPositions.push(tri.positions);
        if (tri.normals) solidNormals.push(tri.normals);
      }
      for (const [id, faceIds] of groups) {
        const entry = this.palette.entries.get(id)!;
        const geometry = new THREE.BufferGeometry();
        const tri = transformTrianglesForRender(
          triPositions(index, faceIds),
          triNormals(index, faceIds),
          transform,
        );
        geometry.setAttribute('position', new THREE.BufferAttribute(tri.positions, 3));
        geometry.setAttribute('normal', new THREE.BufferAttribute(tri.normals!, 3));
        if (entry.kind === 'texture') {
          geometry.setAttribute(
            'uv',
            new THREE.BufferAttribute(triUVs(index, faceIds, entry.tileWidth, entry.tileHeight), 2),
          );
        }
        const front = new THREE.Mesh(geometry, entry.material);
        front.frustumCulled = false;
        if (entry.material.transparent || (entry.kind === 'texture' && entry.doubleSided)) {
          this.texturedGroup.add(front);
          this.texturedMeshes.push({ front, back: null, geometry });
        } else {
          const back = new THREE.Mesh(geometry, this.backFaceMaterial);
          back.frustumCulled = false;
          this.texturedGroup.add(front, back);
          this.texturedMeshes.push({ front, back, geometry });
        }
      }
      const edges = themeEdgeRenderData(index);
      if (edges.positions.length > 0) {
        edgePositionsList.push(this.transformPositions(edges.positions, transform));
        edgeLightColorsList.push(edges.lightColors);
        edgeDarkColorsList.push(edges.darkColors);
      }
    }

    const solidPos = this.concatFloat(solidPositions);
    const solidNorm = this.concatFloat(solidNormals);
    this.setSolidGeometry(solidPos, solidNorm);
    this.solidEdgePositions = this.concatFloat(edgePositionsList);
    this.solidEdgeLightColors = this.concatFloat(edgeLightColorsList);
    this.solidEdgeDarkColors = this.concatFloat(edgeDarkColorsList);
    this.applySolidEdgeLines();
    this.setTriPositions(this.dimmedMesh, this.concatFloat(dimPositions), this.concatFloat(dimNormals));
    this.setLinePositions(this.dimmedLines, this.concatFloat(dimEdges));
    this.hoverFaceId = null;
    this.setTriPositions(this.hoverMesh, null);
    this.hoverEdgeKey = null;
    this.setThickLinePair(this.hoverEdgeLines, this.hoverEdgeOutline, null);
    this.setTriPositions(this.selectionMesh, null);
    this.setThickLinePair(this.selectionLines, this.selectionOutline, null);
    this.requestRender();
  }

  setHoverFace(index: ModelIndex, faceId: number | null): void {
    if (faceId === this.hoverFaceId) return;
    this.hoverFaceId = faceId;
    const positions = faceId === null ? null : triPositions(index, new Set([faceId]));
    this.setTriPositions(
      this.hoverMesh,
      positions
        ? transformTrianglesForRender(positions, null, this.activeTransform).positions
        : null,
    );
  }

  /** Lower the selection face tint while a Smoothness drag previews the shading. */
  setSelectionPreview(on: boolean): void {
    this.selectionFaceMaterial.opacity = on ? SELECTION_PREVIEW_OPACITY : SELECTION_FACE_OPACITY;
    this.requestRender();
  }

  /** Highlight the edge that a click will select. */
  setHoverEdge(index: ModelIndex, edge: [number, number] | null): void {
    this.setHoverEdges(index, edge ? [edge] : null);
  }

  /** Highlight one or more edges, used by the connected-edge hover preview. */
  setHoverEdges(index: ModelIndex, edges: [number, number][] | null): void {
    const list = edges && edges.length > 0 ? edges : null;
    const key = list ? list.map(([a, b]) => edgeKey(a, b)).sort().join('|') : null;
    if (key === this.hoverEdgeKey) return;
    this.hoverEdgeKey = key;
    const pos = list ? selectedEdgePositions(index, list) : null;
    this.setThickLinePair(
      this.hoverEdgeLines,
      this.hoverEdgeOutline,
      pos ? this.transformPositions(pos, this.activeTransform) : null,
    );
  }

  setSelection(index: ModelIndex, selection: SelectionView): void {
    const faceIds = selection.faces.length > 0 ? new Set(selection.faces) : null;
    const triPos = faceIds ? triPositions(index, faceIds) : null;
    const triNorm = faceIds ? triNormals(index, faceIds) : null;
    const selectedTris = triPos
      ? transformTrianglesForRender(triPos, triNorm, this.activeTransform)
      : null;
    this.setTriPositions(
      this.selectionMesh,
      selectedTris ? selectedTris.positions : null,
      selectedTris ? selectedTris.normals : null,
    );
    const selEdges = selection.edges.length > 0 ? selectedEdgePositions(index, selection.edges) : null;
    this.setThickLinePair(
      this.selectionLines,
      this.selectionOutline,
      selEdges ? this.transformPositions(selEdges, this.activeTransform) : null,
    );
  }

  /** Outer bounding box of the selected group, as world-space line segments. */
  setGroupBox(positions: Float32Array | null): void {
    this.setLinePositions(this.groupBoxLines, positions);
  }

  /** Dotted inference guide lines in world space, colored per axis. */
  setInferenceGuides(guides: Array<{ from: THREE.Vector3; to: THREE.Vector3; color: string }> | null): void {
    if (!guides || guides.length === 0) {
      this.inferenceGuideLines.visible = false;
      this.requestRender();
      return;
    }
    const old = this.inferenceGuideLines.geometry;
    const geometry = new THREE.BufferGeometry();
    const list = guides;
    const positions = new Float32Array(list.length * 6);
    const colors = new Float32Array(list.length * 6);
    for (let i = 0; i < list.length; i++) {
      const guide = list[i];
      const p = i * 6;
      positions[p] = guide.from.x;
      positions[p + 1] = guide.from.y;
      positions[p + 2] = guide.from.z;
      positions[p + 3] = guide.to.x;
      positions[p + 4] = guide.to.y;
      positions[p + 5] = guide.to.z;
      const color = new THREE.Color(guide.color);
      colors[p] = color.r;
      colors[p + 1] = color.g;
      colors[p + 2] = color.b;
      colors[p + 3] = color.r;
      colors[p + 4] = color.g;
      colors[p + 5] = color.b;
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    this.inferenceGuideLines.geometry = geometry;
    this.inferenceGuideLines.computeLineDistances();
    this.inferenceGuideLines.visible = true;
    old.dispose();
    this.requestRender();
  }

  /** Highlighted dots and rings for active inference anchors in world space. */
  setInferenceAnchors(points: THREE.Vector3[] | null): void {
    const old = this.inferenceAnchorDots.geometry;
    const geometry = new THREE.BufferGeometry();
    const list = points ?? [];
    if (list.length === 0) {
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
      this.inferenceAnchorDots.geometry = geometry;
      this.inferenceAnchorRings.geometry = geometry;
      this.inferenceAnchorDots.visible = false;
      this.inferenceAnchorRings.visible = false;
      if (old !== geometry) old.dispose();
      this.requestRender();
      return;
    }
    const positions = new Float32Array(list.length * 3);
    for (let i = 0; i < list.length; i++) {
      positions[i * 3] = list[i].x;
      positions[i * 3 + 1] = list[i].y;
      positions[i * 3 + 2] = list[i].z;
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.inferenceAnchorDots.geometry = geometry;
    this.inferenceAnchorRings.geometry = geometry;
    this.inferenceAnchorDots.visible = true;
    this.inferenceAnchorRings.visible = true;
    if (old !== geometry) old.dispose();
    this.requestRender();
  }

  /** Translucent preview of a whole model state (used by Push/Pull). */
  setGhost(index: ModelIndex | null): void {
    if (!index) {
      this.setTriPositions(this.ghostMesh, null);
      this.setLinePositions(this.ghostLines, null);
      return;
    }
    const ghostTri = transformTrianglesForRender(
      triPositions(index),
      triNormals(index),
      this.activeTransform,
    );
    this.setTriPositions(this.ghostMesh, ghostTri.positions, ghostTri.normals);
    this.setLinePositions(
      this.ghostLines,
      this.transformPositions(edgePositions(index), this.activeTransform),
    );
  }

  /** Show or hide the view-only 6 ft scale figure. */
  setScaleFigureVisible(visible: boolean): void {
    this.scaleFigure.visible = visible;
    this.requestRender();
  }

  /** Move the scale figure so its feet stand at a world-space point. */
  setScaleFigurePosition(position: THREE.Vector3): void {
    this.scaleFigure.position.copy(position);
    this.requestRender();
  }

  /** Show the orange pivot marker at a point in active-context local space. */
  setPivot(point: THREE.Vector3 | null): void {
    if (!point) {
      this.pivotMarker.visible = false;
      this.requestRender();
      return;
    }
    this.pivotMarker.position.copy(point).applyMatrix4(this.activeTransform);
    this.pivotMarker.visible = true;
    this.requestRender();
  }

  /** Preview line segments in active-context local space: x1,y1,z1,x2,y2,z2... */
  setPreviewLines(positions: number[] | null): void {
    if (!positions || positions.length === 0) {
      this.setLinePositions(this.previewLines, null);
      return;
    }
    const local = new Float32Array(positions);
    this.setLinePositions(this.previewLines, this.transformPositions(local, this.activeTransform));
  }

  /** Hide the ghosted texture overlay and release its texture binding. */
  private hideTexturePreview(): void {
    this.texturePreviewMesh.visible = false;
    if (this.texturePreviewMaterial.map !== null) {
      this.texturePreviewMaterial.map = null;
      this.texturePreviewMaterial.needsUpdate = true;
    }
    this.requestRender();
  }

  /** Ghosted texture on one face with an explicit UV transform (active-local space). */
  setTexturePreview(
    index: ModelIndex,
    faceId: number | null,
    transform: readonly number[] | null,
    tileWidth: number,
    tileHeight: number,
    materialId: string | null,
  ): void {
    const entry = materialId ? this.palette.entries.get(materialId) : undefined;
    if (faceId === null || !transform || !entry || entry.kind !== 'texture') {
      this.hideTexturePreview();
      return;
    }
    const faceIds = new Set([faceId]);
    const positions = transformTrianglesForRender(
      triPositions(index, faceIds),
      null,
      this.activeTransform,
    ).positions;
    if (positions.length === 0) {
      this.hideTexturePreview();
      return;
    }
    const uvs = triUVs(index, faceIds, tileWidth, tileHeight, transform);
    const old = this.texturePreviewMesh.geometry;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    this.texturePreviewMesh.geometry = geometry;
    this.texturePreviewMesh.visible = true;
    if (old !== geometry) old.dispose();
    const map = entry.textures.baseColor;
    if (this.texturePreviewMaterial.map !== map) {
      this.texturePreviewMaterial.map = map;
      this.texturePreviewMaterial.needsUpdate = true;
    }
    this.texturePreviewMaterial.color.set(entry.tint ?? '#ffffff');
    const opacity = Math.max(0.25, 0.62 * (entry.opacity ?? 1));
    this.texturePreviewMaterial.opacity = Math.min(1, opacity);
    this.requestRender();
  }

  /** Draggable texture handles in active-local space, with a color for each point. */
  setTextureHandles(handles: Array<{ point: THREE.Vector3; color: string }> | null): void {
    const old = this.textureHandleDots.geometry;
    const geometry = new THREE.BufferGeometry();
    if (!handles || handles.length === 0) {
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
      this.textureHandleDots.geometry = geometry;
      this.textureHandleDots.visible = false;
      if (old !== geometry) old.dispose();
      this.requestRender();
      return;
    }
    const positions = new Float32Array(handles.length * 3);
    const colors = new Float32Array(handles.length * 3);
    const p = new THREE.Vector3();
    const color = new THREE.Color();
    for (let i = 0; i < handles.length; i++) {
      p.copy(handles[i].point).applyMatrix4(this.activeTransform);
      positions[i * 3] = p.x;
      positions[i * 3 + 1] = p.y;
      positions[i * 3 + 2] = p.z;
      color.set(handles[i].color);
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    this.textureHandleDots.geometry = geometry;
    this.textureHandleDots.visible = true;
    if (old !== geometry) old.dispose();
    this.requestRender();
  }

  /** Remove the ghosted texture overlay, tile outline and handles. */
  clearTexturePreview(): void {
    this.hideTexturePreview();
    this.setTextureHandles(null);
    this.setPreviewLines(null);
  }

  /** Translucent flat polygon with an outline (used for the Box base rectangle). */
  setPreviewPolygon(points: THREE.Vector3[] | null): void {
    if (!points || points.length < 3) {
      this.setTriPositions(this.previewMesh, null);
      this.setLinePositions(this.previewOutline, null);
      return;
    }
    const world = points.map((p) => p.clone().applyMatrix4(this.activeTransform));
    const tris: number[] = [];
    for (let i = 1; i + 1 < world.length; i++) {
      tris.push(
        world[0].x, world[0].y, world[0].z,
        world[i].x, world[i].y, world[i].z,
        world[i + 1].x, world[i + 1].y, world[i + 1].z,
      );
    }
    const outline: number[] = [];
    for (let i = 0; i < world.length; i++) {
      const a = world[i];
      const b = world[(i + 1) % world.length];
      outline.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
    this.setTriPositions(this.previewMesh, new Float32Array(tris));
    this.setLinePositions(this.previewOutline, new Float32Array(outline));
  }

  /** Keep screen-space line widths correct after the window size changes. */
  private setHighlightResolution(width: number, height: number): void {
    for (const material of this.thickLineMaterials) material.resolution.set(width, height);
  }

  resize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.renderer.setSize(w, h);
    this.setHighlightResolution(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.requestRender();
  }
}
