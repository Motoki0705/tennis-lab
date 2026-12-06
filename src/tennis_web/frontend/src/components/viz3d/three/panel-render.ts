/**
 * Side-by-side panels without touching the shared camera. Each panel draws,
 * and hit-tests, with a camera of its own: the shared camera's lens and pose,
 * the panel's aspect, moved (and turned) by the panel's `PanelView`. The
 * shared camera keeps the whole canvas's projection, so switching back to one
 * view draws exactly what R3F set up.
 */
import * as THREE from "three";

import { courtToWorld, worldToCourt } from "@/lib/viz3d/coords";
import { type PanelLayout, panelPoint, panelRect, type PanelView } from "@/lib/viz3d/panels";

/** The group of each panel's content, by panel index; `userData.view` holds its `PanelView` (or null). */
export type PanelRegistry = Map<number, THREE.Object3D>;

const HALF_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI);

export function viewOf(registry: PanelRegistry, index: number): PanelView | null {
  return (registry.get(index)?.userData.view as PanelView | null | undefined) ?? null;
}

/** A world point of the shared camera as `view` sees it. */
function viewPoint(view: PanelView, p: THREE.Vector3): THREE.Vector3 {
  return p.set(...courtToWorld(panelPoint(view, worldToCourt([p.x, p.y, p.z]))));
}

/** One camera per panel, reused from frame to frame. */
export class PanelCameras {
  private readonly cameras: THREE.PerspectiveCamera[] = [];

  /** Panel `index`'s camera, brought up to date with the shared camera; the shared camera is only read. */
  sync(index: number, shared: THREE.PerspectiveCamera, rect: { w: number; h: number }, view: PanelView | null): THREE.PerspectiveCamera {
    let camera = this.cameras[index];
    if (!camera) {
      camera = new THREE.PerspectiveCamera();
      this.cameras[index] = camera;
    }
    camera.fov = shared.fov;
    camera.near = shared.near;
    camera.far = shared.far;
    camera.zoom = shared.zoom;
    camera.layers.mask = shared.layers.mask;
    camera.aspect = rect.w / Math.max(1, rect.h);
    // R3F's camera is not in the scene graph, so its own pose is its world pose.
    if (shared.parent) throw new Error("The shared camera must not have a parent");
    camera.position.copy(shared.position);
    camera.quaternion.copy(shared.quaternion);
    if (view) {
      viewPoint(view, camera.position);
      if (view.turn) camera.quaternion.premultiply(HALF_TURN);
    }
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    return camera;
  }
}

/** The renderer calls `renderPanels` makes (a WebGLRenderer, or a recorder in tests). */
export interface PanelGl {
  setScissorTest(on: boolean): void;
  clear(): void;
  setViewport(x: number, y: number, width: number, height: number): void;
  setScissor(x: number, y: number, width: number, height: number): void;
  render(scene: THREE.Object3D, camera: THREE.Camera): void;
}

/**
 * Draws every registered panel into its own viewport with its own camera,
 * showing only that panel's group. Afterwards, even if a draw throws, every
 * group has its visibility back and the renderer draws to the whole canvas
 * again; the shared camera is never changed.
 */
export function renderPanels(
  gl: PanelGl,
  scene: THREE.Object3D,
  shared: THREE.PerspectiveCamera,
  size: { width: number; height: number },
  layout: PanelLayout,
  registry: PanelRegistry,
  cameras: PanelCameras,
) {
  const visible = new Map([...registry].map(([index, group]) => [index, group.visible]));
  gl.setScissorTest(false);
  gl.clear();
  gl.setScissorTest(true);
  try {
    const count = layout.cols * layout.rows;
    for (let i = 0; i < count; i++) {
      // A grid cell without a panel (e.g. the 4th of 3 in 2 × 2) stays empty.
      if (!registry.has(i)) continue;
      const r = panelRect(layout, size.width, size.height, i);
      const y = size.height - r.y - r.h;
      gl.setViewport(r.x, y, r.w, r.h);
      gl.setScissor(r.x, y, r.w, r.h);
      registry.forEach((group, index) => {
        group.visible = index === i && (visible.get(index) ?? true);
      });
      gl.render(scene, cameras.sync(i, shared, r, viewOf(registry, i)));
    }
  } finally {
    registry.forEach((group, index) => {
      group.visible = visible.get(index) ?? true;
    });
    gl.setScissorTest(false);
    gl.setViewport(0, 0, size.width, size.height);
  }
}
