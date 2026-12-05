"use client";

import { addAfterEffect, Canvas, type DomEvent, events as pointerEvents, type RootState, useFrame, useThree } from "@react-three/fiber";
import { createContext, type ReactNode, useContext, useEffect, useLayoutEffect, useRef, useState } from "react";
import * as THREE from "three";

import { courtToWorld, worldToCourt } from "@/lib/viz3d/coords";
import { type PanelLayout, panelPoint, panelRect, type PanelView } from "@/lib/viz3d/panels";
import { CAMERA_FOV_DEG, type FrameState, type RenderStats } from "@/lib/viz3d/view";

import { CameraRig } from "./camera-rig";
import { CourtModel } from "./court-model";

/** Device pixel ratio cap: sharp lines on phones without paying for 3x. */
export const MAX_DPR = 2;

type PanelRegistry = Map<number, THREE.Object3D>;
const PanelContext = createContext<PanelRegistry | null>(null);

/**
 * Content of one panel. Outside a panel layout it simply draws. `view` moves
 * this panel's camera to its own subject (see `PanelView`).
 */
export function Panel({ index, view = null, children }: { index: number; view?: PanelView | null; children: ReactNode }) {
  const registry = useContext(PanelContext);
  const ref = useRef<THREE.Group>(null);
  useLayoutEffect(() => {
    const group = ref.current;
    if (!registry || !group) return;
    group.userData.panel = index;
    group.userData.view = view;
    registry.set(index, group);
    return () => {
      registry.delete(index);
    };
  }, [registry, index, view]);
  return <group ref={ref}>{children}</group>;
}

const HALF_TURN = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI);

function viewOf(registry: PanelRegistry, index: number): PanelView | null {
  return (registry.get(index)?.userData.view as PanelView | null | undefined) ?? null;
}

/** A world point of the shared camera as `view` sees it. */
function viewPoint(view: PanelView, p: THREE.Vector3): THREE.Vector3 {
  return p.set(...courtToWorld(panelPoint(view, worldToCourt([p.x, p.y, p.z]))));
}

function panelOf(object: THREE.Object3D | null): number | null {
  for (let o = object; o; o = o.parent) if (typeof o.userData.panel === "number") return o.userData.panel;
  return null;
}

/** Draws every panel into its own viewport with the shared camera. */
const savedPosition = new THREE.Vector3();
const savedQuaternion = new THREE.Quaternion();

function renderPanels({ gl, scene, camera, size }: RootState, layout: PanelLayout, registry: PanelRegistry) {
  const cam = camera as THREE.PerspectiveCamera;
  savedPosition.copy(cam.position);
  savedQuaternion.copy(cam.quaternion);
  gl.setScissorTest(false);
  gl.clear();
  gl.setScissorTest(true);
  const count = layout.cols * layout.rows;
  for (let i = 0; i < count; i++) {
    // A grid cell without a panel (e.g. the 4th of 3 in 2 × 2) stays empty.
    if (!registry.has(i)) continue;
    const r = panelRect(layout, size.width, size.height, i);
    const y = size.height - r.y - r.h;
    gl.setViewport(r.x, y, r.w, r.h);
    gl.setScissor(r.x, y, r.w, r.h);
    cam.aspect = r.w / r.h;
    cam.updateProjectionMatrix();
    registry.forEach((group, index) => {
      group.visible = index === i;
    });
    const view = viewOf(registry, i);
    if (view) {
      viewPoint(view, cam.position);
      if (view.turn) cam.quaternion.premultiply(HALF_TURN);
      cam.updateMatrixWorld();
    }
    gl.render(scene, cam);
    if (view) {
      cam.position.copy(savedPosition);
      cam.quaternion.copy(savedQuaternion);
      cam.updateMatrixWorld();
    }
  }
  gl.setScissorTest(false);
  gl.setViewport(0, 0, size.width, size.height);
}

/** Takes over rendering from R3F while panels are shown. */
function PanelRenderer({ layout, registry }: { layout: PanelLayout; registry: PanelRegistry }) {
  useFrame((state) => renderPanels(state, layout, registry), 1);
  return null;
}

/**
 * Reports draw calls and triangles after every rendered frame (only when they
 * change). Counters accumulate over the panels of one frame.
 */
function watchRenderStats(gl: THREE.WebGLRenderer, report: (stats: RenderStats) => void) {
  gl.info.autoReset = false;
  let last = "";
  return addAfterEffect(() => {
    const { calls, triangles } = gl.info.render;
    const key = `${calls}/${triangles}`;
    if (calls > 0 && key !== last) {
      last = key;
      report({ calls, triangles });
    }
    gl.info.reset();
  });
}

/** Fat lines are thin targets; a finger needs a wider band than a mouse. */
function setLineHitWidth(raycaster: THREE.Raycaster, px: number) {
  (raycaster.params as unknown as Record<string, unknown>).Line2 = { threshold: px };
}

function StatsProbe({ onStats }: { onStats: FrameState["onStats"] }) {
  const gl = useThree((s) => s.gl);
  const callback = useRef(onStats);
  useEffect(() => {
    callback.current = onStats;
  }, [onStats]);
  useEffect(() => watchRenderStats(gl, (stats) => callback.current(stats)), [gl]);
  return null;
}

function RaycastThreshold({ coarse }: { coarse: boolean }) {
  const raycaster = useThree((s) => s.raycaster);
  useEffect(() => setLineHitWidth(raycaster, coarse ? 18 : 8), [raycaster, coarse]);
  return null;
}

/** The panel layout the pointer events read; updated from an effect. */
class PanelPointer {
  active: number | null = null;
  constructor(
    public layout: PanelLayout | null,
    readonly registry: PanelRegistry,
  ) {}
  setLayout(layout: PanelLayout | null) {
    this.layout = layout;
  }
}

/**
 * Pointer events that know about panels: the pointer is mapped into the panel
 * under it, and only that panel's objects are hit.
 */
function panelEvents(pointer: PanelPointer) {
  return (store: Parameters<typeof pointerEvents>[0]) => {
    const base = pointerEvents(store);
    return {
      ...base,
      compute(event: DomEvent, state: RootState) {
        const layout = pointer.layout;
        const { width, height } = state.size;
        let x = event.offsetX;
        let y = event.offsetY;
        let w = width;
        let h = height;
        pointer.active = null;
        if (layout) {
          const count = layout.cols * layout.rows;
          for (let i = 0; i < count; i++) {
            const r = panelRect(layout, width, height, i);
            if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
              pointer.active = i;
              x -= r.x;
              y -= r.y;
              w = r.w;
              h = r.h;
              break;
            }
          }
          if (pointer.active === null) {
            // In a gap between panels: aim the ray where nothing can be hit.
            state.pointer.set(2, 2);
            state.raycaster.setFromCamera(state.pointer, state.camera);
            return;
          }
        }
        state.pointer.set((x / w) * 2 - 1, -(y / h) * 2 + 1);
        state.raycaster.setFromCamera(state.pointer, state.camera);
        // The panel's own camera: the same move as when it is drawn.
        const view = pointer.active === null ? null : viewOf(pointer.registry, pointer.active);
        if (view) {
          viewPoint(view, state.raycaster.ray.origin);
          if (view.turn) state.raycaster.ray.direction.applyQuaternion(HALF_TURN);
        }
      },
      filter(items: THREE.Intersection[]) {
        if (!pointer.layout) return items;
        return items.filter((hit) => {
          const panel = panelOf(hit.object);
          return panel === null || panel === pointer.active;
        });
      },
    };
  };
}

export interface StageProps {
  frame: FrameState;
  /** Draw `Panel` children side by side with one shared camera. */
  layout?: PanelLayout | null;
  /** A tap or click that hits nothing (e.g. to clear the selection). */
  onPointerMissed?: () => void;
  /** Lights for lit content (the skeleton); the court and lines are unlit. */
  lit?: boolean;
  children?: ReactNode;
}

/**
 * The 3D court stage every part draws on. Children are in court metres
 * (`coords.ts`): the root group turns the court frame (z up) into three.js's
 * y-up world. Rendering is on demand, and stops while the canvas is off screen.
 */
export function Stage({ frame, layout = null, onPointerMissed, lit = false, children }: StageProps) {
  const [registry] = useState<PanelRegistry>(() => new Map());
  const [pointer] = useState(() => new PanelPointer(layout, registry));
  useEffect(() => pointer.setLayout(layout), [pointer, layout]);
  const { onReady, onContextLost } = frame;
  const [factory] = useState(() => panelEvents(pointer));

  return (
    <Canvas
      frameloop={frame.visible ? "demand" : "never"}
      dpr={[1, MAX_DPR]}
      flat
      gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
      camera={{ fov: CAMERA_FOV_DEG, near: 0.3, far: 300, position: [0, 9, 25] }}
      events={factory}
      onPointerMissed={onPointerMissed}
      onCreated={({ gl }) => {
        gl.setClearColor(0x000000, 0);
        gl.domElement.addEventListener("webglcontextlost", () => onContextLost(), { once: true });
        onReady();
      }}
    >
      <RaycastThreshold coarse={frame.coarsePointer} />
      <CameraRig frame={frame} layout={layout} />
      {lit && (
        <>
          <hemisphereLight args={["#f2f7ff", "#24302c", 1.6]} />
          <directionalLight position={[6, 14, 8]} intensity={1.8} />
        </>
      )}
      <PanelContext.Provider value={layout ? registry : null}>
        <group rotation={[-Math.PI / 2, 0, 0]}>
          <CourtModel />
          {children}
        </group>
      </PanelContext.Provider>
      {layout && <PanelRenderer layout={layout} registry={registry} />}
      <StatsProbe onStats={frame.onStats} />
    </Canvas>
  );
}
