"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";

import { bodyBox, boxCorners, coveredShares, fitView, type Insets, type StageView, type Vec3 } from "@/lib/stage/camera";

import type { LabelBoard } from "../labels";
import { CameraDirector } from "./director";
import type { LiveCast } from "./live-cast";
import { COURT_REACH, NightCourt, NightLights, STUDIO_REACH } from "./night-court";
import { keepShaders, Prepared } from "./shaders";
import { Studio } from "./studio";

/** How the camera is held: a fixed view, along with a player, or through a player's eyes. */
export type Shot =
  | { kind: "view"; view: StageView }
  | { kind: "follow"; playerId: string; azimuthDeg: number }
  | { kind: "eyes"; playerId: string; toward: 1 | -1 };

export interface StageCameraProps {
  shot: Shot;
  /** Changing it brings the camera back to the shot, also after the person moved it. */
  nonce: string;
  /** The place the camera is in; going to another one is a cut, not a glide. */
  place: "court" | "studio";
  /** Pixels of the canvas covered by the caption and the controls. */
  covered: Insets;
  animate: boolean;
  wheelZoom: boolean;
  fullTouch: boolean;
  onManual: () => void;
}

const FOLLOW = { elevationDeg: 16, fovDeg: 30, reach: 2.1, height: 2.6 };

function StageCamera({ shot, nonce, place, covered, animate, wheelZoom, fullTouch, onManual, live }: StageCameraProps & { live: LiveCast }) {
  const camera = useThree((state) => state.camera) as THREE.PerspectiveCamera;
  const element = useThree((state) => state.gl.domElement);
  const { width, height } = useThree((state) => state.size);
  const invalidate = useThree((state) => state.invalidate);
  const manual = useRef(onManual);
  useEffect(() => {
    manual.current = onManual;
  }, [onManual]);
  // The controls hold no DOM listeners until they are attached: Strict Mode may build a second director and drop it.
  const [director] = useState(() => new CameraDirector(camera));
  useEffect(() => {
    director.attach(element, () => manual.current());
    const onChange = () => invalidate();
    director.controls.addEventListener("change", onChange);
    return () => {
      director.controls.removeEventListener("change", onChange);
      director.detach();
    };
  }, [director, element, invalidate]);
  useEffect(() => director.configure({ wheelZoom, fullTouch }), [director, wheelZoom, fullTouch]);

  const insets = useMemo(() => coveredShares(covered, width, height), [covered, width, height]);
  const wanted = useRef<{ key: string; pending: boolean }>({ key: "", pending: true });
  const last = useRef(place);
  const pose = useRef<() => ReturnType<typeof fitView> | null>(() => null);
  useLayoutEffect(() => {
    pose.current = () => {
      // A canvas folded away has no picture to fit; the shot waits for its return.
      if (width < 1 || height < 1) return null;
      const aspect = width / height;
      if (shot.kind === "view") return fitView(shot.view, aspect, insets);
      const subject = live.players.get(shot.playerId);
      if (shot.kind === "eyes" || !subject) return null;
      return fitView({ azimuthDeg: shot.azimuthDeg, elevationDeg: FOLLOW.elevationDeg, fovDeg: FOLLOW.fovDeg, subject: boxCorners(bodyBox(subject.ground, FOLLOW.reach, FOLLOW.height)) }, aspect, insets);
    };
  });
  useLayoutEffect(() => {
    // Waits for the followed player to be placed; the frame loop then shows the view.
    wanted.current = { key: nonce, pending: true };
    invalidate();
  }, [director, nonce, shot, invalidate]);
  const held = useRef(true);
  useEffect(() => {
    held.current = true;
    const onStart = () => {
      held.current = false;
    };
    director.controls.addEventListener("start", onStart);
    return () => director.controls.removeEventListener("start", onStart);
  }, [director, nonce, shot]);
  useLayoutEffect(() => {
    // A new shape of the canvas keeps the view fitted, unless the person has moved the camera.
    if (wanted.current.pending || !held.current) return;
    const next = pose.current();
    if (next) director.refit(next);
    invalidate();
  }, [director, width, height, insets, invalidate]);

  useFrame((_, delta) => {
    const step = Math.min(delta, 0.1);
    if (shot.kind === "eyes") {
      const subject = live.players.get(shot.playerId);
      if (!subject) return;
      const [x, y, z] = subject.head;
      const far = shot.toward * 9;
      const ball = live.ball;
      const toward: Vec3 = ball && Math.hypot(ball[0] - x, ball[1] - y) > 1.2 ? [ball[0], ball[1], Math.max(ball[2], 0.6) * 0.6 + 0.35] : [x * 0.3, far, 0.7];
      director.follow(null, step);
      if (director.look([x, y, z + 0.09], toward, 62, step, animate)) invalidate();
      wanted.current.pending = false;
      return;
    }
    if (wanted.current.pending) {
      const next = pose.current();
      if (next) {
        director.follow(null, step);
        director.show(next, animate && last.current === place);
        last.current = place;
        wanted.current.pending = false;
        invalidate();
      }
    }
    const subject = shot.kind === "follow" ? live.players.get(shot.playerId) : undefined;
    if (shot.kind === "follow" && subject) director.follow([subject.ground[0], subject.ground[1], 0], step);
    if (shot.kind === "view") director.follow(null, step);
    if (director.update(step)) invalidate();
  }, -2);
  return null;
}

/** Moves the page's labels after everything else of the frame is placed. */
function LabelProjector({ board }: { board: LabelBoard }) {
  useFrame(({ camera, gl, size }) => {
    camera.updateMatrixWorld();
    board.project(camera, gl.domElement, size.width, size.height);
  }, -0.2);
  return null;
}

/**
 * The one canvas of the page: the court at night, or the studio for a swing,
 * and whatever the scene puts there. Children use metres with z up; the root
 * group turns them into three.js's y-up world. It draws on demand only.
 */
export function StageCanvas({ live, board, camera, background, onDrawn, onLost, children }: {
  live: LiveCast;
  board: LabelBoard;
  camera: StageCameraProps;
  background: string;
  /** Told when the court, or the studio, is in the picture. */
  onDrawn: () => void;
  onLost: () => void;
  children: ReactNode;
}) {
  return (
    <Canvas
      flat
      shadows={{ type: THREE.PCFShadowMap }}
      frameloop="demand"
      dpr={[1, 2]}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      camera={{ fov: 34, near: 0.1, far: 160, position: [0, 9, 26] }}
      onCreated={({ gl, scene, camera: seen }) => {
        scene.background = new THREE.Color(background);
        keepShaders({ gl, scene, camera: seen });
        gl.domElement.addEventListener("webglcontextlost", onLost, { once: true });
      }}
    >
      <NightLights key={camera.place} reach={camera.place === "court" ? COURT_REACH : STUDIO_REACH} />
      <group rotation={[-Math.PI / 2, 0, 0]}>
        <Prepared key={camera.place} onReady={onDrawn}>{camera.place === "court" ? <NightCourt /> : <Studio />}</Prepared>
        {children}
      </group>
      <StageCamera {...camera} live={live} />
      <LabelProjector board={board} />
    </Canvas>
  );
}
