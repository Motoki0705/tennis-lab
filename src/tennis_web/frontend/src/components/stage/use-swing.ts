"use client";

import { useEffect, useMemo } from "react";

import { PlaybackClock } from "@/lib/stage/clock";
import { type FormActor, type FormScene, SWING_SEC } from "@/lib/stage/form-scene";

import type { Swing } from "./three/form-layer";
import { type MotionSource, type MotionState, useShotClips } from "./use-motion";

/** Where a new comparison starts, so that it swings into the contact and rests there. */
const RUN_UP_SEC = -0.7;

export interface SwingState {
  /** Null until the motions of both sets are read. */
  swing: Swing | null;
  /** The reading that is not done: still loading, or the reason it failed. */
  waiting: MotionState<unknown> | null;
  /** Figures whose shot has no body motion. */
  withoutMotion: FormActor[];
}

/** The two swings of a form scene. Their clock starts anew with another stroke or another comparison, not with another shot. */
export function useSwing(source: MotionSource, scene: FormScene | null, reduced: boolean): SwingState {
  const query = (actor: FormActor | undefined) => (scene && actor ? { playerId: actor.playerId, stroke: scene.stroke } : null);
  const first = useShotClips(source, query(scene?.actors[0]));
  const second = useShotClips(source, query(scene?.actors[1]));
  const firstClips = first.status === "ready" ? first.value : null;
  const secondClips = second.status === "ready" ? second.value : null;
  const [a, b] = [scene?.actors[0].shot.shotId ?? null, scene?.actors[1]?.shot.shotId ?? null];

  const sceneId = scene?.id ?? null;
  const clock = useMemo(
    () => (sceneId === null ? null : new PlaybackClock(SWING_SEC.start, SWING_SEC.end, { at: reduced ? 0 : RUN_UP_SEC, rate: 0.5, loop: true })),
    [sceneId, reduced],
  );
  const swing = useMemo((): Swing | null => {
    if (clock === null || a === null || firstClips === null || (b !== null && secondClips === null)) return null;
    return { clock, clips: [firstClips.get(a) ?? null, ...(b === null ? [] : [secondClips!.get(b) ?? null])] };
  }, [clock, a, b, firstClips, secondClips]);
  const ready = swing !== null;
  useEffect(() => {
    if (ready && !reduced) clock?.playTo(0);
    return () => clock?.pause();
  }, [clock, ready, reduced]);

  const waiting = [first, second].find(({ status }) => status === "problem") ?? [first, second].find(({ status }) => status === "loading") ?? null;
  return { swing, waiting, withoutMotion: scene && swing ? scene.actors.filter((_, i) => swing.clips[i] === null) : [] };
}
