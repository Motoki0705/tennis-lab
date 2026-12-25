"use client";

import { useCallback, useEffect, useState } from "react";

import type { PointMotion, ShotMotionSet } from "@/lib/contract/motion";
import { type PointClip, pointClip, type ShotClip, shotClips } from "@/lib/motion/clip";

/** Why a motion could not be read. `missing` is an answer (there is none); the others may pass. */
export type MotionProblem = "missing" | "signed-out" | "stale" | "offline" | "failed";

export type MotionState<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; value: T }
  | { status: "problem"; problem: MotionProblem; retry: () => void };

class MotionFailure extends Error {
  constructor(readonly problem: MotionProblem) {
    super(`The motion is ${problem}.`);
  }
}

/** The clips read last, so going back to a point does not read it again. */
const KEPT = 8;
const cache = new Map<string, Promise<unknown>>();

function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
  const known = cache.get(key) as Promise<T> | undefined;
  if (known) {
    cache.delete(key);
    cache.set(key, known);
    return known;
  }
  const promise = load();
  cache.set(key, promise);
  promise.catch(() => cache.get(key) === promise && cache.delete(key));
  while (cache.size > KEPT) cache.delete(cache.keys().next().value!);
  return promise;
}

async function read<T>(url: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { cache: "no-store", redirect: "error" });
  } catch {
    throw new MotionFailure("offline");
  }
  if (response.status === 401 || response.status === 403) throw new MotionFailure("signed-out");
  if (response.status === 404) throw new MotionFailure("missing");
  if (response.status === 409) throw new MotionFailure("stale");
  if (response.status === 503) throw new MotionFailure("offline");
  if (!response.ok) throw new MotionFailure("failed");
  return response.json() as Promise<T>;
}

function useMotion<T>(key: string | null, load: () => Promise<T>): MotionState<T> {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ key: string; attempt: number; state: MotionState<T> } | null>(null);
  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  useEffect(() => {
    if (key === null) return;
    let current = true;
    const settle = (state: MotionState<T>) => {
      if (current) setResult({ key, attempt, state });
    };
    cached(key, load).then(
      (value) => settle({ status: "ready", value }),
      (error: unknown) => {
        if (!(error instanceof MotionFailure)) console.error("The motion could not be read.", error);
        settle({ status: "problem", problem: error instanceof MotionFailure ? error.problem : "failed", retry });
      },
    );
    return () => {
      current = false;
    };
    // `load` is a function of the key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, attempt, retry]);
  if (key === null) return { status: "idle" };
  return result?.key === key && result.attempt === attempt ? result.state : { status: "loading" };
}

export interface MotionSource {
  matchId: string;
  /** The page's statistics generation; a motion of another one is stale. */
  generation: string;
}

/** Everyone's motion during a point, or nothing for no point. */
export function usePointClip({ matchId, generation }: MotionSource, pointId: string | null): MotionState<PointClip> {
  const url = pointId === null ? null
    : `/api/matches/${encodeURIComponent(matchId)}/points/${encodeURIComponent(pointId)}/motion?generation=${encodeURIComponent(generation)}`;
  return useMotion(url, async () => {
    const clip = await pointClip(await read<PointMotion>(url!));
    if (clip === null) throw new MotionFailure("missing");
    return clip;
  });
}

/** One player's swings of a stroke by shot, or nothing for no player. */
export function useShotClips(
  { matchId, generation }: MotionSource, query: { playerId: string; stroke: ShotMotionSet["stroke"] } | null,
): MotionState<Map<string, ShotClip>> {
  const url = query === null ? null
    : `/api/matches/${encodeURIComponent(matchId)}/shot-motions?${new URLSearchParams({ generation, playerId: query.playerId, stroke: query.stroke })}`;
  return useMotion(url, async () => shotClips(await read<ShotMotionSet>(url!)));
}
