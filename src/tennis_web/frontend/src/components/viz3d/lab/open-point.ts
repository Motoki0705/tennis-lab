"use client";

import { useRouter } from "next/navigation";
import { useCallback } from "react";

import { LAB_MATCH_ID } from "@/lib/viz3d/synthetic/lab-ids";

/** The video link of the lab: the demo match page with the point's video drawer open. */
export function useOpenPoint() {
  const router = useRouter();
  return useCallback((pointId: string) => router.push(`/matches/${LAB_MATCH_ID}?point=${encodeURIComponent(pointId)}`), [router]);
}
