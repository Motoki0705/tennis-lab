"use client";

import type { FrameState } from "@/lib/viz3d/view";

import { CoordinateAxes } from "../three/coordinate-axes";
import { Stage } from "../three/stage";

/** The empty court with the coordinate axes, for checking views and the frame. Loaded lazily. */
export default function CourtScene({ frame, showAxes }: { frame: FrameState; showAxes: boolean }) {
  return <Stage frame={frame}>{showAxes && <CoordinateAxes />}</Stage>;
}
