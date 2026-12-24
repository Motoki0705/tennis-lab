"use client";

import { useEffect } from "react";

import { prepareStage } from "./prepare";

/** Prepares the 3D stage from the frame around the match, which is on the page before the match is read. */
export function StageWarmUp() {
  useEffect(prepareStage, []);
  return null;
}
