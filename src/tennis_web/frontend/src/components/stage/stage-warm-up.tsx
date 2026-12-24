"use client";

import { useEffect } from "react";

import { prepareStage } from "./prepare";

/** Prepares the 3D stage from the frame around the match, which is on the page before the match is read. */
export function StageWarmUp() {
  // After the first picture: asking for the graphics may hold the page.
  useEffect(() => {
    const timer = setTimeout(prepareStage);
    return () => clearTimeout(timer);
  }, []);
  return null;
}
