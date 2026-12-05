"use client";

import dynamic from "next/dynamic";
import { Component, type ReactNode } from "react";

// three.js stays out of the static HTML; the text renders first, the stage fades in.
const Stage = dynamic(() => import("./stage"), { ssr: false });

/**
 * Keeps a 3D failure (no WebGL, a lost context, a chunk that would not load)
 * inside the stage: the page shows a still backdrop and the heading and the
 * app link stay usable. The failure is still reported on the console.
 */
class StageBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: unknown) {
    console.error("The 3D stage could not start; showing the still backdrop instead.", error);
  }

  render() {
    if (this.state.failed) {
      return <div aria-hidden="true" data-testid="stage-fallback" className="hero-still absolute inset-0" />;
    }
    return this.props.children;
  }
}

export function HeroStage() {
  return (
    <StageBoundary>
      <Stage />
    </StageBoundary>
  );
}
