import { type RefObject, useCallback, useEffect, useState } from "react";

/**
 * Shows an element as large as the browser lets it be: on the whole screen,
 * or, where only a video may take the screen (Safari on an iPhone), over the
 * whole page. The page is told about the second (`spread`), because it then
 * lays the element over itself and rests. Escape ends both.
 */
export function useBig(host: RefObject<HTMLElement | null>, spread: boolean, onSpread: (spread: boolean) => void): [big: boolean, toggle: () => void] {
  const [full, setFull] = useState(false);
  useEffect(() => {
    const onChange = () => setFull(document.fullscreenElement !== null && document.fullscreenElement === host.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, [host]);
  useEffect(() => {
    if (!spread) return;
    // As from a full screen, the page does not hear of the key: the panel under the stage, which listens to the document, would close its point.
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      onSpread(false);
    };
    const { style } = document.documentElement;
    const { overflow } = style;
    style.overflow = "hidden";
    window.addEventListener("keydown", onKey, { capture: true });
    return () => {
      style.overflow = overflow;
      window.removeEventListener("keydown", onKey, { capture: true });
    };
  }, [spread, onSpread]);
  const toggle = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else if (spread) onSpread(false);
    else if (document.fullscreenEnabled) host.current!.requestFullscreen().catch(() => onSpread(true));
    else onSpread(true);
  }, [host, spread, onSpread]);
  return [full || spread, toggle];
}
