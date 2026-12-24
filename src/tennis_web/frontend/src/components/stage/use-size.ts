import { type RefObject, useCallback, useEffect, useState } from "react";

/** The height of an element in steps of 8 pixels while it is on the page, else null. */
export function useHeight(): [number | null, (element: HTMLElement | null) => (() => void) | undefined] {
  const [height, setHeight] = useState<number | null>(null);
  const ref = useCallback((element: HTMLElement | null) => {
    if (!element) return undefined;
    const observer = new ResizeObserver(() => setHeight(Math.ceil(element.offsetHeight / 8) * 8));
    observer.observe(element);
    return () => {
      observer.disconnect();
      setHeight(null);
    };
  }, []);
  return [height, ref];
}

/** True while the layout leaves an element no height. `key` changes when another element takes the ref. */
export function useFolded(ref: RefObject<HTMLElement | null>, key: string): boolean {
  const [folded, setFolded] = useState(false);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(() => setFolded(element.offsetHeight === 0));
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref, key]);
  return folded;
}
