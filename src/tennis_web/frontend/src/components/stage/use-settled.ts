import { useEffect, useState } from "react";

/** The value once it has stood still for a while: scrolling past a section neither moves the stage nor reads anything for it. */
export function useSettled<T>(value: T, delay: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return settled;
}
