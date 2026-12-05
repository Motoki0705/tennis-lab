/** Shared colours (sRGB 0-1) so both halves read as one piece. */
function rgb(hex: string): [number, number, number] {
  const value = Number.parseInt(hex.slice(1), 16);
  return [((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255];
}

export const PALETTE = {
  deep: rgb("#1d6f86"),
  mist: rgb("#7fd3e0"),
  ice: rgb("#e4f6ff"),
  ball: rgb("#e2ff6b"),
} as const;
