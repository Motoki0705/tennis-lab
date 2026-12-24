import { COURT } from "@/lib/court/geometry";
import { cn } from "@/lib/utils";

const WIDTH = 1600;
const HEIGHT = 900;
/** The camera stands behind a baseline, above head height, and looks at the net. Metres, z up. */
const CAMERA = { y: -20.5, z: 7.4 };
const LOOK_Y = 1.2;
const HALF_VIEW = Math.tan((34 * Math.PI) / 360);
const NET = { halfWidth: 6.4, height: 1.07, band: 0.07 };

/** Where a point of the court is on the picture. */
function project(x: number, y: number, z = 0): readonly [number, number] {
  const length = Math.hypot(LOOK_Y - CAMERA.y, CAMERA.z);
  const [forwardY, forwardZ] = [(LOOK_Y - CAMERA.y) / length, -CAMERA.z / length];
  const [dy, dz] = [y - CAMERA.y, z - CAMERA.z];
  const depth = dy * forwardY + dz * forwardZ;
  const up = -dy * forwardZ + dz * forwardY;
  const scale = HEIGHT / 2 / HALF_VIEW / depth;
  return [WIDTH / 2 + x * scale, HEIGHT / 2 - up * scale];
}

const outline = (points: readonly (readonly [number, number])[]) => `M${points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}Z`;
const ground = (minX: number, maxX: number, minY: number, maxY: number) =>
  outline([project(minX, minY), project(maxX, minY), project(maxX, maxY), project(minX, maxY)]);
const upright = (minX: number, maxX: number, low: number, high: number) =>
  outline([project(minX, 0, low), project(maxX, 0, low), project(maxX, 0, high), project(minX, 0, high)]);

const { halfLength: L, doublesHalfWidth: D, singlesHalfWidth: S, serviceLineFromNet: T } = COURT;
/** Lines are 5 cm wide, so that near ones look wider than far ones. */
const LINE = 0.025;
const across = (y: number, half: number) => ground(-half - LINE, half + LINE, y - LINE, y + LINE);
const along = (x: number, from: number, to: number) => ground(x - LINE, x + LINE, from, to);

const SURFACE = ground(-D, D, -L, L);
const LINES = [
  across(-L, D), across(L, D), across(-T, S), across(T, S),
  ...[-D, D, -S, S].map((x) => along(x, -L, L)), along(0, -T, T),
  along(0, -L, -L + 0.3), along(0, L - 0.3, L),
].join("");
const NET_MESH = upright(-NET.halfWidth, NET.halfWidth, 0, NET.height);
const NET_FRAME = [
  upright(-NET.halfWidth, NET.halfWidth, NET.height - NET.band, NET.height),
  ...[-1, 1].map((end) => upright(end * NET.halfWidth - 0.04, end * NET.halfWidth + 0.04, 0, NET.height)),
].join("");

/** The night court of the 3D stage as a still drawing behind the pages that have no stage. Decoration only. */
export function CourtBackdrop({ className }: { className?: string }) {
  return (
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="xMidYMax slice" aria-hidden className={cn("pointer-events-none absolute inset-0 size-full", className)}>
      <defs>
        <radialGradient id="backdrop-light" cx="50%" cy="62%" r="62%">
          <stop offset="0" stopColor="#fff" />
          <stop offset="0.45" stopColor="#fff" stopOpacity="0.55" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </radialGradient>
        <mask id="backdrop-fade"><rect width={WIDTH} height={HEIGHT} fill="url(#backdrop-light)" /></mask>
      </defs>
      <g mask="url(#backdrop-fade)">
        <rect width={WIDTH} height={HEIGHT} fill="var(--court-apron)" />
        <path d={SURFACE} fill="var(--court-surface)" />
        <path d={LINES} fill="var(--foreground)" opacity="0.75" />
        <path d={NET_MESH} fill="var(--foreground)" opacity="0.1" />
        <path d={NET_FRAME} fill="var(--foreground)" opacity="0.8" />
      </g>
    </svg>
  );
}
