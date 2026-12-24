import { COURT } from "@/lib/court/geometry";
import { type CameraPose, coveredShares, fitView, type Insets, rallyBox, standingView } from "@/lib/stage/camera";
import { cn } from "@/lib/utils";

const NET = { halfWidth: 6.4, height: 1.07, band: 0.07 };
/** Lines are 5 cm wide, so that near ones look wider than far ones. */
const LINE = 0.025;

/** The court, its lines and its net as paths of a picture taken by this camera, which looks along the court. */
function drawing({ position, target, fovDeg }: CameraPose, width: number, height: number) {
  const [, lookY, lookZ] = [0, 1, 2].map((k) => target[k] - position[k]);
  const length = Math.hypot(lookY, lookZ);
  const [forwardY, forwardZ] = [lookY / length, lookZ / length];
  const perMetre = height / 2 / Math.tan((fovDeg * Math.PI) / 360);
  const project = (x: number, y: number, z = 0): readonly [number, number] => {
    const [dy, dz] = [y - position[1], z - position[2]];
    const scale = perMetre / (dy * forwardY + dz * forwardZ);
    return [width / 2 + (x - position[0]) * scale, height / 2 - (dz * forwardY - dy * forwardZ) * scale];
  };
  const outline = (points: readonly (readonly [number, number])[]) => `M${points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}Z`;
  const ground = (minX: number, maxX: number, minY: number, maxY: number) =>
    outline([project(minX, minY), project(maxX, minY), project(maxX, maxY), project(minX, maxY)]);
  const upright = (minX: number, maxX: number, low: number, high: number) =>
    outline([project(minX, 0, low), project(maxX, 0, low), project(maxX, 0, high), project(minX, 0, high)]);
  const { halfLength: L, doublesHalfWidth: D, singlesHalfWidth: S, serviceLineFromNet: T } = COURT;
  const across = (y: number, half: number) => ground(-half - LINE, half + LINE, y - LINE, y + LINE);
  const along = (x: number, from: number, to: number) => ground(x - LINE, x + LINE, from, to);
  return {
    width, height,
    surface: ground(-D, D, -L, L),
    lines: [
      across(-L, D), across(L, D), across(-T, S), across(T, S),
      ...[-D, D, -S, S].map((x) => along(x, -L, L)), along(0, -T, T),
      along(0, -L, -L + 0.3), along(0, L - 0.3, L),
    ].join(""),
    mesh: upright(-NET.halfWidth, NET.halfWidth, 0, NET.height),
    frame: [
      upright(-NET.halfWidth, NET.halfWidth, NET.height - NET.band, NET.height),
      ...[-1, 1].map((end) => upright(end * NET.halfWidth - 0.04, end * NET.halfWidth + 0.04, 0, NET.height)),
    ].join(""),
  };
}

function Paths({ surface, lines, mesh, frame }: ReturnType<typeof drawing>) {
  return (
    <>
      <path d={surface} fill="var(--court-surface)" />
      <path d={lines} fill="var(--foreground)" opacity="0.75" />
      <path d={mesh} fill="var(--foreground)" opacity="0.1" />
      <path d={frame} fill="var(--foreground)" opacity="0.8" />
    </>
  );
}

/** The camera stands behind a baseline, above head height, and looks at the net. */
const PAGE = drawing({ position: [0, -20.5, 7.4], target: [0, 1.2, 0], fovDeg: 34 }, 1600, 900);

/** The night court of the 3D stage as a still drawing behind the pages that have no stage. Decoration only. */
export function CourtBackdrop({ className }: { className?: string }) {
  const { width, height } = PAGE;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMax slice" aria-hidden className={cn("pointer-events-none absolute inset-0 size-full", className)}>
      <defs>
        <radialGradient id="backdrop-light" cx="50%" cy="62%" r="62%">
          <stop offset="0" stopColor="#fff" />
          <stop offset="0.45" stopColor="#fff" stopOpacity="0.55" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </radialGradient>
        <mask id="backdrop-fade"><rect width={width} height={height} fill="url(#backdrop-light)" /></mask>
      </defs>
      <g mask="url(#backdrop-fade)">
        <rect width={width} height={height} fill="var(--court-apron)" />
        <Paths {...PAGE} />
      </g>
    </svg>
  );
}

/** A stage in pixels, with what its caption and its controls cover. */
export interface StageSize {
  width: number;
  height: number;
  covered: Insets;
}

function FirstView({ id, size: { width, height, covered }, className }: { id: string; size: StageSize; className?: string }) {
  const pose = fitView(standingView("behind", "A", rallyBox("A")), width / height, coveredShares(covered, width, height));
  return (
    <svg viewBox={`0 0 ${width} ${height}`} aria-hidden data-still-court={id} className={cn("pointer-events-none absolute inset-0 size-full overflow-visible", className)}>
      <defs>
        <radialGradient id={`ground-${id}`}>
          <stop offset="0.3" stopColor="var(--court-apron)" />
          <stop offset="1" stopColor="var(--court-apron)" stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx={width / 2} cy={height / 2} rx={width * 0.7} ry={height * 0.62} fill={`url(#ground-${id})`} />
      <Paths {...drawing(pose, width, height)} />
    </svg>
  );
}

const PLAYBACK = { top: 62, bottom: 104, left: 8, right: 8 };
/** Beside the text on a computer; and on a phone, where the stage is low in either direction. */
const USUAL = { high: { width: 980, height: 760, covered: PLAYBACK }, low: { width: 390, height: 363, covered: PLAYBACK } };

/**
 * The court where the 3D stage shows it first, until it does. While the size
 * of the stage is not known it stands about there, fitted into any stage.
 */
export function StageBackdrop({ size = null }: { size?: StageSize | null }) {
  if (size) return <FirstView id="stage" size={size} />;
  return (
    <>
      <FirstView id="high" size={USUAL.high} className="hidden [@media(min-width:64rem)_and_(min-height:32.01rem)]:block" />
      <FirstView id="low" size={USUAL.low} className="[@media(min-width:64rem)_and_(min-height:32.01rem)]:hidden" />
    </>
  );
}
