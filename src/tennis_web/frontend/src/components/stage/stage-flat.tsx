"use client";

import type { ReactNode } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { formValue } from "@/lib/analysis/form";
import type { SideId } from "@/lib/contract/types";
import { COURT_GROUND, facingUp, type GroundRect } from "@/lib/court/geometry";
import type { ShotClip } from "@/lib/motion/clip";
import { contactJoints, hitterFrame } from "@/lib/motion/hitter-frame";
import { JOINT, type RigDescriptor } from "@/lib/motion/rig";
import { type Vec3, viewAxes } from "@/lib/stage/camera";
import { actorMarks, type FormScene, formView, showsCloud } from "@/lib/stage/form-scene";
import type { FloorZone, SceneShot, SceneTone } from "@/lib/stage/scene";

import descriptor from "../../../public/body/body.json";
import { MeasureTag, ZoneText } from "./stage-parts";

interface Label {
  id: string;
  /** In metres of the drawing, y up. */
  at: readonly [x: number, y: number];
  node: ReactNode;
}

/** A drawing in metres, as large as its place allows, with page text at points of it. */
function Fitted({ rect, labels, children }: { rect: GroundRect; labels: readonly Label[]; children: ReactNode }) {
  const [width, height] = [rect.maxX - rect.minX, rect.maxY - rect.minY];
  return (
    <div className="grid size-full place-items-center [container-type:size]">
      <div className="relative" style={{ width: `min(100cqw, ${(100 * width) / height}cqh)`, aspectRatio: `${width} / ${height}` }}>
        {children}
        {labels.map(({ id, at: [x, y], node }) => (
          <div key={id} className="pointer-events-none absolute" style={{ left: `${((x - rect.minX) / width) * 100}%`, top: `${((rect.maxY - y) / height) * 100}%` }}>{node}</div>
        ))}
      </div>
    </div>
  );
}

const line = (points: readonly (readonly [number, number])[]) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(3)} ${y.toFixed(3)}`).join("");

/** The shots of a scene on the court seen from above, hit up the picture by the shown pair. */
export function FlatCourt({ title, side, shots, tones, zones, marks, focusId, onReplay }: {
  title: string;
  side: SideId;
  shots: readonly SceneShot[];
  tones: readonly SceneTone[];
  zones: readonly FloorZone[];
  marks: "landing" | "contact";
  /** The shot the others stand back for. */
  focusId: string | null;
  /** Plays a shot of the scene in its point; null when the shots are the point itself. */
  onReplay: ((shot: SceneShot & { pointId: string }) => void) | null;
}) {
  const up = (x: number, y: number): [number, number] => {
    const at = facingUp(side, x, y);
    return [at.x, at.y];
  };
  const tone = new Map(tones.map((entry) => [entry.id, entry]));
  const labels = zones.map((zone): Label => ({ id: zone.id, at: up(...zone.label.at), node: <ZoneText zone={zone} /> }));
  return (
    <Fitted rect={COURT_GROUND} labels={labels}>
      <CourtSvg title={title} className="rounded-xl">
        {zones.map(({ id, rect, color, strength, marked }) => {
          const [[x0, y0], [x1, y1]] = [up(rect.minX, rect.minY), up(rect.maxX, rect.maxY)];
          return (
            <rect key={id} x={Math.min(x0, x1)} y={Math.min(y0, y1)} width={Math.abs(x1 - x0)} height={Math.abs(y1 - y0)} fill={color} fillOpacity={strength}
              stroke={marked ? "var(--primary)" : "none"} strokeWidth={0.1} />
          );
        })}
        {shots.map((shot) => {
          const { color, quiet } = tone.get(shot.tone)!;
          const out = focusId !== null && focusId !== shot.shotId;
          const met = shot.contact ?? shot.flight?.runs[0]?.[0].slice(1) ?? null;
          const end = marks === "contact" ? null : shot.landing;
          const [ex, ey] = end ? up(end.x, end.y) : [0, 0];
          return (
            <g key={shot.shotId} color={color} opacity={out ? 0.25 : 1} data-flat-shot={shot.shotId}
              className={onReplay && shot.pointId !== null ? "cursor-pointer" : undefined}
              onClick={onReplay && shot.pointId !== null ? () => onReplay({ ...shot, pointId: shot.pointId! }) : undefined}>
              <title>{shot.label}</title>
              {shot.flight?.runs.map((run, i) => {
                const d = line(run.map(([, x, y]) => up(x, y)));
                return (
                  <g key={i} fill="none" strokeLinecap="round" strokeLinejoin="round">
                    <path d={d} stroke="transparent" strokeWidth={0.7} />
                    <path d={d} stroke="currentColor" strokeWidth={1.75} vectorEffect="non-scaling-stroke" opacity={quiet ? 0.3 : 0.8} />
                  </g>
                );
              })}
              {(marks === "contact" || onReplay === null) && met && <circle cx={up(met[0], met[1])[0]} cy={up(met[0], met[1])[1]} r={0.2} fill="currentColor" />}
              {end?.call === "in" && <circle cx={ex} cy={ey} r={0.24} fill="currentColor" />}
              {end?.call === "unknown" && <circle cx={ex} cy={ey} r={0.2} fill="none" stroke="currentColor" strokeWidth={0.1} />}
              {end?.call === "out" && <path d={`M${ex - 0.24} ${ey - 0.24}l.48 .48m0 -.48l-.48 .48`} stroke="currentColor" strokeWidth={0.13} strokeLinecap="round" />}
            </g>
          );
        })}
      </CourtSvg>
    </Fitted>
  );
}

/** The joints are enough for a line figure, so the mesh is not fetched. */
const chain = descriptor as unknown as RigDescriptor;
const BONES = chain.parents.flatMap((parent, joint) => (parent < 0 ? [] : [[parent, joint] as const]));
const RINGS = [0.5, 1, 1.5];
const COLOR = { a: "var(--primary)", b: "var(--other)" };
/** The room a number takes in the drawing on a phone, where it is largest beside the figures. */
const TAG_M = { width: 0.75, height: 0.25 };

/** The two swings of a comparison at the contact, drawn as lines from the side the measure is seen best from. */
export function FlatForm({ scene, clips }: { scene: FormScene; clips: readonly (ShotClip | null)[] | null }) {
  const view = formView(scene, scene.view, "over");
  const { right, up } = viewAxes(view);
  const onto = ([x, y, z]: Vec3): [number, number] => [x * right[0] + y * right[1], x * up[0] + y * up[1] + z * up[2]];
  const seen = view.subject.map(onto);
  const [xs, ys] = [seen.map(([x]) => x), seen.map(([, y]) => y)];
  const pad = 0.12;
  const rect = { minX: Math.min(...xs) - pad, maxX: Math.max(...xs) + pad, minY: Math.min(...ys) - pad, maxY: Math.max(...ys) + pad };
  const figures = scene.actors.map((actor, i) => {
    const clip = clips?.[i] ?? null;
    const frame = clip && hitterFrame(chain, clip, actor.shot.contact?.hips ?? null);
    const joints = clip && frame && contactJoints(chain, clip, frame, actor.mirrored);
    const at = (joint: number) => onto([joints![joint * 3], joints![joint * 3 + 1], joints![joint * 3 + 2]]);
    return {
      actor, marks: actorMarks(scene.measure, actor, joints),
      bones: joints ? BONES.map(([from, to]) => line([at(from), at(to)])).join("") : null,
      head: joints ? at(JOINT.head) : null,
    };
  });
  // Two numbers side by side would cover each other: the second then hangs below its line.
  const [first, second] = figures.map(({ marks: { label } }) => label && onto(label.at));
  const crowded = !!first && !!second && Math.abs(first[0] - second[0]) < TAG_M.width && Math.abs(first[1] - second[1]) < TAG_M.height;
  const labels = figures.flatMap(({ actor, marks: { label } }): Label[] => (label === null ? [] : [{
    id: actor.key, at: onto(label.at),
    node: <MeasureTag of={actor.key} value={formValue(scene.measure, actor.shot.values[scene.measure]!)} below={crowded && actor.key === "b"} />,
  }]));
  return (
    <Fitted rect={rect} labels={labels}>
      <svg viewBox={`${rect.minX} ${-rect.maxY} ${rect.maxX - rect.minX} ${rect.maxY - rect.minY}`} className="block h-auto w-full" role="img" aria-label={scene.title}>
        <g transform="scale(1,-1)" fill="none" strokeLinecap="round" strokeLinejoin="round">
          {RINGS.map((radius) => (
            <path key={radius} stroke="var(--border)" strokeWidth={1} vectorEffect="non-scaling-stroke"
              d={`${line(Array.from({ length: 48 }, (_, i) => onto([Math.cos((i * Math.PI) / 24) * radius, Math.sin((i * Math.PI) / 24) * radius, 0])))}Z`} />
          ))}
          {/* The second one first, so the first lies on top. */}
          {[...figures].reverse().map(({ actor, marks, bones, head }) => {
            const met = actor.cloud.find(({ shotId }) => shotId === actor.shot.shotId);
            const first = actor.key === "a";
            return (
              <g key={actor.key} stroke={COLOR[actor.key]} data-flat-figure={actor.key}>
                {showsCloud(scene.measure) && actor.cloud.map(({ shotId, at }) => {
                  const [x, y] = onto(at);
                  return <circle key={shotId} cx={x} cy={y} r={0.02} fill={first ? COLOR.a : "none"} strokeWidth={0.008} opacity={0.4} />;
                })}
                {bones && <path d={bones} strokeWidth={0.05} opacity={first ? 0.55 : 0.32} />}
                {head && <circle cx={head[0]} cy={head[1]} r={0.1} strokeWidth={0.05} opacity={first ? 0.55 : 0.32} />}
                {marks.lines.map(({ points, kind }, i) => (
                  <path key={i} d={line(points.map(onto))} strokeWidth={kind === "measure" ? 3 : 1.5} vectorEffect="non-scaling-stroke"
                    strokeDasharray={kind === "guide" ? "2 5" : first ? undefined : "7 5"} opacity={kind === "guide" ? 0.6 : 1} />
                ))}
                {met && <circle cx={onto(met.at)[0]} cy={onto(met.at)[1]} r={0.045} fill={first ? COLOR.a : "var(--background)"} strokeWidth={0.022} />}
              </g>
            );
          })}
        </g>
      </svg>
    </Fitted>
  );
}
