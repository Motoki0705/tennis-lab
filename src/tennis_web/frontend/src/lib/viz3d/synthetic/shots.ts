/**
 * Synthetic shot trajectories for the demo match, shaped like the #3590 shot
 * rows (`trajectory` / `trajectoryMissingReason`). The flights are generated
 * from the demo shots' contact and landing, so point ids open the demo video
 * page. Nothing here comes from a real match.
 */
import { COURT } from "@/lib/court/geometry";
import type { MatchDetail, Point, Shot, ShotTrajectory, SideId } from "@/lib/contract/types";
import { createRng } from "@/lib/demo/random";
import { STROKE_LABEL } from "@/lib/format";

import { bounceFromLanding, TRAJECTORY_SOURCE_LABEL, trajectorySegments } from "../adapters";
import type { MissingCount } from "../missing";
import type { OutcomeCategoryId } from "../outcome";
import { pointLink } from "../point-link";
import type { TrajectoryItem } from "../trajectories";
import { simulateFlight, withGap } from "./flight";

export interface SyntheticShotRow {
  shot: Shot;
  point: Point;
  trajectory: ShotTrajectory | null;
  trajectoryMissingReason: string | null;
}

const INPUT = { sceneSchemaVersion: 0, sceneSha256: "synthetic", geometryVersion: "synthetic", observationSha256: null };

export const MISSING_REASON_LABEL: Record<string, string> = {
  contact_missing: "打点の位置が取れない",
  ball_track_missing: "ボールを追えなかった",
};

export function syntheticShotRows(match: MatchDetail, seed = 3613): SyntheticShotRow[] {
  const rng = createRng(seed);
  const rows: SyntheticShotRow[] = [];
  for (const point of match.points) {
    for (const demoShot of point.shots) {
      const shot = withLineCall(demoShot);
      const row = { shot, point, trajectory: null, trajectoryMissingReason: null } as SyntheticShotRow;
      rows.push(row);
      if (!shot.contact) {
        row.trajectoryMissingReason = "contact_missing";
        continue;
      }
      if (rng.chance(0.06)) {
        row.trajectoryMissingReason = "ball_track_missing";
        continue;
      }
      const serve = shot.role === "serve";
      const height =
        shot.contact.heightM ?? (serve ? rng.range(2.2, 2.6) : shot.stroke?.startsWith("volley") ? rng.range(0.9, 1.6) : rng.range(0.5, 1.2));
      const from = [shot.contact.x, shot.contact.y, height] as const;
      const speed = shot.speedKmh ?? rng.range(60, 110);
      let samples;
      if (shot.landing) {
        samples = simulateFlight({
          from,
          to: shot.landing,
          speedKmh: speed,
          spin: shot.stroke === "forehand" || shot.stroke === "backhand" ? 0.35 : 0.05,
          clearNet: !shot.netFault,
        });
      } else if (shot.netFault) {
        // Into the net: the flight ends at y = 0 below the band.
        samples = simulateFlight({ from, to: { x: shot.contact.x * 0.6, y: 0, z: rng.range(0.25, 0.9) }, speedKmh: speed });
      } else {
        // Tracking ends before the bounce: no landing, the trajectory stops in the air.
        const towards = Math.sign(shot.contact.y) || -1;
        const full = simulateFlight({
          from,
          to: { x: shot.contact.x * 0.5, y: -towards * rng.range(4, 9) },
          speedKmh: speed,
          clearNet: true,
        });
        samples = full.slice(0, Math.max(3, Math.floor(full.length * 0.6)));
      }
      const segments =
        samples.length >= 8 && rng.chance(0.12) ? withGap(samples, rng.int(1, samples.length - 5), rng.int(1, 2)) : [samples];
      row.trajectory = {
        version: "shot_trajectory.v1",
        coordinateSystem: "court_pair_a_negative_y",
        input: INPUT,
        sourceKind: rng.chance(0.8) ? "observed" : "estimated",
        segments: segments.map((piece) => piece.map((s) => [s[0], s[1], s[2], s[3]])),
      };
    }
  }
  return rows;
}

/** Within this distance of a line (metres) the synthetic call is left open: the landing is observed, the call is not. */
const LINE_CALL_MARGIN_M = 0.15;

/**
 * #3590 reports the landing's source and its call separately, so an observed
 * landing can have no call. The demo match never does; the lab makes the
 * observed landings on a sideline or a baseline such cases.
 */
function withLineCall(shot: Shot): Shot {
  const l = shot.landing;
  if (!l || l.source !== "observed" || l.call === "unknown") return shot;
  const lines = [Math.abs(Math.abs(l.x) - COURT.singlesHalfWidth), Math.abs(Math.abs(l.x) - COURT.doublesHalfWidth), Math.abs(Math.abs(l.y) - COURT.halfLength)];
  const onLine = Math.min(...lines) < LINE_CALL_MARGIN_M;
  return onLine ? { ...shot, landing: { ...l, call: "unknown" } } : shot;
}

function outcomeFor(point: Point, side: SideId | null): OutcomeCategoryId {
  if (!side || !point.winner || point.winner.status !== "confirmed") return "unresolved";
  return point.winner.side === side ? "won" : "lost";
}

function shotLabel(row: SyntheticShotRow): string {
  const stroke = row.shot.stroke ? STROKE_LABEL[row.shot.stroke] : "種類不明";
  return `第${row.point.index}ポイント ${row.shot.index}打目 ${stroke}`;
}

function shotDetails(shot: Shot) {
  return [
    { label: "球速", value: shot.speedKmh === null ? "出せません" : `${shot.speedKmh} km/h` },
    { label: "打点の高さ", value: shot.contact?.heightM == null ? "出せません" : `${shot.contact.heightM.toFixed(2)} m` },
    { label: "ネット上の高さ", value: shot.netClearanceM === null ? "出せません" : `${shot.netClearanceM.toFixed(2)} m` },
  ];
}

/** The integration step an analysis screen would run on the API rows. */
export function toTrajectoryItems(rows: readonly SyntheticShotRow[]): { items: TrajectoryItem[]; missing: MissingCount[] } {
  const items: TrajectoryItem[] = [];
  const missing = new Map<string, number>();
  for (const row of rows) {
    if (!row.trajectory) {
      const reason = MISSING_REASON_LABEL[row.trajectoryMissingReason ?? ""] ?? `理由不明（${row.trajectoryMissingReason}）`;
      missing.set(reason, (missing.get(reason) ?? 0) + 1);
      continue;
    }
    items.push({
      id: row.shot.id,
      segments: trajectorySegments(row.trajectory),
      category: outcomeFor(row.point, row.shot.hitter.side),
      bounce: bounceFromLanding(row.shot.landing),
      point: pointLink(row.point),
      label: shotLabel(row),
      details: [{ label: "軌道", value: TRAJECTORY_SOURCE_LABEL[row.trajectory.sourceKind] }, ...shotDetails(row.shot)],
    });
  }
  return { items, missing: [...missing].map(([reason, count]) => ({ reason, count })) };
}
