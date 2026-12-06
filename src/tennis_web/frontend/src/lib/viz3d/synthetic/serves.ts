/**
 * Synthetic serves for the demo match, with the court side and outcome the
 * #3610 API is expected to return. The side follows the score (even total:
 * deuce), and the flight goes diagonally into the receiver's service court.
 */
import { COURT } from "@/lib/court/geometry";
import type { MatchDetail, SideId } from "@/lib/contract/types";
import { createRng } from "@/lib/demo/random";

import { type PointLink, pointLink } from "../point-link";
import type { ServeSide, ServeItem } from "../serves";
import type { BounceMark } from "../trajectories";
import { simulateFlight } from "./flight";

export function syntheticServes(match: MatchDetail, seed = 3610): ServeItem[] {
  const rng = createRng(seed);
  const serves: ServeItem[] = [];
  for (const point of match.points) {
    if (!point.server) continue;
    const server = point.server.side;
    const serveSide: ServeSide | null = point.scoreBefore
      ? (point.scoreBefore.points.A + point.scoreBefore.points.B) % 2 === 0
        ? "deuce"
        : "ad"
      : null;
    const outcome =
      point.winner?.status === "confirmed" ? (point.winner.side === server ? "won" : "lost") : null;
    const faultFirst = rng.chance(0.32);
    const numbers: (1 | 2)[] = faultFirst ? [1, 2] : [1];
    for (const serveNumber of numbers) {
      const fault = serveNumber === 1 && faultFirst;
      serves.push(
        makeServe(rng, {
          id: `${point.id}-serve${serveNumber}`,
          server,
          serveSide: serveSide ?? (rng.chance(0.5) ? "deuce" : "ad"),
          reportedSide: serveSide,
          outcome,
          serveNumber,
          fault,
          point: pointLink(point),
          label: `第${point.index}ポイント 第${serveNumber}サーブ${fault ? "（フォルト）" : ""}`,
        }),
      );
    }
  }
  return serves;
}

function makeServe(
  rng: ReturnType<typeof createRng>,
  o: {
    id: string;
    server: SideId;
    serveSide: ServeSide;
    reportedSide: ServeSide | null;
    outcome: ServeItem["outcome"];
    serveNumber: 1 | 2;
    fault: boolean;
    point: PointLink;
    label: string;
  },
): ServeItem {
  // Pair A's end is y < 0 and pair A faces +y, so A's right is +x; pair B's right is -x.
  const end = o.server === "A" ? -1 : 1;
  const right = o.server === "A" ? 1 : -1;
  const across = o.serveSide === "deuce" ? right : -right;
  const underhand = rng.chance(0.15);
  const from = [across * rng.range(0.4, 2.6), end * rng.range(12.0, 12.5), underhand ? rng.range(0.6, 0.9) : rng.range(2.25, 2.6)] as const;
  // The receiving service court is diagonal: the other half across, the other end.
  let target = { x: -across * rng.range(0.4, COURT.singlesHalfWidth - 0.2), y: -end * rng.range(1.2, COURT.serviceLineFromNet - 0.2) };
  let call: BounceMark["call"] = "in";
  if (o.fault) {
    call = "out";
    target = rng.chance(0.5)
      ? { x: target.x, y: -end * rng.range(COURT.serviceLineFromNet + 0.2, COURT.serviceLineFromNet + 1.6) }
      : { x: -across * rng.range(COURT.singlesHalfWidth + 0.15, COURT.singlesHalfWidth + 1.0), y: target.y };
  }
  const speedKmh = Math.round(underhand ? rng.range(55, 80) : o.serveNumber === 1 ? rng.range(110, 150) : rng.range(80, 110));
  const samples = simulateFlight({ from, to: target, speedKmh, spin: underhand ? -0.1 : 0.15, clearNet: true });
  return {
    id: o.id,
    serveSide: o.reportedSide,
    outcome: o.outcome,
    serveNumber: o.serveNumber,
    segments: [samples],
    bounce: { x: target.x, y: target.y, call, source: rng.chance(0.85) ? "observed" : "estimated" },
    point: o.point,
    label: o.label,
    details: [
      { label: "種類", value: underhand ? "アンダーハンド" : "オーバーハンド" },
      { label: "球速", value: `${speedKmh} km/h` },
    ],
  };
}
