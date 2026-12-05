import type {
  MatchDetail,
  MatchSide,
  MetricUnit,
  MetricValue,
  PointScore,
  Shot,
  ShotRole,
  SideId,
  StrokeType,
  TerminalCause,
  WinnerSource,
} from "@/lib/contract/types";

export const WINNER_SOURCE_LABEL: Record<WinnerSource, string | null> = {
  projects_json: "人手確定",
  inferred: "推定",
  demo: null,
};

export const SIDE_COLOR: Record<SideId, string> = {
  A: "var(--side-a)",
  B: "var(--side-b)",
};

export const SIDE_TEXT_CLASS: Record<SideId, string> = {
  A: "text-side-a",
  B: "text-side-b",
};

export const STROKE_LABEL: Record<StrokeType, string> = {
  serve_overhead: "オーバーハンドサーブ",
  serve_underhand: "アンダーカットサーブ",
  forehand: "フォア",
  backhand: "バック",
  volley_forehand: "フォアボレー",
  volley_backhand: "バックボレー",
  volley_center: "ボレー",
  smash: "スマッシュ",
};

export const ROLE_LABEL: Record<ShotRole, string> = {
  serve: "サーブ",
  return: "レシーブ",
  rally: "ラリー",
};

export const CAUSE_LABEL: Record<TerminalCause, string> = {
  winner: "決定打",
  unreturned: "相手が返せず",
  net_error: "ネットミス",
  out_long: "バックアウト",
  out_wide: "サイドアウト",
  out_both: "バック・サイドアウト",
  double_fault: "ダブルフォルト",
  other: "その他",
  unknown: "不明",
};

/** Result of a shot in words. An unknown call is never shown as "in". */
export function shotResultLabel(shot: Pick<Shot, "netFault" | "landing">): { text: string; error: boolean } {
  if (shot.netFault) return { text: "ネット", error: true };
  if (!shot.landing) return { text: "着地不明", error: false };
  switch (shot.landing.call) {
    case "in":
      return { text: "イン", error: false };
    case "out":
      return { text: "アウト", error: true };
    case "unknown":
      return { text: "判定不明", error: false };
  }
}

export type ShotResultGroup = "miss" | "in" | "unknown";

/** Net and out-balls are misses; an unknown call or a missing landing stays unknown. */
export function shotResultGroup(shot: Pick<Shot, "netFault" | "landing">): ShotResultGroup {
  if (shot.netFault || shot.landing?.call === "out") return "miss";
  if (shot.landing?.call === "in") return "in";
  return "unknown";
}

/** Causes in which the loser made the error. */
export const ERROR_CAUSES: readonly TerminalCause[] = ["net_error", "out_long", "out_wide", "out_both", "double_fault"];

export function sideOf(match: { sides: [MatchSide, MatchSide] }, id: SideId): MatchSide {
  const found = match.sides.find((s) => s.id === id);
  if (!found) throw new Error(`side ${id} is missing`);
  return found;
}

export function playerName(match: MatchDetail, playerId: string | null): string | null {
  if (playerId === null) return null;
  for (const s of match.sides) {
    const p = s.players.find((pl) => pl.id === playerId);
    if (p) return p.displayName;
  }
  throw new Error(`player ${playerId} is not in match ${match.id}`);
}

export function formatValue(value: number, unit: MetricUnit): string {
  switch (unit) {
    case "ratio":
      return `${Math.round(value * 100)}`;
    case "count":
      return `${Math.round(value)}`;
    case "shots":
      return value.toFixed(1);
    case "kmh":
      return `${Math.round(value)}`;
    case "m":
      return value.toFixed(2);
  }
}

export const UNIT_SUFFIX: Record<MetricUnit, string> = {
  ratio: "%",
  count: "回",
  shots: "本",
  kmh: "km/h",
  m: "m",
};

/** A metric value in one short string: "18%", "12–25%" or "—" when it cannot be given. */
export function metricText(value: MetricValue, unit: MetricUnit): string {
  switch (value.kind) {
    case "unavailable":
      return "—";
    case "interval":
      return `${formatValue(value.low, unit)}–${formatValue(value.high, unit)}${UNIT_SUFFIX[unit]}`;
    default:
      return `${formatValue(value.value, unit)}${UNIT_SUFFIX[unit]}`;
  }
}

const POINT_CALL = ["0", "1", "2", "3"];

/** Soft tennis point call, e.g. "2-1" or "デュース". */
export function pointCall(score: PointScore, serverSide: SideId | null): string {
  const a = score.points.A;
  const b = score.points.B;
  if (a >= 3 && b >= 3) {
    if (a === b) return "デュース";
    const lead: SideId = a > b ? "A" : "B";
    return serverSide === null ? `アドバンテージ${lead}` : lead === serverSide ? "アドバンテージサーバー" : "アドバンテージレシーバー";
  }
  return `${POINT_CALL[a] ?? a}-${POINT_CALL[b] ?? b}`;
}

export function formatDate(iso: string | null): string {
  if (iso === null) return "日付不明";
  const d = new Date(`${iso}T00:00:00+09:00`);
  return new Intl.DateTimeFormat("ja-JP", { year: "numeric", month: "long", day: "numeric", weekday: "short", timeZone: "Asia/Tokyo" }).format(d);
}

/** Day within a month group of the match list, e.g. "11月28日(土)". */
export function formatMonthDay(iso: string): string {
  const d = new Date(`${iso}T00:00:00+09:00`);
  return new Intl.DateTimeFormat("ja-JP", { month: "long", day: "numeric", weekday: "short", timeZone: "Asia/Tokyo" }).format(d);
}

/** When an undated match was added, e.g. "2026年12月5日に追加". */
export function formatImportedOn(isoDateTime: string): string {
  const day = new Intl.DateTimeFormat("ja-JP", { year: "numeric", month: "long", day: "numeric", timeZone: "Asia/Tokyo" });
  return `${day.format(new Date(isoDateTime))}に追加`;
}
