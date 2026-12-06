import type {
  MatchDetail,
  MatchSide,
  MetricUnit,
  MetricValue,
  PointScore,
  ServeCourse,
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

export const SERVE_COURSE_LABEL: Record<ServeCourse, string> = { t: "センター", body: "ボディ", wide: "ワイド" };

const SERVE_REASON_LABEL = new Map(Object.entries({
  ball_track_missing: "ボールを追えなかった",
  contact_coordinates_missing: "打点の位置が不明",
  contact_x_missing: "打点の横位置が不明",
  demo_landing_missing: "着地の位置が不明",
  human_score_not_confirmed: "スコアが未確認",
  human_winner_not_confirmed: "ポイントの勝敗が未確認",
  landing_coordinates_missing: "着地の位置が不明",
  outgoing_speed_unavailable: "球速を測れなかった",
  point_assignment_unknown: "対応するポイントが不明",
  score_before_unconfirmed: "開始スコアが未確認",
  score_contact_side_conflict: "スコアと打点のサイドが不一致",
  serve_attempt_missing: "サーブ試行の記録がない",
  serve_contact_missing: "サーブの打点の記録がない",
  serve_contact_window_incomplete: "打点前後の観測が不足",
  serve_contact_window_side_ambiguous: "打点がセンターライン付近",
  serve_landing_estimated: "着地が推定",
  serve_landing_window_incomplete: "着地前後の観測が不足",
  serve_landing_outside_diagonal_half: "着地が対角のサービスコート側にない",
  serve_result_unresolved: "サーブの結果が未確定",
  serve_type_unavailable: "打ち方が不明",
  server_team_unconfirmed: "サービス側のペアが未確認",
  shot_geometry_missing: "打球の計測データがない",
  team_end_unresolved: "コートの向きが不明",
  trajectory_not_generated: "軌道データが未生成",
}));

export function serveReasonLabel(reason: string): string {
  return SERVE_REASON_LABEL.get(reason) ?? reason;
}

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
