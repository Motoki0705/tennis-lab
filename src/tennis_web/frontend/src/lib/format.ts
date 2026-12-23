import type {
  MetricUnit,
  PointScore,
  ServeCourse,
  Shot,
  ShotRole,
  SideId,
  StrokeType,
  TerminalCause,
} from "@/lib/contract/types";

export const SIDE_COLOR: Record<SideId, string> = {
  A: "var(--side-a)",
  B: "var(--side-b)",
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

/** Points that win a soft tennis game, by two. Deuce starts when both sides are one point below. */
export const POINTS_TO_WIN = { regular: 4, final: 7 } as const;

/** Soft tennis point call, e.g. "2-1" or "デュース". The count alone when the game, and so its deuce, is unknown. */
export function pointCall(score: PointScore, serverSide: SideId | null, finalGame: boolean | undefined): string {
  const { A: a, B: b } = score.points;
  if (finalGame === undefined || Math.min(a, b) < POINTS_TO_WIN[finalGame ? "final" : "regular"] - 1) return `${a}-${b}`;
  if (a === b) return "デュース";
  const lead: SideId = a > b ? "A" : "B";
  return serverSide === null ? `アドバンテージ${lead}` : lead === serverSide ? "アドバンテージサーバー" : "アドバンテージレシーバー";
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
