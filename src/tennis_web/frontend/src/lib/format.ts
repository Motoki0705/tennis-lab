import type {
  LandingCall,
  ServeAnalysisOutcome,
  Shot,
  ShotAnalysisOutcome,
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

/** How the sections count a shot: the outcome of the shot table, or the call of a serve. */
export type CountedResult = NonNullable<ShotAnalysisOutcome["result"] | ServeAnalysisOutcome["result"]>;

const RESULT_LABEL: Record<CountedResult, string> = {
  legal: "成功", net_error: "ネット", out_long: "バックアウト", out_wide: "サイドアウト", out_both: "バック・サイドアウト", other: "ミス",
  in: "イン", fault: "フォルト", let: "レット",
};

/**
 * Result of a shot in words, by the reading the sections count, so that a
 * number, a line on the court and its label never disagree. A legal ball is
 * "in" only when its landing is called in (`landingCall`); others were taken
 * in the air or lost from sight. A result nobody could tell stays unknown.
 */
export function shotResultLabel(counted: CountedResult | null, { netFault, call }: Pick<Shot, "netFault"> & { call: LandingCall | null }): string {
  if (counted === null) return "結果不明";
  if (counted === "legal" && call === "in") return RESULT_LABEL.in;
  if (counted === "fault" && netFault) return RESULT_LABEL.net_error;
  return RESULT_LABEL[counted];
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
