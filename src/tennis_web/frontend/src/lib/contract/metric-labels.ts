import { CAUSE_LABEL, ROLE_LABEL, STROKE_LABEL } from "@/lib/format";
import type { MetricCell, StrokeType, TerminalCause } from "./types";

const METRIC_LABELS: Record<string, string> = {
  "serve.point_win_rate": "サーブ時の得点率",
  "serve.first_in_rate": "第1サーブの成功率",
  "serve.first_point_win_rate": "第1サーブが入った時の得点率",
  "serve.second_point_win_rate": "第2サーブ時の得点率",
  "serve.double_fault_count": "ダブルフォルト数",
  "serve.double_fault_rate": "ダブルフォルト率",
  "serve.ace_count": "サービスエース数",
  "serve.ace_rate": "サービスエース率",
  "game.service_win_rate": "サービスゲーム獲得率",
  "score.break_point_saved_rate": "ブレークポイントをしのいだ割合",
  "return.point_win_rate": "レシーブ時の得点率",
  "return.in_play_rate": "レシーブ返球率",
  "shot.count": "打球数",
  "shot.type_share": "打球の種類の割合",
  "shot.terminal_error_rate": "直後に失点した打球の割合",
  "shot.unreturned_point_count": "相手が返せなかった打球による得点",
  "point.terminal_cause_count": "原因別の失点数",
  "point.forced_error_count": "相手に追い込まれたミスによる失点",
  "point.unforced_error_count": "自分のミスによる失点",
  "conditional.point_win_rate": "打球条件別の得点率",
  "conditional.shot_error_rate": "打球条件別のミス率",
  "conditional.landing_out_rate": "着地点別のアウト率",
  "conditional.landing_geometry_out_rate": "着地点別のアウト率（座標判定）",
  "conditional.landing_point_win_rate": "着地点別の得点率",
};

const AXIS_LABELS: Record<string, string> = {
  contact_height: "打点の高さ",
  contact_position: "打点の位置",
  hitter_movement: "打つ前の動き",
  incoming_landing_depth: "相手の打球の深さ",
  incoming_speed: "相手の球速",
  landing_course: "着地コース",
  landing_depth: "着地の深さ",
  landing_lane: "着地の位置",
  landing_result: "アウトの種類",
  shot_role: "打球の役割",
  shot_subtype: "打ち方",
};

const BIN_LABELS: Record<string, string> = {
  ...ROLE_LABEL,
  ...CAUSE_LABEL,
  ...STROKE_LABEL,
  non_serve: "レシーブ・ラリー",
  short: "浅い",
  middle: "中央",
  deep: "深い",
  low: "低い",
  high: "高い",
  left: "左",
  center: "中央",
  right: "右",
  cross: "クロス",
  straight: "ストレート",
  slow: "遅い",
  fast: "速い",
};

export function metricLabel(id: string, label: string): string {
  return METRIC_LABELS[id] ?? label;
}

export function metricConditionLabel(cell: MetricCell): string | null {
  const filters = cell.evidence?.filters;
  if (!filters) return null;
  if (typeof filters.terminal_cause === "string") return CAUSE_LABEL[filters.terminal_cause as TerminalCause];
  if (typeof filters.shot_subtype === "string") {
    return STROKE_LABEL[filters.shot_subtype.replace(/^groundstroke_/, "") as StrokeType] ?? filters.shot_subtype;
  }
  const { bins, ...rest } = filters;
  const dimensions = bins !== null && typeof bins === "object" && !Array.isArray(bins) ? bins : {};
  const entries = Object.entries({ ...dimensions, ...rest }).flatMap(([axis, value]) => {
    if (typeof value !== "string") return [];
    const bin = value.replace(/^groundstroke_/, "");
    return [`${AXIS_LABELS[axis] ?? axis}：${BIN_LABELS[bin] ?? value}`];
  });
  return entries.length ? entries.join(" / ") : null;
}
