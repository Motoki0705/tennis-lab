import { CAUSE_LABEL, ROLE_LABEL, STROKE_LABEL } from "@/lib/format";
import type { MetricCell, StrokeType, TerminalCause } from "./types";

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
