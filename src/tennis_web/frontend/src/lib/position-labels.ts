import type { PositionPhase, PositionZone } from "@/lib/contract/types";

export const POSITION_PHASE_LABEL: Record<PositionPhase, string> = {
  serve_contact: "サーブ打点",
  shot_contact: "打球打点",
  point_end: "ポイント終了",
};

export const POSITION_ZONE_LABEL: Record<PositionZone, string> = {
  net_to_service_line: "ネット〜サービスライン",
  service_line_to_baseline: "サービスライン〜ベースライン",
  behind_baseline: "ベースラインより後ろ",
};

const REASON_LABELS: Record<string, string> = {
  player_not_observed: "選手を観測できない",
  body_position_invalid: "身体の位置が無効",
  identity_map_unresolved: "選手の対応が不明",
  player_identity_unresolved: "選手を特定できない",
  position_player_unresolved: "この選手の位置を特定できない",
  duplicate_player_identity: "同じ選手に複数の位置がある",
  pair_assignment_unresolved: "選手のペアが不明",
  pair_side_unresolved: "ペアのA/B割当が不明",
  player_side_unresolved: "ペアのA/B割当が不明",
  conflicting_pair_sides: "ペアのA/B割当が一致しない",
  court_end_unresolved: "ペアのコート側が不明",
  conflicting_team_ends: "ペアのコート側が一致しない",
  point_unresolved: "ポイントが未確定",
  sequence_point_ambiguous: "ポイントを特定できない",
  serve_contact_unresolved: "サーブの打点が不明",
  point_end_unresolved: "ポイントの終了時刻が不明",
  event_frame_unresolved: "対象時刻が不明",
  four_player_slots_unavailable: "4人分の追跡データがない",
  confirmed_winner_unavailable: "ポイントの勝敗が未確定",
  event_timing_uncertainty_missing: "時刻の誤差が不明",
  timing_window_outside_clip: "対象時刻の範囲が映像の外",
  timing_window_crosses_identity_or_pair: "対象時刻の範囲で選手かペアを特定できない",
  timing_window_position_missing: "対象時刻の範囲に位置の欠測がある",
  timing_window_crosses_zone: "対象時刻の範囲でエリアが変わる",
};

export function positionReasonLabel(reason: string): string {
  return Object.hasOwn(REASON_LABELS, reason) ? REASON_LABELS[reason] : `その他の理由（${reason}）`;
}
