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
