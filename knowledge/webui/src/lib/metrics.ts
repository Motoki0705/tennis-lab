import type { JsonValue } from "./types";

type Metrics = Record<string, JsonValue> | undefined;

/**
 * The first `limit` measurements in recorded order. Authors list the
 * headline measurement first, so the list and detail views keep that order
 * instead of ranking keys.
 */
export function headlineMetrics(metrics: Metrics, limit: number): [string, JsonValue][] {
  return Object.entries(metrics ?? {}).slice(0, limit);
}

/**
 * Graph-node headlines: the usual two pose/segmentation/loss measurements in
 * a fixed priority, plus the canonical-pose measurements when recorded.
 */
export function graphMetrics(metrics: Metrics): [string, JsonValue][] {
  if (!metrics) return [];
  const has = (key: string) => Object.hasOwn(metrics, key);
  const angularErrorKey = has("angular_error_deg") ? "angular_error_deg" : "ang_error_deg";
  const out: [string, JsonValue][] = [];
  for (const key of [angularErrorKey, "position_error_m", "best_val_miou", "loss", "total_loss"]) {
    if (has(key)) out.push([key, metrics[key]]);
    if (out.length === 2) break;
  }
  const canonicalMpjpeKey = has("canonical_mpjpe_m")
    ? "canonical_mpjpe_m"
    : has("canonical_mpjpe")
      ? "canonical_mpjpe"
      : null;
  if (canonicalMpjpeKey) out.push(["canonical_mpjpe_m", metrics[canonicalMpjpeKey]]);
  if (has("canonical_pck_0.1m")) out.push(["canonical_pck_0.1m", metrics["canonical_pck_0.1m"]]);
  return out;
}
