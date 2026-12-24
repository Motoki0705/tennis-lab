/**
 * Synthetic shot pose pages and skeleton windows for the demo matches.
 *
 * Rows follow the API contract (`lib/contract/shot-pose.ts`): labels use the
 * analytics outcome rule on the demo points, and the coverage and group
 * summaries are computed with the contract's analytics rules. The skeleton is
 * an illustrative swing whose trunk lean and knee flexion at the contact equal
 * the row's values; it is not a measured pose.
 */
import {
  CONTACT_FORM_VERSION,
  SHOT_POSE_COORDINATES,
  SHOT_POSE_VERSION,
  shotPoseCoverage,
  shotPoseGroups,
  type ShotPoseDefinition,
  type ShotPoseDetail,
  type ShotPoseFeatureValue,
  type ShotPoseMissKind,
  type ShotPosePage,
  type ShotPoseRow,
  type ShotPoseSequence,
} from "@/lib/contract/shot-pose";
import type { EstimationMode, MatchDetail, Point, Shot, StrokeType } from "@/lib/contract/types";

import { demoMatches } from "./generate";
import { createRng, type Rng } from "./random";

const FPS = 30;
const SYNTHETIC_DIGEST = "0".repeat(64);
const DEFINITION: ShotPoseDefinition = {
  featureWindowSec: [-0.05, 0.05],
  skeletonWindowSec: [-0.4, 0.2],
  timingGatesDeg: { trunkLeanDeg: 8, kneeFlexionDeg: 12 },
  minDistributionShots: 5,
  minDistributionPoints: 5,
};
const WINDOW_FRAMES = [Math.ceil(DEFINITION.skeletonWindowSec[0] * FPS), Math.floor(DEFINITION.skeletonWindowSec[1] * FPS)] as const;
const RALLY_ERRORS: readonly ShotPoseMissKind[] = ["net_error", "out_long", "out_wide", "out_both"];
const SERVES: readonly StrokeType[] = ["serve_overhead", "serve_underhand"];

interface DemoShotPoses {
  page: Omit<ShotPosePage, "offset" | "limit" | "rows"> & { rows: ShotPoseRow[] };
  shots: Map<string, { row: ShotPoseRow; shot: Shot }>;
}

function hashText(text: string): number {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
  return hash >>> 0;
}

function gauss(rng: Rng): number {
  return rng.next() + rng.next() + rng.next() + rng.next() - 2;
}

type Label = ShotPoseRow["outcome"];

function label(point: Point, shot: Shot, index: number, rng: Rng): Label {
  const held = (reason: string, routes: string[] = []): Label => ({
    group: "held", basis: null, missKind: null, heldReason: reason, routes, sources: [], outcomeGtLabelIds: [],
  });
  if (rng.chance(0.04)) return held("contact_not_certain");
  const last = index === point.shots.length - 1;
  const reviewed = { sources: ["human_reviewed"], outcomeGtLabelIds: [`demo-${point.id}`] };
  if (shot.stroke !== null && SERVES.includes(shot.stroke)) {
    if (!last) return { group: "success", basis: "reviewed_serve_in", missKind: null, heldReason: null, routes: ["outcome_gt_serve_by_return"], ...reviewed };
    if (point.terminalCause === "double_fault") {
      return { group: "miss", basis: "reviewed_serve_fault", missKind: "serve_fault", heldReason: null, routes: ["outcome_gt_serve_net_fault"], ...reviewed };
    }
    return held("outcome_unconfirmed");
  }
  if (!last) {
    return { group: "success", basis: "continued_play", missKind: null, heldReason: null, routes: ["continued_play"], sources: ["derived_annotation_score"], outcomeGtLabelIds: [] };
  }
  const hitterWon = point.winner !== null && point.winner.side === shot.hitter.side;
  const cause = point.terminalCause;
  if (!hitterWon && (RALLY_ERRORS as readonly string[]).includes(cause)) {
    return { group: "miss", basis: "reviewed_terminal_error", missKind: cause as ShotPoseMissKind, heldReason: null, routes: ["outcome_gt_terminal_cause"], ...reviewed };
  }
  if (hitterWon && (cause === "winner" || cause === "unreturned")) {
    return { group: "success", basis: "reviewed_unreturned", missKind: null, heldReason: null, routes: ["outcome_gt_terminal_cause"], ...reviewed };
  }
  return held("outcome_unconfirmed", ["outcome_gt_terminal_cause"]);
}

/** Per player and stroke, misses lean further and bend the knees less, so the comparison has something to show. */
function feature(rng: Rng, base: number, missShift: number, miss: boolean, gate: number, holds: readonly (readonly [string, number])[]): ShotPoseFeatureValue {
  const reason = rng.weighted<string | null>([[null, 1 - holds.reduce((sum, [, p]) => sum + p, 0)], ...holds]);
  const spread = Number(rng.range(0, gate * (reason === "timing_sensitivity_exceeded" ? 2 : 0.8)).toFixed(3));
  const timingSpreadDeg = reason === "timing_sensitivity_exceeded" ? Math.max(spread, gate + 0.5) : reason === null ? spread : null;
  const windowCoverage = reason === "window_input_missing" ? 0.6 : reason === "contact_input_missing" ? null : rng.chance(0.85) ? 1 : 0.8;
  if (reason !== null) return { valueDeg: null, missingReason: reason, windowCoverage, timingSpreadDeg };
  const value = Math.min(170, Math.max(1, base + (miss ? missShift : 0) + gauss(rng) * 6));
  return { valueDeg: Number(value.toFixed(3)), missingReason: null, windowCoverage, timingSpreadDeg };
}

type Vec = [number, number, number];

const round = <T extends number[]>(values: T): T => values.map((value) => Number(value.toFixed(4))) as T;

/** Where the ball was met: a habit per player and stroke, with misses met later and lower. */
function contactForm(
  shot: Shot, forward: 1 | -1, miss: boolean, poseMissingReason: string | null,
): Pick<ShotPoseRow, "contactForm" | "contactFormMissingReason"> {
  if (poseMissingReason !== null) return { contactForm: null, contactFormMissingReason: poseMissingReason };
  const { contact } = shot;
  if (contact === null || contact.heightM === null) {
    return { contactForm: null, contactFormMissingReason: shot.contactMissingReason ?? "trajectory_coverage_gap" };
  }
  const rng = createRng(hashText(`${shot.id}:contact-form`));
  if (rng.chance(0.07)) return { contactForm: null, contactFormMissingReason: "trajectory_residual_too_large" };
  const habit = createRng(hashText(`${shot.hitter.playerId}:${shot.stroke}:contact-form`));
  const serve = shot.stroke !== null && SERVES.includes(shot.stroke);
  const front = habit.range(0.3, 0.55) - (miss ? 0.2 : 0) + gauss(rng) * 0.1;
  const side = Math.max(0.1, serve ? habit.range(0.2, 0.4) : habit.range(0.8, 1) + gauss(rng) * 0.08);
  const [ball, hip] = [
    round<Vec>([contact.x, contact.y, contact.heightM]),
    round<Vec>([contact.x - forward * side, contact.y - forward * front, habit.range(0.86, 0.94)]),
  ];
  const velocity = round<[number, number]>([gauss(rng) * 0.8, forward * (habit.range(-0.1, 0.8) + gauss(rng) * 0.7)]);
  const [heightM, frontM, sideM, offsetSec, speedMps, forwardSpeedMps] = round([
    ball[2], (ball[1] - hip[1]) * forward, Math.abs(ball[0] - hip[0]), rng.range(-0.5, 0.5) / FPS,
    Math.hypot(...velocity), velocity[1] * forward,
  ]);
  const speed = serve
    ? { velocity: null, speedMps: null, forwardSpeedMps: null, speedMissingReason: "hip_speed_unreliable_for_serves" }
    : { velocity, speedMps, forwardSpeedMps, speedMissingReason: null };
  return { contactForm: { offsetSec, ball, hip, heightM, frontM, sideM, ...speed }, contactFormMissingReason: null };
}

function row(match: MatchDetail, point: Point, shot: Shot, index: number, rng: Rng): ShotPoseRow {
  const frame = Math.round(shot.timeSec * FPS);
  const outcome = label(point, shot, index, rng);
  const playerId = shot.hitter.playerId;
  const slot = playerId === null ? -1 : match.players.findIndex(({ id }) => id === playerId);
  const poseMissingReason = slot < 0 ? "hitter_unresolved" : rng.chance(0.02) ? "scene_identity_unknown" : null;
  const miss = outcome.group === "miss";
  const style = createRng(hashText(`${playerId}:${shot.stroke}`));
  const missing = (reason: string): ShotPoseFeatureValue => ({ valueDeg: null, missingReason: reason, windowCoverage: null, timingSpreadDeg: null });
  const trunkLean = poseMissingReason !== null ? missing(poseMissingReason)
    : feature(rng, style.range(12, 26), 7, miss, 8, [["timing_sensitivity_exceeded", 0.05], ["weak_views", 0.02]]);
  const kneeFlexion = poseMissingReason !== null ? missing(poseMissingReason)
    : feature(rng, style.range(28, 50), -9, miss, 12, [["timing_sensitivity_exceeded", 0.09], ["contact_input_missing", 0.03], ["window_input_missing", 0.02]]);
  return {
    shotId: shot.id,
    pointId: point.id,
    clipId: shot.clipId,
    frame,
    timeSec: frame / FPS,
    frameUncertainty: rng.pick([1, 1, 2, 3, 3, 4]),
    stroke: shot.stroke,
    playerId,
    displayName: shot.hitter.displayName,
    side: shot.hitter.side,
    hitterSlot: slot < 0 ? null : slot,
    poseMissingReason,
    outcome,
    trunkLean,
    kneeFlexion,
    ...contactForm(shot, shot.hitter.side === "B" ? -1 : 1, miss, poseMissingReason),
    sequenceMissingReason: poseMissingReason,
    input: {
      manifestSha256: SYNTHETIC_DIGEST, sceneSchemaVersion: 5, sceneSha256: SYNTHETIC_DIGEST,
      sceneIndexSha256: SYNTHETIC_DIGEST, sceneMetadataSha256: SYNTHETIC_DIGEST, poseVersion: SHOT_POSE_VERSION,
    },
    inputSha256: SYNTHETIC_DIGEST,
    evidence: {
      sourceEventId: shot.id, eventStatus: outcome.heldReason === "contact_not_certain" ? "probable" : "certain",
      hitterEstimateId: null, hitterMissingReason: slot < 0 ? "hitter_unresolved" : null,
      scenePlayerId: poseMissingReason === null ? playerId : null,
    },
  };
}

const built = new Map<string, DemoShotPoses | null>();

function demoShotPoses(matchId: string, mode: EstimationMode): DemoShotPoses | null {
  const key = `${matchId}:${mode}`;
  if (built.has(key)) return built.get(key) ?? null;
  const match = demoMatches(mode).find(({ id }) => id === matchId);
  let result: DemoShotPoses | null = null;
  if (match) {
    const rng = createRng(hashText(`${match.id}:shot-pose`));
    const shots = new Map<string, { row: ShotPoseRow; shot: Shot }>();
    for (const point of match.points) {
      point.shots.forEach((shot, index) => shots.set(shot.id, { row: row(match, point, shot, index, rng), shot }));
    }
    const rows = [...shots.values()].map(({ row }) => row);
    result = {
      page: {
        source: { estimationMode: match.source.estimationMode, fallbackReason: match.source.fallbackReason },
        generation: match.source.generation ?? "",
        poseVersion: SHOT_POSE_VERSION,
        contactFormVersion: CONTACT_FORM_VERSION,
        unavailableReason: rows.length === 0 ? "shot_pose_requires_extraction" : null,
        definition: DEFINITION,
        rows,
        total: rows.length,
        coverage: shotPoseCoverage(rows),
        groups: shotPoseGroups(rows, DEFINITION),
      },
      shots,
    };
  }
  built.set(key, result);
  return result;
}

/** The demo match's `/shot-poses` page, or null for an unknown match. */
export function demoShotPosePage(matchId: string, offset: number, limit: number, mode: EstimationMode = "best_estimate"): ShotPosePage | null {
  const data = demoShotPoses(matchId, mode);
  return data ? { ...data.page, offset, limit, rows: data.page.rows.slice(offset, offset + limit) } : null;
}

const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: Vec, k: number): Vec => [a[0] * k, a[1] * k, a[2] * k];
const radians = (deg: number) => (deg * Math.PI) / 180;

/** COCO17 joints of a player at `base` facing `forward` (+y or -y) with the given posture and racket-arm swing. */
function body(base: Vec, forward: 1 | -1, trunkDeg: number, kneeDeg: number, swingDeg: number): Vec[] {
  const f: Vec = [0, forward, 0];
  const right: Vec = [forward, 0, 0];
  const up: Vec = [0, 0, 1];
  const half = radians(kneeDeg) / 2;
  const hip = add(base, [0, 0, 0.08 + 0.87 * Math.cos(half)]);
  const lean = radians(trunkDeg);
  const shoulder = add(hip, add(scale(f, 0.5 * Math.sin(lean)), scale(up, 0.5 * Math.cos(lean))));
  const joints: Vec[] = Array.from({ length: 17 }, () => [0, 0, 0]);
  for (const [sign, hipIndex, kneeIndex, ankleIndex, shoulderIndex] of [[-1, 11, 13, 15, 5], [1, 12, 14, 16, 6]] as const) {
    const side = scale(right, 0.12 * sign);
    const hipJoint = add(hip, side);
    const knee = add(hipJoint, add(scale(f, 0.45 * Math.sin(half)), scale(up, -0.45 * Math.cos(half))));
    joints[hipIndex] = hipJoint;
    joints[kneeIndex] = knee;
    joints[ankleIndex] = add(knee, add(scale(f, -0.42 * Math.sin(half)), scale(up, -0.42 * Math.cos(half))));
    joints[shoulderIndex] = add(shoulder, scale(right, 0.18 * sign));
  }
  const swing = radians(swingDeg);
  const reach: Vec = add(add(scale(right, Math.cos(swing)), scale(f, Math.sin(swing))), [0, 0, -0.25]);
  joints[8] = add(joints[6], scale(reach, 0.28));
  joints[10] = add(joints[8], scale(reach, 0.27));
  joints[7] = add(joints[5], [0, 0.1 * forward, -0.26]);
  joints[9] = add(joints[7], [0.05 * forward, 0.12 * forward, -0.1]);
  const head = add(shoulder, scale(up, 0.22));
  joints[0] = add(head, scale(f, 0.09));
  joints[1] = add(add(head, scale(f, 0.07)), scale(right, -0.03));
  joints[2] = add(add(head, scale(f, 0.07)), scale(right, 0.03));
  joints[3] = add(head, scale(right, -0.08));
  joints[4] = add(head, scale(right, 0.08));
  return joints.map((joint) => round(joint));
}

function sequence(row: ShotPoseRow, shot: Shot): ShotPoseSequence {
  const forward = row.side === "B" ? -1 : 1;
  const form = row.contactForm;
  const base: Vec = form ? [form.hip[0], form.hip[1], 0] : shot.contact ? [shot.contact.x, shot.contact.y, 0] : [0, forward * -11.5, 0];
  const met: Vec = form ? form.ball : add(base, [0.6 * forward, 0, shot.contact?.heightM ?? 1.0]);
  const trunk = row.trunkLean.valueDeg ?? 20;
  const knee = row.kneeFlexion.valueDeg ?? 35;
  const rng = createRng(hashText(`${row.shotId}:skeleton`));
  const frames: ShotPoseSequence["frames"] = [];
  const ball: ShotPoseSequence["ball"] = [];
  // Like a SceneResult window, the frames stop at the start of the clip.
  const first = Math.max(WINDOW_FRAMES[0], -row.frame);
  for (let offset = first; offset <= WINDOW_FRAMES[1]; offset++) {
    const t = offset / FPS;
    // The racket arm swings from behind (-110°) through the contact (0°) to the follow-through.
    const swing = Math.max(-110, Math.min(80, t * 360));
    const joints = body(base, forward, trunk - 6 * t, knee + 15 * t, swing);
    frames.push({ t, joints: joints.map((joint, index) => (index === 9 && rng.chance(0.08) ? null : joint)) });
    const towardNet: Vec = [0, forward * (t >= 0 ? 18 : -16) * t, 0];
    const flight = t >= 0 ? 4 * t - 4.9 * t * t : -3 * t - 4.9 * t * t;
    ball.push(round(add(add(met, [0, 0, flight]), towardNet)));
  }
  const width = row.frameUncertainty;
  return {
    coordinateSystem: SHOT_POSE_COORDINATES,
    skeleton: "coco17",
    fps: FPS,
    contactFrame: row.frame,
    startFrame: row.frame + first,
    contactWindow: width === null ? null : { start: -width / FPS, end: width / FPS },
    frames,
    ball,
    courtEndSource: "pair_assignment",
  };
}

/** The demo `/shot-poses/{shot_id}` response, or null for an unknown match or shot. */
export function demoShotPoseDetail(matchId: string, shotId: string, mode: EstimationMode = "best_estimate"): ShotPoseDetail | null {
  const data = demoShotPoses(matchId, mode);
  const entry = data?.shots.get(shotId);
  if (!data || !entry) return null;
  return {
    source: data.page.source,
    generation: data.page.generation,
    poseVersion: SHOT_POSE_VERSION,
    shot: entry.row,
    sequence: entry.row.sequenceMissingReason === null ? sequence(entry.row, entry.shot) : null,
  };
}
