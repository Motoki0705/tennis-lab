/**
 * Reader for the rally asset written by scripts/export_scene_asset.py.
 *
 * The descriptor (rally.json) records the binary layout; positions are int16
 * millimetres in court coordinates (origin at the net centre, +x across the
 * court, +y along it, +z up). Every mismatch is an error: the page never draws
 * a partially understood asset.
 */
export const SCENE_SCHEMA = "tennis_web_site_scene_v1";

export type BallEventKind = "shot" | "bounce" | "net" | "unknown";

export interface SceneEvent {
  /** Asset frame, may be fractional when the source frame fell between samples. */
  frame: number;
  kind: BallEventKind;
  position_m: [number, number, number];
}

interface LayoutEntry {
  name: string;
  dtype: string;
  unit: string;
  shape: number[];
  byte_offset: number;
}

export interface SceneDescriptor {
  schema: string;
  fps: number;
  frame_count: number;
  player_count: number;
  points_per_body: number;
  layout: LayoutEntry[];
  events: SceneEvent[];
  payload: { file: string; bytes: number; sha256: string };
}

export interface RallyScene {
  fps: number;
  frameCount: number;
  playerCount: number;
  pointsPerBody: number;
  /** Metres, frame-major: [frame][player][point][xyz]. */
  bodies: Float32Array;
  /** Metres: [frame][xyz]. */
  ball: Float32Array;
  events: SceneEvent[];
}

const EVENT_KINDS: readonly BallEventKind[] = ["shot", "bounce", "net", "unknown"];

function entry(descriptor: SceneDescriptor, name: string, shape: number[]): LayoutEntry {
  const found = descriptor.layout.filter((item) => item.name === name);
  if (found.length !== 1) throw new Error(`Scene layout must have one ${name} entry, found ${found.length}.`);
  const item = found[0];
  if (item.dtype !== "int16" || item.unit !== "mm") {
    throw new Error(`${name} must be int16 millimetres, got ${item.dtype} ${item.unit}.`);
  }
  if (item.shape.length !== shape.length || item.shape.some((size, i) => size !== shape[i])) {
    throw new Error(`${name} shape ${JSON.stringify(item.shape)} != ${JSON.stringify(shape)}.`);
  }
  if (item.byte_offset % 2 !== 0) throw new Error(`${name} byte_offset must be 2-byte aligned.`);
  return item;
}

function readMillimetres(buffer: ArrayBuffer, item: LayoutEntry): Float32Array {
  const count = item.shape.reduce((a, b) => a * b, 1);
  if (item.byte_offset + count * 2 > buffer.byteLength) {
    throw new Error(`${item.name} runs past the end of the payload.`);
  }
  const view = new DataView(buffer, item.byte_offset, count * 2);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = view.getInt16(i * 2, true) / 1000;
  return out;
}

export function decodeRallyScene(descriptor: SceneDescriptor, buffer: ArrayBuffer): RallyScene {
  if (descriptor.schema !== SCENE_SCHEMA) {
    throw new Error(`Scene schema ${JSON.stringify(descriptor.schema)} != ${SCENE_SCHEMA}.`);
  }
  const { frame_count: frames, player_count: players, points_per_body: points } = descriptor;
  if (![frames, players, points].every((n) => Number.isInteger(n) && n > 0)) {
    throw new Error("Scene counts must be positive integers.");
  }
  if (!(descriptor.fps > 0)) throw new Error(`Scene fps must be positive, got ${descriptor.fps}.`);
  if (buffer.byteLength !== descriptor.payload.bytes) {
    throw new Error(`Scene payload is ${buffer.byteLength} bytes, descriptor says ${descriptor.payload.bytes}.`);
  }
  const body = entry(descriptor, "body_positions", [frames, players, points, 3]);
  const ball = entry(descriptor, "ball_positions", [frames, 3]);
  if (body.byte_offset + frames * players * points * 6 > ball.byte_offset) {
    throw new Error("body_positions overlaps ball_positions.");
  }
  if (ball.byte_offset + frames * 6 !== buffer.byteLength) {
    throw new Error("ball_positions must end the payload.");
  }
  for (const event of descriptor.events) {
    if (!EVENT_KINDS.includes(event.kind)) throw new Error(`Unknown ball event kind ${JSON.stringify(event.kind)}.`);
    if (!(event.frame >= 0 && event.frame <= frames - 1)) {
      throw new Error(`Ball event frame ${event.frame} is outside [0, ${frames - 1}].`);
    }
  }
  return {
    fps: descriptor.fps,
    frameCount: frames,
    playerCount: players,
    pointsPerBody: points,
    bodies: readMillimetres(buffer, body),
    ball: readMillimetres(buffer, ball),
    events: descriptor.events,
  };
}

/** Fetch rally.json and its payload from the site's public/scene/ directory. */
export async function loadRallyScene(base = "/scene/rally.json", signal?: AbortSignal): Promise<RallyScene> {
  const descriptorResponse = await fetch(base, { signal });
  if (!descriptorResponse.ok) throw new Error(`GET ${base} failed with ${descriptorResponse.status}.`);
  const descriptor = (await descriptorResponse.json()) as SceneDescriptor;
  const payloadUrl = new URL(descriptor.payload.file, new URL(base, window.location.href)).href;
  const payloadResponse = await fetch(payloadUrl, { signal });
  if (!payloadResponse.ok) throw new Error(`GET ${payloadUrl} failed with ${payloadResponse.status}.`);
  return decodeRallyScene(descriptor, await payloadResponse.arrayBuffer());
}
