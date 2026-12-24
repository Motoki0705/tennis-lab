/**
 * The playback time of the stage, kept outside React: the frame loop reads and
 * advances it, and only the parts of the page that show the time subscribe.
 */
export const RATES = [1, 0.5, 0.25] as const;
export type Rate = (typeof RATES)[number];

export class PlaybackClock {
  private seconds: number;
  private running = false;
  private speed: Rate;
  private readonly looping: boolean;
  /** Where the playback rests, once. */
  private rest: number | null = null;
  private readonly listeners = new Set<() => void>();

  constructor(readonly start: number, readonly end: number, { at = start, rate = 1, loop = false }: { at?: number; rate?: Rate; /** Starts over instead of stopping at the end. */ loop?: boolean } = {}) {
    if (!(end > start)) throw new Error(`A clock needs an end after its start, not ${start}..${end}.`);
    this.seconds = this.clamp(at);
    this.speed = rate;
    this.looping = loop;
  }

  private clamp(value: number) {
    return Math.min(this.end, Math.max(this.start, value));
  }

  get time() {
    return this.seconds;
  }
  get playing() {
    return this.running;
  }
  get rate() {
    return this.speed;
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private tell() {
    for (const listener of this.listeners) listener();
  }

  play() {
    this.rest = null;
    if (this.running) return;
    if (this.seconds >= this.end) this.seconds = this.start;
    this.running = true;
    this.tell();
  }

  /** Plays on up to a time and stops there. */
  playTo(time: number) {
    if (this.seconds >= time) return this.seek(time);
    this.play();
    this.rest = this.clamp(time);
  }

  pause() {
    if (!this.running) return;
    this.running = false;
    this.tell();
  }

  setRate(rate: Rate) {
    this.speed = rate;
    this.tell();
  }

  seek(time: number) {
    this.rest = null;
    this.seconds = this.clamp(time);
    this.tell();
  }

  /** Moves on by the time since the last frame; false when the clock stands still. */
  advance(delta: number): boolean {
    if (!this.running) return false;
    const next = this.seconds + delta * this.speed;
    if (this.rest !== null && next >= this.rest) {
      this.seconds = this.rest;
      this.rest = null;
      this.running = false;
    } else if (next >= this.end) {
      this.seconds = this.looping ? this.start : this.end;
      this.running = this.looping;
    } else this.seconds = this.clamp(next);
    this.tell();
    return true;
  }
}
