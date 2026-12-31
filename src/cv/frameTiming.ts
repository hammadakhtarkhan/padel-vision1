/** A repeat changes this little compared with normal frames... */
const CLEAR_REPEAT = 0.2;
/** ...or this little when it arrives exactly in rhythm. */
const EXPECTED_REPEAT = 0.5;
const GRID_STEP_PX = 5;

const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1];
const remember = (list: number[], value: number, limit: number) => {
  list.push(value);
  if (list.length > limit) list.shift();
};

/**
 * Finds repeated frames and restores the timing of the original recording.
 *
 * Footage filmed at 25 fps is often converted to 30 by repeating every sixth frame. The ball
 * then seems to stop five times a second, which looks exactly like a series of hits.
 */
export class FrameTiming {
  private previous: Uint8Array | null = null;
  private changes: number[] = [];
  private steps: number[] = [];
  private candidates: number[] = [];
  private shownAt = 0;
  private anchor: number | null = null;
  private period: number | null = null;
  private lastTime = -Infinity;

  public reset(): void {
    this.previous = null;
    this.changes = [];
    this.steps = [];
    this.candidates = [];
    this.anchor = null;
    this.period = null;
    this.lastTime = -Infinity;
  }

  private step(): number {
    return this.steps.length > 0 ? median(this.steps) : 1 / 30;
  }

  /** Time of this frame in the original recording, and whether it repeats the previous one. */
  public update(t: number, frame: ImageData): { time: number; repeated: boolean } {
    const { data, width, height } = frame;
    const cols = Math.floor(width / GRID_STEP_PX);
    const rows = Math.floor(height / GRID_STEP_PX);
    const sample = new Uint8Array(cols * rows);
    let difference = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        sample[i] = data[(r * GRID_STEP_PX * width + c * GRID_STEP_PX) * 4 + 1];
        if (this.previous) difference += Math.abs(sample[i] - this.previous[i]);
      }
    }
    const change = this.previous ? difference / sample.length : null;
    const previousShownAt = this.shownAt;
    this.previous = sample;
    this.shownAt = t;

    let repeated = false;
    if (change !== null) {
      if (t > previousShownAt) remember(this.steps, t - previousShownAt, 30);
      const usual = this.changes.length >= 8 ? median(this.changes) : 0;
      const sinceAnchor = this.anchor !== null ? Math.round((previousShownAt - this.anchor) / this.step()) : 0;
      const inRhythm = this.period !== null && sinceAnchor > 0 && sinceAnchor % this.period === 0;
      repeated = change < (inRhythm ? EXPECTED_REPEAT : CLEAR_REPEAT) * usual;
      if (!repeated) remember(this.changes, change, 30);
    }
    const step = this.step();

    if (repeated) {
      if (this.anchor !== null) {
        remember(this.candidates, Math.round((previousShownAt - this.anchor) / step), 4);
        const common = this.candidates.find((c) => this.candidates.filter((o) => o === c).length >= 3);
        if (common !== undefined && common >= 3 && common <= 12) this.period = common;
      }
      this.anchor = previousShownAt;
      return { time: this.lastTime, repeated };
    }

    let time = t;
    if (this.anchor !== null && this.period !== null) {
      const cycle = this.period * step;
      const since = (t - this.anchor) % cycle || cycle;
      time = t - since + (Math.max(0, since - step) * this.period) / (this.period - 1);
    }
    this.lastTime = Math.max(time, this.lastTime + 1e-3);
    return { time: this.lastTime, repeated };
  }
}
