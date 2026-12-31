import { projectPoint, type ProjectionMatrix, type Vec3 } from './camera';
import {
  PADEL_COURT_LENGTH_M,
  PADEL_COURT_WIDTH_M,
  PADEL_GLASS_END_HEIGHT_M,
  PADEL_GLASS_SIDE_WALL_LEN_M,
  type Point2D,
} from './homography';

/**
 * Reconstructs the 3D flight of the ball from a single calibrated camera.
 *
 * One image only gives a viewing ray, but a ball in flight accelerates at exactly g, and
 * that known acceleration reveals its depth and height over a few frames. Each stretch of
 * free flight is a linear least-squares fit; when the ball leaves the fitted path, every
 * possible cause (floor, glass, racket) is fitted and the one that explains the pixels best wins.
 */

const G = 9.81;
/** Linearized air drag of a padel ball at typical rally speeds (1/s). */
export const DRAG_PER_SEC = 0.2;
export const BALL_RADIUS_M = 0.033;
/** Detection noise in pixels: starting value and the range it may adapt to. */
const INITIAL_NOISE_PX = 1.5;
const NOISE_RANGE_PX: [number, number] = [1.5, 5];
/** Flight observed after an impact before its cause is decided. */
const DECISION_WINDOW_SEC = 0.1;
/** Pixel deviation from the fitted path that counts as leaving it. */
const MIN_GATE_PX = 4;
/** Jump between frames that can only be a second hit or a different ball. */
const JUMP_PX = 45;
const MAX_GAP_SEC = 0.35;
const MAX_SAMPLES = 60;
/** Flight needed after first sight of the ball before an impact is believed. */
const MIN_FIRST_FLIGHT_SEC = 0.25;

export type ImpactKind = 'ground' | 'back-glass' | 'side-glass' | 'racket';

export interface Impact {
  kind: ImpactKind;
  timeSec: number;
  position: Vec3;
  velocityIn: Vec3 | null;
  velocityOut: Vec3;
}

export interface FlightState {
  position: Vec3;
  velocity: Vec3;
  speedMps: number;
  /** One-sigma uncertainty of the speed estimate. */
  speedSigmaMps: number;
  /** When the current stretch of free flight began. */
  flyingSinceSec: number;
}

interface Sample {
  t: number;
  u: number;
  v: number;
}

interface Gaussian {
  mean: number[]; // [x, y, z, vx, vy, vz]
  cov: number[][];
}

/** Knowledge that a position coordinate has a certain value at the moment of impact. */
interface Constraint {
  axis: 0 | 1 | 2;
  value: number;
  sigma: number;
}

interface Fit extends Gaussian {
  cost: number;
}

type HypothesisKind =
  | 'none'
  | 'ground'
  | 'back-glass'
  | 'side-glass'
  | 'ground+back-glass'
  | 'ground+side-glass'
  | 'back-glass+side-glass'
  | 'racket'
  | 'new-ball';

interface Hypothesis {
  kind: HypothesisKind;
  cost: number;
  before: Gaussian | null;
  prior: Gaussian;
}

interface Explanation extends Hypothesis {
  t: number;
  after: Fit;
}

const diag = (values: number[]): number[][] =>
  values.map((v, i) => values.map((_, j) => (i === j ? v : 0)));

/** Where each pair stands, and which way they hit: always toward the other half. */
const HALVES = [
  { y: PADEL_COURT_LENGTH_M / 4 - 0.5, towardNet: 1 },
  { y: (PADEL_COURT_LENGTH_M * 3) / 4 + 0.5, towardNet: -1 },
];
const LAUNCH_VARIANCE = [25, 49, 16];

const NEW_BALL: Gaussian = {
  mean: [PADEL_COURT_WIDTH_M / 2, PADEL_COURT_LENGTH_M / 2, 1.2, 0, 0, 1.5],
  cov: diag([16, 64, 0.6, 36, 225, 20]),
};

/** Inverse and log-determinant of a symmetric positive definite matrix. */
function invertSpd(A: number[][]): { inv: number[][]; logDet: number } | null {
  const n = A.length;
  const L = A.map((r) => r.map(() => 0));
  let logDet = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (!(s > 0)) return null;
        L[i][i] = Math.sqrt(s);
        logDet += Math.log(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  const inv = A.map((r) => r.map(() => 0));
  for (let c = 0; c < n; c++) {
    const y = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = i === c ? 1 : 0;
      for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
      y[i] = s / L[i][i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = y[i];
      for (let k = i + 1; k < n; k++) s -= L[k][i] * inv[k][c];
      inv[i][c] = s / L[i][i];
    }
  }
  return { inv, logDet };
}

const travel = (dt: number) => (1 - Math.exp(-DRAG_PER_SEC * dt)) / DRAG_PER_SEC;
const drop = (dt: number) => (G * (dt - travel(dt))) / DRAG_PER_SEC;

/** Ballistic position after dt seconds of free flight. */
function positionAt(m: number[], dt: number): Vec3 {
  const p = travel(dt);
  return { x: m[0] + p * m[3], y: m[1] + p * m[4], z: m[2] + p * m[5] - drop(dt) };
}

/** Advances (or, with a negative dt, rewinds) a position and velocity in free flight. */
export function flyFor(position: Vec3, velocity: Vec3, dt: number): { position: Vec3; velocity: Vec3 } {
  const from = [position.x, position.y, position.z, velocity.x, velocity.y, velocity.z];
  const d = Math.exp(-DRAG_PER_SEC * dt);
  return {
    position: positionAt(from, dt),
    velocity: { x: velocity.x * d, y: velocity.y * d, z: velocity.z * d - G * travel(dt) },
  };
}

/** Moves a flight estimate forward by dt seconds of free flight. */
function propagate(s: Gaussian, dt: number): Gaussian {
  const p = travel(dt);
  const d = Math.exp(-DRAG_PER_SEC * dt);
  const pos = positionAt(s.mean, dt);
  const mean = [pos.x, pos.y, pos.z, s.mean[3] * d, s.mean[4] * d, s.mean[5] * d - G * p];
  const F = diag([1, 1, 1, d, d, d]);
  for (let i = 0; i < 3; i++) F[i][i + 3] = p;
  const FC = F.map((r) => r.map((_, j) => r.reduce((acc, f, k) => acc + f * s.cov[k][j], 0)));
  const cov = F.map((_, i) => F.map((_r, j) => FC[i].reduce((acc, v, k) => acc + v * F[j][k], 0)));
  return { mean, cov };
}

/** Bayesian least-squares fit of one free-flight segment; lower cost means a better explanation. */
function fitFlight(
  P: ProjectionMatrix,
  noisePx: number,
  prior: Gaussian,
  t0: number,
  samples: Sample[],
  /** Flight to linearize the projection around; defaults to iterating from the prior. */
  around?: number[]
): Fit | null {
  const priorInfo = invertSpd(prior.cov);
  if (!priorInfo) return null;
  let mean = around ?? prior.mean;
  let result: Fit | null = null;

  // The projection is linear in the unknowns apart from the depth weight, so iterate on that
  for (let pass = 0; pass < (around ? 1 : 3); pass++) {
    const A = priorInfo.inv.map((r) => [...r]);
    const b = A.map((r) => r.reduce((acc, v, j) => acc + v * prior.mean[j], 0));
    const rows: Array<{ row: number[]; rhs: number }> = [];

    for (const s of samples) {
      const p = travel(s.t - t0);
      const fall = drop(s.t - t0);
      const at = positionAt(mean, s.t - t0);
      const depth = P[8] * at.x + P[9] * at.y + P[10] * at.z + P[11];
      const w = 1 / (noisePx * Math.max(0.05, Math.abs(depth)));
      for (const [k, px] of [[0, s.u], [4, s.v]] as const) {
        const a0 = (P[k] - px * P[8]) * w;
        const a1 = (P[k + 1] - px * P[9]) * w;
        const a2 = (P[k + 2] - px * P[10]) * w;
        rows.push({
          row: [a0, a1, a2, a0 * p, a1 * p, a2 * p],
          rhs: -(P[k + 3] - px * P[11]) * w + a2 * fall,
        });
      }
    }

    for (const { row, rhs } of rows) {
      for (let i = 0; i < 6; i++) {
        b[i] += row[i] * rhs;
        for (let j = 0; j < 6; j++) A[i][j] += row[i] * row[j];
      }
    }
    const post = invertSpd(A);
    if (!post) return null;
    mean = post.inv.map((r) => r.reduce((acc, v, j) => acc + v * b[j], 0));

    let cost = post.logDet + priorInfo.logDet; // log det of information + of prior covariance
    for (const { row, rhs } of rows) {
      const e = row.reduce((acc, v, j) => acc + v * mean[j], 0) - rhs;
      cost += e * e;
    }
    const d = mean.map((v, i) => v - prior.mean[i]);
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) cost += d[i] * priorInfo.inv[i][j] * d[j];
    result = { mean, cov: post.inv, cost };
  }
  return result;
}

/** Conditions an estimate on a known coordinate, adding how surprising that coordinate is. */
function constrain(s: Fit, c: Constraint): Fit {
  const S = s.cov[c.axis][c.axis] + c.sigma ** 2;
  const e = c.value - s.mean[c.axis];
  const gain = s.cov.map((r) => r[c.axis] / S);
  return {
    mean: s.mean.map((v, i) => v + gain[i] * e),
    cov: s.cov.map((r, i) => r.map((v, j) => v - gain[i] * s.cov[c.axis][j])),
    cost: s.cost + (e * e) / S + Math.log(S),
  };
}

/** Applies an impact: velocity is scaled per axis, plus uncertainty in how lively the bounce is. */
function applyImpact(
  s: Gaussian,
  gain: [number, number, number],
  velocitySigma = 0.4,
  positionSigma = 0.02
): Gaussian {
  const k = [1, 1, 1, ...gain];
  const mean = s.mean.map((v, i) => v * k[i]);
  const cov = s.cov.map((r, i) => r.map((v, j) => v * k[i] * k[j]));
  for (let i = 0; i < 3; i++) {
    cov[i][i] += positionSigma ** 2;
    cov[i + 3][i + 3] += (0.12 * Math.abs(s.mean[i + 3]) + velocitySigma) ** 2;
  }
  return { mean, cov };
}

/** Share of velocity kept per axis after hitting the floor, and speed kept off the glass. */
export const FLOOR_GAIN: [number, number, number] = [0.9, 0.9, -0.74];
export const GLASS_GAIN = 0.8;

/** Everything that could happen to a ball arriving in the given state, with its aftermath. */
function hypotheses(arriving: Fit, relinearize: (constrained: Fit) => Fit): Hypothesis[] {
  // Meeting a surface can move the estimate by meters in depth, so refit around the moved path
  const meet = (constraints: Constraint[]) =>
    constraints.reduce(constrain, relinearize(constraints.reduce(constrain, arriving)));
  const out: Hypothesis[] = [
    { kind: 'none', cost: arriving.cost, before: arriving, prior: applyImpact(arriving, [1, 1, 1], 0.8) },
  ];

  // A player hits the ball at a reachable height, from their own half toward the other one.
  // That direction is what tells a hit near the camera from one far away.
  for (const half of HALVES) {
    const launch = [0, half.towardNet * 13, 1.5];
    const hit = meet([
      { axis: 2, value: 1.2, sigma: 0.6 },
      { axis: 1, value: half.y, sigma: 3 },
    ]);
    const cov = diag([0.25, 0.25, 0.09, ...LAUNCH_VARIANCE]);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i][j] += hit.cov[i][j];
    out.push({
      kind: 'racket',
      cost: hit.cost + 5,
      before: hit,
      prior: { mean: [...hit.mean.slice(0, 3), ...launch], cov },
    });
    out.push({
      kind: 'new-ball',
      cost: arriving.cost + 16,
      before: null,
      prior: {
        mean: [PADEL_COURT_WIDTH_M / 2, half.y, 1.2, ...launch],
        cov: diag([9, 9, 0.4, ...LAUNCH_VARIANCE]),
      },
    });
  }

  const onFloor: Constraint = { axis: 2, value: BALL_RADIUS_M, sigma: 0.05 };
  const ground = meet([onFloor]);
  if (ground.mean[5] < 0) {
    out.push({ kind: 'ground', cost: ground.cost, before: ground, prior: applyImpact(ground, FLOOR_GAIN) });
  }

  const walls = [
    { kind: 'back-glass', axis: 1, value: 0, dir: -1 },
    { kind: 'back-glass', axis: 1, value: PADEL_COURT_LENGTH_M, dir: 1 },
    { kind: 'side-glass', axis: 0, value: 0, dir: -1 },
    { kind: 'side-glass', axis: 0, value: PADEL_COURT_WIDTH_M, dir: 1 },
  ] as const;
  for (const w of walls) {
    const onWall: Constraint = {
      axis: w.axis,
      value: w.value - w.dir * BALL_RADIUS_M,
      sigma: 0.08,
    };
    for (const low of [false, true]) {
      const b = meet(low ? [onWall, { ...onFloor, sigma: 0.2 }] : [onWall]);
      const [x, y, z] = b.mean;
      const v = b.mean[3 + w.axis];
      if (v * w.dir <= 0 || z > 4.2 || z < -0.3) continue;
      if (w.axis === 1 && (x < -0.3 || x > PADEL_COURT_WIDTH_M + 0.3)) continue;
      if (w.axis === 0) {
        const fromEnd = Math.min(y, PADEL_COURT_LENGTH_M - y);
        if (fromEnd < -0.3 || fromEnd > PADEL_GLASS_SIDE_WALL_LEN_M + 0.3) continue;
      }
      if (low && b.mean[5] >= 0) continue;
      const gain: [number, number, number] = low ? [...FLOOR_GAIN] : [0.95, 0.95, 0.95];
      gain[w.axis] = -GLASS_GAIN * (low ? 0.9 : 1);
      out.push({
        kind: low ? `ground+${w.kind}` : w.kind,
        cost: b.cost + (low ? 3 : 0),
        before: b,
        // Floor and glass are hit moments apart, not at the same instant
        prior: low ? applyImpact(b, gain, 0.8, 0.12) : applyImpact(b, gain),
      });
    }
  }

  // Straight into a corner: both walls within a moment of each other
  for (const [y, dirY] of [[0, -1], [PADEL_COURT_LENGTH_M, 1]]) {
    for (const [x, dirX] of [[0, -1], [PADEL_COURT_WIDTH_M, 1]]) {
      const b = meet([
        { axis: 1, value: y - dirY * BALL_RADIUS_M, sigma: 0.2 },
        { axis: 0, value: x - dirX * BALL_RADIUS_M, sigma: 0.2 },
      ]);
      const [, , z, vx, vy] = b.mean;
      if (vx * dirX <= 0 || vy * dirY <= 0 || z > 4.2 || z < -0.3) continue;
      out.push({
        kind: 'back-glass+side-glass',
        cost: b.cost + 3,
        before: b,
        prior: applyImpact(b, [-GLASS_GAIN, -GLASS_GAIN, 0.95], 0.8, 0.12),
      });
    }
  }
  return out;
}

/** True when the fitted path has clearly gone through the floor or a glass wall. */
function passedSurface(s: Gaussian): boolean {
  const [x, y, z] = s.mean;
  const by = (excess: number, axis: number) => excess > 0.15 + 2 * Math.sqrt(s.cov[axis][axis]);
  if (by(-z, 2)) return true;
  if (z > PADEL_GLASS_END_HEIGHT_M) return false;
  const fromEnd = Math.min(y, PADEL_COURT_LENGTH_M - y);
  if (by(-fromEnd, 1)) return true;
  return fromEnd < PADEL_GLASS_SIDE_WALL_LEN_M && by(Math.max(-x, x - PADEL_COURT_WIDTH_M), 0);
}

/** Rejects fits that put the ball where no rally ball can be, e.g. after following a wrong object. */
function isPlausible(m: number[]): boolean {
  const [x, y, z, vx, vy, vz] = m;
  return (
    x > -4 &&
    x < PADEL_COURT_WIDTH_M + 4 &&
    y > -4 &&
    y < PADEL_COURT_LENGTH_M + 4 &&
    z > -1.5 &&
    z < 14 &&
    Math.hypot(vx, vy, vz) < 60
  );
}

export class BallFlightEstimator {
  private camera: ProjectionMatrix | null = null;
  private prior: Gaussian = NEW_BALL;
  private startT = 0;
  private samples: Sample[] = [];
  private fit: Fit | null = null;
  private pending: Sample[] = [];
  private pendingFrom = 0;
  private lastT = -Infinity;
  private noisePx = INITIAL_NOISE_PX;
  /** True from the first sight of the ball until its first impact. */
  private justStarted = true;

  public setCamera(camera: ProjectionMatrix | null): void {
    if (this.camera && camera && camera.every((v, i) => v === this.camera?.[i])) return;
    this.camera = camera;
    this.noisePx = INITIAL_NOISE_PX;
    this.reset();
  }

  public reset(): void {
    this.justStarted = true;
    this.restart();
  }

  /** Forgets the current flight, e.g. after losing the ball in the middle of a rally. */
  private restart(): void {
    this.prior = NEW_BALL;
    this.samples = [];
    this.fit = null;
    this.pending = [];
    this.lastT = -Infinity;
  }

  /** Feeds one measured ball position; returns any impacts that were just decided. */
  public step(timeSec: number, measured: Point2D | null): Impact[] {
    if (!this.camera) return [];
    if (timeSec < this.lastT || timeSec - this.lastT > MAX_GAP_SEC) this.restart();
    if (!measured) return [];
    this.lastT = timeSec;
    const impacts: Impact[] = [];
    this.consume({ t: timeSec, u: measured.x, v: measured.y }, impacts);
    return impacts;
  }

  /** Current 3D ball state, or null until enough frames have been seen. */
  public getState(timeSec: number): FlightState | null {
    let base: { s: Gaussian; t: number } | null = null;
    if (this.pending.length >= 3) {
      const e = this.explain();
      if (e) base = { s: e.after, t: e.t };
    }
    if (!base && this.fit && this.samples.length + this.pending.length >= 3) {
      base = { s: this.fit, t: this.startT };
    }
    if (!base) return null;
    const now = propagate(base.s, Math.max(0, timeSec - base.t));
    if (!isPlausible(now.mean)) return null;
    const [x, y, z, vx, vy, vz] = now.mean;
    const speed = Math.hypot(vx, vy, vz);
    const n = [vx, vy, vz].map((v) => v / Math.max(speed, 0.1));
    let variance = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) variance += n[i] * now.cov[i + 3][j + 3] * n[j];
    return {
      position: { x, y, z: Math.max(BALL_RADIUS_M, z) },
      velocity: { x: vx, y: vy, z: vz },
      speedMps: speed,
      speedSigmaMps: Math.sqrt(Math.max(0, variance)),
      flyingSinceSec: base.t,
    };
  }

  private consume(s: Sample, out: Impact[]): void {
    const P = this.camera;
    if (!P) return;
    if (this.samples.length === 0) {
      this.startT = s.t;
      this.samples = [s];
      this.fit = fitFlight(P, this.noisePx, this.prior, this.startT, this.samples);
      return;
    }

    if (this.pending.length < 3 && this.fit) {
      const now = propagate(this.fit, s.t - this.startT);
      const at = projectPoint(P, { x: now.mean[0], y: now.mean[1], z: now.mean[2] });
      const residual = Math.hypot(at.x - s.u, at.y - s.v);
      if (residual <= this.gate(now, at) && !passedSurface(now)) {
        this.pending = []; // isolated misdetections are dropped
        this.samples.push(s);
        if (this.samples.length > MAX_SAMPLES) this.samples.shift();
        this.fit = fitFlight(P, this.noisePx, this.prior, this.startT, this.samples);
        this.adaptNoise(P);
        return;
      }
    }

    if (this.pending.length === 0) this.pendingFrom = s.t;
    const n = this.pending.length;
    if (n >= 3) {
      const a = this.pending[n - 2];
      const b = this.pending[n - 1];
      const k = (s.t - b.t) / Math.max(1e-3, b.t - a.t);
      if (Math.hypot(s.u - b.u - (b.u - a.u) * k, s.v - b.v - (b.v - a.v) * k) > JUMP_PX) {
        this.decide(out);
        this.consume(s, out);
        return;
      }
    }
    this.pending.push(s);
    if (this.pending.length < 4 || s.t - this.pendingFrom < DECISION_WINDOW_SEC) return;
    this.decide(out);
  }

  /** Tracks how noisy the detections are from how well settled flights fit. */
  private adaptNoise(P: ProjectionMatrix): void {
    if (!this.fit || this.samples.length < 8) return;
    const recent = this.samples.slice(-12);
    let sum = 0;
    for (const s of recent) {
      const at = projectPoint(P, positionAt(this.fit.mean, s.t - this.startT));
      sum += (at.x - s.u) ** 2 + (at.y - s.v) ** 2;
    }
    const rms = Math.sqrt(sum / (2 * recent.length - 4));
    const next = this.noisePx * 0.95 + rms * 0.05;
    this.noisePx = Math.max(NOISE_RANGE_PX[0], Math.min(NOISE_RANGE_PX[1], next));
  }

  private decide(out: Impact[]): void {
    const P = this.camera;
    if (!P) return;
    const best = this.explain();
    if (!best) {
      this.restart();
      return;
    }
    if (!isPlausible(best.after.mean)) {
      const recent = this.pending;
      const now = this.lastT;
      this.restart();
      this.lastT = now;
      for (const q of recent.slice(-3)) this.consume(q, out);
      return;
    }
    if (!this.justStarted || best.t - this.startT >= MIN_FIRST_FLIGHT_SEC) this.report(best, out);
    this.justStarted = false;

    // Start the next segment at the impact and replay what was seen since, so that a second
    // impact shortly after the first one is still found
    const replay = [...this.samples, ...this.pending].filter((q) => q.t > best.t);
    this.prior = best.prior;
    this.startT = best.t;
    this.samples = [];
    this.pending = [];
    if (best.kind === 'new-ball') {
      for (const q of replay) this.consume(q, out);
      return;
    }
    const head = replay.slice(0, 3);
    this.samples = head;
    this.fit = fitFlight(P, this.noisePx, this.prior, this.startT, head);
    for (const q of replay.slice(3)) this.consume(q, out);
  }

  /** Largest pixel deviation still compatible with undisturbed flight. */
  private gate(now: Gaussian, at: Point2D): number {
    const P = this.camera as ProjectionMatrix;
    const [x, y, z] = now.mean;
    const J = [
      projectPoint(P, { x: x + 0.1, y, z }),
      projectPoint(P, { x, y: y + 0.1, z }),
      projectPoint(P, { x, y, z: z + 0.1 }),
    ].map((q) => [(q.x - at.x) / 0.1, (q.y - at.y) / 0.1]);
    let variance = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        variance += now.cov[i][j] * (J[i][0] * J[j][0] + J[i][1] * J[j][1]);
      }
    }
    return Math.max(MIN_GATE_PX, Math.min(40, 3 * Math.sqrt(Math.max(0, variance) + 2 * this.noisePx ** 2)));
  }

  /** Finds the impact (cause and time) that best explains the pending samples. */
  private explain(): Explanation | null {
    const P = this.camera;
    if (!P || this.pending.length === 0) return null;
    const all = [...this.samples, ...this.pending];
    const firstPending = this.samples.length;
    // An impact shows up in the pixels with some delay, longer if only the geometry revealed it
    const lookback = this.pendingFrom - (this.fit && passedSurface(propagate(this.fit, this.pendingFrom - this.startT)) ? 0.14 : 0.05);
    let lo = Math.max(1, firstPending - 1);
    while (lo > 1 && all[lo - 1].t >= lookback) lo--;
    let best: Explanation | null = null;

    for (let i = lo; i <= firstPending; i++) {
      const gap = all[i].t - all[i - 1].t;
      const flownSamples = all.slice(0, i);
      const flown = fitFlight(P, this.noisePx, this.prior, this.startT, flownSamples);
      if (!flown) continue;
      const post = all.slice(i);
      for (const frac of [0.25, 0.75]) {
        const t = all[i - 1].t + gap * frac;
        const arriving = { ...propagate(flown, t - this.startT), cost: flown.cost };
        const relinearize = (constrained: Fit): Fit => {
          const back = propagate(constrained, this.startT - t).mean;
          const f = fitFlight(P, this.noisePx, this.prior, this.startT, flownSamples, back);
          return f ? { ...propagate(f, t - this.startT), cost: f.cost } : arriving;
        };
        for (const h of hypotheses(arriving, relinearize)) {
          const after = fitFlight(P, this.noisePx, h.prior, t, post);
          if (!after) continue;
          const cost = h.cost + after.cost;
          if (!best || cost < best.cost) best = { ...h, t, after, cost };
        }
      }
    }
    return best;
  }

  private report(e: Explanation, out: Impact[]): void {
    if (e.kind === 'none') return;
    const vec = (m: number[], o: number): Vec3 => ({ x: m[o], y: m[o + 1], z: m[o + 2] });
    const kinds = (e.kind === 'new-ball' ? ['racket'] : e.kind.split('+')) as ImpactKind[];
    for (const kind of kinds) {
      out.push({
        kind,
        timeSec: e.t,
        position: vec(e.after.mean, 0),
        velocityIn: e.before ? vec(e.before.mean, 3) : null,
        velocityOut: vec(e.after.mean, 3),
      });
    }
  }
}
