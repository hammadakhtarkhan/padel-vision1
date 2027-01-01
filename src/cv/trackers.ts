import type { BallDetection } from './ballDetector';
import type { Point2D } from './homography';

export type TrackerMode = 'kalman' | 'bytetrack';

export interface TrackedBallState {
  trackId: number;
  trackerMode: TrackerMode;
  cx: number;
  cy: number;
  vx: number;
  vy: number;
  ax: number;
  ay: number;
  bbox: { x: number; y: number; w: number; h: number };
  conf: number;
  predicted: boolean; // true when coasting without measurement
  age: number;
  lostFrames: number;
  innovationPx: number;
  /** Raw detection matched this frame, unsmoothed; null while coasting. */
  measurement: Point2D | null;
}

/**
 * 6-state Constant Acceleration Kalman Filter:
 * state x = [px, py, vx, vy, ax, ay]^T
 * Includes maneuver re-locking on sudden racket/glass impact direction changes.
 */
export class KalmanBallTracker {
  private x: number[] = [0, 0, 0, 0, 0, 0];
  private P: number[][] = [];
  private initialized = false;
  private lostFrames = 0;
  private age = 0;
  private trackId = 1;
  private lastBox = { w: 18, h: 18 };

  constructor(private readonly maxLostFrames = 15) {
    this.reset();
  }

  public reset(): void {
    this.x = [0, 0, 0, 0, 0, 0];
    this.P = Array.from({ length: 6 }, (_, i) =>
      Array.from({ length: 6 }, (_, j) => (i === j ? 120 : 0))
    );
    this.initialized = false;
    this.lostFrames = 0;
    this.age = 0;
  }

  public isInitialized(): boolean {
    return this.initialized;
  }

  public seed(cx: number, cy: number): void {
    this.x = [cx, cy, 0, 0, 0, 0];
    this.P = Array.from({ length: 6 }, (_, i) =>
      Array.from({ length: 6 }, (_, j) => (i === j ? 60 : 0))
    );
    this.initialized = true;
    this.lostFrames = 0;
    this.age = 1;
  }

  public getPredictedPosition(): { cx: number; cy: number; vx: number; vy: number } | null {
    if (!this.initialized) return null;
    return { cx: this.x[0], cy: this.x[1], vx: this.x[2], vy: this.x[3] };
  }

  public step(detections: BallDetection[], dt: number): TrackedBallState | null {
    const safeDt = Math.max(1 / 120, Math.min(0.08, dt));
    const dt2 = 0.5 * safeDt * safeDt;

    if (!this.initialized) {
      if (detections.length === 0) return null;
      const best = detections[0];
      this.x = [best.cx, best.cy, 0, 0, 0, 0];
      this.lastBox = { w: best.w, h: best.h };
      this.initialized = true;
      this.lostFrames = 0;
      this.age = 1;
      return {
        trackId: this.trackId,
        trackerMode: 'kalman',
        cx: best.cx,
        cy: best.cy,
        vx: 0,
        vy: 0,
        ax: 0,
        ay: 0,
        bbox: { x: best.x, y: best.y, w: best.w, h: best.h },
        conf: best.conf,
        predicted: false,
        age: this.age,
        lostFrames: 0,
        innovationPx: 0,
        measurement: { x: best.cx, y: best.cy },
      };
    }

    // State transition F with gentle acceleration decay
    const F = [
      [1, 0, safeDt, 0, dt2, 0],
      [0, 1, 0, safeDt, 0, dt2],
      [0, 0, 1, 0, safeDt, 0],
      [0, 0, 0, 1, 0, safeDt],
      [0, 0, 0, 0, 0.86, 0],
      [0, 0, 0, 0, 0, 0.86],
    ];

    const xPred = new Array(6).fill(0);
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        xPred[i] += F[i][j] * this.x[j];
      }
    }

    // Clamp runaway velocities/accelerations
    xPred[2] = Math.max(-2200, Math.min(2200, xPred[2]));
    xPred[3] = Math.max(-2200, Math.min(2200, xPred[3]));
    xPred[4] = Math.max(-5500, Math.min(5500, xPred[4]));
    xPred[5] = Math.max(-5500, Math.min(5500, xPred[5]));

    const qPos = 22;
    const qVel = 180;
    const qAcc = 480;
    const Q = [qPos, qPos, qVel, qVel, qAcc, qAcc];

    const FP = Array.from({ length: 6 }, () => new Array(6).fill(0));
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        for (let k = 0; k < 6; k++) {
          FP[i][j] += F[i][k] * this.P[k][j];
        }
      }
    }
    const PPred = Array.from({ length: 6 }, () => new Array(6).fill(0));
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        for (let k = 0; k < 6; k++) {
          PPred[i][j] += FP[i][k] * F[j][k];
        }
        if (i === j) PPred[i][j] += Q[i];
      }
    }

    this.x = xPred;
    this.P = PPred;
    this.age++;

    // Nearest gated detection
    let chosen: BallDetection | null = null;
    let bestScore = Infinity;
    const gatePx = 150 + this.lostFrames * 45;

    for (const det of detections) {
      const dist = Math.hypot(det.cx - this.x[0], det.cy - this.x[1]);
      if (dist <= gatePx) {
        const score = dist - det.conf * 40;
        if (score < bestScore) {
          bestScore = score;
          chosen = det;
        }
      }
    }

    // Allow global re-lock only after brief coasting (4+ frames) so 1-frame occlusions don't jump to false positives
    let relocked = false;
    if (!chosen && this.lostFrames >= 4 && detections.length > 0 && detections[0].conf >= 0.58) {
      chosen = detections[0];
      relocked = true;
    }

    if (!chosen) {
      this.lostFrames++;
      if (this.lostFrames > this.maxLostFrames || this.x[0] < -120 || this.x[0] > 1400 || this.x[1] < -120 || this.x[1] > 900) {
        this.reset();
        return null;
      }
      return {
        trackId: this.trackId,
        trackerMode: 'kalman',
        cx: this.x[0],
        cy: this.x[1],
        vx: this.x[2],
        vy: this.x[3],
        ax: this.x[4],
        ay: this.x[5],
        bbox: {
          x: this.x[0] - this.lastBox.w / 2,
          y: this.x[1] - this.lastBox.h / 2,
          w: this.lastBox.w,
          h: this.lastBox.h,
        },
        conf: Math.max(0.15, 0.7 - this.lostFrames * 0.05),
        predicted: true,
        age: this.age,
        lostFrames: this.lostFrames,
        innovationPx: 0,
        measurement: null,
      };
    }

    if (relocked) {
      // Soft reset velocity/acceleration when re-locking onto a new shot impulse
      this.x = [chosen.cx, chosen.cy, 0, 0, 0, 0];
      this.P = Array.from({ length: 6 }, (_, i) =>
        Array.from({ length: 6 }, (_, j) => (i === j ? 90 : 0))
      );
      this.lostFrames = 0;
      this.lastBox = { w: chosen.w, h: chosen.h };
      return {
        trackId: this.trackId,
        trackerMode: 'kalman',
        cx: chosen.cx,
        cy: chosen.cy,
        vx: 0,
        vy: 0,
        ax: 0,
        ay: 0,
        bbox: { x: chosen.x, y: chosen.y, w: chosen.w, h: chosen.h },
        conf: chosen.conf,
        predicted: false,
        age: this.age,
        lostFrames: 0,
        innovationPx: 0,
        measurement: { x: chosen.cx, y: chosen.cy },
      };
    }

    // Measurement update
    const R = 12;
    const y0 = chosen.cx - this.x[0];
    const y1 = chosen.cy - this.x[1];
    const innovationPx = Math.hypot(y0, y1);

    const S00 = this.P[0][0] + R;
    const S01 = this.P[0][1];
    const S10 = this.P[1][0];
    const S11 = this.P[1][1] + R;
    const detS = S00 * S11 - S01 * S10 || 1e-6;
    const invS = [
      [S11 / detS, -S01 / detS],
      [-S10 / detS, S00 / detS],
    ];

    const K = Array.from({ length: 6 }, (_, i) => [
      this.P[i][0] * invS[0][0] + this.P[i][1] * invS[1][0],
      this.P[i][0] * invS[0][1] + this.P[i][1] * invS[1][1],
    ]);

    for (let i = 0; i < 6; i++) {
      this.x[i] += K[i][0] * y0 + K[i][1] * y1;
    }

    this.P = Array.from({ length: 6 }, (_, i) =>
      Array.from({ length: 6 }, (_, j) => this.P[i][j] - K[i][0] * this.P[0][j] - K[i][1] * this.P[1][j])
    );

    this.lostFrames = 0;
    this.lastBox = { w: chosen.w, h: chosen.h };

    return {
      trackId: this.trackId,
      trackerMode: 'kalman',
      cx: this.x[0],
      cy: this.x[1],
      vx: this.x[2],
      vy: this.x[3],
      ax: this.x[4],
      ay: this.x[5],
      bbox: { x: chosen.x, y: chosen.y, w: chosen.w, h: chosen.h },
      conf: chosen.conf,
      predicted: false,
      age: this.age,
      lostFrames: 0,
      innovationPx,
      measurement: { x: chosen.cx, y: chosen.cy },
    };
  }
}

interface ByteTrackCandidate {
  id: number;
  kalman: KalmanBallTracker;
  hits: number;
  lost: number;
  lastState: TrackedBallState;
}

/**
 * ByteTrack-style two-stage detector-to-track matcher:
 * Stage 1: Match high-confidence detections (>= highThresh) with active tracks
 * Stage 2: Recover occluded/blurry ball using low-confidence detections (>= lowThresh)
 */
export class ByteTrackBallTracker {
  private tracks: ByteTrackCandidate[] = [];
  private nextId = 1;

  constructor(
    private readonly highThresh = 0.38,
    private readonly lowThresh = 0.14,
    private readonly maxLost = 16
  ) {}

  public reset(): void {
    this.tracks = [];
    this.nextId = 1;
  }

  public seed(cx: number, cy: number): void {
    const k = new KalmanBallTracker(this.maxLost);
    k.seed(cx, cy);
    const id = this.nextId++;
    this.tracks = [
      {
        id,
        kalman: k,
        hits: 3,
        lost: 0,
        lastState: {
          trackId: id,
          trackerMode: 'bytetrack',
          cx,
          cy,
          vx: 0,
          vy: 0,
          ax: 0,
          ay: 0,
          bbox: { x: cx - 10, y: cy - 10, w: 20, h: 20 },
          conf: 0.9,
          predicted: false,
          age: 1,
          lostFrames: 0,
          innovationPx: 0,
          measurement: null,
        },
      },
    ];
  }

  public getPredictedPosition(): { cx: number; cy: number; vx: number; vy: number } | null {
    if (this.tracks.length === 0) return null;
    const primary = this.tracks[0];
    return primary.kalman.getPredictedPosition();
  }

  private iou(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }): number {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w);
    const y2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  public step(detections: BallDetection[], dt: number): TrackedBallState | null {
    // Allow bootstrapping from top available detection when no active tracks exist
    const effectiveHigh = this.tracks.length === 0 ? Math.min(this.highThresh, 0.22) : this.highThresh;
    const highDets = detections.filter((d) => d.conf >= effectiveHigh);
    const lowDets = detections.filter((d) => d.conf >= this.lowThresh && d.conf < effectiveHigh);

    const matchedTracks = new Set<number>();
    const usedHigh = new Set<number>();

    // Stage 1: High-confidence association
    for (let t = 0; t < this.tracks.length; t++) {
      const tr = this.tracks[t];
      const pred = tr.kalman.getPredictedPosition() ?? { cx: tr.lastState.cx, cy: tr.lastState.cy };
      let bestIdx = -1;
      let bestCost = Infinity;

      for (let d = 0; d < highDets.length; d++) {
        if (usedHigh.has(d)) continue;
        const det = highDets[d];
        const dist = Math.hypot(det.cx - pred.cx, det.cy - pred.cy);
        const iouScore = this.iou(tr.lastState.bbox, det);
        const cost = dist - iouScore * 45;
        if (dist < 170 && cost < bestCost) {
          bestCost = cost;
          bestIdx = d;
        }
      }

      if (bestIdx !== -1) {
        const state = tr.kalman.step([highDets[bestIdx]], dt);
        if (state) {
          state.trackId = tr.id;
          state.trackerMode = 'bytetrack';
          tr.lastState = state;
          tr.hits++;
          tr.lost = 0;
          matchedTracks.add(t);
          usedHigh.add(bestIdx);
        }
      }
    }

    // Stage 2: Low-confidence recovery for unmatched tracks
    const usedLow = new Set<number>();
    for (let t = 0; t < this.tracks.length; t++) {
      if (matchedTracks.has(t)) continue;
      const tr = this.tracks[t];
      const pred = tr.kalman.getPredictedPosition() ?? { cx: tr.lastState.cx, cy: tr.lastState.cy };
      let bestIdx = -1;
      let bestDist = 130;

      for (let d = 0; d < lowDets.length; d++) {
        if (usedLow.has(d)) continue;
        const det = lowDets[d];
        const dist = Math.hypot(det.cx - pred.cx, det.cy - pred.cy);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = d;
        }
      }

      if (bestIdx !== -1) {
        const state = tr.kalman.step([lowDets[bestIdx]], dt);
        if (state) {
          state.trackId = tr.id;
          state.trackerMode = 'bytetrack';
          tr.lastState = state;
          tr.hits++;
          tr.lost = 0;
          matchedTracks.add(t);
          usedLow.add(bestIdx);
        }
      } else {
        const state = tr.kalman.step([], dt);
        if (state) {
          state.trackId = tr.id;
          state.trackerMode = 'bytetrack';
          tr.lastState = state;
          tr.lost++;
        } else {
          tr.lost = this.maxLost + 1;
        }
      }
    }

    this.tracks = this.tracks.filter((tr) => tr.lost <= this.maxLost);

    for (let d = 0; d < highDets.length; d++) {
      if (usedHigh.has(d)) continue;
      const k = new KalmanBallTracker(this.maxLost);
      const st = k.step([highDets[d]], dt);
      if (st) {
        const id = this.nextId++;
        st.trackId = id;
        st.trackerMode = 'bytetrack';
        this.tracks.push({
          id,
          kalman: k,
          hits: 1,
          lost: 0,
          lastState: st,
        });
      }
    }

    if (this.tracks.length === 0) return null;

    this.tracks.sort((a, b) => (a.lost - b.lost) || (b.hits - a.hits));
    return this.tracks[0].lastState;
  }
}
