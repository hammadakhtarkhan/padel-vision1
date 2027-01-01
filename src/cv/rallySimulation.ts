import { PADEL_COURT_LENGTH_M, PADEL_COURT_WIDTH_M } from './homography';
import type { Contact } from './playerMotion';

export type RallyScenarioId = 'bandeja-glass' | 'lob-corner' | 'fast-drive';

export interface RallyScenarioMeta {
  id: RallyScenarioId;
  label: string;
  description: string;
  durationSec: number;
}

export const RALLY_SCENARIOS: RallyScenarioMeta[] = [
  {
    id: 'bandeja-glass',
    label: 'Bandeja & Back Glass',
    description: 'Deep overhead bandeja bouncing into rear glass wall with counter-drive',
    durationSec: 7.2,
  },
  {
    id: 'lob-corner',
    label: 'High Lob & Side Glass',
    description: 'Defensive lob dropping into the corner boquilla (back + side glass double rebound)',
    durationSec: 8.8,
  },
  {
    id: 'fast-drive',
    label: 'Net Volley & Smash',
    description: 'Rapid cross-court net exchange ending in an angled smash off the glass',
    durationSec: 5.85,
  },
];

export interface Ball3D {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
}

interface Shot {
  time: number;
  /** Launch velocity in m/s; the ball is struck wherever it is at that moment. */
  velocity: [number, number, number];
  label: string;
}

interface RallyScript {
  start: [number, number, number];
  shots: Shot[];
}

const RALLY_SCRIPTS: Record<RallyScenarioId, RallyScript> = {
  'bandeja-glass': {
    start: [2.9, 16.6, 1.05],
    shots: [
      { time: 0, velocity: [2.66, -14.0, 4.68], label: 'Deep Drive' },
      { time: 1.55, velocity: [-2.02, 11.02, 8.4], label: 'Defensive Lob' },
      { time: 2.983, velocity: [4.83, -14.83, 2.59], label: 'Cross Bandeja' },
      { time: 4.728, velocity: [-5.76, 11.11, 5.06], label: 'Glass Counter' },
    ],
  },
  'lob-corner': {
    start: [7.4, 16.4, 0.95],
    shots: [
      { time: 0, velocity: [-3.36, -9.95, 7.85], label: 'High Cross Lob' },
      { time: 2.556, velocity: [6.55, 12.73, 4.47], label: 'Bajada Drive' },
      { time: 3.839, velocity: [-5.11, -11.04, 7.76], label: 'Corner Lob' },
      { time: 6.317, velocity: [3.01, 12.35, 4.61], label: 'Glass Counter' },
    ],
  },
  'fast-drive': {
    start: [3.4, 13.2, 1.25],
    shots: [
      { time: 0, velocity: [3.89, -14.76, 2.39], label: 'Net Volley' },
      { time: 1.233, velocity: [-4.59, 16.56, 4.3], label: 'Body Drive' },
      { time: 1.956, velocity: [5.85, -14.33, 2.16], label: 'Angle Volley' },
      { time: 3.189, velocity: [-3.22, 9.9, 7.81], label: 'Short Lob' },
      { time: 4.372, velocity: [2.2, -18.69, -1.96], label: 'Flat Smash' },
    ],
  },
};

export interface RallyEvent {
  time: number;
  surface: 'ground' | 'back-glass' | 'side-glass' | 'racket';
  x: number;
  y: number;
  z: number;
}

/**
 * 3D padel ball physics for the demo rallies: gravity, drag, floor and glass bounces, and
 * scripted racket hits. Free of any drawing, so it also serves as ground truth in tests.
 */
export class RallySimulation {
  private scenario: RallyScenarioId = 'bandeja-glass';
  private simTime = 0;
  private shotIndex = 0;
  private ball: Ball3D = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 };
  private actualEvents: RallyEvent[] = [];

  constructor(scenario: RallyScenarioId = 'bandeja-glass') {
    this.setScenario(scenario);
  }

  public setScenario(id: RallyScenarioId): void {
    this.scenario = id;
    this.simTime = 0;
    this.shotIndex = 0;
    this.actualEvents = [];
    const { start, shots } = RALLY_SCRIPTS[id];
    const [vx, vy, vz] = shots[0].velocity;
    this.ball = { x: start[0], y: start[1], z: start[2], vx, vy, vz };
    this.shotIndex = 1;
  }

  public getTime(): number {
    return this.simTime;
  }

  public getDuration(): number {
    return RALLY_SCENARIOS.find((s) => s.id === this.scenario)?.durationSec ?? 8.5;
  }

  public getBall(): Readonly<Ball3D> {
    return this.ball;
  }

  /** Impacts since the rally (re)started, most recent last. */
  public getRecentEvents(): readonly RallyEvent[] {
    return this.actualEvents;
  }

  /** Advances the rally; dt is clamped so one call never skips past an impact. */
  public step(dt: number): void {
    const safeDt = Math.min(0.05, Math.max(0.005, dt));
    const subSteps = 3;
    const subDt = safeDt / subSteps;
    const { shots } = RALLY_SCRIPTS[this.scenario];
    const duration = this.getDuration();

    for (let s = 0; s < subSteps; s++) {
      this.simTime += subDt;
      if (this.simTime >= duration) {
        this.setScenario(this.scenario);
        break;
      }

      if (this.shotIndex < shots.length && this.simTime >= shots[this.shotIndex].time) {
        const [vx, vy, vz] = shots[this.shotIndex].velocity;
        this.ball = { ...this.ball, vx, vy, vz };
        this.shotIndex++;
        this.record('racket', this.ball.x, this.ball.y);
      }

      // 3D Ballistic integration (gravity + mild aerodynamic drag)
      const drag = Math.exp(-0.18 * subDt);
      this.ball.vx *= drag;
      this.ball.vy *= drag;
      this.ball.vz = this.ball.vz * drag - 9.81 * subDt;

      this.ball.x += this.ball.vx * subDt;
      this.ball.y += this.ball.vy * subDt;
      this.ball.z += this.ball.vz * subDt;

      // Ground bounce
      if (this.ball.z <= 0.035 && this.ball.vz < 0) {
        this.ball.z = 0.035;
        this.ball.vz = -this.ball.vz * 0.74;
        this.ball.vx *= 0.93;
        this.ball.vy *= 0.93;
        this.record('ground', this.ball.x, this.ball.y);
      }

      // Back glass walls (y = 0, y = 20)
      if (this.ball.y <= 0.05 && this.ball.vy < 0 && this.ball.z <= 3.1) {
        this.ball.y = 0.05;
        this.ball.vy = -this.ball.vy * 0.80;
        this.ball.vz *= 0.95;
        this.record('back-glass', this.ball.x, 0);
      } else if (this.ball.y >= PADEL_COURT_LENGTH_M - 0.05 && this.ball.vy > 0 && this.ball.z <= 3.1) {
        this.ball.y = PADEL_COURT_LENGTH_M - 0.05;
        this.ball.vy = -this.ball.vy * 0.80;
        this.record('back-glass', this.ball.x, PADEL_COURT_LENGTH_M);
      }

      // Side glass walls (within 4m of ends)
      const inSideGlass = this.ball.y <= 4.0 || this.ball.y >= 16.0;
      if (inSideGlass && this.ball.z <= 3.0) {
        if (this.ball.x <= 0.05 && this.ball.vx < 0) {
          this.ball.x = 0.05;
          this.ball.vx = -this.ball.vx * 0.80;
          this.record('side-glass', 0, this.ball.y);
        } else if (this.ball.x >= PADEL_COURT_WIDTH_M - 0.05 && this.ball.vx > 0) {
          this.ball.x = PADEL_COURT_WIDTH_M - 0.05;
          this.ball.vx = -this.ball.vx * 0.80;
          this.record('side-glass', PADEL_COURT_WIDTH_M, this.ball.y);
        }
      }
    }

    if (this.actualEvents.length > 20) {
      this.actualEvents = this.actualEvents.slice(-20);
    }
  }

  private record(surface: RallyEvent['surface'], x: number, y: number): void {
    this.actualEvents.push({ time: this.simTime, surface, x, y, z: this.ball.z });
  }
}

/** Every racket contact of a rally, so the players can be sent to the right place in time. */
export function rallyContacts(scenario: RallyScenarioId): Contact[] {
  const sim = new RallySimulation(scenario);
  const { x, y, z } = sim.getBall();
  const contacts: Contact[] = [{ time: 0, ball: { x, y, z } }];
  while (sim.getTime() < sim.getDuration() - 0.05) {
    const seen = sim.getRecentEvents().at(-1);
    sim.step(1 / 60);
    for (const e of sim.getRecentEvents()) {
      if (e.surface === 'racket' && (!seen || e.time > seen.time)) {
        contacts.push({ time: e.time, ball: { x: e.x, y: e.y, z: e.z } });
      }
    }
  }
  return contacts;
}
