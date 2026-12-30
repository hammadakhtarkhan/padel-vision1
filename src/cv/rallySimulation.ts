import { PADEL_COURT_LENGTH_M, PADEL_COURT_WIDTH_M } from './homography';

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
    durationSec: 8.5,
  },
  {
    id: 'lob-corner',
    label: 'High Lob & Side Glass',
    description: 'Defensive lob dropping into the corner boquilla (back + side glass double rebound)',
    durationSec: 9.0,
  },
  {
    id: 'fast-drive',
    label: 'Net Volley & Smash',
    description: 'Rapid cross-court net exchange ending in an angled smash off the glass',
    durationSec: 7.5,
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

export interface ShotImpulse {
  triggerTime: number;
  pos: [number, number, number];
  vel: [number, number, number];
  label: string;
}

export const SCENARIO_SHOTS: Record<RallyScenarioId, ShotImpulse[]> = {
  'bandeja-glass': [
    { triggerTime: 0.0, pos: [2.2, 17.5, 1.1], vel: [2.6, -13.5, 4.9], label: 'Deep Serve' },
    { triggerTime: 1.8, pos: [7.6, 2.2, 1.3], vel: [-3.4, 10.8, 6.2], label: 'Defensive Lob' },
    { triggerTime: 3.7, pos: [3.2, 14.5, 2.2], vel: [3.8, -15.4, 2.9], label: 'Cross Bandeja' },
    { triggerTime: 5.9, pos: [8.4, 1.8, 0.9], vel: [-4.1, 14.2, 3.8], label: 'Glass Counter' },
  ],
  'lob-corner': [
    { triggerTime: 0.0, pos: [7.8, 16.5, 0.9], vel: [-2.8, -11.4, 7.6], label: 'High Cross Lob' },
    { triggerTime: 2.6, pos: [1.9, 1.6, 1.1], vel: [4.2, 13.8, 4.1], label: 'Bajada Drive' },
    { triggerTime: 4.9, pos: [7.9, 16.9, 0.85], vel: [-5.1, -12.8, 6.8], label: 'Corner Lob' },
    { triggerTime: 7.1, pos: [1.4, 2.0, 1.0], vel: [3.4, 14.5, 3.6], label: 'Chiquita' },
  ],
  'fast-drive': [
    { triggerTime: 0.0, pos: [3.4, 13.2, 1.15], vel: [3.6, -17.8, 2.4], label: 'Net Volley' },
    { triggerTime: 1.4, pos: [7.4, 5.4, 1.05], vel: [-4.4, 17.2, 2.6], label: 'Body Drive' },
    { triggerTime: 2.8, pos: [2.6, 14.2, 1.2], vel: [5.2, -19.2, 2.2], label: 'Angle Volley' },
    { triggerTime: 4.3, pos: [8.5, 4.5, 1.0], vel: [-2.9, 11.2, 6.9], label: 'Short Lob' },
    { triggerTime: 5.9, pos: [4.6, 12.6, 2.55], vel: [4.3, -21.5, -1.8], label: 'Flat Smash' },
  ],
};

export interface RallyEvent {
  time: number;
  surface: 'ground' | 'back-glass' | 'side-glass';
  x: number;
  y: number;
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
    const first = SCENARIO_SHOTS[id][0];
    this.ball = {
      x: first.pos[0],
      y: first.pos[1],
      z: first.pos[2],
      vx: first.vel[0],
      vy: first.vel[1],
      vz: first.vel[2],
    };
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
    const shots = SCENARIO_SHOTS[this.scenario];
    const duration = this.getDuration();

    for (let s = 0; s < subSteps; s++) {
      this.simTime += subDt;
      if (this.simTime >= duration) {
        this.setScenario(this.scenario);
        break;
      }

      if (this.shotIndex < shots.length && this.simTime >= shots[this.shotIndex].triggerTime) {
        const sh = shots[this.shotIndex];
        this.ball = {
          x: sh.pos[0],
          y: sh.pos[1],
          z: sh.pos[2],
          vx: sh.vel[0],
          vy: sh.vel[1],
          vz: sh.vel[2],
        };
        this.shotIndex++;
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
        this.actualEvents.push({
          time: this.simTime,
          surface: 'ground',
          x: this.ball.x,
          y: this.ball.y,
        });
      }

      // Back glass walls (y = 0, y = 20)
      if (this.ball.y <= 0.05 && this.ball.vy < 0 && this.ball.z <= 3.1) {
        this.ball.y = 0.05;
        this.ball.vy = -this.ball.vy * 0.80;
        this.ball.vz *= 0.95;
        this.actualEvents.push({
          time: this.simTime,
          surface: 'back-glass',
          x: this.ball.x,
          y: 0,
        });
      } else if (this.ball.y >= PADEL_COURT_LENGTH_M - 0.05 && this.ball.vy > 0 && this.ball.z <= 3.1) {
        this.ball.y = PADEL_COURT_LENGTH_M - 0.05;
        this.ball.vy = -this.ball.vy * 0.80;
        this.actualEvents.push({
          time: this.simTime,
          surface: 'back-glass',
          x: this.ball.x,
          y: PADEL_COURT_LENGTH_M,
        });
      }

      // Side glass walls (within 4m of ends)
      const inSideGlass = this.ball.y <= 4.0 || this.ball.y >= 16.0;
      if (inSideGlass && this.ball.z <= 3.0) {
        if (this.ball.x <= 0.05 && this.ball.vx < 0) {
          this.ball.x = 0.05;
          this.ball.vx = -this.ball.vx * 0.80;
          this.actualEvents.push({
            time: this.simTime,
            surface: 'side-glass',
            x: 0,
            y: this.ball.y,
          });
        } else if (this.ball.x >= PADEL_COURT_WIDTH_M - 0.05 && this.ball.vx > 0) {
          this.ball.x = PADEL_COURT_WIDTH_M - 0.05;
          this.ball.vx = -this.ball.vx * 0.80;
          this.actualEvents.push({
            time: this.simTime,
            surface: 'side-glass',
            x: PADEL_COURT_WIDTH_M,
            y: this.ball.y,
          });
        }
      }
    }

    if (this.actualEvents.length > 20) {
      this.actualEvents = this.actualEvents.slice(-20);
    }
  }
}
