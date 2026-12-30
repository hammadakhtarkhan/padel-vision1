import { flyFor, type FlightState, type Impact } from './ballFlight';
import type { Vec3 } from './camera';
import { PADEL_COURT_LENGTH_M } from './homography';
import { classifyCourtZone } from './trajectoryPhysics';

export type ShotType =
  | 'Smash'
  | 'Bandeja'
  | 'Lob'
  | 'Volley'
  | 'Bajada'
  | 'Drive'
  | 'Chiquita';

export interface ClassifiedShotEvent {
  id: number;
  timeSec: number;
  shotType: ShotType;
  speedKmh: number;
  peakHeightM: number;
  netClearanceM: number | null;
  direction: 'Far -> Near' | 'Near -> Far';
  originArea: string;
  targetArea: string;
  confidence: number;
}

export interface LiveShotEstimate {
  shotType: ShotType;
  speedKmh: number;
  netClearanceM: number | null;
  direction: 'Far -> Near' | 'Near -> Far';
  confidence: number;
}

const NET_Y = PADEL_COURT_LENGTH_M / 2;
const NET_HEIGHT_M = 0.88;
/** A shot is logged when the ball next hits something, or after this long at the latest. */
const LOG_AFTER_SEC = 1.5;

interface Stroke {
  contactTime: number;
  contact: Vec3;
  launch: Vec3;
  afterGlass: boolean;
  afterBounce: boolean;
  logged: boolean;
}

/**
 * Classifies padel strokes from the reconstructed 3D flight: a stroke starts at a racket
 * impact and is judged by contact height, launch angle and speed, and what the ball
 * touched on its way to the player.
 */
export class ShotClassifier {
  private stroke: Stroke | null = null;
  private bounced = false;
  private touchedGlass = false;
  private nextId = 1;
  private currentEstimate: LiveShotEstimate | null = null;

  public reset(): void {
    this.stroke = null;
    this.bounced = false;
    this.touchedGlass = false;
    this.currentEstimate = null;
  }

  public getCurrentEstimate(): LiveShotEstimate | null {
    return this.currentEstimate;
  }

  /** Feeds the impacts decided this frame plus the current ball state; returns finished shots. */
  public step(timeSec: number, impacts: Impact[], state: FlightState | null): ClassifiedShotEvent[] {
    const shots: ClassifiedShotEvent[] = [];
    const log = () => {
      if (!this.stroke || this.stroke.logged) return;
      this.stroke.logged = true;
      shots.push(this.describe(this.stroke));
    };

    for (const impact of impacts) {
      if (this.stroke && !this.stroke.logged && impact.velocityIn) {
        // Knowing where the flight ended pins down how it began better than any earlier frame
        this.refine(impact.position, impact.velocityIn, impact.timeSec);
      }
      log();
      if (impact.kind === 'racket') {
        this.stroke = {
          contactTime: impact.timeSec,
          contact: impact.position,
          launch: impact.velocityOut,
          afterGlass: this.touchedGlass,
          afterBounce: this.bounced,
          logged: false,
        };
        this.bounced = false;
        this.touchedGlass = false;
      } else if (impact.kind === 'ground') {
        this.bounced = true;
      } else {
        this.touchedGlass = true;
      }
    }

    // Until the ball touches something, every frame sharpens the estimate of how it was struck
    const sameFlight = state && this.stroke && state.flyingSinceSec <= this.stroke.contactTime + 0.01;
    if (this.stroke && !this.stroke.logged && impacts.length === 0 && state && sameFlight) {
      this.refine(state.position, state.velocity, timeSec);
      if (timeSec - this.stroke.contactTime >= LOG_AFTER_SEC) log();
    }

    if (this.stroke) {
      const { shotType, speedKmh, netClearanceM, direction, confidence } = this.describe(this.stroke, false);
      this.currentEstimate = { shotType, speedKmh, netClearanceM, direction, confidence };
    }
    return shots;
  }

  private refine(position: Vec3, velocity: Vec3, timeSec: number): void {
    if (!this.stroke) return;
    const atContact = flyFor(position, velocity, this.stroke.contactTime - timeSec);
    this.stroke.contact = atContact.position;
    this.stroke.launch = atContact.velocity;
  }

  private describe(s: Stroke, assignId = true): ClassifiedShotEvent {
    const { contact, launch } = s;
    const speedKmh = Math.hypot(launch.x, launch.y, launch.z) * 3.6;
    const launchDeg = (Math.atan2(launch.z, Math.hypot(launch.x, launch.y)) * 180) / Math.PI;

    let peakHeightM = contact.z;
    let netClearanceM: number | null = null;
    let landing = { position: contact, velocity: launch };
    for (let i = 0; i < 180 && landing.position.z > 0; i++) {
      const next = flyFor(landing.position, landing.velocity, 1 / 60);
      const [y0, y1] = [landing.position.y, next.position.y];
      if ((y0 - NET_Y) * (y1 - NET_Y) <= 0 && y0 !== y1 && netClearanceM === null) {
        const k = (NET_Y - y0) / (y1 - y0);
        netClearanceM = landing.position.z + (next.position.z - landing.position.z) * k - NET_HEIGHT_M;
      }
      peakHeightM = Math.max(peakHeightM, next.position.z);
      landing = next;
    }

    const { shotType, confidence } = classifyStroke({
      speedKmh,
      launchDeg,
      contactHeightM: contact.z,
      peakHeightM,
      distanceFromNetM: Math.abs(contact.y - NET_Y),
      landingFromNetM: Math.abs(landing.position.y - NET_Y),
      afterGlass: s.afterGlass,
      afterBounce: s.afterBounce,
    });

    return {
      id: assignId ? this.nextId++ : 0,
      timeSec: s.contactTime,
      shotType,
      speedKmh,
      peakHeightM,
      netClearanceM,
      direction: launch.y > 0 ? 'Far -> Near' : 'Near -> Far',
      originArea: classifyCourtZone(contact.x, contact.y).label,
      targetArea: classifyCourtZone(landing.position.x, landing.position.y).label,
      confidence,
    };
  }
}

function classifyStroke(f: {
  speedKmh: number;
  launchDeg: number;
  contactHeightM: number;
  peakHeightM: number;
  distanceFromNetM: number;
  landingFromNetM: number;
  afterGlass: boolean;
  afterBounce: boolean;
}): { shotType: ShotType; confidence: number } {
  const overhead = f.contactHeightM >= 1.85;

  // Struck above the head: hard and flat or downward is a smash, controlled is a bandeja
  if (overhead && f.speedKmh >= 65 && f.launchDeg <= 5) return { shotType: 'Smash', confidence: 0.9 };
  if (f.launchDeg >= 22 && f.peakHeightM >= 2.7) return { shotType: 'Lob', confidence: 0.88 };
  if (overhead) return { shotType: 'Bandeja', confidence: 0.82 };
  if (f.afterGlass && f.speedKmh >= 45) return { shotType: 'Bajada', confidence: 0.82 };
  if (!f.afterBounce && f.distanceFromNetM <= 6) return { shotType: 'Volley', confidence: 0.85 };
  if (f.speedKmh < 45 && f.landingFromNetM <= 6) return { shotType: 'Chiquita', confidence: 0.76 };
  return { shotType: 'Drive', confidence: 0.78 };
}
