import { classifyCourtZone, type BounceSurface } from './trajectoryPhysics';
import type { Point2D } from './homography';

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

interface StrokeAccumulator {
  startTime: number;
  startCourt: Point2D;
  prevVy: number;
  maxSpeedKmh: number;
  maxHeightM: number;
  netClearanceM: number | null;
  crossedNet: boolean;
  postGlassWindowUntil: number;
  sampleCount: number;
}

/**
 * Classifies padel strokes in real time from calibrated court-space kinematics,
 * net-crossing elevation, flight duration, and preceding glass-wall contacts.
 */
export class ShotClassifier {
  private acc: StrokeAccumulator | null = null;
  private lastShotTime = -10;
  private nextId = 1;
  private lastGlassTime = -10;
  private currentEstimate: LiveShotEstimate | null = null;

  public reset(): void {
    this.acc = null;
    this.lastShotTime = -10;
    this.lastGlassTime = -10;
    this.currentEstimate = null;
  }

  public notifyBounce(surface: BounceSurface, timeSec: number): void {
    if (surface === 'back-glass' || surface === 'side-glass') {
      this.lastGlassTime = timeSec;
      if (this.acc) {
        this.acc.postGlassWindowUntil = timeSec + 0.95;
      }
    }
  }

  public getCurrentEstimate(): LiveShotEstimate | null {
    return this.currentEstimate;
  }

  public step(params: {
    timeSec: number;
    courtPos: Point2D;
    vxCourt: number;
    vyCourt: number;
    speedKmh: number;
    netClearanceM: number | null;
    peakArcHeightM: number;
    targetCourtPos: Point2D | null;
  }): ClassifiedShotEvent | null {
    const {
      timeSec,
      courtPos,
      vyCourt,
      speedKmh,
      netClearanceM,
      peakArcHeightM,
      targetCourtPos,
    } = params;

    if (speedKmh < 8 || Math.abs(vyCourt) < 1.2) {
      return null;
    }

    const currDirSign = vyCourt > 0 ? 1 : -1;

    if (!this.acc) {
      this.acc = {
        startTime: timeSec,
        startCourt: { ...courtPos },
        prevVy: vyCourt,
        maxSpeedKmh: speedKmh,
        maxHeightM: peakArcHeightM,
        netClearanceM,
        crossedNet: false,
        postGlassWindowUntil: timeSec <= this.lastGlassTime + 0.95 ? this.lastGlassTime + 0.95 : -1,
        sampleCount: 1,
      };
      return null;
    }

    const prevDirSign = this.acc.prevVy > 0 ? 1 : -1;
    let emittedShot: ClassifiedShotEvent | null = null;

    // Detect racket stroke reversal (ball switches direction toward opponent court)
    if (
      currDirSign !== prevDirSign &&
      this.acc.sampleCount >= 4 &&
      timeSec - this.lastShotTime > 0.45
    ) {
      emittedShot = this.finalizeStroke(this.acc, timeSec, courtPos, targetCourtPos);
      this.lastShotTime = timeSec;
      this.acc = {
        startTime: timeSec,
        startCourt: { ...courtPos },
        prevVy: vyCourt,
        maxSpeedKmh: speedKmh,
        maxHeightM: peakArcHeightM,
        netClearanceM,
        crossedNet: false,
        postGlassWindowUntil: timeSec <= this.lastGlassTime + 0.95 ? this.lastGlassTime + 0.95 : -1,
        sampleCount: 1,
      };
    } else {
      this.acc.prevVy = vyCourt;
      this.acc.maxSpeedKmh = Math.max(this.acc.maxSpeedKmh, speedKmh);
      this.acc.maxHeightM = Math.max(this.acc.maxHeightM, peakArcHeightM);
      if (netClearanceM !== null) {
        this.acc.netClearanceM = netClearanceM;
      }
      if (
        (this.acc.startCourt.y < 10 && courtPos.y >= 10) ||
        (this.acc.startCourt.y > 10 && courtPos.y <= 10)
      ) {
        this.acc.crossedNet = true;
      }
      this.acc.sampleCount += 1;
    }

    // Update live estimate for HUD while shot is in flight
    const liveClass = this.classifyFeatures({
      speedKmh: Math.max(speedKmh, this.acc.maxSpeedKmh * 0.92),
      peakHeightM: Math.max(peakArcHeightM, this.acc.maxHeightM),
      netClearanceM: this.acc.netClearanceM ?? netClearanceM,
      originY: this.acc.startCourt.y,
      targetY: targetCourtPos?.y ?? courtPos.y,
      durationSec: Math.max(0.2, timeSec - this.acc.startTime),
      afterGlass: timeSec <= this.acc.postGlassWindowUntil,
    });

    this.currentEstimate = {
      shotType: liveClass.shotType,
      speedKmh,
      netClearanceM: this.acc.netClearanceM ?? netClearanceM,
      direction: vyCourt > 0 ? 'Far -> Near' : 'Near -> Far',
      confidence: liveClass.confidence,
    };

    return emittedShot;
  }

  private finalizeStroke(
    acc: StrokeAccumulator,
    endTime: number,
    endCourt: Point2D,
    targetCourtPos: Point2D | null
  ): ClassifiedShotEvent {
    const durationSec = Math.max(0.18, endTime - acc.startTime);
    const targetPt = targetCourtPos ?? endCourt;
    const result = this.classifyFeatures({
      speedKmh: acc.maxSpeedKmh,
      peakHeightM: acc.maxHeightM,
      netClearanceM: acc.netClearanceM,
      originY: acc.startCourt.y,
      targetY: targetPt.y,
      durationSec,
      afterGlass: acc.startTime <= acc.postGlassWindowUntil,
    });

    const originZone = classifyCourtZone(acc.startCourt.x, acc.startCourt.y);
    const targetZone = classifyCourtZone(targetPt.x, targetPt.y);

    return {
      id: this.nextId++,
      timeSec: endTime,
      shotType: result.shotType,
      speedKmh: acc.maxSpeedKmh,
      peakHeightM: acc.maxHeightM,
      netClearanceM: acc.netClearanceM,
      direction: acc.prevVy > 0 ? 'Far -> Near' : 'Near -> Far',
      originArea: originZone.label,
      targetArea: targetZone.label,
      confidence: result.confidence,
    };
  }

  private classifyFeatures(f: {
    speedKmh: number;
    peakHeightM: number;
    netClearanceM: number | null;
    originY: number;
    targetY: number;
    durationSec: number;
    afterGlass: boolean;
  }): { shotType: ShotType; confidence: number } {
    const distFromNetOrigin = Math.abs(f.originY - 10);
    const distFromNetTarget = Math.abs(f.targetY - 10);
    const netClear = f.netClearanceM ?? Math.max(0.2, f.peakHeightM - 0.88);

    // 1. Smash / Remate: explosive speed + downward attack
    if (f.speedKmh >= 84) {
      return { shotType: 'Smash', confidence: 0.91 };
    }

    // 2. Bajada: fast counter-attack shortly after glass wall rebound
    if (f.afterGlass && f.speedKmh >= 58) {
      return { shotType: 'Bajada', confidence: 0.86 };
    }

    // 3. Lob: high net clearance + deep target zone + moderate speed
    if ((netClear >= 1.45 || f.peakHeightM >= 2.5) && f.speedKmh <= 66 && distFromNetTarget >= 5.0) {
      return { shotType: 'Lob', confidence: 0.88 };
    }

    // 4. Bandeja: controlled overhead from mid/transition court landing deep
    if (
      distFromNetOrigin >= 2.5 &&
      distFromNetOrigin <= 7.0 &&
      f.speedKmh >= 48 &&
      f.speedKmh < 84 &&
      f.peakHeightM >= 1.55
    ) {
      return { shotType: 'Bandeja', confidence: 0.84 };
    }

    // 5. Volley: struck near the net with flat trajectory
    if (distFromNetOrigin <= 4.5 && netClear <= 1.15 && f.speedKmh >= 44) {
      return { shotType: 'Volley', confidence: 0.85 };
    }

    // 6. Chiquita: soft low-arc touch dropping into opponent service box
    if (f.speedKmh < 44 && distFromNetTarget <= 5.5 && netClear <= 0.85) {
      return { shotType: 'Chiquita', confidence: 0.79 };
    }

    // 7. Default baseline rally Drive
    return { shotType: 'Drive', confidence: 0.78 };
  }
}
