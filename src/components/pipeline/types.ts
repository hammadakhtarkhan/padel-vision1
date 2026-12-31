import type { DetectionMode } from '../../cv/ballDetector';
import type { Point2D } from '../../cv/homography';
import type { LiveShotEstimate } from '../../cv/shotClassifier';
import type { TrackedBallState } from '../../cv/trackers';
import type { BounceSurface, PredictedBounce } from '../../cv/trajectoryPhysics';

/** Internal processing resolution; uploaded videos are letterboxed into it. */
export const CANVAS_W = 960;
export const CANVAS_H = 540;

/** 'ai' plays back the detections of a finished video analysis. */
export type BallSource = DetectionMode | 'ai';

export type CourtCorners = [Point2D, Point2D, Point2D, Point2D];

export interface OverlaySettings {
  detections: boolean;
  trackerReticle: boolean;
  trail: boolean;
  preBounce: boolean;
  postBounce: boolean;
  bounceMarkers: boolean;
  courtArea: boolean;
  courtGrid: boolean;
  speedHud: boolean;
  shotHud: boolean;
}

export const DEFAULT_OVERLAYS: OverlaySettings = {
  detections: true,
  trackerReticle: true,
  trail: true,
  preBounce: true,
  postBounce: true,
  bounceMarkers: true,
  courtArea: true,
  courtGrid: false,
  speedHud: true,
  shotHud: true,
};

/** The last detected bounce and the ball's path since, shown fading out. */
export interface BounceTrace {
  expiresAtMs: number;
  bouncePx: Point2D;
  surface: BounceSurface;
  areaLabel: string;
  postArcPx: Point2D[];
}

export interface PipelineTelemetry {
  frameIndex: number;
  fps: number;
  speedKmh: number;
  peakSpeedKmh: number;
  avgSpeedKmh: number;
  detectionsCount: number;
  trackerState: TrackedBallState | null;
  ballCourtPos: Point2D | null;
  predictedBounce: PredictedBounce | null;
  trackerErrorPx: number | null;
  maePx: number | null;
  liveShot: LiveShotEstimate | null;
  netClearanceM: number | null;
}
