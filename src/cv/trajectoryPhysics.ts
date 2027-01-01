import { BALL_RADIUS_M, FLOOR_GAIN, flyFor, GLASS_GAIN, type FlightState } from './ballFlight';
import { projectPoint, type ProjectionMatrix } from './camera';
import {
  applyHomography,
  PADEL_COURT_LENGTH_M,
  PADEL_COURT_WIDTH_M,
  PADEL_GLASS_END_HEIGHT_M,
  PADEL_GLASS_SIDE_WALL_LEN_M,
  type HomographyMatrix,
  type Point2D,
} from './homography';

export type BounceSurface = 'ground' | 'back-glass' | 'side-glass';

export interface CourtZonePolygon {
  id: string;
  label: string;
  inBounds: boolean;
  cornersMeters: [Point2D, Point2D, Point2D, Point2D];
  cornersPixels: [Point2D, Point2D, Point2D, Point2D];
}

export interface PredictedBounce {
  surface: BounceSurface;
  courtX: number;
  courtY: number;
  pixelX: number;
  pixelY: number;
  timeToImpactSec: number;
  confidence: number;
  courtAreaLabel: string;
  inBounds: boolean;
}

export interface TrajectoryForecast {
  preBouncePixels: Point2D[];
  postBouncePixels: Point2D[];
  preBounceCourt: Point2D[];
  postBounceCourt: Point2D[];
  predictedBounce: PredictedBounce | null;
  secondaryWallBounce: PredictedBounce | null;
  predictedCourtZone: CourtZonePolygon | null;
}

export interface HeatmapSummary {
  cols: number;
  rows: number;
  cells: number[][]; // rows (20m) x cols (10m), normalized [0..1]
  maxRaw: number;
  farHalfPct: number;
  nearHalfPct: number;
}

/**
 * Generates a 10x20m (1m x 1m resolution) Gaussian-smoothed bounce density heatmap.
 */
export function buildCourtHeatmapGrid(
  bounces: Array<{ courtX: number; courtY: number }>
): HeatmapSummary {
  const cols = 10;
  const rows = 20;
  const raw: number[][] = Array.from({ length: rows }, () => Array(cols).fill(0));

  let farCount = 0;
  let nearCount = 0;

  for (const b of bounces) {
    if (b.courtY < 10) farCount++;
    else nearCount++;

    for (let r = 0; r < rows; r++) {
      const cy = r + 0.5;
      const dy = cy - b.courtY;
      if (Math.abs(dy) > 2.6) continue;
      for (let c = 0; c < cols; c++) {
        const cx = c + 0.5;
        const dx = cx - b.courtX;
        if (Math.abs(dx) > 2.6) continue;
        const dist2 = dx * dx + dy * dy;
        raw[r][c] += Math.exp(-dist2 / 1.45);
      }
    }
  }

  let maxRaw = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (raw[r][c] > maxRaw) maxRaw = raw[r][c];
    }
  }

  const cells = raw.map((row) =>
    row.map((v) => (maxRaw > 0.001 ? Math.min(1, v / maxRaw) : 0))
  );

  const total = farCount + nearCount;
  return {
    cols,
    rows,
    cells,
    maxRaw,
    farHalfPct: total > 0 ? Math.round((farCount / total) * 100) : 0,
    nearHalfPct: total > 0 ? Math.round((nearCount / total) * 100) : 0,
  };
}

/**
 * Classifies a (courtX, courtY) coordinate on the 10m x 20m padel court
 * into its official tactical zone and returns the zone's boundary polygon in meters.
 */
export function classifyCourtZone(
  courtX: number,
  courtY: number
): { id: string; label: string; inBounds: boolean; cornersMeters: [Point2D, Point2D, Point2D, Point2D] } {
  const xClamped = Math.max(0, Math.min(PADEL_COURT_WIDTH_M, courtX));
  const yClamped = Math.max(0, Math.min(PADEL_COURT_LENGTH_M, courtY));
  const inBounds =
    courtX >= -0.15 &&
    courtX <= PADEL_COURT_WIDTH_M + 0.15 &&
    courtY >= -0.15 &&
    courtY <= PADEL_COURT_LENGTH_M + 0.15;

  const side = xClamped < 5 ? 'Left' : 'Right';
  const x0 = xClamped < 5 ? 0 : 5;
  const x1 = xClamped < 5 ? 5 : 10;

  let bandId = 'far-deep';
  let bandLabel = 'Far Deep';
  let y0 = 0;
  let y1 = 3.05;

  if (yClamped < 3.05) {
    bandId = 'far-deep';
    bandLabel = 'Far Backcourt';
    y0 = 0;
    y1 = 3.05;
  } else if (yClamped < 10) {
    bandId = 'far-service';
    bandLabel = 'Far Service Box';
    y0 = 3.05;
    y1 = 10;
  } else if (yClamped < 16.95) {
    bandId = 'near-service';
    bandLabel = 'Near Service Box';
    y0 = 10;
    y1 = 16.95;
  } else {
    bandId = 'near-deep';
    bandLabel = 'Near Backcourt';
    y0 = 16.95;
    y1 = 20;
  }

  return {
    id: `${bandId}-${side.toLowerCase()}`,
    label: inBounds ? `${bandLabel} (${side})` : 'Out of Bounds',
    inBounds,
    cornersMeters: [
      { x: x0, y: y0 },
      { x: x1, y: y0 },
      { x: x1, y: y1 },
      { x: x0, y: y1 },
    ],
  };
}

export const EMPTY_FORECAST: TrajectoryForecast = {
  preBouncePixels: [],
  postBouncePixels: [],
  preBounceCourt: [],
  postBounceCourt: [],
  predictedBounce: null,
  secondaryWallBounce: null,
  predictedCourtZone: null,
};

const FORECAST_SEC = 1.6;
const POST_BOUNCE_SEC = 0.6;
const FORECAST_STEP_SEC = 1 / 60;

/**
 * Flies the estimated 3D ball state forward and reports:
 * 1. The arc down to the first impact (floor, back glass or side glass)
 * 2. Where that impact lands, with the court zone around it
 * 3. The rebound afterwards, including a following glass contact
 */
export function forecastFlight(
  state: FlightState,
  camera: ProjectionMatrix,
  courtToPixel: HomographyMatrix
): TrajectoryForecast {
  const preBouncePixels: Point2D[] = [projectPoint(camera, state.position)];
  const postBouncePixels: Point2D[] = [];
  const preBounceCourt: Point2D[] = [{ x: state.position.x, y: state.position.y }];
  const postBounceCourt: Point2D[] = [];
  let predictedBounce: PredictedBounce | null = null;
  let secondaryWallBounce: PredictedBounce | null = null;

  let ball = { position: state.position, velocity: state.velocity };
  const relativeSpeedError = state.speedSigmaMps / Math.max(1, state.speedMps);
  const confidence = Math.max(0.2, Math.min(0.95, 0.95 - relativeSpeedError));

  for (let t = FORECAST_STEP_SEC; t <= FORECAST_SEC; t += FORECAST_STEP_SEC) {
    if (predictedBounce && t - predictedBounce.timeToImpactSec > POST_BOUNCE_SEC) break;
    ball = flyFor(ball.position, ball.velocity, FORECAST_STEP_SEC);
    const { position: p, velocity: v } = ball;
    const fromEnd = Math.min(p.y, PADEL_COURT_LENGTH_M - p.y);
    const underGlassTop = p.z <= PADEL_GLASS_END_HEIGHT_M;
    const inWidth = p.x >= 0 && p.x <= PADEL_COURT_WIDTH_M;

    let surface: BounceSurface | null = null;
    if (p.z <= BALL_RADIUS_M && v.z < 0) {
      surface = 'ground';
      p.z = BALL_RADIUS_M;
      v.x *= FLOOR_GAIN[0];
      v.y *= FLOOR_GAIN[1];
      v.z *= FLOOR_GAIN[2];
    } else if (underGlassTop && inWidth && ((p.y <= 0 && v.y < 0) || (p.y >= PADEL_COURT_LENGTH_M && v.y > 0))) {
      surface = 'back-glass';
      p.y = p.y <= 0 ? 0 : PADEL_COURT_LENGTH_M;
      v.y *= -GLASS_GAIN;
    } else if (
      underGlassTop &&
      fromEnd >= 0 &&
      fromEnd <= PADEL_GLASS_SIDE_WALL_LEN_M &&
      ((p.x <= 0 && v.x < 0) || (p.x >= PADEL_COURT_WIDTH_M && v.x > 0))
    ) {
      surface = 'side-glass';
      p.x = p.x <= 0 ? 0 : PADEL_COURT_WIDTH_M;
      v.x *= -GLASS_GAIN;
    }

    const pixel = projectPoint(camera, p);
    const court = { x: p.x, y: p.y };
    if (surface) {
      const zone = classifyCourtZone(p.x, p.y);
      const suffix = surface === 'ground' ? '' : surface === 'back-glass' ? ' · Back Glass' : ' · Side Glass';
      const bounce: PredictedBounce = {
        surface,
        courtX: p.x,
        courtY: p.y,
        pixelX: pixel.x,
        pixelY: pixel.y,
        timeToImpactSec: t,
        confidence,
        courtAreaLabel: `${zone.label}${suffix}`,
        inBounds: zone.inBounds,
      };
      if (!predictedBounce) {
        predictedBounce = bounce;
        preBouncePixels.push(pixel);
        preBounceCourt.push(court);
      } else if (!secondaryWallBounce && surface !== 'ground') {
        secondaryWallBounce = bounce;
      }
    }
    if (predictedBounce) {
      postBouncePixels.push(pixel);
      postBounceCourt.push(court);
    } else {
      preBouncePixels.push(pixel);
      preBounceCourt.push(court);
    }
  }

  let predictedCourtZone: CourtZonePolygon | null = null;
  if (predictedBounce) {
    const z = classifyCourtZone(predictedBounce.courtX, predictedBounce.courtY);
    const [a, b, c, d] = z.cornersMeters;
    predictedCourtZone = {
      ...z,
      cornersPixels: [
        applyHomography(courtToPixel, a),
        applyHomography(courtToPixel, b),
        applyHomography(courtToPixel, c),
        applyHomography(courtToPixel, d),
      ],
    };
  }

  return {
    preBouncePixels,
    postBouncePixels,
    preBounceCourt,
    postBounceCourt,
    predictedBounce,
    secondaryWallBounce,
    predictedCourtZone,
  };
}
