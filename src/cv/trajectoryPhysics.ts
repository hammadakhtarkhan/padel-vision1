import {
  applyHomography,
  PADEL_COURT_LENGTH_M,
  PADEL_COURT_WIDTH_M,
  PADEL_GLASS_SIDE_WALL_LEN_M,
  type HomographyMatrix,
  type Point2D,
} from './homography';

export type BounceSurface = 'ground' | 'back-glass' | 'side-glass';

export interface CourtSample {
  t: number;        // seconds
  px: number;       // pixel x
  py: number;       // pixel y
  courtX: number;   // meters [0..10]
  courtY: number;   // meters [0..20]
  estZ: number;     // estimated elevation meters
}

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
  speedKmh: number;
  velocityCourtMps: { vx: number; vy: number };
  netClearanceM: number | null;
  peakArcHeightM: number;
  preBouncePixels: Point2D[];
  postBouncePixels: Point2D[];
  futurePixels: Point2D[];
  preBounceCourt: Point2D[];
  postBounceCourt: Point2D[];
  futureCourt: Point2D[];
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

/**
 * Isolates the latest smooth ballistic segment (after the most recent shot hit or bounce inflection)
 * so velocity and curvature fits are never polluted by pre-bounce samples.
 */
function extractLatestSmoothSegment(history: CourtSample[]): CourtSample[] {
  if (history.length <= 3) return history;
  let startIdx = Math.max(0, history.length - 10);

  for (let i = history.length - 2; i >= startIdx + 1; i--) {
    const dt1 = Math.max(0.008, history[i].t - history[i - 1].t);
    const dt2 = Math.max(0.008, history[i + 1].t - history[i].t);
    const vx1 = (history[i].px - history[i - 1].px) / dt1;
    const vy1 = (history[i].py - history[i - 1].py) / dt1;
    const vx2 = (history[i + 1].px - history[i].px) / dt2;
    const vy2 = (history[i + 1].py - history[i].py) / dt2;

    const mag1 = Math.hypot(vx1, vy1);
    const mag2 = Math.hypot(vx2, vy2);
    if (mag1 > 35 && mag2 > 35) {
      const dot = (vx1 * vx2 + vy1 * vy2) / (mag1 * mag2);
      // Sharp reversal (bounce or racket strike)
      if (dot < 0.25 || (vy1 > 40 && vy2 < -40)) {
        startIdx = i;
        break;
      }
    }
  }

  return history.slice(startIdx);
}

/**
 * Fits recent tracked motion (post-inflection) and predicts:
 * 1. Pre-bounce ballistic arc down to Ground / Back Glass / Side Glass
 * 2. Exact landing coordinates & highlighted court area polygon
 * 3. Post-bounce rebound trajectory (and secondary glass wall reflection)
 */
export function predictTrajectoryAndBounces(
  history: CourtSample[],
  pixelToCourt: HomographyMatrix | null,
  courtToPixel: HomographyMatrix | null
): TrajectoryForecast {
  const empty: TrajectoryForecast = {
    speedKmh: 0,
    velocityCourtMps: { vx: 0, vy: 0 },
    netClearanceM: null,
    peakArcHeightM: 0,
    preBouncePixels: [],
    postBouncePixels: [],
    futurePixels: [],
    preBounceCourt: [],
    postBounceCourt: [],
    futureCourt: [],
    predictedBounce: null,
    secondaryWallBounce: null,
    predictedCourtZone: null,
  };

  if (history.length < 3 || !pixelToCourt || !courtToPixel) {
    return empty;
  }

  const recent = extractLatestSmoothSegment(history);
  const n = recent.length;
  if (n < 2) return empty;

  const latest = recent[n - 1];
  const prev = recent[Math.max(0, n - Math.min(4, n))];
  const dtSpan = Math.max(0.025, latest.t - prev.t);

  // Court-plane velocity (m/s), clamped to realistic padel ball speeds (<= 158 km/h)
  let vxCourt = (latest.courtX - prev.courtX) / dtSpan;
  let vyCourt = (latest.courtY - prev.courtY) / dtSpan;
  const rawSpeedMps = Math.hypot(vxCourt, vyCourt);
  const clampedSpeedMps = Math.min(44, rawSpeedMps);
  if (rawSpeedMps > 0.01) {
    const scale = clampedSpeedMps / rawSpeedMps;
    vxCourt *= scale;
    vyCourt *= scale;
  }
  const speedKmh = clampedSpeedMps * 3.6;

  // Pixel velocity & vertical gravitational curvature
  const vxPx = (latest.px - prev.px) / dtSpan;
  const vyPx = (latest.py - prev.py) / dtSpan;

  let ayPx = 560;
  if (n >= 4) {
    const mid = recent[Math.floor(n / 2)];
    const dt1 = Math.max(0.016, mid.t - recent[0].t);
    const dt2 = Math.max(0.016, latest.t - mid.t);
    const vy1 = (mid.py - recent[0].py) / dt1;
    const vy2 = (latest.py - mid.py) / dt2;
    const rawAy = (vy2 - vy1) / Math.max(0.025, (dt1 + dt2) * 0.5);
    if (rawAy > 80 && rawAy < 1900) {
      ayPx = rawAy;
    }
  }

  const preBouncePixels: Point2D[] = [{ x: latest.px, y: latest.py }];
  const postBouncePixels: Point2D[] = [];
  const futurePixels: Point2D[] = [{ x: latest.px, y: latest.py }];

  const preBounceCourt: Point2D[] = [{ x: latest.courtX, y: latest.courtY }];
  const postBounceCourt: Point2D[] = [];
  const futureCourt: Point2D[] = [{ x: latest.courtX, y: latest.courtY }];

  let simCx = latest.courtX;
  let simCy = latest.courtY;
  let simVxC = vxCourt;
  let simVyC = vyCourt;

  let simPx = latest.px;
  let simPy = latest.py;
  let simVxP = vxPx;
  let simVyP = vyPx;

  let predictedBounce: PredictedBounce | null = null;
  let secondaryWallBounce: PredictedBounce | null = null;

  const stepDt = 1 / 60;
  const totalSteps = 54; // ~0.90s forward horizon covering pre-bounce + post-bounce rebound
  const eGround = 0.74;
  const eGlass = 0.80;
  const drag = 0.994;

  // Estimate height & vertical velocity from pixel vertical trend + court depth speed
  let estHeightM = Math.max(0.18, Math.min(3.4, Math.abs(vyCourt) * 0.08 + 0.42));
  let estVz =
    vyPx < 0
      ? Math.min(6.8, Math.abs(vyPx) * 0.013)
      : -Math.max(1.1, Math.min(5.8, Math.abs(vyPx) * 0.011));

  let hasBounced = false;
  let peakArcHeightM = estHeightM;
  let netClearanceM: number | null = null;
  let prevSimCy = simCy;

  for (let s = 1; s <= totalSteps; s++) {
    const tElapsed = s * stepDt;

    simVxC *= drag;
    simVyC *= drag;
    simCx += simVxC * stepDt;
    simCy += simVyC * stepDt;

    estVz -= 9.81 * stepDt;
    estHeightM += estVz * stepDt;
    if (estHeightM > peakArcHeightM) peakArcHeightM = estHeightM;

    if (
      netClearanceM === null &&
      ((prevSimCy < 10 && simCy >= 10) || (prevSimCy > 10 && simCy <= 10))
    ) {
      netClearanceM = Math.max(-0.2, estHeightM - 0.88);
    }
    prevSimCy = simCy;

    simVxP *= 0.993;
    simVyP += ayPx * stepDt;
    simPx += simVxP * stepDt;
    simPy += simVyP * stepDt;

    // 1. Ground bounce detection (z <= 0)
    if (!hasBounced && estHeightM <= 0) {
      hasBounced = true;
      estHeightM = 0.02;
      estVz = Math.max(2.2, Math.abs(estVz) * eGround);

      const inCourtWindow =
        simCx >= -2.5 &&
        simCx <= PADEL_COURT_WIDTH_M + 2.5 &&
        simCy >= -2.5 &&
        simCy <= PADEL_COURT_LENGTH_M + 2.5;

      if (inCourtWindow) {
        const floorPx = applyHomography(courtToPixel, { x: simCx, y: simCy });
        // Blend simPx/simPy toward floor projection when inside calibrated court
        simPx = simPx * 0.5 + floorPx.x * 0.5;
        simPy = simPy * 0.5 + floorPx.y * 0.5;
      }

      // Post-bounce rebound velocity (upward in screen space = negative vyP, slight forward friction)
      simVxP *= 0.91;
      simVyP = -Math.max(95, Math.abs(simVyP) * 0.68);
      simVxC *= 0.92;
      simVyC *= 0.92;

      const zone = classifyCourtZone(simCx, simCy);
      predictedBounce = {
        surface: 'ground',
        courtX: Math.max(0, Math.min(PADEL_COURT_WIDTH_M, simCx)),
        courtY: Math.max(0, Math.min(PADEL_COURT_LENGTH_M, simCy)),
        pixelX: simPx,
        pixelY: simPy,
        timeToImpactSec: tElapsed,
        confidence: Math.min(0.95, 0.62 + n * 0.04),
        courtAreaLabel: zone.label,
        inBounds: zone.inBounds,
      };

      preBouncePixels.push({ x: simPx, y: simPy });
      preBounceCourt.push({
        x: Math.max(0, Math.min(PADEL_COURT_WIDTH_M, simCx)),
        y: Math.max(0, Math.min(PADEL_COURT_LENGTH_M, simCy)),
      });
      postBouncePixels.push({ x: simPx, y: simPy });
      postBounceCourt.push({
        x: Math.max(0, Math.min(PADEL_COURT_WIDTH_M, simCx)),
        y: Math.max(0, Math.min(PADEL_COURT_LENGTH_M, simCy)),
      });
    }

    // 2. Back glass wall rebound (Y = 0 or Y = 20m)
    if (simCy <= 0.12 || simCy >= PADEL_COURT_LENGTH_M - 0.12) {
      const hitY = simCy <= 0.12 ? 0 : PADEL_COURT_LENGTH_M;
      const hitX = Math.max(0, Math.min(PADEL_COURT_WIDTH_M, simCx));
      const wallPx = applyHomography(courtToPixel, { x: hitX, y: hitY });
      const zone = classifyCourtZone(hitX, hitY);

      const bounceObj: PredictedBounce = {
        surface: 'back-glass',
        courtX: hitX,
        courtY: hitY,
        pixelX: wallPx.x,
        pixelY: wallPx.y - Math.max(18, Math.min(60, estHeightM * 26)),
        timeToImpactSec: tElapsed,
        confidence: 0.82,
        courtAreaLabel: `${zone.label} · Back Glass`,
        inBounds: true,
      };

      if (!predictedBounce) {
        predictedBounce = bounceObj;
        hasBounced = true;
        postBouncePixels.push({ x: simPx, y: simPy });
        postBounceCourt.push({ x: hitX, y: hitY });
      } else if (!secondaryWallBounce) {
        secondaryWallBounce = bounceObj;
      }

      simVyC = -simVyC * eGlass;
      simCy = hitY + (hitY === 0 ? 0.18 : -0.18);
      simVyP = -simVyP * eGlass;
    }

    // 3. Side glass wall rebound (within 4m of back corners)
    const inSideGlassZone =
      simCy <= PADEL_GLASS_SIDE_WALL_LEN_M ||
      simCy >= PADEL_COURT_LENGTH_M - PADEL_GLASS_SIDE_WALL_LEN_M;

    if (inSideGlassZone && (simCx <= 0.12 || simCx >= PADEL_COURT_WIDTH_M - 0.12)) {
      const hitX = simCx <= 0.12 ? 0 : PADEL_COURT_WIDTH_M;
      const hitY = Math.max(0, Math.min(PADEL_COURT_LENGTH_M, simCy));
      const wallPx = applyHomography(courtToPixel, { x: hitX, y: hitY });
      const zone = classifyCourtZone(hitX, hitY);

      const bounceObj: PredictedBounce = {
        surface: 'side-glass',
        courtX: hitX,
        courtY: hitY,
        pixelX: wallPx.x,
        pixelY: wallPx.y - Math.max(16, Math.min(55, estHeightM * 24)),
        timeToImpactSec: tElapsed,
        confidence: 0.78,
        courtAreaLabel: `${zone.label} · Side Glass`,
        inBounds: true,
      };

      if (!predictedBounce) {
        predictedBounce = bounceObj;
        hasBounced = true;
        postBouncePixels.push({ x: simPx, y: simPy });
        postBounceCourt.push({ x: hitX, y: hitY });
      } else if (!secondaryWallBounce) {
        secondaryWallBounce = bounceObj;
      }

      simVxC = -simVxC * eGlass;
      simCx = hitX + (hitX === 0 ? 0.18 : -0.18);
      simVxP = -simVxP * eGlass;
    }

    const courtPt = {
      x: Math.max(-0.8, Math.min(PADEL_COURT_WIDTH_M + 0.8, simCx)),
      y: Math.max(-0.8, Math.min(PADEL_COURT_LENGTH_M + 0.8, simCy)),
    };
    const pxPt = { x: simPx, y: simPy };

    futurePixels.push(pxPt);
    futureCourt.push(courtPt);

    if (!hasBounced) {
      preBouncePixels.push(pxPt);
      preBounceCourt.push(courtPt);
    } else {
      postBouncePixels.push(pxPt);
      postBounceCourt.push(courtPt);
    }
  }

  let predictedCourtZone: CourtZonePolygon | null = null;
  if (predictedBounce) {
    const z = classifyCourtZone(predictedBounce.courtX, predictedBounce.courtY);
    predictedCourtZone = {
      id: z.id,
      label: z.label,
      inBounds: z.inBounds,
      cornersMeters: z.cornersMeters,
      cornersPixels: [
        applyHomography(courtToPixel, z.cornersMeters[0]),
        applyHomography(courtToPixel, z.cornersMeters[1]),
        applyHomography(courtToPixel, z.cornersMeters[2]),
        applyHomography(courtToPixel, z.cornersMeters[3]),
      ],
    };
  }

  return {
    speedKmh,
    velocityCourtMps: { vx: vxCourt, vy: vyCourt },
    netClearanceM,
    peakArcHeightM,
    preBouncePixels,
    postBouncePixels,
    futurePixels,
    preBounceCourt,
    postBounceCourt,
    futureCourt,
    predictedBounce,
    secondaryWallBounce,
    predictedCourtZone,
  };
}
