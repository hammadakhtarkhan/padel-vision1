import type { BallDetection } from '../../cv/ballDetector';
import { applyHomography, type HomographyMatrix, type Point2D } from '../../cv/homography';
import type { LiveShotEstimate } from '../../cv/shotClassifier';
import type { TrackedBallState, TrackerMode } from '../../cv/trackers';
import type { TrajectoryForecast } from '../../cv/trajectoryPhysics';
import { CANVAS_H, CANVAS_W, type BounceTrace, type CourtCorners, type OverlaySettings } from './types';

interface OverlayFrame {
  now: number;
  overlays: OverlaySettings;
  trackerMode: TrackerMode;
  calibratingCorners: boolean;
  courtCorners: CourtCorners;
  courtToPixel: HomographyMatrix | null;
  detections: BallDetection[];
  state: TrackedBallState | null;
  trail: Point2D[];
  forecast: TrajectoryForecast;
  bounceTrace: BounceTrace | null;
  speedKmh: number;
  liveShot: LiveShotEstimate | null;
}

/** Draws the enabled analysis layers on top of the current video frame. */
export function drawOverlays(ctx: CanvasRenderingContext2D, frame: OverlayFrame): void {
  const {
    now,
    overlays,
    trackerMode,
    calibratingCorners,
    courtCorners,
    courtToPixel,
    detections,
    state,
    trail,
    forecast,
    bounceTrace,
    speedKmh,
    liveShot,
  } = frame;

  // Draw optional Homography Court Calibration Grid
  if ((overlays.courtGrid || calibratingCorners) && courtToPixel) {
    ctx.save();
    ctx.strokeStyle = calibratingCorners
      ? 'rgba(56, 189, 248, 0.85)'
      : 'rgba(148, 163, 184, 0.45)';
    ctx.lineWidth = calibratingCorners ? 2 : 1;

    for (let xm = 0; xm <= 10; xm += 2.5) {
      const p1 = applyHomography(courtToPixel, { x: xm, y: 0 });
      const p2 = applyHomography(courtToPixel, { x: xm, y: 20 });
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }
    for (let ym = 0; ym <= 20; ym += 5) {
      const p1 = applyHomography(courtToPixel, { x: 0, y: ym });
      const p2 = applyHomography(courtToPixel, { x: 10, y: ym });
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }

    if (calibratingCorners) {
      const labels = ['FL (0,0)', 'FR (10,0)', 'NR (10,20)', 'NL (0,20)'];
      courtCorners.forEach((c, idx) => {
        const cx = c.x * CANVAS_W;
        const cy = c.y * CANVAS_H;
        ctx.beginPath();
        ctx.arc(cx, cy, 8, 0, Math.PI * 2);
        ctx.fillStyle = '#0284c7';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.fillStyle = '#ffffff';
        ctx.fillText(labels[idx], cx + 12, cy + 4);
      });
    }
    ctx.restore();
  }

  // Overlay: Raw CV Detections
  if (overlays.detections) {
    for (const d of detections) {
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(d.x, d.y, d.w, d.h);

      ctx.font = '500 11px "JetBrains Mono", monospace';
      const text = `ball ${d.conf.toFixed(2)}`;
      const tw = ctx.measureText(text).width + 8;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
      ctx.fillRect(d.x, Math.max(0, d.y - 18), tw, 16);
      ctx.fillStyle = '#fef08a';
      ctx.fillText(text, d.x + 4, Math.max(12, d.y - 6));
    }
  }

  // Overlay: Tracked Motion Trail
  if (overlays.trail && trail.length > 1) {
    const pts = trail;
    for (let i = 1; i < pts.length; i++) {
      const alpha = i / pts.length;
      ctx.beginPath();
      ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
      ctx.lineTo(pts[i].x, pts[i].y);
      ctx.strokeStyle = `rgba(163, 230, 53, ${alpha * 0.9})`;
      ctx.lineWidth = 1.5 + alpha * 2.5;
      ctx.lineCap = 'round';
      ctx.stroke();
    }
  }

  // Overlay: Predicted Court Area Polygon + Pre-Bounce & Post-Bounce Trajectories
  // 1. Predicted Landing Court Zone Highlight
  if (overlays.courtArea && forecast.predictedCourtZone) {
    const z = forecast.predictedCourtZone;
    const pts = z.cornersPixels;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    ctx.lineTo(pts[1].x, pts[1].y);
    ctx.lineTo(pts[2].x, pts[2].y);
    ctx.lineTo(pts[3].x, pts[3].y);
    ctx.closePath();
    ctx.fillStyle = z.inBounds
      ? 'rgba(245, 158, 11, 0.14)'
      : 'rgba(244, 63, 94, 0.16)';
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = z.inBounds
      ? 'rgba(251, 191, 36, 0.72)'
      : 'rgba(251, 113, 133, 0.78)';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();
  }

  // 2. Pre-Bounce Incoming Ball Trajectory (sky blue dashed)
  if (overlays.preBounce && forecast.preBouncePixels.length > 1) {
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([6, 5]);
    forecast.preBouncePixels.forEach((p, idx) => {
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.restore();
  }

  // 3. Post-Bounce Rebound Trajectory (amber dashed arc after bounce)
  if (overlays.postBounce && forecast.postBouncePixels.length > 1) {
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    forecast.postBouncePixels.forEach((p, idx) => {
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.restore();
  }

  // 4. Captured Actual Bounce Point + Live Post-Bounce Trajectory Arc
  const activeTrace = bounceTrace;
  if (overlays.postBounce && activeTrace && now < activeTrace.expiresAtMs) {
    const fade = Math.max(0.2, (activeTrace.expiresAtMs - now) / 2200);
    ctx.save();
    if (activeTrace.postArcPx.length > 1) {
      ctx.beginPath();
      activeTrace.postArcPx.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.strokeStyle = `rgba(251, 191, 36, ${fade * 0.92})`;
      ctx.lineWidth = 2.6;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(activeTrace.bouncePx.x, activeTrace.bouncePx.y, 9, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(251, 191, 36, ${fade})`;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  // 5. Primary Predicted Bounce Target & Court Area Callout
  if (overlays.bounceMarkers && forecast.predictedBounce) {
    const b = forecast.predictedBounce;
    const color =
      b.surface === 'ground'
        ? '#f59e0b'
        : b.surface === 'back-glass'
        ? '#38bdf8'
        : '#fb7185';
    ctx.save();
    ctx.beginPath();
    ctx.arc(b.pixelX, b.pixelY, 11, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(b.pixelX, b.pixelY, 3.8, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();

    const tag = `${b.surface.toUpperCase()} · ${b.courtAreaLabel} (${b.courtX.toFixed(1)}m, ${b.courtY.toFixed(1)}m)`;
    ctx.font = '600 11px "JetBrains Mono", monospace';
    const tw = ctx.measureText(tag).width + 10;
    const lx = Math.max(8, Math.min(CANVAS_W - tw - 8, b.pixelX + 14));
    const ly = Math.max(20, Math.min(CANVAS_H - 12, b.pixelY - 8));
    ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
    ctx.fillRect(lx, ly - 13, tw, 18);
    ctx.fillStyle = color;
    ctx.fillText(tag, lx + 5, ly);
    ctx.restore();
  }

  // 6. Secondary Predicted Glass Wall Rebound Ring
  if (overlays.bounceMarkers && forecast.secondaryWallBounce) {
    const sb = forecast.secondaryWallBounce;
    ctx.save();
    ctx.beginPath();
    ctx.arc(sb.pixelX, sb.pixelY, 8, 0, Math.PI * 2);
    ctx.strokeStyle = '#fb7185';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  // Overlay: Active Tracker Reticle
  if (overlays.trackerReticle && state) {
    const ringColor = state.predicted ? '#fb923c' : '#a3e635';
    ctx.beginPath();
    ctx.arc(state.cx, state.cy, 10, 0, Math.PI * 2);
    ctx.strokeStyle = ringColor;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.font = '600 11px "JetBrains Mono", monospace';
    const label = `ID:${state.trackId} ${state.predicted ? 'PRED' : 'MEAS'}`;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
    ctx.fillRect(state.cx + 13, state.cy - 9, 88, 17);
    ctx.fillStyle = ringColor;
    ctx.fillText(label, state.cx + 17, state.cy + 3);
  }

  // Overlay: Speed & Tracker HUD on Video Corner
  if (overlays.speedHud) {
    const hudText = `Speed ${speedKmh.toFixed(1)} km/h · ${
      trackerMode === 'kalman' ? 'Kalman' : 'ByteTrack'
    }`;
    ctx.save();
    ctx.font = '600 12px "JetBrains Mono", monospace';
    const hudW = ctx.measureText(hudText).width + 20;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
    ctx.fillRect(14, 14, hudW, 26);
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(hudText, 24, 31);
    ctx.restore();
  }

  // Overlay: Live Shot Classification & Net Clearance HUD (top-right corner)
  if (overlays.shotHud && liveShot) {
    const netText =
      liveShot.netClearanceM !== null
        ? ` · Net ${liveShot.netClearanceM >= 0 ? '+' : ''}${liveShot.netClearanceM.toFixed(2)}m`
        : '';
    const shotText = `Shot: ${liveShot.shotType.toUpperCase()}${netText}`;
    ctx.save();
    ctx.font = '600 12px "JetBrains Mono", monospace';
    const shotW = ctx.measureText(shotText).width + 20;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.80)';
    ctx.fillRect(CANVAS_W - shotW - 14, 14, shotW, 26);
    ctx.fillStyle = '#bef264';
    ctx.fillText(shotText, CANVAS_W - shotW - 4, 31);
    ctx.restore();
  }
}
