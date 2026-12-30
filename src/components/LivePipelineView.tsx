import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Crosshair,
  Download,
  Film,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from 'lucide-react';
import {
  PixelBallDetector,
  type BallDetection,
  type DetectionMode,
} from '../cv/ballDetector';
import { BallFlightEstimator, type FlightState } from '../cv/ballFlight';
import { projectPoint, recoverCamera } from '../cv/camera';
import {
  applyHomography,
  buildCourtHomographies,
  DEFAULT_NORMALIZED_COURT_CORNERS,
  PADEL_COURT_LENGTH_M,
  PADEL_COURT_WIDTH_M,
  type Point2D,
} from '../cv/homography';
import {
  PadelRallyVideoSynthesizer,
  RALLY_SCENARIOS,
  recordSampleRallyWebm,
  type RallyScenarioId,
} from '../cv/padelRallyRenderer';
import {
  ByteTrackBallTracker,
  KalmanBallTracker,
  type TrackedBallState,
  type TrackerMode,
} from '../cv/trackers';
import {
  buildCourtHeatmapGrid,
  classifyCourtZone,
  EMPTY_FORECAST,
  forecastFlight,
  type CourtZonePolygon,
  type PredictedBounce,
  type TrajectoryForecast,
} from '../cv/trajectoryPhysics';
import {
  ShotClassifier,
  type ClassifiedShotEvent,
  type LiveShotEstimate,
} from '../cv/shotClassifier';
import { CourtMinimap, type LoggedBounceEvent } from './CourtMinimap';
import { triggerBlobDownload } from '../utils/zipExport';

const CANVAS_W = 960;
const CANVAS_H = 540;
const MAX_LOGGED_EVENTS = 500;
/** Speeds are only shown (or counted as peak) once their relative error is below these. */
const SHOWN_SPEED_ERROR = 0.3;
const PEAK_SPEED_ERROR = 0.2;

interface PipelineTelemetry {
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

export function LivePipelineView() {
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoElemRef = useRef<HTMLVideoElement | null>(null);
  const videoBufferCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [sourceMode, setSourceMode] = useState<'synthetic' | 'uploaded'>('synthetic');
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null);
  const [uploadedName, setUploadedName] = useState<string>('');
  const [scenario, setScenario] = useState<RallyScenarioId>('bandeja-glass');
  const [isPlaying, setIsPlaying] = useState(true);
  const [trackerMode, setTrackerMode] = useState<TrackerMode>('kalman');
  const [detectionMode, setDetectionMode] = useState<DetectionMode>('hybrid');
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoError, setVideoError] = useState<string | null>(null);

  const [showDetections, setShowDetections] = useState(true);
  const [showTrackerReticle, setShowTrackerReticle] = useState(true);
  const [showTrail, setShowTrail] = useState(true);
  const [showPreBounce, setShowPreBounce] = useState(true);
  const [showPostBounce, setShowPostBounce] = useState(true);
  const [showBounceMarkers, setShowBounceMarkers] = useState(true);
  const [showCourtArea, setShowCourtArea] = useState(true);
  const [showCourtGrid, setShowCourtGrid] = useState(false);
  const [showSpeedHud, setShowSpeedHud] = useState(true);
  const [showShotHud, setShowShotHud] = useState(true);
  const [calibratingCorners, setCalibratingCorners] = useState(false);
  const [analyticsTab, setAnalyticsTab] = useState<'bounces' | 'shots'>('bounces');

  const [courtCorners, setCourtCorners] = useState<[Point2D, Point2D, Point2D, Point2D]>(
    DEFAULT_NORMALIZED_COURT_CORNERS
  );
  const draggingCornerIdx = useRef<number | null>(null);

  const [recordingSample, setRecordingSample] = useState(false);
  const [recordProgress, setRecordProgress] = useState(0);

  const [telemetry, setTelemetry] = useState<PipelineTelemetry>({
    frameIndex: 0,
    fps: 30,
    speedKmh: 0,
    peakSpeedKmh: 0,
    avgSpeedKmh: 0,
    detectionsCount: 0,
    trackerState: null,
    ballCourtPos: null,
    predictedBounce: null,
    trackerErrorPx: null,
    maePx: null,
    liveShot: null,
    netClearanceM: null,
  });

  const [trailCourt, setTrailCourt] = useState<Point2D[]>([]);
  const [preBounceCourt, setPreBounceCourt] = useState<Point2D[]>([]);
  const [postBounceCourt, setPostBounceCourt] = useState<Point2D[]>([]);
  const [secondaryWallBounce, setSecondaryWallBounce] = useState<PredictedBounce | null>(null);
  const [predictedCourtZone, setPredictedCourtZone] = useState<CourtZonePolygon | null>(null);
  const [bounceLog, setBounceLog] = useState<LoggedBounceEvent[]>([]);
  const [shotLog, setShotLog] = useState<ClassifiedShotEvent[]>([]);

  // Mutable CV engine instances stored in refs for 60fps loop
  const synthRef = useRef<PadelRallyVideoSynthesizer | null>(null);
  const detectorRef = useRef(new PixelBallDetector());
  const kalmanRef = useRef(new KalmanBallTracker(15));
  const byteTrackRef = useRef(new ByteTrackBallTracker(0.45, 0.16, 16));
  const shotClassifierRef = useRef(new ShotClassifier());
  const pixelTrailRef = useRef<Point2D[]>([]);
  const flightRef = useRef(new BallFlightEstimator());
  const courtTrailRef = useRef<Point2D[]>([]);
  const shownSpeedKmhRef = useRef(0);
  const mediaTimeRef = useRef<number | null>(null);
  const lastSimTimeRef = useRef(-1);
  const lastBounceTraceRef = useRef<{
    expiresAtMs: number;
    bouncePx: Point2D;
    surface: LoggedBounceEvent['surface'];
    areaLabel: string;
    postArcPx: Point2D[];
  } | null>(null);
  const lastVideoTimeRef = useRef(-1);
  const cachedCvRef = useRef<{
    frameImageData: ImageData;
    detections: BallDetection[];
    state: TrackedBallState | null;
    ballCourtPos: Point2D | null;
    forecast: TrajectoryForecast;
    liveShot: LiveShotEstimate | null;
    speedKmh: number;
  } | null>(null);
  const peakSpeedRef = useRef(0);
  const speedSumRef = useRef(0);
  const speedCountRef = useRef(0);
  const frameCounterRef = useRef(0);
  const bounceIdRef = useRef(1);
  const maeSumRef = useRef(0);
  const maeCountRef = useRef(0);

  // Sync config refs for animation loop without restarting RAF
  const configRef = useRef({
    isPlaying,
    trackerMode,
    detectionMode,
    confThreshold,
    showDetections,
    showTrackerReticle,
    showTrail,
    showPreBounce,
    showPostBounce,
    showBounceMarkers,
    showCourtArea,
    showCourtGrid,
    showSpeedHud,
    showShotHud,
    calibratingCorners,
    courtCorners,
    sourceMode,
  });
  configRef.current = {
    isPlaying,
    trackerMode,
    detectionMode,
    confThreshold,
    showDetections,
    showTrackerReticle,
    showTrail,
    showPreBounce,
    showPostBounce,
    showBounceMarkers,
    showCourtArea,
    showCourtGrid,
    showSpeedHud,
    showShotHud,
    calibratingCorners,
    courtCorners,
    sourceMode,
  };

  const resetPipelineState = useCallback(() => {
    detectorRef.current.reset();
    detectorRef.current.clearLearnedAppearance();
    kalmanRef.current.reset();
    byteTrackRef.current.reset();
    shotClassifierRef.current.reset();
    shownSpeedKmhRef.current = 0;
    pixelTrailRef.current = [];
    courtTrailRef.current = [];
    flightRef.current.reset();
    lastBounceTraceRef.current = null;
    lastVideoTimeRef.current = -1;
    cachedCvRef.current = null;
    peakSpeedRef.current = 0;
    speedSumRef.current = 0;
    speedCountRef.current = 0;
    frameCounterRef.current = 0;
    maeSumRef.current = 0;
    maeCountRef.current = 0;
    setTrailCourt([]);
    setPreBounceCourt([]);
    setPostBounceCourt([]);
    setSecondaryWallBounce(null);
    setPredictedCourtZone(null);
    setBounceLog([]);
    setShotLog([]);
    setTelemetry((prev) => ({
      ...prev,
      frameIndex: 0,
      speedKmh: 0,
      peakSpeedKmh: 0,
      avgSpeedKmh: 0,
      detectionsCount: 0,
      trackerState: null,
      ballCourtPos: null,
      predictedBounce: null,
      trackerErrorPx: null,
      maePx: null,
      liveShot: null,
      netClearanceM: null,
    }));
  }, []);

  // Initialize synthesizer & offscreen buffer once
  useEffect(() => {
    synthRef.current = new PadelRallyVideoSynthesizer(CANVAS_W, CANVAS_H);
    const buf = document.createElement('canvas');
    buf.width = CANVAS_W;
    buf.height = CANVAS_H;
    videoBufferCanvasRef.current = buf;

    return () => {
      if (uploadedUrl) URL.revokeObjectURL(uploadedUrl);
    };
  }, []);

  // Handle scenario switching
  const handleScenarioChange = (id: RallyScenarioId) => {
    setSourceMode('synthetic');
    setVideoError(null);
    setScenario(id);
    synthRef.current?.setScenario(id);
    resetPipelineState();
    setIsPlaying(true);
  };

  // Handle user MP4/WebM upload
  const handleVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl);
    const url = URL.createObjectURL(file);
    setVideoError(null);
    setUploadedUrl(url);
    setUploadedName(file.name);
    setVideoTime(0);
    setVideoDuration(0);
    setSourceMode('uploaded');
    resetPipelineState();
    setIsPlaying(true);
  };

  // Main CV processing & render loop
  useEffect(() => {
    let rafId = 0;
    let lastTimestamp = performance.now();
    let fpsAccumulator = 0;
    let fpsFrames = 0;
    let measuredFps = 30;
    let lastUiSync = 0;

    const processFrame = (now: number) => {
      rafId = requestAnimationFrame(processFrame);

      const dtSec = Math.min(0.05, Math.max(0.008, (now - lastTimestamp) / 1000));
      lastTimestamp = now;

      const cfg = configRef.current;
      const displayCanvas = displayCanvasRef.current;
      if (!displayCanvas) return;
      const dCtx = displayCanvas.getContext('2d');
      if (!dCtx) return;

      // Obtain raw frame ImageData (either synthetic broadcast video or uploaded HTMLVideoElement)
      let frameImageData: ImageData | null = null;
      let groundTruthPx: Point2D | null = null;
      let simTimeSec = now / 1000;
      let shouldRunCv = true;
      let cvDt = dtSec;

      if (cfg.sourceMode === 'synthetic') {
        const synth = synthRef.current;
        if (!synth) return;
        if (cfg.isPlaying) {
          frameImageData = synth.step(dtSec);
          frameCounterRef.current += 1;
        } else {
          frameImageData = synth.renderCurrentFrame();
          shouldRunCv = cachedCvRef.current === null;
        }
        simTimeSec = synth.getTime();
        groundTruthPx = synth.getGroundTruthPixel();
      } else {
        const vid = videoElemRef.current;
        const buf = videoBufferCanvasRef.current;
        if (!vid || !buf || vid.readyState < 2) return;

        // Prefer the exact timestamp of the frame on screen; currentTime runs on between frames
        const currVidTime = mediaTimeRef.current ?? vid.currentTime;
        // Detect video loop or backward scrub -> cleanly reset trails & EMA background
        if (lastVideoTimeRef.current >= 0 && currVidTime < lastVideoTimeRef.current - 0.12) {
          detectorRef.current.reset();
          kalmanRef.current.reset();
          byteTrackRef.current.reset();
          pixelTrailRef.current = [];
          courtTrailRef.current = [];
          flightRef.current.reset();
          shotClassifierRef.current.reset();
          lastBounceTraceRef.current = null;
          cachedCvRef.current = null;
        }

        const isNewFrame =
          lastVideoTimeRef.current < 0 || Math.abs(currVidTime - lastVideoTimeRef.current) > 0.002;

        if (!isNewFrame && cachedCvRef.current) {
          // Do NOT re-run motion detector or push duplicate timestamps on unchanged video frames!
          shouldRunCv = false;
          frameImageData = cachedCvRef.current.frameImageData;
          simTimeSec = currVidTime;
        } else {
          const bCtx = buf.getContext('2d', { willReadFrequently: true });
          if (!bCtx) return;
          bCtx.fillStyle = '#020617';
          bCtx.fillRect(0, 0, CANVAS_W, CANVAS_H);
          const vw = vid.videoWidth || CANVAS_W;
          const vh = vid.videoHeight || CANVAS_H;
          const scale = Math.min(CANVAS_W / vw, CANVAS_H / vh);
          const dw = vw * scale;
          const dh = vh * scale;
          const dx = (CANVAS_W - dw) * 0.5;
          const dy = (CANVAS_H - dh) * 0.5;
          bCtx.drawImage(vid, dx, dy, dw, dh);
          frameImageData = bCtx.getImageData(0, 0, CANVAS_W, CANVAS_H);

          cvDt =
            lastVideoTimeRef.current >= 0 && currVidTime > lastVideoTimeRef.current
              ? Math.max(1 / 120, Math.min(0.12, currVidTime - lastVideoTimeRef.current))
              : 1 / 30;
          lastVideoTimeRef.current = currVidTime;
          simTimeSec = currVidTime;
          if (isNewFrame) frameCounterRef.current += 1;
        }
      }

      if (!frameImageData) return;

      // Draw raw video frame to visible display canvas
      dCtx.putImageData(frameImageData, 0, 0);

      // Compute active homographies from current 4 court corners
      const homos = buildCourtHomographies(cfg.courtCorners, CANVAS_W, CANVAS_H);

      let detections: BallDetection[] = [];
      let state: TrackedBallState | null = null;
      let ballCourtPos: Point2D | null = null;
      const camera = homos && recoverCamera(homos.courtToPixel, CANVAS_W, CANVAS_H);
      let forecast = EMPTY_FORECAST;
      let speedKmh = shownSpeedKmhRef.current;
      let liveShot: LiveShotEstimate | null = shotClassifierRef.current.getCurrentEstimate();

      if (shouldRunCv) {
        const activeTracker =
          cfg.trackerMode === 'kalman' ? kalmanRef.current : byteTrackRef.current;
        const predPos = activeTracker.getPredictedPosition();
        const roiHint = predPos ? { cx: predPos.cx, cy: predPos.cy, radius: 145 } : null;
        const velHint = predPos ? { vx: predPos.vx, vy: predPos.vy } : null;

        detections = detectorRef.current.detect(frameImageData, {
          confThreshold: cfg.confThreshold,
          mode: cfg.detectionMode,
          roiHint,
          velHint,
        });
        state = activeTracker.step(detections, cvDt);

        if (state && groundTruthPx && cfg.isPlaying) {
          const frameErr = Math.hypot(state.cx - groundTruthPx.x, state.cy - groundTruthPx.y);
          maeSumRef.current += frameErr;
          maeCountRef.current += 1;
        }

        if (state) {
          pixelTrailRef.current.push({ x: state.cx, y: state.cy });
          if (pixelTrailRef.current.length > 26) pixelTrailRef.current.shift();
        }

        if (homos && camera && (cfg.isPlaying || cfg.sourceMode === 'uploaded')) {
          const flight = flightRef.current;
          flight.setCamera(camera);
          // The demo rally loops: start over instead of linking the last ball to the first
          if (simTimeSec < lastSimTimeRef.current) {
            flight.reset();
            shotClassifierRef.current.reset();
          }
          lastSimTimeRef.current = simTimeSec;

          // Detections index pixels, the camera model measures from the pixel's corner
          const m = state?.measurement;
          const impacts = flight.step(simTimeSec, m ? { x: m.x + 0.5, y: m.y + 0.5 } : null);
          const ball: FlightState | null = state ? flight.getState(simTimeSec) : null;

          if (ball) {
            ballCourtPos = { x: ball.position.x, y: ball.position.y };
            courtTrailRef.current.push(ballCourtPos);
            if (courtTrailRef.current.length > 26) courtTrailRef.current.shift();

            const speedError = ball.speedSigmaMps / Math.max(ball.speedMps, 3);
            if (speedError < SHOWN_SPEED_ERROR) {
              forecast = forecastFlight(ball, camera, homos.courtToPixel);
              speedKmh = ball.speedMps * 3.6;
              shownSpeedKmhRef.current = speedKmh;
              speedSumRef.current += speedKmh;
              speedCountRef.current += 1;
            }
            if (speedError < PEAK_SPEED_ERROR) {
              peakSpeedRef.current = Math.max(peakSpeedRef.current, ball.speedMps * 3.6);
            }
          }

          for (const impact of impacts) {
            if (impact.kind === 'racket') continue;
            const zoneInfo = classifyCourtZone(impact.position.x, impact.position.y);
            const v = impact.velocityIn ?? impact.velocityOut;
            const bouncePx = projectPoint(camera, impact.position);
            lastBounceTraceRef.current = {
              expiresAtMs: now + 2200,
              bouncePx,
              surface: impact.kind,
              areaLabel: zoneInfo.label,
              postArcPx: [bouncePx],
            };
            const ev: LoggedBounceEvent = {
              id: bounceIdRef.current++,
              timeSec: impact.timeSec,
              surface: impact.kind,
              courtX: Math.max(0, Math.min(PADEL_COURT_WIDTH_M, impact.position.x)),
              courtY: Math.max(0, Math.min(PADEL_COURT_LENGTH_M, impact.position.y)),
              speedKmh: Math.hypot(v.x, v.y, v.z) * 3.6,
              courtAreaLabel: zoneInfo.label,
            };
            setBounceLog((prev) => [ev, ...prev].slice(0, MAX_LOGGED_EVENTS));
          }
          const trace = lastBounceTraceRef.current;
          if (state && trace && now < trace.expiresAtMs && trace.postArcPx.length < 36) {
            trace.postArcPx.push({ x: state.cx, y: state.cy });
          }

          const shots = shotClassifierRef.current.step(simTimeSec, impacts, ball);
          if (shots.length > 0) {
            // Logged shots are measured over their whole flight, so they also count for the peak
            peakSpeedRef.current = Math.max(peakSpeedRef.current, ...shots.map((q) => q.speedKmh));
            setShotLog((prev) => [...shots.reverse(), ...prev].slice(0, MAX_LOGGED_EVENTS));
          }
          liveShot = shotClassifierRef.current.getCurrentEstimate();
        }

        cachedCvRef.current = {
          frameImageData,
          detections,
          state,
          ballCourtPos,
          forecast,
          liveShot,
          speedKmh,
        };
      } else if (cachedCvRef.current) {
        detections = cachedCvRef.current.detections;
        state = cachedCvRef.current.state;
        ballCourtPos = cachedCvRef.current.ballCourtPos;
        forecast = cachedCvRef.current.forecast;
        liveShot = cachedCvRef.current.liveShot;
        speedKmh = cachedCvRef.current.speedKmh;
      }

      // Draw optional Homography Court Calibration Grid
      if ((cfg.showCourtGrid || cfg.calibratingCorners) && homos) {
        dCtx.save();
        dCtx.strokeStyle = cfg.calibratingCorners
          ? 'rgba(56, 189, 248, 0.85)'
          : 'rgba(148, 163, 184, 0.45)';
        dCtx.lineWidth = cfg.calibratingCorners ? 2 : 1;

        for (let xm = 0; xm <= 10; xm += 2.5) {
          const p1 = applyHomography(homos.courtToPixel, { x: xm, y: 0 });
          const p2 = applyHomography(homos.courtToPixel, { x: xm, y: 20 });
          dCtx.beginPath();
          dCtx.moveTo(p1.x, p1.y);
          dCtx.lineTo(p2.x, p2.y);
          dCtx.stroke();
        }
        for (let ym = 0; ym <= 20; ym += 5) {
          const p1 = applyHomography(homos.courtToPixel, { x: 0, y: ym });
          const p2 = applyHomography(homos.courtToPixel, { x: 10, y: ym });
          dCtx.beginPath();
          dCtx.moveTo(p1.x, p1.y);
          dCtx.lineTo(p2.x, p2.y);
          dCtx.stroke();
        }

        if (cfg.calibratingCorners) {
          const labels = ['FL (0,0)', 'FR (10,0)', 'NR (10,20)', 'NL (0,20)'];
          cfg.courtCorners.forEach((c, idx) => {
            const cx = c.x * CANVAS_W;
            const cy = c.y * CANVAS_H;
            dCtx.beginPath();
            dCtx.arc(cx, cy, 8, 0, Math.PI * 2);
            dCtx.fillStyle = '#0284c7';
            dCtx.fill();
            dCtx.strokeStyle = '#ffffff';
            dCtx.lineWidth = 2;
            dCtx.stroke();

            dCtx.font = '600 11px "JetBrains Mono", monospace';
            dCtx.fillStyle = '#ffffff';
            dCtx.fillText(labels[idx], cx + 12, cy + 4);
          });
        }
        dCtx.restore();
      }

      // Overlay: Raw CV Detections
      if (cfg.showDetections) {
        for (const d of detections) {
          dCtx.strokeStyle = '#facc15';
          dCtx.lineWidth = 1.5;
          dCtx.strokeRect(d.x, d.y, d.w, d.h);

          dCtx.font = '500 11px "JetBrains Mono", monospace';
          const text = `ball ${d.conf.toFixed(2)}`;
          const tw = dCtx.measureText(text).width + 8;
          dCtx.fillStyle = 'rgba(15, 23, 42, 0.78)';
          dCtx.fillRect(d.x, Math.max(0, d.y - 18), tw, 16);
          dCtx.fillStyle = '#fef08a';
          dCtx.fillText(text, d.x + 4, Math.max(12, d.y - 6));
        }
      }

      // Overlay: Tracked Motion Trail
      if (cfg.showTrail && pixelTrailRef.current.length > 1) {
        const pts = pixelTrailRef.current;
        for (let i = 1; i < pts.length; i++) {
          const alpha = i / pts.length;
          dCtx.beginPath();
          dCtx.moveTo(pts[i - 1].x, pts[i - 1].y);
          dCtx.lineTo(pts[i].x, pts[i].y);
          dCtx.strokeStyle = `rgba(163, 230, 53, ${alpha * 0.9})`;
          dCtx.lineWidth = 1.5 + alpha * 2.5;
          dCtx.lineCap = 'round';
          dCtx.stroke();
        }
      }

      // Overlay: Predicted Court Area Polygon + Pre-Bounce & Post-Bounce Trajectories
      // 1. Predicted Landing Court Zone Highlight
      if (cfg.showCourtArea && forecast.predictedCourtZone) {
        const z = forecast.predictedCourtZone;
        const pts = z.cornersPixels;
        dCtx.save();
        dCtx.beginPath();
        dCtx.moveTo(pts[0].x, pts[0].y);
        dCtx.lineTo(pts[1].x, pts[1].y);
        dCtx.lineTo(pts[2].x, pts[2].y);
        dCtx.lineTo(pts[3].x, pts[3].y);
        dCtx.closePath();
        dCtx.fillStyle = z.inBounds
          ? 'rgba(245, 158, 11, 0.14)'
          : 'rgba(244, 63, 94, 0.16)';
        dCtx.fill();
        dCtx.setLineDash([5, 4]);
        dCtx.strokeStyle = z.inBounds
          ? 'rgba(251, 191, 36, 0.72)'
          : 'rgba(251, 113, 133, 0.78)';
        dCtx.lineWidth = 1.6;
        dCtx.stroke();
        dCtx.restore();
      }

      // 2. Pre-Bounce Incoming Ball Trajectory (sky blue dashed)
      if (cfg.showPreBounce && forecast.preBouncePixels.length > 1) {
        dCtx.save();
        dCtx.beginPath();
        dCtx.setLineDash([6, 5]);
        forecast.preBouncePixels.forEach((p, idx) => {
          if (idx === 0) dCtx.moveTo(p.x, p.y);
          else dCtx.lineTo(p.x, p.y);
        });
        dCtx.strokeStyle = '#38bdf8';
        dCtx.lineWidth = 2.4;
        dCtx.stroke();
        dCtx.restore();
      }

      // 3. Post-Bounce Rebound Trajectory (amber dashed arc after bounce)
      if (cfg.showPostBounce && forecast.postBouncePixels.length > 1) {
        dCtx.save();
        dCtx.beginPath();
        dCtx.setLineDash([4, 4]);
        forecast.postBouncePixels.forEach((p, idx) => {
          if (idx === 0) dCtx.moveTo(p.x, p.y);
          else dCtx.lineTo(p.x, p.y);
        });
        dCtx.strokeStyle = '#f59e0b';
        dCtx.lineWidth = 2.5;
        dCtx.stroke();
        dCtx.restore();
      }

      // 4. Captured Actual Bounce Point + Live Post-Bounce Trajectory Arc
      const activeTrace = lastBounceTraceRef.current;
      if (cfg.showPostBounce && activeTrace && now < activeTrace.expiresAtMs) {
        const fade = Math.max(0.2, (activeTrace.expiresAtMs - now) / 2200);
        dCtx.save();
        if (activeTrace.postArcPx.length > 1) {
          dCtx.beginPath();
          activeTrace.postArcPx.forEach((p, idx) => {
            if (idx === 0) dCtx.moveTo(p.x, p.y);
            else dCtx.lineTo(p.x, p.y);
          });
          dCtx.strokeStyle = `rgba(251, 191, 36, ${fade * 0.92})`;
          dCtx.lineWidth = 2.6;
          dCtx.stroke();
        }

        dCtx.beginPath();
        dCtx.arc(activeTrace.bouncePx.x, activeTrace.bouncePx.y, 9, 0, Math.PI * 2);
        dCtx.strokeStyle = `rgba(251, 191, 36, ${fade})`;
        dCtx.lineWidth = 2;
        dCtx.stroke();
        dCtx.restore();
      }

      // 5. Primary Predicted Bounce Target & Court Area Callout
      if (cfg.showBounceMarkers && forecast.predictedBounce) {
        const b = forecast.predictedBounce;
        const color =
          b.surface === 'ground'
            ? '#f59e0b'
            : b.surface === 'back-glass'
            ? '#38bdf8'
            : '#fb7185';
        dCtx.save();
        dCtx.beginPath();
        dCtx.arc(b.pixelX, b.pixelY, 11, 0, Math.PI * 2);
        dCtx.strokeStyle = color;
        dCtx.lineWidth = 2.2;
        dCtx.stroke();

        dCtx.beginPath();
        dCtx.arc(b.pixelX, b.pixelY, 3.8, 0, Math.PI * 2);
        dCtx.fillStyle = color;
        dCtx.fill();

        const tag = `${b.surface.toUpperCase()} · ${b.courtAreaLabel} (${b.courtX.toFixed(1)}m, ${b.courtY.toFixed(1)}m)`;
        dCtx.font = '600 11px "JetBrains Mono", monospace';
        const tw = dCtx.measureText(tag).width + 10;
        const lx = Math.max(8, Math.min(CANVAS_W - tw - 8, b.pixelX + 14));
        const ly = Math.max(20, Math.min(CANVAS_H - 12, b.pixelY - 8));
        dCtx.fillStyle = 'rgba(15, 23, 42, 0.88)';
        dCtx.fillRect(lx, ly - 13, tw, 18);
        dCtx.fillStyle = color;
        dCtx.fillText(tag, lx + 5, ly);
        dCtx.restore();
      }

      // 6. Secondary Predicted Glass Wall Rebound Ring
      if (cfg.showBounceMarkers && forecast.secondaryWallBounce) {
        const sb = forecast.secondaryWallBounce;
        dCtx.save();
        dCtx.beginPath();
        dCtx.arc(sb.pixelX, sb.pixelY, 8, 0, Math.PI * 2);
        dCtx.strokeStyle = '#fb7185';
        dCtx.lineWidth = 2;
        dCtx.stroke();
        dCtx.restore();
      }

      // Overlay: Active Tracker Reticle
      if (cfg.showTrackerReticle && state) {
        const ringColor = state.predicted ? '#fb923c' : '#a3e635';
        dCtx.beginPath();
        dCtx.arc(state.cx, state.cy, 10, 0, Math.PI * 2);
        dCtx.strokeStyle = ringColor;
        dCtx.lineWidth = 2;
        dCtx.stroke();

        dCtx.font = '600 11px "JetBrains Mono", monospace';
        const label = `ID:${state.trackId} ${state.predicted ? 'PRED' : 'MEAS'}`;
        dCtx.fillStyle = 'rgba(15, 23, 42, 0.82)';
        dCtx.fillRect(state.cx + 13, state.cy - 9, 88, 17);
        dCtx.fillStyle = ringColor;
        dCtx.fillText(label, state.cx + 17, state.cy + 3);
      }

      // Overlay: Speed & Tracker HUD on Video Corner
      if (cfg.showSpeedHud) {
        const hudText = `Speed ${speedKmh.toFixed(1)} km/h · ${
          cfg.trackerMode === 'kalman' ? 'Kalman' : 'ByteTrack'
        }`;
        dCtx.save();
        dCtx.font = '600 12px "JetBrains Mono", monospace';
        const hudW = dCtx.measureText(hudText).width + 20;
        dCtx.fillStyle = 'rgba(15, 23, 42, 0.78)';
        dCtx.fillRect(14, 14, hudW, 26);
        dCtx.fillStyle = '#f8fafc';
        dCtx.fillText(hudText, 24, 31);
        dCtx.restore();
      }

      // Overlay: Live Shot Classification & Net Clearance HUD (top-right corner)
      if (cfg.showShotHud && liveShot) {
        const netText =
          liveShot.netClearanceM !== null
            ? ` · Net ${liveShot.netClearanceM >= 0 ? '+' : ''}${liveShot.netClearanceM.toFixed(2)}m`
            : '';
        const shotText = `Shot: ${liveShot.shotType.toUpperCase()}${netText}`;
        dCtx.save();
        dCtx.font = '600 12px "JetBrains Mono", monospace';
        const shotW = dCtx.measureText(shotText).width + 20;
        dCtx.fillStyle = 'rgba(15, 23, 42, 0.80)';
        dCtx.fillRect(CANVAS_W - shotW - 14, 14, shotW, 26);
        dCtx.fillStyle = '#bef264';
        dCtx.fillText(shotText, CANVAS_W - shotW - 4, 31);
        dCtx.restore();
      }

      // Update FPS counter & React telemetry at ~12 Hz to keep DOM crisp without jitter
      fpsAccumulator += dtSec;
      fpsFrames += 1;
      if (fpsAccumulator >= 0.5) {
        measuredFps = Math.round(fpsFrames / fpsAccumulator);
        fpsAccumulator = 0;
        fpsFrames = 0;
      }

      if (now - lastUiSync > 85) {
        lastUiSync = now;
        const errPx =
          state && groundTruthPx
            ? Math.hypot(state.cx - groundTruthPx.x, state.cy - groundTruthPx.y)
            : null;
        const maePx =
          maeCountRef.current > 0 ? maeSumRef.current / maeCountRef.current : null;
        const avgSpeedKmh =
          speedCountRef.current > 0 ? speedSumRef.current / speedCountRef.current : 0;

        if (cfg.sourceMode === 'uploaded' && videoElemRef.current) {
          setVideoTime(videoElemRef.current.currentTime || 0);
        }

        setTelemetry({
          frameIndex: frameCounterRef.current,
          fps: measuredFps,
          speedKmh,
          peakSpeedKmh: peakSpeedRef.current,
          avgSpeedKmh,
          detectionsCount: detections.length,
          trackerState: state,
          ballCourtPos,
          predictedBounce: forecast.predictedBounce,
          trackerErrorPx: errPx,
          maePx,
          liveShot,
          netClearanceM: liveShot?.netClearanceM ?? null,
        });

        if (homos) {
          setTrailCourt([...courtTrailRef.current]);
          setPreBounceCourt(forecast.preBounceCourt);
          setPostBounceCourt(forecast.postBounceCourt);
          setSecondaryWallBounce(forecast.secondaryWallBounce);
          setPredictedCourtZone(forecast.predictedCourtZone);
        }
      }
    };

    rafId = requestAnimationFrame(processFrame);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // Track the exact media time of each video frame as it is presented
  useEffect(() => {
    const vid = videoElemRef.current;
    mediaTimeRef.current = null;
    if (!vid || !('requestVideoFrameCallback' in vid)) return;
    let handle = 0;
    const onFrame: VideoFrameRequestCallback = (_now, meta) => {
      mediaTimeRef.current = meta.mediaTime;
      handle = vid.requestVideoFrameCallback(onFrame);
    };
    handle = vid.requestVideoFrameCallback(onFrame);
    return () => vid.cancelVideoFrameCallback(handle);
  }, [uploadedUrl]);

  // Control uploaded video element playback & rate in sync with controls
  useEffect(() => {
    const vid = videoElemRef.current;
    if (!vid || sourceMode !== 'uploaded') return;
    vid.playbackRate = playbackRate;
    if (isPlaying) {
      vid.play().catch(() => {});
    } else {
      vid.pause();
    }
  }, [isPlaying, sourceMode, uploadedUrl, playbackRate]);

  // Pointer handlers for 4-corner Homography calibration
  const getNormalizedPointer = (e: React.PointerEvent<HTMLCanvasElement>): Point2D => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height)),
    };
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = getNormalizedPointer(e);
    if (!calibratingCorners) {
      // Click directly on the ball to sample its color/luma and lock the tracker onto it
      const px = p.x * CANVAS_W;
      const py = p.y * CANVAS_H;
      if (cachedCvRef.current?.frameImageData) {
        detectorRef.current.learnAppearance(cachedCvRef.current.frameImageData, px, py);
      }
      kalmanRef.current.seed(px, py);
      byteTrackRef.current.seed(px, py);
      pixelTrailRef.current = [{ x: px, y: py }];
      courtTrailRef.current = [];
      flightRef.current.reset();
      return;
    }
    let closestIdx = -1;
    let minD = 0.045;
    courtCorners.forEach((c, idx) => {
      const d = Math.hypot(c.x - p.x, c.y - p.y);
      if (d < minD) {
        minD = d;
        closestIdx = idx;
      }
    });
    if (closestIdx !== -1) {
      draggingCornerIdx.current = closestIdx;
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!calibratingCorners || draggingCornerIdx.current === null) return;
    const p = getNormalizedPointer(e);
    const idx = draggingCornerIdx.current;
    setCourtCorners((prev) => {
      const next: [Point2D, Point2D, Point2D, Point2D] = [...prev] as [
        Point2D,
        Point2D,
        Point2D,
        Point2D,
      ];
      next[idx] = p;
      return next;
    });
  };

  const handleCanvasPointerUp = () => {
    draggingCornerIdx.current = null;
  };

  const handleExportAnalytics = () => {
    const heatmap = buildCourtHeatmapGrid(bounceLog);
    const shotDistribution: Record<string, number> = {};
    for (const s of shotLog) {
      shotDistribution[s.shotType] = (shotDistribution[s.shotType] ?? 0) + 1;
    }
    const payload = {
      source: sourceMode === 'synthetic' ? `synthetic:${scenario}` : uploadedName,
      tracker: trackerMode,
      conf_threshold: confThreshold,
      peak_speed_kmh: Number(telemetry.peakSpeedKmh.toFixed(1)),
      avg_speed_kmh: Number(telemetry.avgSpeedKmh.toFixed(1)),
      shot_distribution: shotDistribution,
      heatmap_10x20: heatmap.cells,
      bounces: bounceLog,
      shots: shotLog,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    triggerBlobDownload(blob, 'padelvision_rally_analytics.json');
  };

  const handleExportCsv = () => {
    const rows = [
      'event_type,time_sec,label,court_x_m,court_y_m,speed_kmh,net_clearance_m,area',
      ...bounceLog.map(
        (b) =>
          `bounce,${b.timeSec.toFixed(2)},${b.surface},${b.courtX.toFixed(2)},${b.courtY.toFixed(2)},${b.speedKmh.toFixed(1)},,"${b.courtAreaLabel}"`
      ),
      ...shotLog.map(
        (s) =>
          `shot,${s.timeSec.toFixed(2)},${s.shotType},,,${s.speedKmh.toFixed(1)},${
            s.netClearanceM !== null ? s.netClearanceM.toFixed(2) : ''
          },"${s.targetArea}"`
      ),
    ];
    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
    triggerBlobDownload(blob, 'padelvision_events.csv');
  };

  const handleDownloadSampleVideo = async () => {
    if (recordingSample) return;
    setRecordingSample(true);
    setRecordProgress(0);
    try {
      const blob = await recordSampleRallyWebm(scenario, setRecordProgress);
      triggerBlobDownload(blob, `padelvision_${scenario}.webm`);
    } finally {
      setRecordingSample(false);
      setRecordProgress(0);
    }
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      {/* Offscreen active video element (kept rendered so browser continuously decodes frames) */}
      {uploadedUrl && (
        <video
          ref={videoElemRef}
          src={uploadedUrl}
          loop
          muted
          playsInline
          preload="auto"
          className="fixed -left-[9999px] top-0 w-px h-px opacity-0 pointer-events-none"
          onLoadedMetadata={(e) => {
            setVideoDuration(e.currentTarget.duration || 0);
            e.currentTarget.playbackRate = playbackRate;
          }}
          onLoadedData={() => {
            if (isPlaying) videoElemRef.current?.play().catch(() => {});
          }}
          onError={() => {
            setVideoError('Browser could not decode this video codec. Try an H.264 MP4 or WebM file.');
            setIsPlaying(false);
          }}
        />
      )}

      {/* Header & Source Controls */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Ball Detection, Tracking &amp; Bounce Prediction
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Real-time pixel detection, Kalman and ByteTrack state estimation, 4-point court homography, and ground or glass rebound forecasting.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 min-w-0 max-w-full">
          <div className="inline-flex items-center max-w-full overflow-x-auto p-1 bg-slate-100 rounded-lg border border-slate-200">
            {RALLY_SCENARIOS.map((sc) => {
              const active = sourceMode === 'synthetic' && scenario === sc.id;
              return (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => handleScenarioChange(sc.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {sc.label}
                </button>
              );
            })}
          </div>

          <label className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer">
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            {sourceMode === 'uploaded' ? uploadedName.slice(0, 20) : 'Upload Video (.mp4)'}
            <input
              type="file"
              accept="video/mp4,video/webm,video/quicktime"
              onChange={handleVideoUpload}
              className="sr-only"
            />
          </label>

          <button
            type="button"
            onClick={handleDownloadSampleVideo}
            disabled={recordingSample}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Film className="w-3.5 h-3.5" aria-hidden="true" />
            {recordingSample ? `Recording ${recordProgress}%` : 'Download Test Video'}
          </button>
        </div>
      </div>

      {/* Main 12-column CV Studio Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left 8 columns: Video Canvas & Pipeline Controls */}
        <div className="lg:col-span-8 space-y-4">
          <div className="bg-slate-950 rounded-xl overflow-hidden border border-slate-800">
            <canvas
              ref={displayCanvasRef}
              width={CANVAS_W}
              height={CANVAS_H}
              onPointerDown={handleCanvasPointerDown}
              onPointerMove={handleCanvasPointerMove}
              onPointerUp={handleCanvasPointerUp}
              className="w-full h-auto block cursor-crosshair"
            />
          </div>
          {sourceMode === 'uploaded' && (
            <div className="bg-white border border-slate-200 rounded-xl p-3 space-y-2.5">
              {videoError ? (
                <p className="text-xs font-medium text-rose-700">{videoError}</p>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3 flex-1 min-w-[200px]">
                      <span className="text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap">
                        {videoTime.toFixed(1)}s / {videoDuration.toFixed(1)}s
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={Math.max(0.1, videoDuration)}
                        step={0.05}
                        value={videoTime}
                        onChange={(e) => {
                          const t = parseFloat(e.target.value);
                          setVideoTime(t);
                          if (videoElemRef.current) {
                            videoElemRef.current.currentTime = t;
                          }
                          lastVideoTimeRef.current = -1;
                          cachedCvRef.current = null;
                          detectorRef.current.reset();
                          pixelTrailRef.current = [];
                          courtTrailRef.current = [];
                          flightRef.current.reset();
                        }}
                        className="w-full accent-blue-700 cursor-pointer"
                      />
                    </div>

                    <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
                      {[0.25, 0.5, 1].map((rate) => (
                        <button
                          key={rate}
                          type="button"
                          onClick={() => setPlaybackRate(rate)}
                          className={`px-2 py-1 text-[11px] font-mono rounded transition-colors cursor-pointer ${
                            playbackRate === rate
                              ? 'bg-white text-slate-900 font-semibold shadow-sm'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {rate}x
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                    <span>
                      Click directly on the ball in the video to lock tracking, and use{' '}
                      <strong className="font-medium text-slate-700">Calibrate Court</strong> to align the 4 corners.
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          setCourtCorners([
                            { x: 0.295, y: 0.255 },
                            { x: 0.705, y: 0.255 },
                            { x: 0.875, y: 0.865 },
                            { x: 0.125, y: 0.865 },
                          ])
                        }
                        className="px-2 py-1 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded cursor-pointer"
                      >
                        Broadcast Preset
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setCourtCorners([
                            { x: 0.22, y: 0.34 },
                            { x: 0.78, y: 0.34 },
                            { x: 0.95, y: 0.93 },
                            { x: 0.05, y: 0.93 },
                          ])
                        }
                        className="px-2 py-1 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded cursor-pointer"
                      >
                        Wide Low Preset
                      </button>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* Pipeline Control Toolbar */}
          <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setIsPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {isPlaying ? (
                  <>
                    <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                    Pause
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" aria-hidden="true" />
                    Resume
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => {
                  if (sourceMode === 'synthetic') {
                    synthRef.current?.setScenario(scenario);
                  } else if (videoElemRef.current) {
                    videoElemRef.current.currentTime = 0;
                  }
                  resetPipelineState();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                Reset
              </button>

              <div className="inline-flex items-center p-1 bg-slate-100 rounded-lg border border-slate-200">
                <button
                  type="button"
                  onClick={() => {
                    setTrackerMode('kalman');
                    kalmanRef.current.reset();
                  }}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    trackerMode === 'kalman'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Kalman Filter
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setTrackerMode('bytetrack');
                    byteTrackRef.current.reset();
                  }}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    trackerMode === 'bytetrack'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  ByteTrack
                </button>
              </div>

              <div className="inline-flex items-center p-1 bg-slate-100 rounded-lg border border-slate-200">
                <button
                  type="button"
                  onClick={() => setDetectionMode('hybrid')}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    detectionMode === 'hybrid'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Color + Motion
                </button>
                <button
                  type="button"
                  onClick={() => setDetectionMode('motion')}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    detectionMode === 'motion'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Motion-First
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <label className="flex items-center gap-2 text-xs text-slate-700">
                <span className="font-medium whitespace-nowrap">Conf</span>
                <input
                  type="range"
                  min={0.1}
                  max={0.85}
                  step={0.05}
                  value={confThreshold}
                  onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                  className="w-24 accent-blue-700 cursor-pointer"
                />
                <span className="font-mono tabular-nums text-slate-900 w-9">
                  {confThreshold.toFixed(2)}
                </span>
              </label>

              <button
                type="button"
                onClick={() => {
                  setCalibratingCorners((c) => !c);
                  if (!calibratingCorners) setShowCourtGrid(true);
                }}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  calibratingCorners
                    ? 'bg-blue-50 border-blue-300 text-blue-800'
                    : 'bg-white border-slate-300 text-slate-700 hover:bg-slate-50'
                }`}
              >
                <Crosshair className="w-3.5 h-3.5" aria-hidden="true" />
                {calibratingCorners ? 'Done Calibrating' : 'Calibrate Court'}
              </button>
            </div>
          </div>

          {/* Video Overlay Feature Toggles & Telemetry Strip */}
          <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-4">
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-900">
                  Video Overlay Features
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setShowDetections(true);
                      setShowTrackerReticle(true);
                      setShowTrail(true);
                      setShowPreBounce(true);
                      setShowPostBounce(true);
                      setShowBounceMarkers(true);
                      setShowCourtArea(true);
                      setShowCourtGrid(true);
                      setShowSpeedHud(true);
                      setShowShotHud(true);
                    }}
                    className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Turn All On
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setShowDetections(false);
                      setShowTrackerReticle(false);
                      setShowTrail(false);
                      setShowPreBounce(false);
                      setShowPostBounce(false);
                      setShowBounceMarkers(false);
                      setShowCourtArea(false);
                      setShowCourtGrid(false);
                      setShowSpeedHud(false);
                      setShowShotHud(false);
                    }}
                    className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Turn All Off
                  </button>
                  {calibratingCorners && (
                    <button
                      type="button"
                      onClick={() => setCourtCorners(DEFAULT_NORMALIZED_COURT_CORNERS)}
                      className="px-2.5 py-1 text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      Reset Corners
                    </button>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {[
                  {
                    label: 'Detection Box',
                    active: showDetections,
                    toggle: () => setShowDetections((v) => !v),
                  },
                  {
                    label: 'Tracker Reticle',
                    active: showTrackerReticle,
                    toggle: () => setShowTrackerReticle((v) => !v),
                  },
                  {
                    label: 'Ball Trail',
                    active: showTrail,
                    toggle: () => setShowTrail((v) => !v),
                  },
                  {
                    label: 'Pre-Bounce Arc',
                    active: showPreBounce,
                    toggle: () => setShowPreBounce((v) => !v),
                  },
                  {
                    label: 'Post-Bounce Arc',
                    active: showPostBounce,
                    toggle: () => setShowPostBounce((v) => !v),
                  },
                  {
                    label: 'Bounce Target',
                    active: showBounceMarkers,
                    toggle: () => setShowBounceMarkers((v) => !v),
                  },
                  {
                    label: 'Court Area',
                    active: showCourtArea,
                    toggle: () => setShowCourtArea((v) => !v),
                  },
                  {
                    label: 'Court Grid',
                    active: showCourtGrid,
                    toggle: () => setShowCourtGrid((v) => !v),
                  },
                  {
                    label: 'Speed HUD',
                    active: showSpeedHud,
                    toggle: () => setShowSpeedHud((v) => !v),
                  },
                  {
                    label: 'Shot HUD',
                    active: showShotHud,
                    toggle: () => setShowShotHud((v) => !v),
                  },
                ].map((feat) => (
                  <button
                    key={feat.label}
                    type="button"
                    aria-pressed={feat.active}
                    onClick={feat.toggle}
                    className={`inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      feat.active
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-600 border-slate-200 hover:border-slate-300 hover:text-slate-900'
                    }`}
                  >
                    <span>{feat.label}</span>
                    <span
                      className={`font-mono text-[10px] ${
                        feat.active ? 'text-lime-300' : 'text-slate-400'
                      }`}
                    >
                      {feat.active ? 'ON' : 'OFF'}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* 4-column Tabular Metrics Row */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-3 border-t border-slate-100">
              <div>
                <div className="text-xs text-slate-500">Instant Ball Speed</div>
                <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                  {telemetry.speedKmh.toFixed(1)} km/h
                </div>
                <div className="text-xs text-slate-500 font-mono tabular-nums">
                  Peak {telemetry.peakSpeedKmh.toFixed(0)} · Avg {telemetry.avgSpeedKmh.toFixed(0)} km/h
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Shot Classification</div>
                <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                  {telemetry.liveShot ? telemetry.liveShot.shotType : 'Analyzing'}
                </div>
                <div className="text-xs text-slate-500 font-mono tabular-nums truncate">
                  {telemetry.liveShot
                    ? `${telemetry.liveShot.direction} · ${
                        telemetry.liveShot.netClearanceM !== null
                          ? `Net +${Math.max(0, telemetry.liveShot.netClearanceM).toFixed(2)}m`
                          : `${Math.round(telemetry.liveShot.confidence * 100)}% conf`
                      }`
                    : `${trackerMode === 'kalman' ? 'Kalman 6-state' : 'ByteTrack'} · ${telemetry.fps} FPS`}
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Court Position &amp; Tracker</div>
                <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                  {telemetry.ballCourtPos
                    ? `${telemetry.ballCourtPos.x.toFixed(1)}m, ${telemetry.ballCourtPos.y.toFixed(1)}m`
                    : '—'}
                </div>
                <div className="text-xs text-slate-500 font-mono tabular-nums">
                  {telemetry.trackerErrorPx !== null
                    ? `Err ${telemetry.trackerErrorPx.toFixed(1)} px · MAE ${
                        telemetry.maePx !== null ? telemetry.maePx.toFixed(1) : '—'
                      } px`
                    : `${telemetry.trackerState?.predicted ? 'Predicted' : 'Measured'} · ${telemetry.fps} FPS`}
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-500">Next Predicted Impact</div>
                <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                  {telemetry.predictedBounce
                    ? telemetry.predictedBounce.surface === 'ground'
                      ? 'Ground'
                      : telemetry.predictedBounce.surface === 'back-glass'
                      ? 'Back Glass'
                      : 'Side Glass'
                    : 'In Flight'}
                </div>
                <div className="text-xs text-slate-500 font-mono tabular-nums truncate">
                  {telemetry.predictedBounce
                    ? `${telemetry.predictedBounce.courtAreaLabel} · ${telemetry.predictedBounce.timeToImpactSec.toFixed(2)}s`
                    : 'Computing arc'}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right 4 columns: Court Minimap + Bounces / Shots Analytics Table */}
        <div className="lg:col-span-4 space-y-4">
          <CourtMinimap
            ballCourtPos={telemetry.ballCourtPos}
            trailCourt={trailCourt}
            preBounceCourt={preBounceCourt}
            postBounceCourt={postBounceCourt}
            predictedBounce={telemetry.predictedBounce}
            secondaryWallBounce={secondaryWallBounce}
            predictedCourtZone={predictedCourtZone}
            bounceHistory={bounceLog}
          />

          <div className="bg-white border border-slate-200 rounded-xl p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
                <button
                  type="button"
                  onClick={() => setAnalyticsTab('bounces')}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    analyticsTab === 'bounces'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Bounces ({bounceLog.length})
                </button>
                <button
                  type="button"
                  onClick={() => setAnalyticsTab('shots')}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    analyticsTab === 'shots'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Shots ({shotLog.length})
                </button>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleExportAnalytics}
                  className="inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3 h-3" aria-hidden="true" />
                  JSON
                </button>
                <button
                  type="button"
                  onClick={handleExportCsv}
                  className="inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3 h-3" aria-hidden="true" />
                  CSV
                </button>
              </div>
            </div>

            {analyticsTab === 'bounces' ? (
              bounceLog.length === 0 ? (
                <div className="py-8 text-center text-xs text-slate-500 border border-dashed border-slate-200 rounded-lg">
                  Bounce events will appear as the ball contacts the court floor or glass walls.
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500 text-left">
                        <th className="py-2 font-medium">Surface · Court Area</th>
                        <th className="py-2 font-medium text-right">Coords</th>
                        <th className="py-2 font-medium text-right">Speed</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {bounceLog.slice(0, 7).map((b) => (
                        <tr key={b.id} className="hover:bg-slate-50">
                          <td className="py-2">
                            <div className="font-medium text-slate-800">
                              {b.surface === 'ground'
                                ? 'Ground'
                                : b.surface === 'back-glass'
                                ? 'Back Glass'
                                : 'Side Glass'}
                            </div>
                            <div className="text-[11px] text-slate-500">{b.courtAreaLabel}</div>
                          </td>
                          <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                            {b.courtX.toFixed(1)}m, {b.courtY.toFixed(1)}m
                          </td>
                          <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                            {b.speedKmh.toFixed(0)} km/h
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )
            ) : shotLog.length === 0 ? (
              <div className="py-8 text-center text-xs text-slate-500 border border-dashed border-slate-200 rounded-lg">
                Shot classifications (Smash, Bandeja, Lob, Volley, Bajada) appear as strokes cross the court.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 text-left">
                      <th className="py-2 font-medium">Shot · Target Zone</th>
                      <th className="py-2 font-medium text-right">Net Clear</th>
                      <th className="py-2 font-medium text-right">Speed</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {shotLog.slice(0, 7).map((s) => (
                      <tr key={s.id} className="hover:bg-slate-50">
                        <td className="py-2">
                          <div className="font-medium text-slate-800">
                            {s.shotType} · {s.direction}
                          </div>
                          <div className="text-[11px] text-slate-500">{s.targetArea}</div>
                        </td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                          {s.netClearanceM !== null
                            ? `${s.netClearanceM >= 0 ? '+' : ''}${s.netClearanceM.toFixed(2)}m`
                            : '—'}
                        </td>
                        <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                          {s.speedKmh.toFixed(0)} km/h
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
