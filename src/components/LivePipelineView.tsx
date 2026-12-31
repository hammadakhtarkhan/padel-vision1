import { useCallback, useEffect, useRef, useState } from 'react';
import { Film, Upload } from 'lucide-react';
import {
  PixelBallDetector,
  type BallDetection,
} from '../cv/ballDetector';
import { BallFlightEstimator, type FlightState } from '../cv/ballFlight';
import { FrameTiming } from '../cv/frameTiming';
import { projectPoint, recoverCamera } from '../cv/camera';
import {
  buildCourtHomographies,
  DEFAULT_NORMALIZED_COURT_CORNERS,
  PADEL_COURT_LENGTH_M,
  PADEL_COURT_WIDTH_M,
  type Point2D,
} from '../cv/homography';
import {
  PadelRallyVideoSynthesizer,
  recordSampleRallyWebm,
} from '../cv/padelRallyRenderer';
import { RALLY_SCENARIOS, type RallyScenarioId } from '../cv/rallySimulation';
import {
  ByteTrackBallTracker,
  KalmanBallTracker,
  type TrackedBallState,
  type TrackerMode,
} from '../cv/trackers';
import {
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
import { analyseVideo, frameAt, type VideoAnalysis } from '../ai/analyseVideo';
import { analyticsJson, eventsCsv } from '../utils/analyticsExport';
import { triggerBlobDownload } from '../utils/zipExport';
import type { AnalysisState } from './pipeline/AiAnalysis';
import { drawOverlays } from './pipeline/drawOverlays';
import { EventLog } from './pipeline/EventLog';
import { OverlayToggles } from './pipeline/OverlayToggles';
import { PipelineToolbar } from './pipeline/PipelineToolbar';
import { TelemetryPanel } from './pipeline/TelemetryPanel';
import {
  CANVAS_H,
  CANVAS_W,
  DEFAULT_OVERLAYS,
  type BallSource,
  type BounceTrace,
  type CourtCorners,
  type OverlaySettings,
  type PipelineTelemetry,
} from './pipeline/types';
import { VideoControls } from './pipeline/VideoControls';

const MAX_LOGGED_EVENTS = 500;
/** Speeds are only shown (or counted as peak) once their relative error is below these. */
const SHOWN_SPEED_ERROR = 0.3;
const PEAK_SPEED_ERROR = 0.2;

/** Model detections for a playback time, converted to the letterboxed processing canvas. */
function analysedDetections(analysis: VideoAnalysis, time: number, minConf: number): BallDetection[] {
  const { width, height } = analysis;
  const scale = Math.min(CANVAS_W / width, CANVAS_H / height);
  const dx = (CANVAS_W - width * scale) / 2;
  const dy = (CANVAS_H - height * scale) / 2;
  return (frameAt(analysis, time)?.boxes ?? [])
    .filter((b) => b.conf >= minConf)
    .map((b) => {
      const [x, y, w, h] = [b.x * scale + dx, b.y * scale + dy, b.w * scale, b.h * scale];
      // Half a pixel less, because detections index pixels while boxes measure from their edge
      return { x, y, w, h, cx: x + w / 2 - 0.5, cy: y + h / 2 - 0.5, conf: b.conf, area: w * h };
    });
}

interface LivePipelineViewProps {
  /** False while another tab is shown; processing pauses but nothing is lost. */
  active: boolean;
}

export function LivePipelineView({ active }: LivePipelineViewProps) {
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoElemRef = useRef<HTMLVideoElement | null>(null);
  const videoBufferCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [sourceMode, setSourceMode] = useState<'synthetic' | 'uploaded'>('synthetic');
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null);
  const [uploadedName, setUploadedName] = useState<string>('');
  const [scenario, setScenario] = useState<RallyScenarioId>('bandeja-glass');
  const [isPlaying, setIsPlaying] = useState(true);
  const [trackerMode, setTrackerMode] = useState<TrackerMode>('kalman');
  const [detectionMode, setDetectionMode] = useState<BallSource>('hybrid');
  const [analysisState, setAnalysisState] = useState<AnalysisState>({ status: 'idle' });
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoError, setVideoError] = useState<string | null>(null);

  const [overlays, setOverlays] = useState<OverlaySettings>(DEFAULT_OVERLAYS);
  const [calibratingCorners, setCalibratingCorners] = useState(false);

  const [courtCorners, setCourtCorners] = useState<CourtCorners>(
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
  const frameTimingRef = useRef(new FrameTiming());
  const analysisRef = useRef<VideoAnalysis | null>(null);
  const analysisAbortRef = useRef<AbortController | null>(null);
  const lastSimTimeRef = useRef(-1);
  /** Total length of the demo rallies already played, so that logged times keep increasing. */
  const demoElapsedRef = useRef(0);
  /** True while seeking to the end of a video just to learn its length. */
  const probingLengthRef = useRef(false);
  const lastBounceTraceRef = useRef<BounceTrace | null>(null);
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
    overlays,
    calibratingCorners,
    courtCorners,
    sourceMode,
    active,
  });
  configRef.current = {
    isPlaying,
    trackerMode,
    detectionMode,
    confThreshold,
    overlays,
    calibratingCorners,
    courtCorners,
    sourceMode,
    active,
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
    frameTimingRef.current.reset();
    cachedCvRef.current = null;
    peakSpeedRef.current = 0;
    speedSumRef.current = 0;
    speedCountRef.current = 0;
    frameCounterRef.current = 0;
    demoElapsedRef.current = 0;
    lastSimTimeRef.current = -1;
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
  }, []);

  useEffect(() => {
    if (!uploadedUrl) return;
    return () => {
      analysisAbortRef.current?.abort();
      analysisRef.current = null;
      setAnalysisState({ status: 'idle' });
      setDetectionMode((mode) => (mode === 'ai' ? 'hybrid' : mode));
      URL.revokeObjectURL(uploadedUrl);
    };
  }, [uploadedUrl]);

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
    e.target.value = ''; // lets the same file be picked again
    if (!file) return;
    const url = URL.createObjectURL(file);
    setVideoError(null);
    probingLengthRef.current = false;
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
      if (!cfg.active) return;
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
        if (!vid || !buf || vid.readyState < 2 || probingLengthRef.current) return;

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
          frameTimingRef.current.reset();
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
          const timing = frameTimingRef.current.update(currVidTime, frameImageData);
          simTimeSec = timing.time;
          if (timing.repeated && cachedCvRef.current) shouldRunCv = false;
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

        const analysis = cfg.sourceMode === 'uploaded' ? analysisRef.current : null;
        detections =
          cfg.detectionMode === 'ai' && analysis
            ? analysedDetections(analysis, lastVideoTimeRef.current, cfg.confThreshold)
            : detectorRef.current.detect(frameImageData, {
                confThreshold: cfg.confThreshold,
                mode: cfg.detectionMode === 'motion' ? 'motion' : 'hybrid',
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
            if (cfg.sourceMode === 'synthetic') {
              demoElapsedRef.current += synthRef.current?.getDuration() ?? 0;
            }
          }
          lastSimTimeRef.current = simTimeSec;
          const clockOffset = cfg.sourceMode === 'synthetic' ? demoElapsedRef.current : 0;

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
              timeSec: clockOffset + impact.timeSec,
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

          const shots = shotClassifierRef.current
            .step(simTimeSec, impacts, ball)
            .map((s) => ({ ...s, timeSec: clockOffset + s.timeSec }));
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

      drawOverlays(dCtx, {
        now,
        overlays: cfg.overlays,
        trackerMode: cfg.trackerMode,
        calibratingCorners: cfg.calibratingCorners,
        courtCorners: cfg.courtCorners,
        courtToPixel: homos?.courtToPixel ?? null,
        detections,
        state,
        trail: pixelTrailRef.current,
        forecast,
        bounceTrace: lastBounceTraceRef.current,
        speedKmh,
        liveShot,
      });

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
    if (!vid) return;
    vid.playbackRate = playbackRate;
    if (isPlaying && active && sourceMode === 'uploaded') {
      vid.play().catch(() => {});
    } else {
      vid.pause();
    }
  }, [isPlaying, active, sourceMode, uploadedUrl, playbackRate]);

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
      const next: CourtCorners = [...prev] as [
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
    const blob = analyticsJson({
      source: sourceMode === 'synthetic' ? `synthetic:${scenario}` : uploadedName,
      tracker: trackerMode,
      confThreshold,
      peakSpeedKmh: telemetry.peakSpeedKmh,
      avgSpeedKmh: telemetry.avgSpeedKmh,
      bounces: bounceLog,
      shots: shotLog,
    });
    triggerBlobDownload(blob, 'padelvision_rally_analytics.json');
  };

  const handleReset = () => {
    if (sourceMode === 'synthetic') {
      synthRef.current?.setScenario(scenario);
    } else if (videoElemRef.current) {
      videoElemRef.current.currentTime = 0;
    }
    resetPipelineState();
  };

  const handleTogglePlay = () => {
    // Playing again from the end is a new analysis of the same video
    if (!isPlaying && sourceMode === 'uploaded' && videoElemRef.current?.ended) handleReset();
    setIsPlaying((p) => !p);
  };

  const handleDetectionMode = (mode: BallSource) => {
    setDetectionMode(mode);
    // Results of different detectors must not be mixed
    if (mode !== detectionMode) handleReset();
  };

  const handleAnalyse = async () => {
    if (!uploadedUrl) return;
    analysisAbortRef.current?.abort();
    const abort = new AbortController();
    analysisAbortRef.current = abort;
    setIsPlaying(false);
    try {
      const result = await analyseVideo(
        uploadedUrl,
        (progress) => {
          if (!abort.signal.aborted) setAnalysisState({ status: 'running', progress });
        },
        abort.signal
      );
      if (abort.signal.aborted) return;
      analysisRef.current = result;
      setAnalysisState({
        status: 'done',
        frames: result.frames.length,
        ballFrames: result.frames.filter((f) => f.boxes.some((b) => b.conf >= confThreshold)).length,
      });
      setDetectionMode('ai');
      handleReset();
      setIsPlaying(true);
    } catch (error) {
      if (abort.signal.aborted) return;
      console.error(error);
      setAnalysisState({
        status: 'failed',
        message: 'The AI analysis could not run in this browser. Color detection still works.',
      });
    }
  };

  const handleCancelAnalysis = () => {
    analysisAbortRef.current?.abort();
    setAnalysisState({ status: 'idle' });
  };

  const handleTrackerMode = (mode: TrackerMode) => {
    setTrackerMode(mode);
    (mode === 'kalman' ? kalmanRef : byteTrackRef).current.reset();
  };

  const handleToggleCalibration = () => {
    if (!calibratingCorners) setOverlays((o) => ({ ...o, courtGrid: true }));
    setCalibratingCorners((c) => !c);
  };

  const handleSeek = (timeSec: number) => {
    // Whatever comes after this point is about to be analysed again
    setBounceLog((prev) => prev.filter((b) => b.timeSec < timeSec));
    setShotLog((prev) => prev.filter((s) => s.timeSec < timeSec));
    setVideoTime(timeSec);
    if (videoElemRef.current) videoElemRef.current.currentTime = timeSec;
    lastVideoTimeRef.current = -1;
    frameTimingRef.current.reset();
    cachedCvRef.current = null;
    detectorRef.current.reset();
    pixelTrailRef.current = [];
    courtTrailRef.current = [];
    flightRef.current.reset();
    shotClassifierRef.current.reset();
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
          muted
          playsInline
          preload="auto"
          className="fixed -left-[9999px] top-0 w-px h-px opacity-0 pointer-events-none"
          onLoadedMetadata={(e) => {
            const vid = e.currentTarget;
            vid.playbackRate = playbackRate;
            // Browser-recorded WebM files only learn their length by seeking past the end
            if (vid.duration === Infinity) {
              probingLengthRef.current = true;
              vid.addEventListener(
                'seeked',
                () => {
                  probingLengthRef.current = false;
                  vid.currentTime = 0;
                  if (configRef.current.isPlaying) vid.play().catch(() => {});
                },
                { once: true }
              );
              vid.currentTime = 1e7;
            }
          }}
          onDurationChange={(e) => {
            const { duration } = e.currentTarget;
            setVideoDuration(Number.isFinite(duration) ? duration : 0);
          }}
          onLoadedData={() => {
            if (isPlaying) videoElemRef.current?.play().catch(() => {});
          }}
          onEnded={(e) => {
            // Stop instead of looping, so that every bounce is counted once. The event can also
            // arrive late from the length check above, when the video is already back at the start
            if (!probingLengthRef.current && e.currentTarget.ended) setIsPlaying(false);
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
            <VideoControls
              error={videoError}
              time={videoTime}
              duration={videoDuration}
              onSeek={handleSeek}
              playbackRate={playbackRate}
              onPlaybackRate={setPlaybackRate}
              onCornerPreset={setCourtCorners}
              analysis={analysisState}
              onAnalyse={handleAnalyse}
              onCancelAnalysis={handleCancelAnalysis}
            />
          )}

          <PipelineToolbar
            isPlaying={isPlaying}
            onTogglePlay={handleTogglePlay}
            onReset={handleReset}
            trackerMode={trackerMode}
            onTrackerMode={handleTrackerMode}
            detectionMode={detectionMode}
            onDetectionMode={handleDetectionMode}
            aiReady={sourceMode === 'uploaded' && analysisState.status === 'done'}
            confThreshold={confThreshold}
            onConfThreshold={setConfThreshold}
            calibratingCorners={calibratingCorners}
            onToggleCalibration={handleToggleCalibration}
          />

          {/* Video Overlay Feature Toggles & Telemetry Strip */}
          <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-4">
            <OverlayToggles
              overlays={overlays}
              onChange={setOverlays}
              onResetCorners={
                calibratingCorners ? () => setCourtCorners(DEFAULT_NORMALIZED_COURT_CORNERS) : undefined
              }
            />

            <TelemetryPanel telemetry={telemetry} trackerMode={trackerMode} />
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

          <EventLog
            bounces={bounceLog}
            shots={shotLog}
            onExportJson={handleExportAnalytics}
            onExportCsv={() => triggerBlobDownload(eventsCsv(bounceLog, shotLog), 'padelvision_events.csv')}
          />
        </div>
      </div>
    </div>
  );
}
