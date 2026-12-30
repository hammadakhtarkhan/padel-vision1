import {
  buildCourtHomographies,
  DEFAULT_NORMALIZED_COURT_CORNERS,
  PADEL_COURT_LENGTH_M,
  type Point2D,
} from './homography';
import { projectPoint, recoverCamera, type ProjectionMatrix } from './camera';
import { RallySimulation, type RallyScenarioId } from './rallySimulation';

/**
 * Runs a simulated rally and renders a broadcast-perspective court video frame
 * onto an offscreen HTMLCanvasElement.
 */
export class PadelRallyVideoSynthesizer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private width: number;
  private height: number;
  private camera: ProjectionMatrix;

  private simulation = new RallySimulation();

  constructor(width = 960, height = 540) {
    this.width = width;
    this.height = height;
    this.canvas = document.createElement('canvas');
    this.canvas.width = width;
    this.canvas.height = height;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Could not initialize 2D canvas context');
    this.ctx = ctx;

    const h = buildCourtHomographies(DEFAULT_NORMALIZED_COURT_CORNERS, width, height);
    if (!h) throw new Error('Could not initialize default court homography');
    const camera = recoverCamera(h.courtToPixel, width, height);
    if (!camera) throw new Error('Could not recover default camera');
    this.camera = camera;
  }

  public setScenario(id: RallyScenarioId): void {
    this.simulation.setScenario(id);
  }

  public getTime(): number {
    return this.simulation.getTime();
  }

  public getDuration(): number {
    return this.simulation.getDuration();
  }

  public getGroundTruthPixel(): Point2D {
    const { x, y, z } = this.simulation.getBall();
    return this.project3D(x, y, z);
  }

  private project3D(xM: number, yM: number, zM: number): Point2D {
    return projectPoint(this.camera, { x: xM, y: yM, z: zM });
  }

  public step(dt: number): ImageData {
    this.simulation.step(dt);
    return this.renderCurrentFrame();
  }

  /** Renders the current state without advancing the simulation (used while paused). */
  public renderCurrentFrame(): ImageData {
    this.renderFrame();
    return this.ctx.getImageData(0, 0, this.width, this.height);
  }

  private renderFrame(): void {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;

    // Arena backdrop
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, '#0f172a');
    bg.addColorStop(0.35, '#1e293b');
    bg.addColorStop(1, '#111827');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Outer run-off turf (dark slate-emerald)
    const outerTL = this.project3D(-1.6, -1.2, 0);
    const outerTR = this.project3D(11.6, -1.2, 0);
    const outerBR = this.project3D(11.6, 21.4, 0);
    const outerBL = this.project3D(-1.6, 21.4, 0);
    ctx.beginPath();
    ctx.moveTo(outerTL.x, outerTL.y);
    ctx.lineTo(outerTR.x, outerTR.y);
    ctx.lineTo(outerBR.x, outerBR.y);
    ctx.lineTo(outerBL.x, outerBL.y);
    ctx.closePath();
    ctx.fillStyle = '#1b3a4b';
    ctx.fill();

    // Main WPT-style Blue Padel Turf
    const cTL = this.project3D(0, 0, 0);
    const cTR = this.project3D(10, 0, 0);
    const cBR = this.project3D(10, 20, 0);
    const cBL = this.project3D(0, 20, 0);
    ctx.beginPath();
    ctx.moveTo(cTL.x, cTL.y);
    ctx.lineTo(cTR.x, cTR.y);
    ctx.lineTo(cBR.x, cBR.y);
    ctx.lineTo(cBL.x, cBL.y);
    ctx.closePath();
    const turfGrad = ctx.createLinearGradient(0, cTL.y, 0, cBL.y);
    turfGrad.addColorStop(0, '#134e9b');
    turfGrad.addColorStop(1, '#1d63b8');
    ctx.fillStyle = turfGrad;
    ctx.fill();

    // Court white boundary & service lines
    const drawCourtLine = (x1: number, y1: number, x2: number, y2: number, widthPx = 2) => {
      const p1 = this.project3D(x1, y1, 0);
      const p2 = this.project3D(x2, y2, 0);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.88)';
      ctx.lineWidth = widthPx;
      ctx.stroke();
    };

    drawCourtLine(0, 0, 10, 0, 2);
    drawCourtLine(10, 0, 10, 20, 2.2);
    drawCourtLine(10, 20, 0, 20, 2.5);
    drawCourtLine(0, 20, 0, 0, 2.2);
    // Service lines (6.95m from net => y = 3.05 and y = 16.95)
    drawCourtLine(0, 3.05, 10, 3.05, 1.8);
    drawCourtLine(0, 16.95, 10, 16.95, 2.0);
    // Center service line
    drawCourtLine(5, 3.05, 5, 16.95, 1.8);

    // Far Back Glass Wall (3m high)
    const fgBL = this.project3D(0, 0, 0);
    const fgBR = this.project3D(10, 0, 0);
    const fgTR = this.project3D(10, 0, 3.0);
    const fgTL = this.project3D(0, 0, 3.0);
    ctx.beginPath();
    ctx.moveTo(fgBL.x, fgBL.y);
    ctx.lineTo(fgBR.x, fgBR.y);
    ctx.lineTo(fgTR.x, fgTR.y);
    ctx.lineTo(fgTL.x, fgTL.y);
    ctx.closePath();
    ctx.fillStyle = 'rgba(148, 197, 255, 0.14)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(203, 213, 225, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Glass panel vertical seams on far wall
    for (const gx of [2, 4, 6, 8]) {
      const b = this.project3D(gx, 0, 0);
      const t = this.project3D(gx, 0, 3.0);
      ctx.beginPath();
      ctx.moveTo(b.x, b.y);
      ctx.lineTo(t.x, t.y);
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.22)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Side glass panels (4m from far & near corners)
    const drawSideGlass = (x: number, y1: number, y2: number, heightM: number) => {
      const p1 = this.project3D(x, y1, 0);
      const p2 = this.project3D(x, y2, 0);
      const p3 = this.project3D(x, y2, heightM);
      const p4 = this.project3D(x, y1, heightM);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.lineTo(p3.x, p3.y);
      ctx.lineTo(p4.x, p4.y);
      ctx.closePath();
      ctx.fillStyle = 'rgba(186, 230, 253, 0.10)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(203, 213, 225, 0.35)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    };
    drawSideGlass(0, 0, 4, 3.0);
    drawSideGlass(10, 0, 4, 3.0);
    drawSideGlass(0, 16, 20, 3.0);
    drawSideGlass(10, 16, 20, 3.0);

    // Center Net (y = 10, height = 0.88m)
    const nL0 = this.project3D(0, 10, 0);
    const nR0 = this.project3D(10, 10, 0);
    const nR1 = this.project3D(10, 10, 0.88);
    const nL1 = this.project3D(0, 10, 0.88);
    ctx.beginPath();
    ctx.moveTo(nL0.x, nL0.y);
    ctx.lineTo(nR0.x, nR0.y);
    ctx.lineTo(nR1.x, nR1.y);
    ctx.lineTo(nL1.x, nL1.y);
    ctx.closePath();
    ctx.fillStyle = 'rgba(15, 23, 42, 0.42)';
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(nL1.x, nL1.y);
    ctx.lineTo(nR1.x, nR1.y);
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Subtle moving player silhouettes (using cool navy/crimson colors so they don't trigger yellow ball HSV mask)
    const drawPlayer = (pxM: number, pyM: number, jersey: string) => {
      const foot = this.project3D(pxM, pyM, 0);
      const head = this.project3D(pxM, pyM, 1.75);
      const heightPx = Math.max(24, foot.y - head.y);
      const bodyW = heightPx * 0.32;

      // Ground shadow
      ctx.beginPath();
      ctx.ellipse(foot.x, foot.y, bodyW * 0.65, bodyW * 0.25, 0, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(2, 6, 23, 0.45)';
      ctx.fill();

      // Torso
      ctx.fillStyle = jersey;
      ctx.beginPath();
      ctx.roundRect(foot.x - bodyW / 2, head.y + heightPx * 0.22, bodyW, heightPx * 0.45, 5);
      ctx.fill();

      // Shorts
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(foot.x - bodyW * 0.42, head.y + heightPx * 0.65, bodyW * 0.84, heightPx * 0.22);

      // Head
      ctx.beginPath();
      ctx.arc(foot.x, head.y + heightPx * 0.12, bodyW * 0.3, 0, Math.PI * 2);
      ctx.fillStyle = '#cbd5e1';
      ctx.fill();
    };

    const sway = Math.sin(this.simulation.getTime() * 1.8) * 0.55;
    drawPlayer(2.6 + sway, 3.2, '#334155');
    drawPlayer(7.4 - sway * 0.8, 3.8, '#334155');
    drawPlayer(2.9 - sway * 0.6, 16.4, '#b91c1c');
    drawPlayer(7.2 + sway * 0.7, 15.8, '#b91c1c');

    // Ball shadow on court floor
    const ball = this.simulation.getBall();
    const shadowPos = this.project3D(ball.x, ball.y, 0);
    const shadowScale = Math.max(0.35, 1 - ball.z / 7);
    ctx.beginPath();
    ctx.ellipse(
      shadowPos.x,
      shadowPos.y,
      6.5 * shadowScale,
      3.0 * shadowScale,
      0,
      0,
      Math.PI * 2
    );
    ctx.fillStyle = `rgba(2, 6, 23, ${0.42 * shadowScale})`;
    ctx.fill();

    // Optic-yellow pressurized padel ball
    const ballPos = this.project3D(ball.x, ball.y, ball.z);
    const depthScale = 0.62 + (ball.y / PADEL_COURT_LENGTH_M) * 0.68;
    const radiusPx = Math.max(5.5, 7.8 * depthScale);

    const ballGrad = ctx.createRadialGradient(
      ballPos.x - radiusPx * 0.28,
      ballPos.y - radiusPx * 0.28,
      radiusPx * 0.12,
      ballPos.x,
      ballPos.y,
      radiusPx
    );
    ballGrad.addColorStop(0, '#ecff4d');
    ballGrad.addColorStop(0.55, '#d9f926');
    ballGrad.addColorStop(1, '#84cc16');

    ctx.beginPath();
    ctx.arc(ballPos.x, ballPos.y, radiusPx, 0, Math.PI * 2);
    ctx.fillStyle = ballGrad;
    ctx.fill();
  }

  public getCanvas(): HTMLCanvasElement {
    return this.canvas;
  }
}

/**
 * Records a clean 30fps WebM video of the selected synthetic rally scenario
 * so users have a real video file for testing or YOLOv8 frame extraction.
 */
export async function recordSampleRallyWebm(
  scenarioId: RallyScenarioId,
  onProgress?: (pct: number) => void
): Promise<Blob> {
  const synth = new PadelRallyVideoSynthesizer(960, 540);
  synth.setScenario(scenarioId);
  const canvas = synth.getCanvas();
  const durationSec = synth.getDuration();

  const stream = canvas.captureStream(30);
  const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
    ? 'video/webm;codecs=vp9'
    : 'video/webm';
  const recorder = new MediaRecorder(stream, {
    mimeType,
    videoBitsPerSecond: 3_500_000,
  });

  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (ev) => {
    if (ev.data.size > 0) chunks.push(ev.data);
  };

  const done = new Promise<Blob>((resolve) => {
    recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }));
  });

  recorder.start(200);

  // The recorder timestamps frames by wall clock, so advance the rally by the time that really
  // passed; fixed steps would come out as slow motion whenever a frame is late
  const startedAt = performance.now();
  let simulated = 0;
  while (simulated < durationSec - 0.02) {
    await new Promise((r) => setTimeout(r, 1000 / 30));
    const elapsed = Math.min(durationSec - 0.01, (performance.now() - startedAt) / 1000);
    while (elapsed - simulated >= 0.005) {
      const dt = Math.min(0.05, elapsed - simulated);
      synth.step(dt);
      simulated += dt;
    }
    onProgress?.(Math.round((simulated / durationSec) * 100));
  }

  recorder.stop();
  stream.getTracks().forEach((t) => t.stop());
  if (onProgress) onProgress(100);
  return done;
}

