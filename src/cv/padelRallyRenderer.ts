import {
  buildCourtHomographies,
  DEFAULT_NORMALIZED_COURT_CORNERS,
  PADEL_COURT_LENGTH_M,
  PADEL_COURT_WIDTH_M,
  type Point2D,
} from './homography';
import { projectPoint, recoverCamera, type ProjectionMatrix } from './camera';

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

interface Ball3D {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
}

interface ShotImpulse {
  triggerTime: number;
  pos: [number, number, number];
  vel: [number, number, number];
  label: string;
}

const SCENARIO_SHOTS: Record<RallyScenarioId, ShotImpulse[]> = {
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

/**
 * Simulates 3D padel ball physics and renders a broadcast-perspective court video frame
 * onto an offscreen HTMLCanvasElement.
 */
export class PadelRallyVideoSynthesizer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private width: number;
  private height: number;
  private camera: ProjectionMatrix;

  private scenario: RallyScenarioId = 'bandeja-glass';
  private simTime = 0;
  private shotIndex = 0;
  private ball: Ball3D = { x: 2.2, y: 17.5, z: 1.1, vx: 2.6, vy: -13.5, vz: 4.9 };
  private actualEvents: Array<{ time: number; surface: 'ground' | 'back-glass' | 'side-glass'; x: number; y: number }> = [];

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

    this.setScenario('bandeja-glass');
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

  public getGroundTruthPixel(): Point2D {
    return this.project3D(this.ball.x, this.ball.y, this.ball.z);
  }

  public getRecentActualEvents(): typeof this.actualEvents {
    return this.actualEvents;
  }

  private project3D(xM: number, yM: number, zM: number): Point2D {
    return projectPoint(this.camera, { x: xM, y: yM, z: zM });
  }

  public step(dt: number): ImageData {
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

    const sway = Math.sin(this.simTime * 1.8) * 0.55;
    drawPlayer(2.6 + sway, 3.2, '#334155');
    drawPlayer(7.4 - sway * 0.8, 3.8, '#334155');
    drawPlayer(2.9 - sway * 0.6, 16.4, '#b91c1c');
    drawPlayer(7.2 + sway * 0.7, 15.8, '#b91c1c');

    // Ball shadow on court floor
    const shadowPos = this.project3D(this.ball.x, this.ball.y, 0);
    const shadowScale = Math.max(0.35, 1 - this.ball.z / 7);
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
    const ballPos = this.project3D(this.ball.x, this.ball.y, this.ball.z);
    const depthScale = 0.62 + (this.ball.y / PADEL_COURT_LENGTH_M) * 0.68;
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

