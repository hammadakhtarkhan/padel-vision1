import { INPUT_H, INPUT_W, loadBallModel, WINDOW, type BallModel, type Box } from './ballModel';

export interface AnalysedFrame {
  time: number;
  /** In pixels of the video. */
  boxes: Box[];
}

export interface AnalysisProgress {
  /** Share of the video done, 0 to 1. */
  done: number;
  secondsLeft: number | null;
  device: BallModel['device'] | null;
}

export interface VideoAnalysis {
  frames: AnalysedFrame[];
  width: number;
  height: number;
}

const once = (target: EventTarget, event: string) =>
  new Promise<void>((resolve, reject) => {
    target.addEventListener(event, () => resolve(), { once: true });
    target.addEventListener('error', () => reject(new Error('The video could not be read.')), { once: true });
  });

/** Moves to a moment and returns the exact timestamp of the frame shown there. */
async function showFrameAt(video: HTMLVideoElement, time: number): Promise<number> {
  const shown =
    'requestVideoFrameCallback' in video
      ? new Promise<number>((resolve) => video.requestVideoFrameCallback((_, meta) => resolve(meta.mediaTime)))
      : null;
  const seeked = once(video, 'seeked');
  video.currentTime = time;
  await seeked;
  // The callback stays silent when the browser does not need to repaint
  const fallback = new Promise<number>((resolve) => setTimeout(() => resolve(video.currentTime), 250));
  return shown ? Promise.race([shown, fallback]) : video.currentTime;
}

/** A ball this certain is good enough to keep following it. */
const FOLLOW_CONFIDENCE = 0.25;
const MAX_STEP_PX = 150;

/**
 * Follows the ball: once found, only a window around its expected position is searched, which is
 * many times faster. The whole picture is searched again whenever the ball is not there.
 */
export function createBallFollower(model: Pick<BallModel, 'detect'>) {
  let last: { x: number; y: number } | null = null;
  let step = { x: 0, y: 0 };

  return async (picture: ImageData): Promise<Box[]> => {
    let boxes: Box[] = [];
    if (last) {
      const corner = {
        x: Math.round(Math.max(0, Math.min(picture.width - WINDOW, last.x + step.x - WINDOW / 2))),
        y: Math.round(Math.max(0, Math.min(picture.height - WINDOW, last.y + step.y - WINDOW / 2))),
      };
      boxes = await model.detect(picture, corner);
    }
    if (!boxes[0] || boxes[0].conf < FOLLOW_CONFIDENCE) boxes = await model.detect(picture);

    const best = boxes[0];
    if (!best || best.conf < FOLLOW_CONFIDENCE) {
      last = null;
      step = { x: 0, y: 0 };
      return boxes;
    }
    const now = { x: best.x + best.w / 2, y: best.y + best.h / 2 };
    const moved = last ? { x: now.x - last.x, y: now.y - last.y } : { x: 0, y: 0 };
    step = Math.hypot(moved.x, moved.y) < MAX_STEP_PX ? moved : { x: 0, y: 0 };
    last = now;
    return boxes;
  };
}

/** Runs the ball detector on every frame of a video, independent of playback. */
export async function analyseVideo(
  url: string,
  onProgress: (progress: AnalysisProgress) => void,
  signal: AbortSignal
): Promise<VideoAnalysis> {
  onProgress({ done: 0, secondsLeft: null, device: null });
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.style.cssText = 'position:fixed;left:-9999px;width:1px;height:1px';
  document.body.appendChild(video);
  let model: BallModel | null = null;

  try {
    const ready = once(video, 'loadeddata');
    video.src = url;
    await ready;
    if (video.duration === Infinity) {
      const end = once(video, 'seeked');
      video.currentTime = 1e7; // browser-recorded files only learn their length this way
      await end;
    }
    const { duration, videoWidth: width, videoHeight: height } = video;
    signal.throwIfAborted();
    model = await loadBallModel();
    const findBall = createBallFollower(model);

    const canvas = document.createElement('canvas');
    canvas.width = INPUT_W;
    canvas.height = INPUT_H;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not initialize 2D canvas context');
    context.fillStyle = 'rgb(114, 114, 114)'; // the padding color used in training
    context.fillRect(0, 0, INPUT_W, INPUT_H);
    const scale = Math.min(INPUT_W / width, INPUT_H / height);
    const left = Math.round((INPUT_W - width * scale) / 2);
    const top = Math.round((INPUT_H - height * scale) / 2);

    const frames: AnalysedFrame[] = [];
    const startedAt = performance.now();
    let spacing = 1 / 60;
    let target = 0;
    while (target < duration) {
      signal.throwIfAborted();
      const time = await showFrameAt(video, target);
      const last = frames[frames.length - 1];
      if (last && time <= last.time + 1e-4) {
        target += spacing / 2; // still the same frame
        continue;
      }
      if (last) {
        const gap = time - last.time;
        spacing = frames.length === 1 ? gap : Math.max(1 / 120, Math.min(spacing, gap));
      }
      context.drawImage(video, left, top, width * scale, height * scale);
      const boxes = await findBall(context.getImageData(0, 0, INPUT_W, INPUT_H));
      frames.push({
        time,
        boxes: boxes.map((b) => ({
          x: (b.x - left) / scale,
          y: (b.y - top) / scale,
          w: b.w / scale,
          h: b.h / scale,
          conf: b.conf,
        })),
      });
      // Just past the start of the next frame: no frame is skipped, at worst this one is seen twice
      target = time + spacing * (frames.length === 1 ? 0.6 : 1.05);
      const done = Math.min(1, time / duration);
      const elapsed = (performance.now() - startedAt) / 1000;
      onProgress({ done, secondsLeft: done > 0.01 ? (elapsed / done) * (1 - done) : null, device: model.device });
    }
    return { frames, width, height };
  } finally {
    video.removeAttribute('src');
    video.load();
    video.remove();
    await model?.release();
  }
}

/** The analysed frame shown at a playback time, or null when it was not analysed. */
export function frameAt(analysis: VideoAnalysis, time: number): AnalysedFrame | null {
  const { frames } = analysis;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].time < time) lo = mid + 1;
    else hi = mid;
  }
  const nearest = [frames[lo - 1], frames[lo]]
    .filter((f) => f !== undefined)
    .sort((a, b) => Math.abs(a.time - time) - Math.abs(b.time - time))[0];
  return nearest && Math.abs(nearest.time - time) < 0.02 ? nearest : null;
}
