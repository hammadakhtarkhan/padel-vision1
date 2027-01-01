import type { InferenceSession, Tensor } from 'onnxruntime-web';
// Served as they are: the runtime starts its worker threads from these very scripts
import cpuScript from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import cpuBinary from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import gpuScript from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import gpuBinary from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';

/** The size the network was trained with: 1280x720 video plus padding to a multiple of 32. */
export const INPUT_W = 1280;
export const INPUT_H = 736;
/** Side of the square searched when the ball's position is roughly known. */
export const WINDOW = 320;

const STRIDES = [8, 16, 32];
const DISTANCE_BINS = 16;
const MIN_CONFIDENCE = 0.1;
const MAX_OVERLAP = 0.45;

/** A detected ball; x and y are the top left corner. */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
  conf: number;
}

export interface BallModel {
  device: 'GPU' | 'CPU';
  /** Finds balls in a picture of INPUT_W x INPUT_H, or only in the WINDOW square at the given corner. */
  detect(picture: ImageData, corner?: { x: number; y: number }): Promise<Box[]>;
  release(): Promise<void>;
}

/**
 * Decodes one output scale. Every cell holds a confidence and, for each side of the box, a
 * distribution over distances from the cell center.
 */
export function decodeScale(
  scores: ArrayLike<number>,
  boxes: ArrayLike<number>,
  cols: number,
  rows: number,
  stride: number
): Box[] {
  const cells = cols * rows;
  const minScore = Math.log(MIN_CONFIDENCE / (1 - MIN_CONFIDENCE));
  const found: Box[] = [];
  for (let cell = 0; cell < cells; cell++) {
    if (scores[cell] < minScore) continue;
    const [left, top, right, bottom] = [0, 1, 2, 3].map((side) => {
      let sum = 0;
      let mean = 0;
      for (let bin = 0; bin < DISTANCE_BINS; bin++) {
        const p = Math.exp(boxes[(side * DISTANCE_BINS + bin) * cells + cell]);
        sum += p;
        mean += p * bin;
      }
      return (mean / sum) * stride;
    });
    const cx = ((cell % cols) + 0.5) * stride;
    const cy = (Math.floor(cell / cols) + 0.5) * stride;
    found.push({
      x: cx - left,
      y: cy - top,
      w: left + right,
      h: top + bottom,
      conf: 1 / (1 + Math.exp(-scores[cell])),
    });
  }
  return found;
}

/** Keeps the most confident of overlapping boxes. */
export function dropDuplicates(boxes: Box[]): Box[] {
  const kept: Box[] = [];
  for (const box of [...boxes].sort((a, b) => b.conf - a.conf)) {
    const duplicate = kept.some((k) => {
      const w = Math.min(k.x + k.w, box.x + box.w) - Math.max(k.x, box.x);
      const h = Math.min(k.y + k.h, box.y + box.h) - Math.max(k.y, box.y);
      const shared = Math.max(0, w) * Math.max(0, h);
      return shared / (k.w * k.h + box.w * box.h - shared) > MAX_OVERLAP;
    });
    if (!duplicate) kept.push(box);
  }
  return kept;
}

async function supportsGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } }).gpu;
    const adapter = await gpu?.requestAdapter();
    return adapter?.features.has('shader-f16') ?? false;
  } catch {
    return false;
  }
}

// The runtimes load on demand, so visitors who never analyse a video do not download them
async function openOnGpu() {
  const ort = await import('onnxruntime-web/webgpu');
  ort.env.wasm.wasmPaths = { mjs: gpuScript, wasm: gpuBinary };
  const session = await ort.InferenceSession.create(`${import.meta.env.BASE_URL}models/padel-ball-gpu.onnx`, {
    executionProviders: ['webgpu'],
  });
  return { ort, session };
}

async function openOnCpu() {
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.wasmPaths = { mjs: cpuScript, wasm: cpuBinary };
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 1) : 1;
  const session = await ort.InferenceSession.create(`${import.meta.env.BASE_URL}models/padel-ball-cpu.onnx`, {
    executionProviders: ['wasm'],
  });
  return { ort, session };
}

function wrap(
  session: InferenceSession,
  createTensor: (data: Float32Array, dims: number[]) => Tensor,
  device: BallModel['device']
): BallModel {
  return {
    device,
    async detect(picture, corner) {
      const [x0, y0] = corner ? [corner.x, corner.y] : [0, 0];
      const [w, h] = corner ? [WINDOW, WINDOW] : [picture.width, picture.height];
      const pixels = new Float32Array(3 * w * h);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const from = ((y0 + y) * picture.width + x0 + x) * 4;
          const to = y * w + x;
          for (let c = 0; c < 3; c++) pixels[c * w * h + to] = picture.data[from + c] / 255;
        }
      }
      const input = createTensor(pixels, [1, 3, h, w]);
      const outputs = await session.run({ images: input });
      const boxes = STRIDES.flatMap((stride) => {
        const scores = outputs[`score${stride}`];
        const [, , rows, cols] = scores.dims;
        return decodeScale(
          scores.data as Float32Array,
          outputs[`box${stride}`].data as Float32Array,
          cols,
          rows,
          stride
        );
      });
      input.dispose();
      Object.values(outputs).forEach((o) => o.dispose());
      return dropDuplicates(boxes).map((b) => ({ ...b, x: b.x + x0, y: b.y + y0 }));
    },
    release: () => session.release(),
  };
}

/** Loads the ball detector; the graphics card is used when the browser allows it. */
export async function loadBallModel(): Promise<BallModel> {
  if (await supportsGpu()) {
    try {
      const { ort, session } = await openOnGpu();
      const model = wrap(session, (data, dims) => new ort.Tensor('float32', data, dims), 'GPU');
      // Some drivers only fail once the model really runs, so try it before relying on it
      await model.detect(new ImageData(WINDOW, WINDOW));
      return model;
    } catch (error) {
      console.warn('The model could not start on the graphics card; using the processor.', error);
    }
  }
  const { ort, session } = await openOnCpu();
  return wrap(session, (data, dims) => new ort.Tensor('float32', data, dims), 'CPU');
}
