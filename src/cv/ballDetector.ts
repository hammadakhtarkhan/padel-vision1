export interface BallDetection {
  x: number;      // top-left pixel x
  y: number;      // top-left pixel y
  w: number;      // box width px
  h: number;      // box height px
  cx: number;     // center x px
  cy: number;     // center y px
  conf: number;   // confidence [0..1]
  area: number;   // foreground pixels
}

export type DetectionMode = 'hybrid' | 'motion';

export interface LearnedBallAppearance {
  r: number;
  g: number;
  b: number;
  luma: number;
  hue: number;
  sat: number;
}

export interface DetectorOptions {
  confThreshold: number;
  mode?: DetectionMode;
  roiHint?: { cx: number; cy: number; radius: number } | null;
  velHint?: { vx: number; vy: number } | null;
}

function rgbToHsv(r: number, g: number, b: number): { hue: number; sat: number; maxC: number; delta: number } {
  const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
  const minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
  const delta = maxC - minC;
  const sat = maxC > 0 ? delta / maxC : 0;

  let hue = 0;
  if (delta > 6) {
    if (maxC === r) {
      hue = 60 * (((g - b) / delta) % 6);
    } else if (maxC === g) {
      hue = 60 * ((b - r) / delta + 2);
    } else {
      hue = 60 * ((r - g) / delta + 4);
    }
    if (hue < 0) hue += 360;
  }
  return { hue, sat, maxC, delta };
}

/**
 * Pixel-level Padel Ball Detector with:
 * - Global camera motion estimation (handles handheld/panning videos safely)
 * - Dual frame-delta & EMA background subtraction (suppresses static sponsor logos)
 * - Click-to-sample adaptive ball appearance matching (handles custom indoor lighting/colors)
 * - Outer-ring isolation & upper-column human silhouette rejection (filters out feet/shoes)
 */
export class PixelBallDetector {
  private prevLuma: Float32Array | null = null;
  private bgLuma: Float32Array | null = null;
  private prevW = 0;
  private prevH = 0;
  private warmupFrames = 0;
  private learnedBall: LearnedBallAppearance | null = null;

  public reset(): void {
    this.prevLuma = null;
    this.bgLuma = null;
    this.prevW = 0;
    this.prevH = 0;
    this.warmupFrames = 0;
  }

  public clearLearnedAppearance(): void {
    this.learnedBall = null;
  }

  public learnAppearance(imageData: ImageData, cx: number, cy: number): LearnedBallAppearance | null {
    const { width, height, data } = imageData;
    const x0 = Math.max(0, Math.round(cx) - 4);
    const x1 = Math.min(width - 1, Math.round(cx) + 4);
    const y0 = Math.max(0, Math.round(cy) - 4);
    const y1 = Math.min(height - 1, Math.round(cy) + 4);

    let bestLuma = -1;
    let bestSample: LearnedBallAppearance | null = null;

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const idx = (y * width + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        const { hue, sat } = rgbToHsv(r, g, b);
        const score = luma + sat * 80;
        if (score > bestLuma) {
          bestLuma = score;
          bestSample = { r, g, b, luma, hue, sat };
        }
      }
    }

    this.learnedBall = bestSample;
    return bestSample;
  }

  public detect(imageData: ImageData, options: DetectorOptions): BallDetection[] {
    const { width, height, data } = imageData;
    const totalPixels = width * height;
    const mode: DetectionMode = options.mode ?? 'hybrid';

    if (!this.prevLuma || !this.bgLuma || this.prevW !== width || this.prevH !== height) {
      this.prevLuma = new Float32Array(totalPixels);
      this.bgLuma = new Float32Array(totalPixels);
      for (let i = 0; i < totalPixels; i++) {
        const d = i * 4;
        const l = 0.299 * data[d] + 0.587 * data[d + 1] + 0.114 * data[d + 2];
        this.prevLuma[i] = l;
        this.bgLuma[i] = l;
      }
      this.prevW = width;
      this.prevH = height;
      this.warmupFrames = 1;
    } else {
      this.warmupFrames++;
    }

    // Estimate global camera pan/shake from sparse grid median frame difference
    let sampleSum = 0;
    let sampleCount = 0;
    for (let sy = 20; sy < height - 20; sy += 36) {
      for (let sx = 20; sx < width - 20; sx += 48) {
        const idx = sy * width + sx;
        const d = idx * 4;
        const l = 0.299 * data[d] + 0.587 * data[d + 1] + 0.114 * data[d + 2];
        sampleSum += Math.abs(l - this.prevLuma[idx]);
        sampleCount++;
      }
    }
    const globalCamMotion = sampleCount > 0 ? sampleSum / sampleCount : 0;
    const isMovingCamera = globalCamMotion > 5.5;
    const motionFloor = isMovingCamera ? Math.min(24, globalCamMotion * 1.45) : 7;

    const scoreGrid = new Float32Array(totalPixels);
    const frameDiffGrid = new Float32Array(totalPixels);
    const bgDiffGrid = new Float32Array(totalPixels);
    const nextLuma = new Float32Array(totalPixels);

    const bgAlpha = this.warmupFrames < 6 ? 0.25 : isMovingCamera ? 0.22 : 0.08;

    for (let i = 0; i < totalPixels; i++) {
      const d = i * 4;
      const r = data[d];
      const g = data[d + 1];
      const b = data[d + 2];

      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const frameDiff = Math.max(0, Math.abs(luma - this.prevLuma[i]) - (isMovingCamera ? globalCamMotion * 0.7 : 0));
      const bgDiff = Math.max(0, Math.abs(luma - this.bgLuma[i]) - (isMovingCamera ? globalCamMotion * 0.7 : 0));

      nextLuma[i] = luma;
      this.bgLuma[i] = this.bgLuma[i] * (1 - bgAlpha) + luma * bgAlpha;

      frameDiffGrid[i] = frameDiff;
      bgDiffGrid[i] = bgDiff;

      if (luma < 55) continue;

      const motion = Math.max(frameDiff, bgDiff * 0.9);
      if (frameDiff < 6 && bgDiff < 9) continue;

      const { hue, sat, maxC, delta } = rgbToHsv(r, g, b);

      // Optic yellow / yellow-green spectrum
      const inYellowGreenHue =
        delta >= 16 && sat >= 0.15 && hue >= 34 && hue <= 102 && g >= b + 8;

      // Adaptive learned color match when user clicked their ball
      let matchesLearned = false;
      if (this.learnedBall) {
        const colorDist = Math.hypot(r - this.learnedBall.r, g - this.learnedBall.g, b - this.learnedBall.b);
        matchesLearned = colorDist < 68 && Math.abs(luma - this.learnedBall.luma) < 55;
      }

      const isMovingBrightBall = motion >= 16 && luma >= 130 && g >= b - 3;

      if (mode === 'motion') {
        if (motion < 15 || luma < 110) continue;
      } else {
        if (!inYellowGreenHue && !matchesLearned && !isMovingBrightBall) continue;
      }

      let chromaScore = 0;
      if (matchesLearned) {
        chromaScore = 0.82;
      } else if (inYellowGreenHue) {
        const hueCenter = 64;
        const hueDist = Math.max(0, Math.abs(hue - hueCenter) - 12);
        const hueScore = Math.max(0, 1 - hueDist / 28);
        const satScore = Math.min(1, (sat - 0.13) / 0.45);
        const valScore = Math.min(1, (maxC - 75) / 145);
        chromaScore = hueScore * 0.48 + satScore * 0.30 + valScore * 0.22;
      } else {
        chromaScore = Math.min(0.64, 0.32 + (motion - 15) / 70);
      }

      if (chromaScore >= 0.30) {
        scoreGrid[i] = chromaScore;
      }
    }

    this.prevLuma = nextLuma;

    // 8-neighbor BFS connected component clustering
    const visited = new Uint8Array(totalPixels);
    const detections: BallDetection[] = [];
    const queue = new Int32Array(totalPixels);

    const minAreaPx = 4;
    const maxAreaPx = 380;
    const maxDimPx = 28;

    for (let i = 0; i < totalPixels; i++) {
      if (scoreGrid[i] < 0.30 || visited[i]) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = i;
      visited[i] = 1;

      let minX = width;
      let maxX = 0;
      let minY = height;
      let maxY = 0;
      let sumX = 0;
      let sumY = 0;
      let sumWeight = 0;
      let sumChroma = 0;
      let sumFrameDiff = 0;
      let maxFrameDiff = 0;
      let count = 0;

      while (head < tail) {
        const curr = queue[head++];
        const px = curr % width;
        const py = (curr / width) | 0;
        const sc = scoreGrid[curr];
        const fd = frameDiffGrid[curr];

        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;

        sumX += px * sc;
        sumY += py * sc;
        sumWeight += sc;
        sumChroma += sc;
        sumFrameDiff += fd;
        if (fd > maxFrameDiff) maxFrameDiff = fd;
        count++;

        for (let dy = -1; dy <= 1; dy++) {
          const ny = py + dy;
          if (ny < 0 || ny >= height) continue;
          const rowOff = ny * width;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = px + dx;
            if (nx < 0 || nx >= width) continue;
            const nIdx = rowOff + nx;
            if (!visited[nIdx] && scoreGrid[nIdx] >= 0.30) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      if (count < minAreaPx || count > maxAreaPx) continue;

      const boxW = maxX - minX + 1;
      const boxH = maxY - minY + 1;
      const cx = sumX / sumWeight;
      const cy = sumY / sumWeight;

      const roiDist = options.roiHint
        ? Math.hypot(cx - options.roiHint.cx, cy - options.roiHint.cy)
        : Infinity;
      const inTightRoi = options.roiHint ? roiDist < 75 : false;
      const inRoi = options.roiHint ? roiDist < options.roiHint.radius : false;
      const highSpeedHint = options.velHint ? Math.hypot(options.velHint.vx, options.velHint.vy) > 420 : false;

      const effMaxDim = inTightRoi && highSpeedHint ? 38 : maxDimPx;
      if (boxW > effMaxDim || boxH > effMaxDim) continue;

      const aspect = Math.max(boxW, boxH) / Math.max(1, Math.min(boxW, boxH));
      const maxAspect = inTightRoi && highSpeedHint ? 4.4 : 3.2;
      if (aspect > maxAspect) continue;

      const avgFrameDiff = sumFrameDiff / count;
      if (avgFrameDiff < motionFloor && maxFrameDiff < motionFloor + 7) continue;

      // 1. Outer Ring Isolation Check (rejects sponsor logos & court lines)
      const ringRadius = Math.max(boxW, boxH) * 0.75 + 5;
      let ringActiveCount = 0;
      let ringSamples = 0;
      for (let a = 0; a < 12; a++) {
        const ang = (a / 12) * Math.PI * 2;
        const rx = Math.round(cx + Math.cos(ang) * ringRadius);
        const ry = Math.round(cy + Math.sin(ang) * ringRadius);
        if (rx >= 0 && rx < width && ry >= 0 && ry < height) {
          ringSamples++;
          const rIdx = ry * width + rx;
          if (scoreGrid[rIdx] >= 0.30 || (!isMovingCamera && bgDiffGrid[rIdx] >= 16)) {
            ringActiveCount++;
          }
        }
      }
      const ringDensity = ringSamples > 0 ? ringActiveCount / ringSamples : 0;
      if (ringDensity > (inTightRoi ? 0.58 : 0.36)) continue;

      // 2. Upper-Column Human Body Check (rejects feet/shoes when camera is stable)
      if (!isMovingCamera) {
        const colHalfW = 16;
        const colTop = Math.max(0, Math.round(minY - 56));
        const colBot = Math.max(0, Math.round(minY - 6));
        let upperMoving = 0;
        let upperTotal = 0;
        if (colBot > colTop + 8) {
          const xStart = Math.max(0, Math.round(cx - colHalfW));
          const xEnd = Math.min(width - 1, Math.round(cx + colHalfW));
          for (let uy = colTop; uy < colBot; uy += 2) {
            const rowOff = uy * width;
            for (let ux = xStart; ux <= xEnd; ux += 2) {
              upperTotal++;
              const uIdx = rowOff + ux;
              if (bgDiffGrid[uIdx] >= 13 || frameDiffGrid[uIdx] >= 11) {
                upperMoving++;
              }
            }
          }
        }
        const upperBodyRatio = upperTotal > 0 ? upperMoving / upperTotal : 0;
        if (upperBodyRatio > (inTightRoi ? 0.44 : 0.18)) continue;
      }

      const avgChroma = sumChroma / count;
      const motionScore = Math.min(1, avgFrameDiff / 24);
      const fillRatio = count / (boxW * boxH);
      const shapeScore = Math.max(0.25, 1 - (aspect - 1) / 2.4) * Math.min(1, fillRatio / 0.42);
      const isolationBonus = Math.max(0, (0.25 - ringDensity) * 0.3);
      const roiBoost = inRoi && options.roiHint ? 0.16 * (1 - roiDist / options.roiHint.radius) : 0;

      const conf = Math.max(
        0,
        Math.min(
          0.99,
          avgChroma * 0.42 +
            motionScore * 0.32 +
            shapeScore * 0.20 +
            isolationBonus +
            roiBoost
        )
      );

      if (conf >= options.confThreshold) {
        const pad = Math.max(3, Math.round(Math.max(boxW, boxH) * 0.25));
        const x = Math.max(0, minX - pad);
        const y = Math.max(0, minY - pad);
        const w = Math.min(width - x, boxW + pad * 2);
        const h = Math.min(height - y, boxH + pad * 2);

        detections.push({
          x,
          y,
          w,
          h,
          cx,
          cy,
          conf,
          area: count,
        });
      }
    }

    detections.sort((a, b) => b.conf - a.conf);
    return detections;
  }
}
