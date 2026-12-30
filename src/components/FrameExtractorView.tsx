import { useRef, useState } from 'react';
import { Download, Eraser, Film, Sparkles, Upload } from 'lucide-react';
import { PixelBallDetector } from '../cv/ballDetector';
import { PadelRallyVideoSynthesizer } from '../cv/padelRallyRenderer';
import { buildZipBlob, triggerBlobDownload, type ZipEntryInput } from '../utils/zipExport';

interface ExtractedFrame {
  id: number;
  name: string;
  dataUrl: string;
  width: number;
  height: number;
  bbox: { x: number; y: number; w: number; h: number } | null; // pixel coords
  conf: number | null;
}

function dataUrlToUint8Array(dataUrl: string): Uint8Array {
  const base64 = dataUrl.split(',')[1] ?? '';
  const bin = atob(base64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

/**
 * The detector needs a previous frame to measure motion, so it never finds a ball in the
 * first frame of a clip. Label that frame by comparing it against the frame that follows.
 */
function labelFirstFrame(frame: ExtractedFrame, first: ImageData, next: ImageData): void {
  const detector = new PixelBallDetector();
  detector.detect(next, { confThreshold: 0.25 });
  const top = detector.detect(first, { confThreshold: 0.25 })[0];
  if (!top) return;
  frame.bbox = { x: top.x, y: top.y, w: top.w, h: top.h };
  frame.conf = top.conf;
}

export function FrameExtractorView() {
  const [everyN, setEveryN] = useState(4);
  const [maxFrames, setMaxFrames] = useState(32);
  const [extracting, setExtracting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [frames, setFrames] = useState<ExtractedFrame[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [extractError, setExtractError] = useState<string | null>(null);
  const [sourceLabel, setSourceLabel] = useState<string>('No video loaded');

  const drawStartRef = useRef<{ x: number; y: number } | null>(null);
  const [draftBox, setDraftBox] = useState<{ x: number; y: number; w: number; h: number } | null>(
    null
  );

  const selectedFrame = frames[selectedIdx] ?? null;

  const generateSampleFrames = async () => {
    setExtracting(true);
    setProgress(0);
    setExtractError(null);
    setSourceLabel('Sample Rally (Bandeja & Back Glass)');

    const w = 640;
    const h = 360;
    const synth = new PadelRallyVideoSynthesizer(w, h);
    const detector = new PixelBallDetector();
    const offscreen = document.createElement('canvas');
    offscreen.width = w;
    offscreen.height = h;
    const ctx = offscreen.getContext('2d');
    if (!ctx) {
      setExtracting(false);
      return;
    }

    const extracted: ExtractedFrame[] = [];
    let firstImage: ImageData | null = null;
    const totalToGenerate = Math.min(60, maxFrames);
    const stepDt = (1 / 30) * everyN;

    for (let i = 0; i < totalToGenerate; i++) {
      // Step a few subframes to keep motion differencing realistic
      synth.step(0.033);
      const imgData = synth.step(Math.max(0.016, stepDt - 0.033));
      ctx.putImageData(imgData, 0, 0);

      const dets = detector.detect(imgData, { confThreshold: 0.25 });
      const top = dets[0] ?? null;

      extracted.push({
        id: i,
        name: `rally_${String(i * everyN).padStart(6, '0')}`,
        dataUrl: offscreen.toDataURL('image/jpeg', 0.92),
        width: w,
        height: h,
        bbox: top ? { x: top.x, y: top.y, w: top.w, h: top.h } : null,
        conf: top ? top.conf : null,
      });
      if (i === 0) firstImage = imgData;
      else if (i === 1 && firstImage) labelFirstFrame(extracted[0], firstImage, imgData);
      setProgress(Math.round(((i + 1) / totalToGenerate) * 100));
    }

    setFrames(extracted);
    setSelectedIdx(0);
    setExtracting(false);
  };

  const handleVideoFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = ''; // lets the same file be picked again
    if (!file) return;

    setExtracting(true);
    setProgress(0);
    setExtractError(null);
    setFrames([]);
    setSelectedIdx(0);
    setSourceLabel(file.name);

    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    video.src = url;
    video.muted = true;
    video.playsInline = true;

    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error('Unable to decode video file'));
    }).catch(() => {}); // reported below: a failed video has no duration

    if (video.duration === Infinity) {
      // Browser-recorded WebM files only learn their length by seeking past the end
      await new Promise<void>((res) => {
        video.onseeked = () => res();
        video.currentTime = 1e7;
      });
    }

    if (!video.duration || !Number.isFinite(video.duration)) {
      URL.revokeObjectURL(url);
      setExtracting(false);
      setExtractError(
        `Could not read ${file.name}. Try an H.264 MP4 or WebM file.`
      );
      return;
    }

    const targetW = 640;
    const targetH = Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * targetW) || 360;
    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      URL.revokeObjectURL(url);
      setExtracting(false);
      return;
    }

    const detector = new PixelBallDetector();
    const assumedFps = 30;
    const timeStep = everyN / assumedFps;
    const maxCount = Math.min(maxFrames, Math.floor(video.duration / timeStep));
    const extracted: ExtractedFrame[] = [];
    let firstImage: ImageData | null = null;

    for (let i = 0; i < maxCount; i++) {
      const seekTime = i * timeStep;
      video.currentTime = seekTime;
      await new Promise<void>((res) => {
        video.onseeked = () => res();
      });
      ctx.drawImage(video, 0, 0, targetW, targetH);
      const imgData = ctx.getImageData(0, 0, targetW, targetH);
      const dets = detector.detect(imgData, { confThreshold: 0.25 });
      const top = dets[0] ?? null;

      extracted.push({
        id: i,
        name: `${file.name.replace(/\.[^.]+$/, '')}_${String(i * everyN).padStart(6, '0')}`,
        dataUrl: canvas.toDataURL('image/jpeg', 0.92),
        width: targetW,
        height: targetH,
        bbox: top ? { x: top.x, y: top.y, w: top.w, h: top.h } : null,
        conf: top ? top.conf : null,
      });
      if (i === 0) firstImage = imgData;
      else if (i === 1 && firstImage) labelFirstFrame(extracted[0], firstImage, imgData);

      setProgress(Math.round(((i + 1) / Math.max(1, maxCount)) * 100));
    }

    URL.revokeObjectURL(url);
    setFrames(extracted);
    setSelectedIdx(0);
    setExtracting(false);
  };

  const toYoloLine = (f: ExtractedFrame): string => {
    if (!f.bbox) return '';
    const cx = (f.bbox.x + f.bbox.w / 2) / f.width;
    const cy = (f.bbox.y + f.bbox.h / 2) / f.height;
    const bw = f.bbox.w / f.width;
    const bh = f.bbox.h / f.height;
    return `0 ${cx.toFixed(6)} ${cy.toFixed(6)} ${bw.toFixed(6)} ${bh.toFixed(6)}`;
  };

  const handleExportYoloZip = () => {
    if (frames.length === 0) return;
    const entries: ZipEntryInput[] = [];

    entries.push({
      path: 'padel_ball_dataset/data.yaml',
      content: `train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\nnc: 1\nnames: ['ball']\n`,
    });

    frames.forEach((f, idx) => {
      const split = idx % 5 === 0 ? 'valid' : 'train';
      entries.push({
        path: `padel_ball_dataset/${split}/images/${f.name}.jpg`,
        content: dataUrlToUint8Array(f.dataUrl),
      });
      entries.push({
        path: `padel_ball_dataset/${split}/labels/${f.name}.txt`,
        content: toYoloLine(f),
      });
    });

    const blob = buildZipBlob(entries);
    triggerBlobDownload(blob, 'padel_ball_dataset_yolov8.zip');
  };

  // Interactive manual bounding-box drawing over the selected frame
  const getRelPoint = (e: React.PointerEvent<HTMLDivElement>, f: ExtractedFrame) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(f.width, ((e.clientX - rect.left) / rect.width) * f.width));
    const y = Math.max(0, Math.min(f.height, ((e.clientY - rect.top) / rect.height) * f.height));
    return { x, y };
  };

  const handleBoxPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!selectedFrame) return;
    const p = getRelPoint(e, selectedFrame);
    drawStartRef.current = p;
    setDraftBox({ x: p.x, y: p.y, w: 0, h: 0 });
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleBoxPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!selectedFrame || !drawStartRef.current) return;
    const p = getRelPoint(e, selectedFrame);
    const s = drawStartRef.current;
    setDraftBox({
      x: Math.min(s.x, p.x),
      y: Math.min(s.y, p.y),
      w: Math.abs(p.x - s.x),
      h: Math.abs(p.y - s.y),
    });
  };

  const handleBoxPointerUp = () => {
    if (!selectedFrame || !drawStartRef.current) return;
    drawStartRef.current = null;
    if (draftBox && draftBox.w >= 6 && draftBox.h >= 6) {
      setFrames((prev) =>
        prev.map((item, idx) =>
          idx === selectedIdx ? { ...item, bbox: draftBox, conf: 1.0 } : item
        )
      );
    }
    setDraftBox(null);
  };

  const annotatedCount = frames.filter((f) => f.bbox !== null).length;

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Frame Extractor &amp; YOLOv8 Pre-Labeler
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Sample every Nth frame from match clips, auto-detect candidate ball boxes, refine tight annotations, and export YOLOv8 train/valid splits.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={generateSampleFrames}
            disabled={extracting}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
          >
            <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
            Generate Sample Frames
          </button>

          <label className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer">
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            Extract From MP4
            <input
              type="file"
              accept="video/mp4,video/webm,video/quicktime"
              onChange={handleVideoFile}
              className="sr-only"
            />
          </label>
        </div>
      </div>

      {/* Extraction Settings Strip */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-6 text-xs">
          <label className="flex items-center gap-2 text-slate-700">
            <span className="font-medium">every_n</span>
            <input
              type="number"
              min={1}
              max={30}
              value={everyN}
              onChange={(e) => setEveryN(Math.max(1, parseInt(e.target.value, 10) || 4))}
              className="w-16 px-2.5 py-1.5 border border-slate-300 rounded-md font-mono tabular-nums text-slate-900"
            />
          </label>

          <label className="flex items-center gap-2 text-slate-700">
            <span className="font-medium">max_frames</span>
            <input
              type="number"
              min={10}
              max={400}
              step={10}
              value={maxFrames}
              onChange={(e) =>
                setMaxFrames(Math.min(400, Math.max(10, parseInt(e.target.value, 10) || 40)))
              }
              className="w-20 px-2.5 py-1.5 border border-slate-300 rounded-md font-mono tabular-nums text-slate-900"
            />
          </label>

          <div className="text-slate-500">
            <span>Source: {sourceLabel}</span>
            <span aria-hidden="true" className="mx-2">·</span>
            <span className="font-mono tabular-nums">
              {frames.length} frames ({annotatedCount} labeled)
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={handleExportYoloZip}
          disabled={frames.length === 0}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <Download className="w-3.5 h-3.5" aria-hidden="true" />
          Export YOLOv8 Dataset (.zip)
        </button>
      </div>

      {extractError && (
        <p role="alert" className="text-sm font-medium text-rose-700 bg-rose-50 border border-rose-200 rounded-xl p-4">
          {extractError}
        </p>
      )}

      {extracting && (
        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-700 mb-2">
            <span>Extracting frames and running pre-labeling detector...</span>
            <span className="font-mono tabular-nums">{progress}%</span>
          </div>
          <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-blue-700 transition-all duration-150"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {frames.length === 0 && !extracting ? (
        <div className="bg-white border border-dashed border-slate-300 rounded-xl p-12 text-center space-y-3">
          <Film className="w-8 h-8 text-slate-400 mx-auto" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">No extracted frames yet</h2>
          <p className="text-sm text-slate-600 max-w-md mx-auto">
            Upload a local padel rally MP4 or generate sample rally frames to extract images, pre-label ball bounding boxes, and export a YOLOv8 dataset.
          </p>
        </div>
      ) : selectedFrame ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Interactive Annotation Inspector */}
          <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl p-4 space-y-4">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Frame Inspector · {selectedFrame.name}.jpg
                </h2>
                <p className="text-xs text-slate-500">
                  Click and drag anywhere on the image to draw or tighten the bounding box for class <span className="font-mono text-slate-800">ball</span>.
                </p>
              </div>
              <button
                type="button"
                onClick={() =>
                  setFrames((prev) =>
                    prev.map((item, idx) =>
                      idx === selectedIdx ? { ...item, bbox: null, conf: null } : item
                    )
                  )
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Eraser className="w-3.5 h-3.5" aria-hidden="true" />
                Clear Box
              </button>
            </div>

            <div
              onPointerDown={handleBoxPointerDown}
              onPointerMove={handleBoxPointerMove}
              onPointerUp={handleBoxPointerUp}
              className="relative bg-slate-950 rounded-lg overflow-hidden select-none cursor-crosshair border border-slate-800"
            >
              <img
                src={selectedFrame.dataUrl}
                alt={selectedFrame.name}
                draggable={false}
                className="w-full h-auto block"
              />
              {(draftBox || selectedFrame.bbox) && (
                <div
                  className="absolute border-2 border-lime-400 bg-lime-400/15 pointer-events-none"
                  style={{
                    left: `${(((draftBox ?? selectedFrame.bbox)!.x) / selectedFrame.width) * 100}%`,
                    top: `${(((draftBox ?? selectedFrame.bbox)!.y) / selectedFrame.height) * 100}%`,
                    width: `${(((draftBox ?? selectedFrame.bbox)!.w) / selectedFrame.width) * 100}%`,
                    height: `${(((draftBox ?? selectedFrame.bbox)!.h) / selectedFrame.height) * 100}%`,
                  }}
                >
                  <span className="absolute -top-5 left-0 px-1.5 py-0.5 text-[10px] font-mono font-semibold bg-slate-950/90 text-lime-300 whitespace-nowrap">
                    ball{selectedFrame.conf !== null ? ` ${selectedFrame.conf.toFixed(2)}` : ''}
                  </span>
                </div>
              )}
            </div>

            <div className="bg-slate-900 text-slate-100 rounded-lg p-3 flex items-center justify-between gap-4 font-mono text-xs">
              <span className="text-slate-400 shrink-0">{selectedFrame.name}.txt</span>
              <span className="truncate">
                {toYoloLine(selectedFrame) || '(empty — negative sample)'}
              </span>
            </div>
          </div>

          {/* Thumbnail Filmstrip */}
          <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-4">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-slate-900">Extracted Frames</h3>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {selectedIdx + 1} / {frames.length}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 max-h-[520px] overflow-y-auto pr-1">
              {frames.map((f, idx) => {
                const active = idx === selectedIdx;
                return (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setSelectedIdx(idx)}
                    className={`text-left rounded-lg overflow-hidden border transition-colors cursor-pointer ${
                      active
                        ? 'border-blue-600 ring-2 ring-blue-600/20'
                        : 'border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <div className="relative bg-slate-900 aspect-video">
                      <img
                        src={f.dataUrl}
                        alt={f.name}
                        className="w-full h-full object-cover"
                      />
                    </div>
                    <div className="px-2 py-1.5 bg-white flex items-center justify-between text-[11px]">
                      <span className="font-mono truncate text-slate-700">#{idx + 1}</span>
                      <span
                        className={`font-mono ${
                          f.bbox ? 'text-emerald-700 font-medium' : 'text-slate-400'
                        }`}
                      >
                        {f.bbox ? 'ball' : 'none'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
