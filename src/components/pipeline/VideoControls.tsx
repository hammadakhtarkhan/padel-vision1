import { DEFAULT_NORMALIZED_COURT_CORNERS } from '../../cv/homography';
import { AiAnalysis, type AnalysisState } from './AiAnalysis';
import type { CourtCorners } from './types';

const WIDE_LOW_CORNERS: CourtCorners = [
  { x: 0.22, y: 0.34 },
  { x: 0.78, y: 0.34 },
  { x: 0.95, y: 0.93 },
  { x: 0.05, y: 0.93 },
];

interface VideoControlsProps {
  error: string | null;
  time: number;
  duration: number;
  onSeek: (timeSec: number) => void;
  playbackRate: number;
  onPlaybackRate: (rate: number) => void;
  onCornerPreset: (corners: CourtCorners) => void;
  analysis: AnalysisState;
  onAnalyse: () => void;
  onCancelAnalysis: () => void;
}

/** Seek bar, playback speed and court presets for an uploaded video. */
export function VideoControls({
  error,
  time,
  duration,
  onSeek,
  playbackRate,
  onPlaybackRate,
  onCornerPreset,
  analysis,
  onAnalyse,
  onCancelAnalysis,
}: VideoControlsProps) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-3 space-y-2.5">
      {error ? (
        <p className="text-xs font-medium text-rose-700">{error}</p>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 flex-1 min-w-[200px]">
              <span className="text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap">
                {time.toFixed(1)}s / {duration > 0 ? `${duration.toFixed(1)}s` : 'unknown'}
              </span>
              <input
                type="range"
                min={0}
                max={Math.max(0.1, duration, time)}
                step={0.05}
                value={time}
                onChange={(e) => onSeek(parseFloat(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </div>

            <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
              {[0.25, 0.5, 1].map((rate) => (
                <button
                  key={rate}
                  type="button"
                  onClick={() => onPlaybackRate(rate)}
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
                onClick={() => onCornerPreset(DEFAULT_NORMALIZED_COURT_CORNERS)}
                className="px-2 py-1 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded cursor-pointer"
              >
                Broadcast Preset
              </button>
              <button
                type="button"
                onClick={() => onCornerPreset(WIDE_LOW_CORNERS)}
                className="px-2 py-1 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded cursor-pointer"
              >
                Wide Low Preset
              </button>
            </div>
          </div>

          <AiAnalysis state={analysis} onStart={onAnalyse} onCancel={onCancelAnalysis} />
        </>
      )}
    </div>
  );
}
