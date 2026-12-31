import { ScanSearch } from 'lucide-react';
import type { AnalysisProgress } from '../../ai/analyseVideo';

export type AnalysisState =
  | { status: 'idle' }
  | { status: 'running'; progress: AnalysisProgress }
  | { status: 'done'; ballFrames: number; frames: number }
  | { status: 'failed'; message: string };

interface AiAnalysisProps {
  state: AnalysisState;
  onStart: () => void;
  onCancel: () => void;
}

const duration = (seconds: number) =>
  seconds >= 90 ? `${Math.round(seconds / 60)} min` : `${Math.max(1, Math.round(seconds))} s`;

/** Starts the trained ball detector on the uploaded video and shows how far it is. */
export function AiAnalysis({ state, onStart, onCancel }: AiAnalysisProps) {
  if (state.status === 'running') {
    const { done, secondsLeft, device } = state.progress;
    const percent = Math.floor(done * 100);
    return (
      <div className="space-y-1.5 pt-2.5 border-t border-slate-100">
        <div className="flex items-center justify-between gap-3 text-xs text-slate-700">
          <span role="status">
            {device === null
              ? 'Loading the AI model…'
              : `Finding the ball in every frame: ${percent}%${secondsLeft !== null ? `, about ${duration(secondsLeft)} left` : ''}`}
            {device === 'CPU' && (
              <span className="text-slate-500"> (no graphics card available, so this is slow)</span>
            )}
          </span>
          <button
            type="button"
            onClick={onCancel}
            className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded cursor-pointer"
          >
            Cancel
          </button>
        </div>
        <div
          role="progressbar"
          aria-valuenow={percent}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="AI analysis"
          className="h-1.5 bg-slate-100 rounded-full overflow-hidden"
        >
          <div className="h-full bg-blue-700" style={{ width: `${percent}%` }} />
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 pt-2.5 border-t border-slate-100 text-xs">
      <span className={state.status === 'failed' ? 'text-rose-700 font-medium' : 'text-slate-600'} role="status">
        {state.status === 'failed'
          ? state.message
          : state.status === 'done'
            ? `AI analysis finished: ball found in ${state.ballFrames} of ${state.frames} frames.`
            : 'Real match? The AI model finds the ball far better than color detection. Your video stays on this device.'}
      </span>
      <button
        type="button"
        onClick={onStart}
        className="inline-flex items-center gap-1.5 px-3 py-1.5 font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg cursor-pointer whitespace-nowrap"
      >
        <ScanSearch className="w-3.5 h-3.5" aria-hidden="true" />
        {state.status === 'done' ? 'Analyze Again' : 'Analyze with AI'}
      </button>
    </div>
  );
}
