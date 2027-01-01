import { Crosshair, Pause, Play, RotateCcw } from 'lucide-react';
import type { TrackerMode } from '../../cv/trackers';
import type { BallSource } from './types';

interface PipelineToolbarProps {
  isPlaying: boolean;
  onTogglePlay: () => void;
  onReset: () => void;
  trackerMode: TrackerMode;
  onTrackerMode: (mode: TrackerMode) => void;
  detectionMode: BallSource;
  onDetectionMode: (mode: BallSource) => void;
  /** True once the current video has been analysed by the model. */
  aiReady: boolean;
  confThreshold: number;
  onConfThreshold: (value: number) => void;
  calibratingCorners: boolean;
  onToggleCalibration: () => void;
}

export function PipelineToolbar({
  isPlaying,
  onTogglePlay,
  onReset,
  trackerMode,
  onTrackerMode,
  detectionMode,
  onDetectionMode,
  aiReady,
  confThreshold,
  onConfThreshold,
  calibratingCorners,
  onToggleCalibration,
}: PipelineToolbarProps) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onTogglePlay}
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
          onClick={onReset}
          className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
          Reset
        </button>

        <div className="inline-flex items-center p-1 bg-slate-100 rounded-lg border border-slate-200">
          <button
            type="button"
            onClick={() => onTrackerMode('kalman')}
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
            onClick={() => onTrackerMode('bytetrack')}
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
          {aiReady && (
            <button
              type="button"
              onClick={() => onDetectionMode('ai')}
              className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                detectionMode === 'ai'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              AI Model
            </button>
          )}
          <button
            type="button"
            onClick={() => onDetectionMode('hybrid')}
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
            onClick={() => onDetectionMode('motion')}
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
            onChange={(e) => onConfThreshold(parseFloat(e.target.value))}
            className="w-24 accent-blue-700 cursor-pointer"
          />
          <span className="font-mono tabular-nums text-slate-900 w-9">
            {confThreshold.toFixed(2)}
          </span>
        </label>

        <button
          type="button"
          onClick={onToggleCalibration}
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
  );
}
