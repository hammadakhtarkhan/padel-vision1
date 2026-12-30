import type { TrackerMode } from '../../cv/trackers';
import type { PipelineTelemetry } from './types';

interface TelemetryPanelProps {
  telemetry: PipelineTelemetry;
  trackerMode: TrackerMode;
}

export function TelemetryPanel({ telemetry, trackerMode }: TelemetryPanelProps) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-3 border-t border-slate-100">
      <div>
        <div className="text-xs text-slate-500">Instant Ball Speed</div>
        <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
          {telemetry.speedKmh.toFixed(1)} km/h
        </div>
        <div className="text-xs text-slate-500 font-mono tabular-nums">
          Peak {telemetry.peakSpeedKmh.toFixed(0)} · Avg {telemetry.avgSpeedKmh.toFixed(0)} km/h
        </div>
      </div>

      <div>
        <div className="text-xs text-slate-500">Shot Classification</div>
        <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
          {telemetry.liveShot ? telemetry.liveShot.shotType : 'Analyzing'}
        </div>
        <div className="text-xs text-slate-500 font-mono tabular-nums truncate">
          {telemetry.liveShot
            ? `${telemetry.liveShot.direction} · ${
                telemetry.liveShot.netClearanceM !== null
                  ? `Net +${Math.max(0, telemetry.liveShot.netClearanceM).toFixed(2)}m`
                  : `${Math.round(telemetry.liveShot.confidence * 100)}% conf`
              }`
            : `${trackerMode === 'kalman' ? 'Kalman 6-state' : 'ByteTrack'} · ${telemetry.fps} FPS`}
        </div>
      </div>

      <div>
        <div className="text-xs text-slate-500">Court Position &amp; Tracker</div>
        <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
          {telemetry.ballCourtPos
            ? `${telemetry.ballCourtPos.x.toFixed(1)}m, ${telemetry.ballCourtPos.y.toFixed(1)}m`
            : '—'}
        </div>
        <div className="text-xs text-slate-500 font-mono tabular-nums">
          {telemetry.trackerErrorPx !== null
            ? `Err ${telemetry.trackerErrorPx.toFixed(1)} px · MAE ${
                telemetry.maePx !== null ? telemetry.maePx.toFixed(1) : '—'
              } px`
            : `${telemetry.trackerState?.predicted ? 'Predicted' : 'Measured'} · ${telemetry.fps} FPS`}
        </div>
      </div>

      <div>
        <div className="text-xs text-slate-500">Next Predicted Impact</div>
        <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
          {telemetry.predictedBounce
            ? telemetry.predictedBounce.surface === 'ground'
              ? 'Ground'
              : telemetry.predictedBounce.surface === 'back-glass'
              ? 'Back Glass'
              : 'Side Glass'
            : 'In Flight'}
        </div>
        <div className="text-xs text-slate-500 font-mono tabular-nums truncate">
          {telemetry.predictedBounce
            ? `${telemetry.predictedBounce.courtAreaLabel} · ${telemetry.predictedBounce.timeToImpactSec.toFixed(2)}s`
            : 'Computing arc'}
        </div>
      </div>
    </div>
  );
}
