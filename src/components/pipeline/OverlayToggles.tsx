import type { OverlaySettings } from './types';

const OVERLAY_LABELS: Array<[keyof OverlaySettings, string]> = [
  ['detections', 'Detection Box'],
  ['trackerReticle', 'Tracker Reticle'],
  ['trail', 'Ball Trail'],
  ['preBounce', 'Pre-Bounce Arc'],
  ['postBounce', 'Post-Bounce Arc'],
  ['bounceMarkers', 'Bounce Target'],
  ['courtArea', 'Court Area'],
  ['courtGrid', 'Court Grid'],
  ['speedHud', 'Speed HUD'],
  ['shotHud', 'Shot HUD'],
];

interface OverlayTogglesProps {
  overlays: OverlaySettings;
  onChange: (next: OverlaySettings) => void;
  /** Present only while the court corners are being calibrated. */
  onResetCorners?: () => void;
}

export function OverlayToggles({ overlays, onChange, onResetCorners }: OverlayTogglesProps) {
  const setAll = (on: boolean) => {
    const next = { ...overlays };
    for (const [key] of OVERLAY_LABELS) next[key] = on;
    onChange(next);
  };

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-900">
          Video Overlay Features
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setAll(true)}
            className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Turn All On
          </button>
          <button
            type="button"
            onClick={() => setAll(false)}
            className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Turn All Off
          </button>
          {onResetCorners && (
            <button
              type="button"
              onClick={onResetCorners}
              className="px-2.5 py-1 text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Reset Corners
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {OVERLAY_LABELS.map(([key, label]) => (
          <button
            key={key}
            type="button"
            aria-pressed={overlays[key]}
            onClick={() => onChange({ ...overlays, [key]: !overlays[key] })}
            className={`inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              overlays[key]
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-600 border-slate-200 hover:border-slate-300 hover:text-slate-900'
            }`}
          >
            <span>{label}</span>
            <span
              className={`font-mono text-[10px] ${
                overlays[key] ? 'text-lime-300' : 'text-slate-400'
              }`}
            >
              {overlays[key] ? 'ON' : 'OFF'}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
