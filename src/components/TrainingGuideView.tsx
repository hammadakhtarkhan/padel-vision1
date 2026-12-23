import { useEffect, useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface ChecklistItem {
  id: string;
  label: string;
  detail: string;
}

const CHECKLIST_ITEMS: ChecklistItem[] = [
  {
    id: 'videos',
    label: '15–25 padel match clips collected in data/raw_videos/',
    detail: '1080p clips (10–40s rallies) across side, rear, and high angles under indoor and outdoor lighting.',
  },
  {
    id: 'frames',
    label: 'Frames extracted via scripts/extract_all_frames.py',
    detail: 'Sample every 4th frame (max 400 per clip) yielding 3,000–6,000 raw images.',
  },
  {
    id: 'annotate',
    label: '1,000+ tight bounding boxes annotated (class: ball)',
    detail: 'Include blurry motion frames, glass wall rebounds, and balls near players to reduce false positives.',
  },
  {
    id: 'dataset',
    label: 'YOLOv8 dataset exported & organized in data/padel_ball_dataset/',
    detail: '640x640 resize with horizontal flip, brightness +/-20%, light blur, and light noise augmentations.',
  },
  {
    id: 'trained',
    label: 'Model trained with scripts/train_ball_detector.py',
    detail: 'Produces runs/detect/padel_ball/weights/best.pt using yolov8s.pt for 60 epochs.',
  },
  {
    id: 'tested',
    label: 'Verified best.pt with debug_tracker.py and full main.py pipeline',
    detail: 'Validated both Kalman Filter and ByteTrack modes on held-out test videos.',
  },
];

interface CommandSnippet {
  title: string;
  command: string;
}

const CLI_COMMANDS: CommandSnippet[] = [
  {
    title: '01. Environment Setup',
    command: `cd PadelVision
python -m venv venv
# Windows: venv\\Scripts\\activate
source venv/bin/activate
pip install -r requirements.txt`,
  },
  {
    title: '02. Extract Frames (Every 4th Frame)',
    command: `python scripts/extract_all_frames.py`,
  },
  {
    title: '03. Prepare Roboflow YOLOv8 Export',
    command: `python scripts/prepare_dataset.py --source /path/to/extracted/roboflow/folder`,
  },
  {
    title: '04. Train Ball Detector (YOLOv8s)',
    command: `python scripts/train_ball_detector.py`,
  },
  {
    title: '05. Visual Tracker Debugger',
    command: `python -m src.debug_tracker \\
  --video data/raw_videos/your_video.mp4 \\
  --model runs/detect/padel_ball/weights/best.pt \\
  --conf 0.25`,
  },
  {
    title: '06. Full Pipeline (Kalman or ByteTrack)',
    command: `python -m src.main \\
  --video data/raw_videos/your_video.mp4 \\
  --model runs/detect/padel_ball/weights/best.pt \\
  --tracker kalman \\
  --output output/result.mp4`,
  },
];

const STORAGE_KEY = 'padelvision_training_checklist_v1';

export function TrainingGuideView() {
  const [checkedIds, setCheckedIds] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as string[]) : [];
    } catch {
      return [];
    }
  });
  const [copiedCmdIdx, setCopiedCmdIdx] = useState<number | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(checkedIds));
    } catch {
      // ignore storage quota errors
    }
  }, [checkedIds]);

  const toggleItem = (id: string) => {
    setCheckedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const copyCommand = async (cmd: string, idx: number) => {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCmdIdx(idx);
      setTimeout(() => setCopiedCmdIdx(null), 1500);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Training &amp; Execution Runbook
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Step-by-step workflow from raw match video collection and Roboflow annotation to YOLOv8 training and tracker verification.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left 5 columns: Progress Checklist + Roboflow Settings */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-slate-900">Pipeline Checklist</h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {checkedIds.length} / {CHECKLIST_ITEMS.length} complete
              </span>
            </div>

            <div className="divide-y divide-slate-100">
              {CHECKLIST_ITEMS.map((item) => {
                const checked = checkedIds.includes(item.id);
                return (
                  <label
                    key={item.id}
                    className="py-3 first:pt-0 last:pb-0 flex items-start gap-3 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleItem(item.id)}
                      className="mt-0.5 accent-blue-700 rounded cursor-pointer"
                    />
                    <div>
                      <div
                        className={`text-sm font-medium ${
                          checked ? 'line-through text-slate-400' : 'text-slate-900'
                        }`}
                      >
                        {item.label}
                      </div>
                      <p className="text-xs text-slate-500 mt-0.5">{item.detail}</p>
                    </div>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <h2 className="text-base font-semibold text-slate-900">
              Roboflow Preprocessing &amp; Augmentations
            </h2>
            <table className="w-full text-xs">
              <tbody className="divide-y divide-slate-100">
                <tr>
                  <td className="py-2 text-slate-500">Project Type</td>
                  <td className="py-2 text-right font-medium text-slate-900">
                    Object Detection · class: ball
                  </td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">Preprocessing</td>
                  <td className="py-2 text-right font-mono text-slate-900">Resize 640×640</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">Flip Augmentation</td>
                  <td className="py-2 text-right font-mono text-slate-900">Horizontal</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">Brightness</td>
                  <td className="py-2 text-right font-mono text-slate-900">+/- 20%</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">Blur &amp; Noise</td>
                  <td className="py-2 text-right font-mono text-slate-900">Light blur + Light noise</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">Export Format</td>
                  <td className="py-2 text-right font-mono text-slate-900">YOLOv8</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Right 7 columns: CLI Command Reference */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Execution Commands</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Run inside the extracted <span className="font-mono">PadelVision/</span> project directory.
            </p>
          </div>

          <div className="space-y-4">
            {CLI_COMMANDS.map((snippet, idx) => (
              <div key={snippet.title} className="border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-3.5 py-2 bg-slate-50 border-b border-slate-200 flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-800">{snippet.title}</span>
                  <button
                    type="button"
                    onClick={() => copyCommand(snippet.command, idx)}
                    className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                  >
                    {copiedCmdIdx === idx ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                        Copy
                      </>
                    )}
                  </button>
                </div>
                <pre className="p-3.5 bg-slate-950 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
                  <code>{snippet.command}</code>
                </pre>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
