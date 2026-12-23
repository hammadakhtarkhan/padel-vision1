import { useState } from 'react';
import { Check, Copy, Download, FileCode2, Folder } from 'lucide-react';
import { PADEL_VISION_FILES, type RepoFile } from '../data/padelVisionRepo';

interface CodebaseViewProps {
  onExportProject: () => void;
}

export function CodebaseView({ onExportProject }: CodebaseViewProps) {
  const [selectedPath, setSelectedPath] = useState<string>('src/main.py');
  const [copied, setCopied] = useState(false);

  const selectedFile: RepoFile =
    PADEL_VISION_FILES.find((f) => f.path === selectedPath) ?? PADEL_VISION_FILES[0];

  const handleCopyFile = async () => {
    try {
      await navigator.clipboard.writeText(selectedFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored if clipboard permissions are restricted
    }
  };

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            PadelVision Python &amp; YOLOv8 Repository
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Complete production-ready source tree covering YOLOv8 detection, Kalman and ByteTrack tracking, court homography, bounce prediction, and automation scripts.
          </p>
        </div>

        <button
          type="button"
          onClick={onExportProject}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" aria-hidden="true" />
          Download Full Repository (.zip)
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left 4 columns: File Explorer */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-4">
          <div className="flex items-center gap-2 pb-3 mb-3 border-b border-slate-100 text-xs font-semibold text-slate-700">
            <Folder className="w-4 h-4 text-blue-700" aria-hidden="true" />
            <span>PadelVision/</span>
            <span className="ml-auto font-mono text-slate-400">
              {PADEL_VISION_FILES.length} files
            </span>
          </div>

          <div className="space-y-1 max-h-[600px] overflow-y-auto pr-1">
            {PADEL_VISION_FILES.map((file) => {
              const active = file.path === selectedFile.path;
              return (
                <button
                  key={file.path}
                  type="button"
                  onClick={() => {
                    setSelectedPath(file.path);
                    setCopied(false);
                  }}
                  className={`w-full text-left px-3 py-2 rounded-lg text-xs font-mono flex items-center gap-2 transition-colors cursor-pointer ${
                    active
                      ? 'bg-blue-50 text-blue-900 font-medium'
                      : 'text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <FileCode2
                    className={`w-3.5 h-3.5 shrink-0 ${
                      active ? 'text-blue-700' : 'text-slate-400'
                    }`}
                    aria-hidden="true"
                  />
                  <span className="truncate">{file.path}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Right 8 columns: Source Code Inspector */}
        <div className="lg:col-span-8 bg-slate-950 border border-slate-800 rounded-xl overflow-hidden">
          <div className="px-4 py-3 bg-slate-900 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="font-mono text-xs font-semibold text-slate-100">
                PadelVision/{selectedFile.path}
              </div>
              <div className="text-xs text-slate-400 mt-0.5">{selectedFile.summary}</div>
            </div>

            <button
              type="button"
              onClick={handleCopyFile}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  Copy File
                </>
              )}
            </button>
          </div>

          <pre className="p-4 text-xs leading-relaxed font-mono text-slate-200 overflow-x-auto max-h-[600px] overflow-y-auto">
            <code>{selectedFile.content || '# Empty __init__.py package marker'}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
