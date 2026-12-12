import React, { useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  CheckCircle2,
  Film,
  Loader2,
  SearchCheck,
  ShieldAlert,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { useSceneMind } from '../context/SceneMindContext';
import { ALLOWED_EXTENSIONS, validateVideoFileClient } from '../services/api';

export const UploadAnalyzePage: React.FC = () => {
  const {
    activeVideo,
    uploadAndSelectVideo,
    runFullAnalysis,
    runManipulationScan,
    isProcessing,
    processingLabel,
    setActiveNav,
  } = useSceneMind();

  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [maxFrames, setMaxFrames] = useState(16);

  const handleFile = async (file: File) => {
    setClientError(null);
    const err = validateVideoFileClient(file);
    if (err) {
      setClientError(err);
      return;
    }
    try {
      await uploadAndSelectVideo(file);
    } catch (e: unknown) {
      setClientError(e instanceof Error ? e.message : 'Upload failed.');
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="max-w-4xl mx-auto space-y-5"
    >
      <div>
        <h1 className="font-display text-xl font-bold text-white">Upload &amp; Analyze Video</h1>
        <p className="text-xs text-slate-400 mt-1">
          Enforces PreWebHardenedAPI security guards: {ALLOWED_EXTENSIONS.join(', ')} up to 500 MiB,
          isolated per-tenant sandbox, sequential 8 GB VRAM execution.
        </p>
      </div>

      {/* Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void handleFile(f);
        }}
        onClick={() => inputRef.current?.click()}
        className={`smx-panel cursor-pointer p-10 flex flex-col items-center justify-center text-center border-2 border-dashed transition ${
          dragOver
            ? 'border-[#00C8FF] bg-[#00C8FF]/10'
            : 'border-cyan-500/30 hover:border-[#00C8FF]/60'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ALLOWED_EXTENSIONS.join(',')}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleFile(f);
          }}
        />
        <div className="h-14 w-14 rounded-2xl bg-[#00C8FF]/15 border border-cyan-400/40 flex items-center justify-center mb-3 shadow-[0_0_24px_rgba(0,200,255,0.2)]">
          {isProcessing ? (
            <Loader2 className="h-7 w-7 text-[#00C8FF] animate-spin" />
          ) : (
            <UploadCloud className="h-7 w-7 text-[#00C8FF]" />
          )}
        </div>
        <div className="font-display text-sm font-bold text-white">
          {isProcessing ? processingLabel : 'Drop video file here or click to browse'}
        </div>
        <div className="mt-1 text-xs text-slate-400">
          Allowed: .mp4, .avi, .mov, .mkv, .webm · Max size: 500 MiB
        </div>
      </div>

      {clientError && (
        <div className="rounded-xl bg-red-500/15 border border-red-500/40 px-4 py-3 text-xs text-red-200">
          {clientError}
        </div>
      )}

      {activeVideo && (
        <div className="smx-panel p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <CheckCircle2 className="h-5 w-5 text-[#10B981]" />
              <div>
                <div className="text-sm font-bold text-white">{activeVideo.filename}</div>
                <div className="font-mono-tech text-[11px] text-slate-400">
                  Ref: {activeVideo.video_ref} · {(activeVideo.size_bytes / 1024 / 1024).toFixed(2)}{' '}
                  MiB · Status: {activeVideo.analyzed ? 'ANALYZED' : 'READY'}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs">
              <label className="text-slate-400">Sampled Frames:</label>
              <select
                value={maxFrames}
                onChange={(e) => setMaxFrames(Number(e.target.value))}
                className="rounded-lg bg-[#07111F] border border-cyan-500/30 px-2.5 py-1 text-cyan-200"
              >
                {[8, 12, 16, 24, 32].map((n) => (
                  <option key={n} value={n}>
                    {n} frames
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap gap-2.5 pt-2 border-t border-cyan-500/15">
            <button
              disabled={isProcessing}
              onClick={async () => {
                await runFullAnalysis(maxFrames);
                setActiveNav('dashboard');
              }}
              className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-4 py-2 text-xs font-bold text-slate-950 shadow-[0_0_18px_rgba(0,200,255,0.3)] hover:brightness-110 disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              Run Full 12-Feature Analysis
            </button>
            <button
              disabled={isProcessing}
              onClick={() => setActiveNav('f10_hdeap')}
              className="flex items-center gap-2 rounded-lg bg-[#102033] border border-amber-500/40 px-4 py-2 text-xs font-semibold text-amber-200 hover:border-amber-400 disabled:opacity-50"
            >
              <SearchCheck className="h-4 w-4" />
              Open HDEAP Investigation (F10)
            </button>
            <button
              disabled={isProcessing}
              onClick={async () => {
                await runManipulationScan();
                setActiveNav('f11_mars');
              }}
              className="flex items-center gap-2 rounded-lg bg-[#102033] border border-red-500/40 px-4 py-2 text-xs font-semibold text-red-200 hover:border-red-400 disabled:opacity-50"
            >
              <ShieldAlert className="h-4 w-4" />
              Run MARS Forensics (F11)
            </button>
          </div>
        </div>
      )}
    </motion.div>
  );
};

export const VideoLibraryPage: React.FC = () => {
  const { videos, activeVideo, setActiveVideo, setActiveNav } = useSceneMind();

  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="font-display text-xl font-bold text-white">Video Library</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Tenant-scoped videos uploaded in the current backend session (zero local filesystem paths exposed).
          </p>
        </div>
        <button
          onClick={() => setActiveNav('upload')}
          className="rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-3.5 py-2 text-xs font-bold text-slate-950"
        >
          + Upload Video
        </button>
      </div>

      {videos.length === 0 ? (
        <div className="smx-panel p-12 text-center space-y-2">
          <Film className="h-9 w-9 text-cyan-400/60 mx-auto" />
          <div className="text-sm font-semibold text-white">No Videos in Session Library</div>
          <p className="text-xs text-slate-400">
            Upload a video to begin real SceneMindX perception, temporal reasoning, or forensic analysis.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {videos.map((v) => {
            const isSelected = activeVideo?.video_ref === v.video_ref;
            return (
              <motion.div
                key={v.video_ref}
                whileHover={{ y: -2 }}
                onClick={() => {
                  setActiveVideo(v);
                  setActiveNav('dashboard');
                }}
                className={`smx-panel p-4 cursor-pointer ${isSelected ? 'smx-panel-active' : ''}`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Film className="h-4 w-4 text-[#00C8FF] shrink-0" />
                    <span className="text-xs font-bold text-white truncate">{v.filename}</span>
                  </div>
                  <span
                    className={`rounded px-2 py-0.5 font-mono-tech text-[10px] ${
                      v.analyzed
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                        : 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
                    }`}
                  >
                    {v.analyzed ? 'ANALYZED' : 'UPLOADED'}
                  </span>
                </div>
                <div className="mt-2 font-mono-tech text-[10px] text-slate-400 space-y-0.5">
                  <div>Ref: {v.video_ref}</div>
                  <div>Size: {(v.size_bytes / 1024 / 1024).toFixed(2)} MiB</div>
                  <div>
                    Duration:{' '}
                    {v.duration_seconds ? `${v.duration_seconds.toFixed(1)}s` : 'Pending analysis'}
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>
      )}
    </motion.div>
  );
};
