import React, { useEffect, useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  ChevronLeft,
  ChevronRight,
  Film,
  Loader2,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  UploadCloud,
  Users,
  Volume2,
  VolumeX,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useSceneMind } from '../../context/SceneMindContext';
import { getVideoStreamUrl } from '../../services/api';
import { formatSpan, formatTimestamp } from '../../utils/normalizers';

const SPEEDS = [0.25, 0.5, 1, 1.5, 2];

export const VideoAnalysisPlayer: React.FC<{ compact?: boolean }> = () => {
  const {
    activeVideo,
    analysisEnvelope,
    marsEnvelope,
    timelineEvents,
    objectTracks,
    personMetrics,
    currentTime,
    setCurrentTime,
    seekRequest,
    requestSeek,
    selectedEventIndex,
    selectEvent,
    selectedTrackId,
    isProcessing,
    processingLabel,
    runFullAnalysis,
    setActiveNav,
  } = useSceneMind();

  const containerRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const ambientVideoRef = useRef<HTMLVideoElement | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [muted, setMuted] = useState(true);
  const [speedIdx, setSpeedIdx] = useState(2); // 1x
  const [playerDuration, setPlayerDuration] = useState(0);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number }>({ w: 1280, h: 720 });
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [timelineZoom, setTimelineZoom] = useState(1);

  const isPortrait = videoDims.h > videoDims.w;
  const duration =
    playerDuration ||
    analysisEnvelope?.orchestrator_result?.video_duration_seconds ||
    activeVideo?.duration_seconds ||
    0;

  // Measure actual video stage container via ResizeObserver for exact object-fit: contain letterbox math
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      setStageSize({ w: rect.width, h: rect.height });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [activeVideo, isPortrait]);

  // Exact uniform contain scaling & letterbox offsets:
  // scale = min(containerW / frameW, containerH / frameH)
  const renderedRect = useMemo(() => {
    const fw = Math.max(1, videoDims.w);
    const fh = Math.max(1, videoDims.h);
    if (stageSize.w <= 0 || stageSize.h <= 0) {
      return { width: 0, height: 0, left: 0, top: 0, scale: 1 };
    }
    const pad = isPortrait ? 12 : 0;
    const availW = Math.max(1, stageSize.w - pad * 2);
    const availH = Math.max(1, stageSize.h - pad * 2);
    const scale = Math.min(availW / fw, availH / fh);
    const width = Math.round(fw * scale);
    const height = Math.round(fh * scale);
    const left = Math.round((stageSize.w - width) / 2);
    const top = Math.round((stageSize.h - height) / 2);
    return { width, height, left, top, scale };
  }, [videoDims, stageSize, isPortrait]);

  // Coordinate space of backend bbox_xyxy (native video resolution after QC, with legacy 640-cap fallback)
  const coordDims = useMemo(() => {
    if (personMetrics.nativeResolution) {
      return { w: personMetrics.nativeResolution[0], h: personMetrics.nativeResolution[1] };
    }
    return { w: Math.max(1, videoDims.w), h: Math.max(1, videoDims.h) };
  }, [personMetrics.nativeResolution, videoDims]);

  // Keep seek synchronized between primary video and softly blurred ambient backdrop
  useEffect(() => {
    if (seekRequest !== null && videoRef.current && Number.isFinite(seekRequest)) {
      const target = Math.max(0, Math.min(duration || seekRequest, seekRequest));
      videoRef.current.currentTime = target;
      if (ambientVideoRef.current) ambientVideoRef.current.currentTime = target;
    }
  }, [seekRequest, duration]);

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
      if (ambientVideoRef.current) void ambientVideoRef.current.play();
      setIsPlaying(true);
    } else {
      el.pause();
      if (ambientVideoRef.current) ambientVideoRef.current.pause();
      setIsPlaying(false);
    }
  };

  const stepFrame = (dir: -1 | 1) => {
    const el = videoRef.current;
    if (!el) return;
    el.pause();
    if (ambientVideoRef.current) ambientVideoRef.current.pause();
    setIsPlaying(false);
    requestSeek(Math.max(0, Math.min(duration, el.currentTime + dir * (1 / 30))));
  };

  const cycleSpeed = () => {
    const next = (speedIdx + 1) % SPEEDS.length;
    setSpeedIdx(next);
    if (videoRef.current) videoRef.current.playbackRate = SPEEDS[next];
    if (ambientVideoRef.current) ambientVideoRef.current.playbackRate = SPEEDS[next];
  };

  const toggleFullscreen = () => {
    const el = containerRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      void el.requestFullscreen?.();
    } else {
      void document.exitFullscreen?.();
    }
  };

  // Synchronized & smoothly interpolated bounding boxes in native frame coordinates
  const activeBoxes = useMemo(() => {
    const boxes: Array<{
      trackId: string | number;
      label: string;
      bbox: [number, number, number, number];
      trail: Array<[number, number]>;
      conf: number;
      selected: boolean;
      isPerson: boolean;
    }> = [];

    for (const tr of objectTracks) {
      const obs = (tr.observations || []).filter(
        (o) => Array.isArray(o.bbox_xyxy) && typeof o.timestamp === 'number'
      );
      if (!obs.length) continue;

      const tFirst = obs[0].timestamp as number;
      const tLast = obs[obs.length - 1].timestamp as number;
      // Only display box while track is genuinely active within its observed lifespan (+0.45s tail)
      if (currentTime < tFirst - 0.35 || currentTime > tLast + 0.55) {
        continue;
      }

      let interpBox: [number, number, number, number] = obs[0].bbox_xyxy!;
      let interpConf = obs[0].confidence ?? tr.mean_confidence ?? 0;

      if (currentTime <= tFirst) {
        interpBox = obs[0].bbox_xyxy!;
        interpConf = obs[0].confidence ?? interpConf;
      } else if (currentTime >= tLast) {
        const last = obs[obs.length - 1];
        interpBox = last.bbox_xyxy!;
        interpConf = last.confidence ?? interpConf;
      } else {
        for (let i = 0; i < obs.length - 1; i++) {
          const t0 = obs[i].timestamp as number;
          const t1 = obs[i + 1].timestamp as number;
          if (currentTime >= t0 && currentTime <= t1) {
            const b0 = obs[i].bbox_xyxy!;
            const b1 = obs[i + 1].bbox_xyxy!;
            const gap = t1 - t0;
            // Interpolate smoothly across adjacent sampled frames (up to 2.2s gap)
            const alpha = gap > 1e-4 && gap <= 2.2 ? (currentTime - t0) / gap : 0;
            interpBox = [
              b0[0] + alpha * (b1[0] - b0[0]),
              b0[1] + alpha * (b1[1] - b0[1]),
              b0[2] + alpha * (b1[2] - b0[2]),
              b0[3] + alpha * (b1[3] - b0[3]),
            ];
            const c0 = obs[i].confidence ?? interpConf;
            const c1 = obs[i + 1].confidence ?? interpConf;
            interpConf = c0 + alpha * (c1 - c0);
            break;
          }
        }
      }

      const trail: Array<[number, number]> = obs
        .filter((o) => (o.timestamp as number) <= currentTime + 0.05)
        .slice(-8)
        .map((o) => {
          const b = o.bbox_xyxy!;
          return [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])];
        });

      const cls = String(tr.class_name || 'object');
      boxes.push({
        trackId: tr.track_id,
        label: `${cls} (${tr.track_id})`,
        bbox: interpBox,
        trail,
        conf: interpConf,
        selected: String(tr.track_id) === String(selectedTrackId),
        isPerson: cls.toLowerCase() === 'person',
      });
    }
    return boxes;
  }, [objectTracks, currentTime, selectedTrackId]);

  const marsOutput = marsEnvelope?.orchestrator_result?.feature_outputs?.['11'];
  const inSuspiciousInterval = useMemo(() => {
    const intervals = marsOutput?.suspicious_intervals || [];
    return intervals.some(
      (iv: { start_sec: number; end_sec: number }) =>
        currentTime >= iv.start_sec && currentTime <= iv.end_sec
    );
  }, [marsOutput, currentTime]);

  const streamUrl = activeVideo ? getVideoStreamUrl(activeVideo.video_ref) : '';

  return (
    <div ref={containerRef} className="smx-panel flex flex-col overflow-hidden">
      {/* Clean Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-cyan-500/15 bg-[#0B1726]/80">
        <div className="flex items-center gap-2.5 min-w-0 flex-wrap">
          <span className="h-2.5 w-2.5 rounded-full bg-[#00C8FF] shadow-[0_0_12px_#00C8FF]" />
          <h2 className="font-display text-xs font-bold tracking-wider uppercase text-white">
            Video Analysis Workstation
          </h2>
          {activeVideo && (
            <>
              <span className="rounded-md border border-cyan-500/25 bg-[#102033] px-2.5 py-0.5 font-mono-tech text-[11px] text-cyan-200 truncate max-w-[210px]">
                {activeVideo.filename}
              </span>
              <span className="rounded-md border border-purple-500/30 bg-purple-500/15 px-2 py-0.5 font-mono-tech text-[10px] text-purple-200">
                {isPortrait
                  ? `PORTRAIT ${videoDims.w}×${videoDims.h}`
                  : `LANDSCAPE ${videoDims.w}×${videoDims.h}`}
              </span>
              {analysisEnvelope?.status === 'OK' && (
                <span className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 font-mono-tech text-[10px] text-emerald-200">
                  <Users className="h-3 w-3" />
                  Active Persons @ {currentTime.toFixed(1)}s: {personMetrics.activePersonTracksNow} · Max Simul:{' '}
                  {personMetrics.maxSimultaneousPersonTracks}
                </span>
              )}
            </>
          )}
        </div>

        <div className="flex items-center gap-2">
          {activeVideo && (
            <button
              onClick={() => void runFullAnalysis(24)}
              disabled={isProcessing}
              className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-3.5 py-1.5 text-xs font-bold text-slate-950 shadow-[0_0_18px_rgba(0,200,255,0.35)] hover:brightness-110 disabled:opacity-50 transition"
            >
              {isProcessing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              {isProcessing ? 'Analyzing...' : 'Run Full Analysis'}
            </button>
          )}
        </div>
      </div>

      {/* Adaptive Video Stage (Exact ResizeObserver Letterbox Container) */}
      <div
        ref={stageRef}
        className={`relative w-full bg-[#040B14] overflow-hidden ${
          isPortrait ? 'h-[470px] md:h-[530px]' : 'h-[360px] md:h-[440px]'
        }`}
      >
        {activeVideo ? (
          <>
            {/* Ambient Softly-Blurred Frame Fill for Portrait Videos */}
            {isPortrait && (
              <video
                ref={ambientVideoRef}
                src={streamUrl}
                muted
                playsInline
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 h-full w-full object-cover scale-110 blur-2xl opacity-30 saturate-125"
              />
            )}

            {/* Exact Aspect-Locked Rendered Video Box (video + SVG share identical pixel rectangle!) */}
            <div
              style={
                renderedRect.width > 0
                  ? {
                      position: 'absolute',
                      left: `${renderedRect.left}px`,
                      top: `${renderedRect.top}px`,
                      width: `${renderedRect.width}px`,
                      height: `${renderedRect.height}px`,
                    }
                  : undefined
              }
              className={`z-10 ${
                renderedRect.width === 0 ? 'relative h-full w-full flex items-center justify-center' : ''
              } ${
                isPortrait
                  ? 'rounded-lg shadow-[0_0_48px_rgba(0,0,0,0.85)] ring-1 ring-cyan-500/25 overflow-hidden'
                  : ''
              }`}
            >
              <video
                ref={videoRef}
                src={streamUrl}
                muted={muted}
                playsInline
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setPlayerDuration(v.duration || 0);
                  if (v.videoWidth && v.videoHeight) {
                    setVideoDims({ w: v.videoWidth, h: v.videoHeight });
                  }
                }}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                className="block h-full w-full object-contain"
              />

              {/* Pixel-Exact Native-Coordinate SVG Overlay */}
              {activeBoxes.length > 0 && (
                <svg
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  viewBox={`0 0 ${coordDims.w} ${coordDims.h}`}
                  preserveAspectRatio="none"
                >
                  {activeBoxes.map((b) => {
                    const [x1, y1, x2, y2] = b.bbox;
                    const norm = x2 <= 1.5 && y2 <= 1.5;
                    const rx = norm ? x1 * coordDims.w : x1;
                    const ry = norm ? y1 * coordDims.h : y1;
                    const rw = norm ? (x2 - x1) * coordDims.w : x2 - x1;
                    const rh = norm ? (y2 - y1) * coordDims.h : y2 - y1;
                    const stroke = b.selected
                      ? '#EF4444'
                      : b.isPerson
                      ? '#00C8FF'
                      : '#A855F7';
                    // Scale stroke & font inversely with render scale so labels remain crisp at any size
                    const invScale = renderedRect.scale > 0 ? 1 / renderedRect.scale : 1;
                    const sw = (b.selected ? 3 : 2.2) * invScale;
                    const fontSize = Math.round(11.5 * invScale);
                    const badgeH = Math.round(20 * invScale);
                    const badgeW = Math.round((b.label.length + 6) * 7.2 * invScale);
                    const badgeY = ry >= badgeH + 4 ? ry - badgeH - 2 : ry + 2;

                    return (
                      <g key={String(b.trackId)}>
                        {b.trail.length >= 2 && (
                          <polyline
                            fill="none"
                            stroke={stroke}
                            strokeOpacity={0.55}
                            strokeWidth={1.8 * invScale}
                            strokeDasharray={`${4 * invScale} ${3 * invScale}`}
                            points={b.trail.map((pt) => `${pt[0]},${pt[1]}`).join(' ')}
                          />
                        )}
                        <rect
                          x={Math.max(0, rx)}
                          y={Math.max(0, ry)}
                          width={Math.max(10, rw)}
                          height={Math.max(10, rh)}
                          fill={`${stroke}1A`}
                          stroke={stroke}
                          strokeWidth={sw}
                          rx={4 * invScale}
                        />
                        <rect
                          x={Math.max(0, Math.min(coordDims.w - badgeW, rx))}
                          y={Math.max(0, badgeY)}
                          width={badgeW}
                          height={badgeH}
                          fill="#07111F"
                          fillOpacity={0.9}
                          stroke={stroke}
                          strokeOpacity={0.5}
                          strokeWidth={1 * invScale}
                          rx={3 * invScale}
                        />
                        <text
                          x={Math.max(4, Math.min(coordDims.w - badgeW, rx) + 6 * invScale)}
                          y={Math.max(fontSize, badgeY + badgeH * 0.72)}
                          fill={stroke}
                          fontSize={fontSize}
                          fontWeight="700"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {b.label} {b.conf > 0 ? `${(b.conf * 100).toFixed(0)}%` : ''}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>

            {/* Pulsing Forensic Radar Hotspot Overlay */}
            {inSuspiciousInterval && (
              <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center">
                <div className="relative h-28 w-28">
                  <div className="smx-radar-ring absolute inset-0 rounded-full border-2 border-[#EF4444]" />
                  <div className="absolute inset-4 rounded-full border border-[#EF4444]/80 bg-[#EF4444]/15" />
                  <div className="absolute -bottom-6 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-[#EF4444]/95 px-2.5 py-0.5 font-mono-tech text-[10px] font-bold text-white shadow-lg">
                    MARS ATTRIBUTION INTERVAL
                  </div>
                </div>
              </div>
            )}

            {/* Real Processing Overlay */}
            {isProcessing && (
              <div className="absolute inset-0 z-30 bg-[#07111F]/80 backdrop-blur-sm flex flex-col items-center justify-center gap-3 p-6 text-center">
                <Loader2 className="h-9 w-9 text-[#00C8FF] animate-spin" />
                <div className="font-display text-sm font-bold text-white">
                  {processingLabel || 'Executing SceneMindX Sequential GPU Pipeline...'}
                </div>
                <div className="text-xs text-cyan-300/80 max-w-md">
                  8 GB VRAM stage isolation active (Perception → CPU Reasoning → MARS → Qwen3).
                </div>
              </div>
            )}
          </>
        ) : (
          <div className="h-full flex flex-col items-center justify-center p-10 text-center gap-3.5">
            <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-cyan-500/35 bg-[#102033]/90 shadow-[0_0_32px_rgba(0,200,255,0.18)]">
              <Film className="h-8 w-8 text-[#00C8FF]" />
            </div>
            <div className="font-display text-base font-bold text-white">
              Ready for Video Intelligence Investigation
            </div>
            <p className="max-w-md text-xs text-slate-400 leading-relaxed">
              Upload any portrait or landscape video (.mp4, .avi, .mov, .mkv, .webm up to 500 MiB).
              SceneMindX adapts automatically to preserve original aspect ratio without cropping.
            </p>
            <button
              onClick={() => setActiveNav('upload')}
              className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-5 py-2.5 text-xs font-bold text-slate-950 shadow-[0_0_22px_rgba(0,200,255,0.35)] hover:brightness-110 transition"
            >
              <UploadCloud className="h-4 w-4" />
              Upload &amp; Analyze Video
            </button>
          </div>
        )}
      </div>

      {/* Synchronized Horizontal Interactive Event Timeline + Transport Bar */}
      <div className="px-4 py-3 bg-[#081322]/95 border-t border-cyan-500/15 space-y-2.5">
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span className="font-semibold uppercase tracking-wider text-cyan-300/90">
              Synchronized Event Timeline ({timelineEvents.length} unverified proposals)
            </span>
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => setTimelineZoom((z) => Math.max(1, z - 1))}
                className="rounded bg-[#102033] p-1 text-slate-300 hover:text-cyan-200"
                title="Zoom out timeline"
              >
                <ZoomOut className="h-3 w-3" />
              </button>
              <span className="font-mono-tech text-[10px] text-cyan-200">{timelineZoom}x</span>
              <button
                onClick={() => setTimelineZoom((z) => Math.min(4, z + 1))}
                className="rounded bg-[#102033] p-1 text-slate-300 hover:text-cyan-200"
                title="Zoom in timeline"
              >
                <ZoomIn className="h-3 w-3" />
              </button>
            </div>
          </div>

          <div className="overflow-x-auto pb-1">
            <div
              onClick={(e) => {
                if (!duration) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                requestSeek(frac * duration);
              }}
              style={{ width: `${timelineZoom * 100}%` }}
              className="relative h-12 min-w-full cursor-pointer rounded-xl bg-[#050D18] border border-cyan-500/20 overflow-hidden"
            >
              {duration > 0 &&
                timelineEvents.map((ev, idx) => {
                  const s = ev.start_sec;
                  const e = ev.end_sec;
                  if (typeof s !== 'number' || typeof e !== 'number') return null;
                  const leftPct = Math.max(0, Math.min(98, (s / duration) * 100));
                  const widthPct = Math.max(2.5, Math.min(100 - leftPct, ((e - s) / duration) * 100));
                  const selected = selectedEventIndex === idx;
                  return (
                    <motion.button
                      key={ev.event_id || idx}
                      whileHover={{ y: -1 }}
                      onClick={(evt) => {
                        evt.stopPropagation();
                        selectEvent(idx);
                      }}
                      title={`${ev.event_id}: ${formatSpan(s, e)} — ${ev.caption || ''}`}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      className={`absolute top-1.5 bottom-1.5 rounded-md px-1.5 text-left overflow-hidden border transition ${
                        selected
                          ? 'bg-[#00C8FF]/35 border-[#00C8FF] shadow-[0_0_14px_rgba(0,200,255,0.5)] z-10'
                          : 'bg-[#2585FF]/25 border-cyan-400/35 hover:bg-[#00C8FF]/25'
                      }`}
                    >
                      <div className="truncate font-mono-tech text-[9px] font-bold text-white">
                        {ev.event_id || `E${idx + 1}`} · {formatSpan(s, e)}
                      </div>
                      <div className="truncate text-[9px] text-cyan-100/80">
                        {ev.caption || ev.action_label || ''}
                      </div>
                    </motion.button>
                  );
                })}

              {duration > 0 && (
                <div
                  style={{ left: `${Math.min(100, (currentTime / duration) * 100)}%` }}
                  className="pointer-events-none absolute top-0 bottom-0 w-[2px] bg-white shadow-[0_0_12px_#00C8FF] z-20"
                />
              )}
            </div>
          </div>
        </div>

        {/* Transport & Precision Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-1.5">
            <button
              onClick={togglePlay}
              disabled={!activeVideo}
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#00C8FF]/20 border border-[#00C8FF]/45 text-cyan-100 hover:bg-[#00C8FF]/30 disabled:opacity-40"
              aria-label={isPlaying ? 'Pause' : 'Play'}
            >
              {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            </button>
            <button
              onClick={() => stepFrame(-1)}
              disabled={!activeVideo}
              title="Step back 1 frame"
              className="flex h-8 px-2 items-center gap-0.5 rounded-lg bg-[#102033] border border-cyan-500/20 text-slate-200 hover:text-[#00C8FF] disabled:opacity-40 text-[10px] font-mono-tech"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> 1f
            </button>
            <button
              onClick={() => stepFrame(1)}
              disabled={!activeVideo}
              title="Step forward 1 frame"
              className="flex h-8 px-2 items-center gap-0.5 rounded-lg bg-[#102033] border border-cyan-500/20 text-slate-200 hover:text-[#00C8FF] disabled:opacity-40 text-[10px] font-mono-tech"
            >
              1f <ChevronRight className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={cycleSpeed}
              disabled={!activeVideo}
              className="h-8 px-2.5 rounded-lg bg-[#102033] border border-cyan-500/20 font-mono-tech text-[11px] font-semibold text-cyan-200 hover:border-[#00C8FF] disabled:opacity-40"
            >
              {SPEEDS[speedIdx]}x
            </button>
            <button
              onClick={() => requestSeek(0)}
              disabled={!activeVideo}
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#102033] border border-cyan-500/20 text-slate-300 hover:text-cyan-200 disabled:opacity-40"
              aria-label="Restart"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => setMuted((m) => !m)}
              disabled={!activeVideo}
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#102033] border border-cyan-500/20 text-slate-300 hover:text-cyan-200 disabled:opacity-40"
              aria-label={muted ? 'Unmute' : 'Mute'}
            >
              {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
            </button>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="font-mono-tech text-xs text-cyan-200">
              {formatTimestamp(currentTime)} <span className="text-slate-500">/</span>{' '}
              {formatTimestamp(duration)}
            </div>
            <button
              onClick={toggleFullscreen}
              disabled={!activeVideo}
              className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#102033] border border-cyan-500/20 text-slate-300 hover:text-cyan-200 disabled:opacity-40"
              aria-label="Fullscreen"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
