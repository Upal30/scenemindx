import React from 'react';
import { motion } from 'framer-motion';
import {
  ArrowUpRight,
  Clock,
  Network,
  PanelRightClose,
  PanelRightOpen,
  ScanEye,
  SearchCheck,
} from 'lucide-react';
import { useSceneMind } from '../context/SceneMindContext';
import { KpiStrip } from '../components/dashboard/KpiStrip';
import { VideoAnalysisPlayer } from '../components/video/VideoAnalysisPlayer';
import { ChatbotPanel } from '../components/chatbot/ChatbotPanel';
import { InteractiveGraphView } from '../components/graph/InteractiveGraphView';
import { formatSpan } from '../utils/normalizers';

export const DashboardPage: React.FC = () => {
  const {
    assistantOpen,
    setAssistantOpen,
    analysisEnvelope,
    timelineEvents,
    objectTracks,
    personMetrics,
    fusedEvidence,
    selectedEventIndex,
    selectEvent,
    selectedTrackId,
    selectTrack,
    requestSeek,
    setActiveNav,
    requestExplanation,
  } = useSceneMind();

  const selectedTrack =
    objectTracks.find((t) => String(t.track_id) === String(selectedTrackId)) || objectTracks[0];

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-4 pb-6"
    >
      {/* Top Bar: KPI Strip + Collapsible Assistant Toggle */}
      <div className="flex items-center justify-between gap-2">
        <div className="text-[11px] font-semibold uppercase tracking-widest text-cyan-300/80">
          SceneMindX Intelligence Command Center
        </div>
        <button
          onClick={() => setAssistantOpen((o) => !o)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#102033] border border-cyan-500/25 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:border-[#00C8FF] transition"
        >
          {assistantOpen ? (
            <>
              <PanelRightClose className="h-3.5 w-3.5" /> Collapse Assistant
            </>
          ) : (
            <>
              <PanelRightOpen className="h-3.5 w-3.5" /> Open AI Assistant
            </>
          )}
        </button>
      </div>

      <KpiStrip />

      {/* Main Workspace: Spacious Adaptive Video Player + Collapsible Right AI Assistant */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <div className={assistantOpen ? 'xl:col-span-7 2xl:col-span-8' : 'xl:col-span-12'}>
          <VideoAnalysisPlayer />
        </div>
        {assistantOpen && (
          <div className="xl:col-span-5 2xl:col-span-4">
            <ChatbotPanel />
          </div>
        )}
      </div>

      {/* Full-Width Interactive Event Timeline Strip (Below Video) */}
      <div className="smx-panel p-4 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 text-[#00C8FF]" />
            <h3 className="font-display text-xs font-bold uppercase tracking-wider text-white">
              Automatic Event Timeline (F01) · {timelineEvents.length} Proposals
            </h3>
          </div>
          <button
            onClick={() => setActiveNav('f01_timeline')}
            className="text-xs text-cyan-300 hover:text-white inline-flex items-center gap-1"
          >
            Open Full F01 <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {timelineEvents.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
            {timelineEvents.map((ev, idx) => {
              const active = selectedEventIndex === idx;
              return (
                <motion.button
                  key={ev.event_id || idx}
                  whileHover={{ y: -2 }}
                  onClick={() => {
                    selectEvent(idx);
                    if (ev.event_id) void requestExplanation({ focusEventId: ev.event_id });
                  }}
                  className={`text-left rounded-xl p-3 border transition ${
                    active
                      ? 'bg-[#00C8FF]/15 border-[#00C8FF]/60 shadow-[0_0_16px_rgba(0,200,255,0.2)]'
                      : 'bg-[#081322]/90 border-cyan-500/15 hover:border-cyan-400/45'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono-tech text-[11px] font-bold text-[#00C8FF]">
                      {ev.event_id} · {formatSpan(ev.start_sec, ev.end_sec)}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <span className="rounded bg-amber-500/15 border border-amber-500/30 px-1.5 py-0.5 font-mono-tech text-[9px] text-amber-200">
                        UNVERIFIED
                      </span>
                      <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono-tech text-[10px] text-cyan-200">
                        {typeof ev.score === 'number' ? ev.score.toFixed(2) : 'raw'}
                      </span>
                    </div>
                  </div>
                  <div className="mt-1.5 text-xs text-slate-100 line-clamp-2">
                    {ev.caption || ev.action_label || `Event Proposal #${idx + 1}`}
                  </div>
                  {(ev.observed_objects?.length || ev.action_interpretation) && (
                    <div className="mt-1.5 flex flex-wrap items-center gap-1 text-[10px]">
                      {(ev.observed_objects || []).map((obj) => (
                        <span
                          key={obj}
                          className="rounded bg-[#102033] border border-cyan-500/25 px-1.5 py-0.5 font-mono-tech text-cyan-200"
                        >
                          det: {obj}
                        </span>
                      ))}
                      {ev.action_interpretation && !ev.action_interpretation.action_gate_passed && (
                        <span className="rounded bg-slate-800/90 border border-slate-600/60 px-1.5 py-0.5 font-mono-tech text-slate-400">
                          R3D low-conf ({(ev.action_interpretation.raw_kinetics400_confidence ?? 0).toFixed(2)} &lt; {(ev.action_interpretation.confidence_threshold ?? 0.55).toFixed(2)})
                        </span>
                      )}
                    </div>
                  )}
                </motion.button>
              );
            })}
          </div>
        ) : (
          <div className="py-6 text-center text-xs text-slate-500">
            No F01 event proposals available yet. Upload and analyze a video to populate real intervals.
          </div>
        )}
      </div>

      {/* Bottom 3 Balanced Analytical Panels (Roomy & Uncrowded) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* 1. Object Tracking Gallery (F04/F05) */}
        <div className="smx-panel p-4 flex flex-col min-h-[340px]">
          <div className="flex items-center justify-between pb-2.5 mb-3 border-b border-cyan-500/15">
            <div className="flex items-center gap-2">
              <ScanEye className="h-4 w-4 text-[#A855F7]" />
              <h3 className="font-display text-xs font-bold uppercase tracking-wider text-white">
                Object Tracking ({objectTracks.length})
              </h3>
            </div>
            <button
              onClick={() => setActiveNav('f04_f05_tracking')}
              className="text-xs text-purple-300 hover:text-white inline-flex items-center gap-0.5"
            >
              F04/05 <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {analysisEnvelope?.status === 'OK' && (
            <div className="grid grid-cols-5 gap-1.5 mb-3 text-center">
              <div className="rounded-lg bg-[#081322] border border-purple-500/25 px-1.5 py-1.5">
                <div className="font-mono-tech text-xs font-bold text-purple-200">
                  {personMetrics.uniquePersonTrackIds}
                </div>
                <div className="text-[9px] text-slate-400 leading-tight">Unique IDs</div>
              </div>
              <div className="rounded-lg bg-[#081322] border border-cyan-500/25 px-1.5 py-1.5">
                <div className="font-mono-tech text-xs font-bold text-cyan-200">
                  {personMetrics.maxSimultaneousPersonTracks}
                </div>
                <div className="text-[9px] text-slate-400 leading-tight">Max Simul</div>
              </div>
              <div className="rounded-lg bg-[#081322] border border-emerald-500/25 px-1.5 py-1.5">
                <div className="font-mono-tech text-xs font-bold text-emerald-200">
                  {personMetrics.activePersonTracksNow}
                </div>
                <div className="text-[9px] text-slate-400 leading-tight">Active Now</div>
              </div>
              <div className="rounded-lg bg-[#081322] border border-sky-500/20 px-1.5 py-1.5">
                <div className="font-mono-tech text-xs font-bold text-sky-200">
                  {personMetrics.personDetectionsTotal}
                </div>
                <div className="text-[9px] text-slate-400 leading-tight">Person Dets</div>
              </div>
              <div className="rounded-lg bg-[#081322] border border-amber-500/20 px-1.5 py-1.5">
                <div className="font-mono-tech text-xs font-bold text-amber-200">
                  {personMetrics.trackFragmentationCount}
                </div>
                <div className="text-[9px] text-slate-400 leading-tight">Frag Review</div>
              </div>
            </div>
          )}

          {objectTracks.length > 0 ? (
            <div className="flex-1 flex flex-col gap-3">
              <div className="flex gap-2 overflow-x-auto pb-1.5">
                {objectTracks.map((tr) => {
                  const sel = String(tr.track_id) === String(selectedTrack?.track_id);
                  const frameCount = tr.observations?.length ?? 0;
                  return (
                    <button
                      key={String(tr.track_id)}
                      onClick={() => {
                        selectTrack(tr.track_id);
                        void requestExplanation({ focusTrackId: String(tr.track_id) });
                      }}
                      className={`shrink-0 rounded-xl px-3 py-2 border text-left transition min-w-[118px] ${
                        sel
                          ? 'bg-[#A855F7]/20 border-[#A855F7]/65 shadow-[0_0_14px_rgba(168,85,247,0.22)]'
                          : 'bg-[#081322] border-cyan-500/15 hover:border-purple-400/45'
                      }`}
                    >
                      <div className="text-xs font-bold text-white capitalize">
                        {tr.class_name}
                      </div>
                      <div className="font-mono-tech text-[10px] text-purple-300">
                        {tr.track_id}
                      </div>
                      <div className="font-mono-tech text-[10px] text-slate-400 mt-0.5">
                        {frameCount > 0 ? `${frameCount} frames` : 'Frames N/A'}
                      </div>
                    </button>
                  );
                })}
              </div>

              {selectedTrack && (
                <div className="rounded-xl bg-[#081322]/95 border border-purple-500/25 p-3.5 text-xs space-y-1.5 mt-auto">
                  <div className="flex items-center justify-between font-bold text-white">
                    <span className="capitalize">
                      {selectedTrack.class_name} ({selectedTrack.track_id})
                    </span>
                    <span className="font-mono-tech text-purple-300">
                      {typeof selectedTrack.mean_confidence === 'number'
                        ? `${(selectedTrack.mean_confidence * 100).toFixed(1)}%`
                        : 'Conf N/A'}
                    </span>
                  </div>
                  <div className="font-mono-tech text-[11px] text-cyan-200">
                    Span: {formatSpan(selectedTrack.start_sec, selectedTrack.end_sec)}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Observations: {selectedTrack.observations?.length ?? 0} · Occlusion recoveries:{' '}
                    {selectedTrack.occlusion_gaps ?? 0}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    Single-camera ByteTrack + OSNet ReID (cross-camera identity not supported).
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center text-center text-xs text-slate-500 px-3">
              No tracked objects yet. Run analysis to populate F05 tracks.
            </div>
          )}
        </div>

        {/* 2. Interactive Scene Graph Preview (F04/F09) */}
        <div className="smx-panel p-4 flex flex-col min-h-[340px]">
          <div className="flex items-center justify-between pb-2.5 mb-3 border-b border-cyan-500/15">
            <div className="flex items-center gap-2">
              <Network className="h-4 w-4 text-[#2585FF]" />
              <h3 className="font-display text-xs font-bold uppercase tracking-wider text-white">
                Interactive Scene Graph
              </h3>
            </div>
            <button
              onClick={() => setActiveNav('f09_graph')}
              className="text-xs text-sky-300 hover:text-white inline-flex items-center gap-0.5"
            >
              Full F09 <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <InteractiveGraphView interactive={false} heightClass="h-[265px]" />
        </div>

        {/* 3. Evidence Review (F10 / Fusion) */}
        <div className="smx-panel p-4 flex flex-col min-h-[340px]">
          <div className="flex items-center justify-between pb-2.5 mb-3 border-b border-cyan-500/15">
            <div className="flex items-center gap-2">
              <SearchCheck className="h-4 w-4 text-[#F59E0B]" />
              <h3 className="font-display text-xs font-bold uppercase tracking-wider text-white">
                Evidence Review ({fusedEvidence.length})
              </h3>
            </div>
            <button
              onClick={() => setActiveNav('evidence_review')}
              className="text-xs text-amber-300 hover:text-white inline-flex items-center gap-0.5"
            >
              HITL Queue <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto space-y-2 pr-1 max-h-[265px]">
            {fusedEvidence.length > 0 ? (
              fusedEvidence.slice(0, 10).map((ev, idx) => (
                <button
                  key={ev.evidence_id || idx}
                  onClick={() => {
                    if (typeof ev.start_sec === 'number') requestSeek(ev.start_sec);
                  }}
                  className="w-full text-left rounded-xl bg-[#081322]/90 border border-amber-500/20 hover:border-amber-400/55 p-2.5 transition"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="rounded bg-amber-500/15 border border-amber-500/35 px-1.5 py-0.5 font-mono-tech text-[9px] text-amber-200">
                      {ev.source_feature} · {ev.polarity}
                    </span>
                    <span className="font-mono-tech text-[10px] text-cyan-300">
                      {formatSpan(ev.start_sec, ev.end_sec)}
                    </span>
                  </div>
                  <div className="mt-1 text-xs text-slate-200 line-clamp-2">
                    {ev.description}
                  </div>
                </button>
              ))
            ) : (
              <div className="h-full flex items-center justify-center text-center text-xs text-slate-500 px-3">
                No fused evidence candidates yet. Candidates are never presented as confirmed threats.
              </div>
            )}
          </div>
        </div>
      </div>
    </motion.div>
  );
};
