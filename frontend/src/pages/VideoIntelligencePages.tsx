import React, { useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  Clock,
  GitBranch,
  GitCompareArrows,
  Link2,
  ListOrdered,
  Loader2,
  Network,
  Play,
  PlaySquare,
  ScanEye,
  Search,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useSceneMind } from '../context/SceneMindContext';
import { VideoAnalysisPlayer } from '../components/video/VideoAnalysisPlayer';
import { InteractiveGraphView } from '../components/graph/InteractiveGraphView';
import { formatSpan } from '../utils/normalizers';

const FeatureHeader: React.FC<{
  code: string;
  title: string;
  subtitle: string;
  icon: React.FC<{ className?: string }>;
  onRun?: () => void;
  runLabel?: string;
  warning?: string;
}> = ({ code, title, subtitle, icon: Icon, onRun, runLabel, warning }) => {
  const { activeVideo, isProcessing } = useSceneMind();
  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#00C8FF]/15 border border-cyan-400/40 shadow-[0_0_16px_rgba(0,200,255,0.2)]">
            <Icon className="h-5 w-5 text-[#00C8FF]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded bg-[#00C8FF]/20 border border-cyan-400/40 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-cyan-200">
                {code}
              </span>
              <h1 className="font-display text-lg font-bold text-white">{title}</h1>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">{subtitle}</p>
          </div>
        </div>
        {onRun && (
          <button
            disabled={!activeVideo || isProcessing}
            onClick={onRun}
            className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-3.5 py-2 text-xs font-bold text-slate-950 shadow-[0_0_16px_rgba(0,200,255,0.25)] hover:brightness-110 disabled:opacity-40"
          >
            {isProcessing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            {runLabel || `Run ${code}`}
          </button>
        )}
      </div>
      {warning && (
        <div className="flex items-start gap-2 rounded-xl bg-amber-500/10 border border-amber-500/35 px-3.5 py-2 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 text-[#F59E0B] shrink-0 mt-0.5" />
          <span>{warning}</span>
        </div>
      )}
    </div>
  );
};

/* ---------------- F01 — AUTOMATIC EVENT TIMELINE ---------------- */
export const F01TimelinePage: React.FC = () => {
  const { timelineEvents, runSpecificFeatures, requestSeek, setSelectedEventIndex } = useSceneMind();
  const chartData = timelineEvents.map((ev, i) => ({
    name: `E${i + 1}`,
    score: Number((ev.score ?? ev.confidence ?? 0).toFixed(3)),
    duration: Number(((ev.end_sec ?? 0) - (ev.start_sec ?? 0)).toFixed(2)),
  }));

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F01"
        title="Automatic Event Timeline"
        subtitle="V8 CatBoost proposal scorer + Phase 5 change-point boundary engine + BLIP captions & R3D-18 actions."
        icon={Clock}
        onRun={() => void runSpecificFeatures(['01'], 'Generate automatic event timeline.')}
        warning="Active V8 model is trained on ActivityNet timestamp proposal proxies (uncalibrated). Phase 6.6 Round 2 UCF-101 candidate was not promoted due to task mismatch."
      />

      <VideoAnalysisPlayer compact />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 smx-panel p-4">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-3">
            Event Intervals &amp; Provenance ({timelineEvents.length})
          </h3>
          {timelineEvents.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              Run F01 or Full Analysis to populate real event intervals.
            </div>
          ) : (
            <div className="space-y-2 max-h-[340px] overflow-y-auto pr-1">
              {timelineEvents.map((ev, i) => (
                <button
                  key={ev.event_id || i}
                  onClick={() => {
                    setSelectedEventIndex(i);
                    requestSeek(ev.start_sec ?? 0);
                  }}
                  className="w-full text-left rounded-xl bg-[#081322] border border-cyan-500/15 hover:border-[#00C8FF]/55 p-3 transition"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono-tech text-xs font-bold text-[#00C8FF]">
                      {ev.event_id || `#${i + 1}`} · {formatSpan(ev.start_sec, ev.end_sec)}
                    </span>
                    <div className="flex items-center gap-2">
                      {ev.action_label && ev.action_label !== 'uncertain_action' ? (
                        <span className="rounded bg-purple-500/20 border border-purple-500/35 px-2 py-0.5 text-[10px] text-purple-200">
                          {ev.action_label}
                        </span>
                      ) : (
                        <span className="rounded bg-slate-800 border border-slate-600/60 px-2 py-0.5 font-mono-tech text-[10px] text-slate-300">
                          Action uncertain (low R3D-18 conf)
                        </span>
                      )}
                      <span className="rounded bg-amber-500/15 border border-amber-500/35 px-2 py-0.5 font-mono-tech text-[10px] text-amber-200">
                        {ev.diagnostic_state || 'UNVERIFIED_EVENT_PROPOSAL'}
                      </span>
                      <span className="rounded bg-cyan-500/15 px-2 py-0.5 font-mono-tech text-[10px] text-cyan-200">
                        score: {typeof ev.score === 'number' ? ev.score.toFixed(3) : 'N/A'}
                      </span>
                    </div>
                  </div>
                  <div className="mt-1.5 text-xs text-slate-200">
                    {ev.caption || ev.dominant_action || 'Caption-free temporal event proposal'}
                  </div>
                  {(ev.blip_frame_captions?.length || ev.action_interpretation) && (
                    <div className="mt-1.5 rounded-lg bg-[#050D18] border border-cyan-500/10 px-2.5 py-1.5 text-[10px] text-slate-400 space-y-0.5">
                      {ev.observed_objects && ev.observed_objects.length > 0 && (
                        <div>
                          <span className="text-cyan-300 font-semibold">Confirmed Objects:</span>{' '}
                          {ev.observed_objects.join(', ')}
                        </div>
                      )}
                      {ev.blip_frame_captions && ev.blip_frame_captions.length > 0 && (
                        <div>
                          <span className="text-amber-300 font-semibold">
                            Separate BLIP Frame Caption (image-level, unverified, max conf{' '}
                            {(ev.blip_max_confidence ?? 0).toFixed(2)}):
                          </span>{' '}
                          &ldquo;{ev.blip_frame_captions[0]}&rdquo;
                        </div>
                      )}
                      {ev.action_interpretation && (
                        <div>
                          <span className="text-purple-300 font-semibold">R3D-18 Kinetics-400 Raw Top-1:</span>{' '}
                          {ev.action_interpretation.raw_kinetics400_top1 || 'none'} (
                          {(ev.action_interpretation.raw_kinetics400_confidence ?? 0).toFixed(3)} —{' '}
                          {ev.action_interpretation.action_gate_passed
                            ? `passed >= ${(ev.action_interpretation.confidence_threshold ?? 0.55).toFixed(2)} gate`
                            : `suppressed < ${(ev.action_interpretation.confidence_threshold ?? 0.55).toFixed(2)} out-of-vocabulary/low-confidence gate`}
                          )
                        </div>
                      )}
                    </div>
                  )}
                  <div className="mt-1 font-mono-tech text-[10px] text-slate-500">
                    Provenance: {ev.provenance || 'feature_01_automatic_event_timeline_v8'}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-5 smx-panel p-4">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-3">
            Proposal Score Distribution (Uncalibrated)
          </h3>
          {chartData.length > 0 ? (
            <div className="h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0B1726',
                      border: '1px solid rgba(0,200,255,0.35)',
                      borderRadius: 8,
                      fontSize: 11,
                    }}
                  />
                  <Bar dataKey="score" fill="#00C8FF" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-[300px] flex items-center justify-center text-xs text-slate-500">
              No score data available until F01 runs.
            </div>
          )}
        </div>
      </div>
    </motion.div>
  );
};

/* ---------------- F02 — MULTI-EVENT REASONING ---------------- */
export const F02MultiEventPage: React.FC = () => {
  const { analysisEnvelope, runSpecificFeatures } = useSceneMind();
  const f02 = analysisEnvelope?.orchestrator_result?.feature_outputs?.['02'];
  const edges: Array<Record<string, any>> =
    f02?.temporal_relation_graph?.edges || f02?.relations || [];

  const relColor = (r: string) => {
    const u = r.toUpperCase();
    if (u === 'BEFORE') return 'bg-cyan-500/20 text-cyan-200 border-cyan-500/40';
    if (u === 'AFTER') return 'bg-blue-500/20 text-blue-200 border-blue-500/40';
    if (u === 'OVERLAPS' || u === 'CO_OCCURS') return 'bg-purple-500/20 text-purple-200 border-purple-500/40';
    if (u === 'INTERACTS') return 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40';
    return 'bg-slate-700/40 text-slate-300 border-slate-600';
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F02"
        title="Multi-Event Reasoning"
        subtitle="Pairwise event relationship classification (BEFORE, AFTER, OVERLAPS, CO_OCCURS, INTERACTS, UNKNOWN)."
        icon={GitCompareArrows}
        onRun={() => void runSpecificFeatures(['01', '02'], 'Infer multi-event temporal relationships.')}
      />

      <div className="smx-panel p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200">
            Connected Event Relationships ({edges.length})
          </h3>
          <span className="font-mono-tech text-[10px] text-slate-400">
            Active: V8 fusion_0.5 · Round 2 TempCompass QA calibrated (Platt ECE 0.0534, unpromoted)
          </span>
        </div>

        {edges.length === 0 ? (
          <div className="py-12 text-center text-xs text-slate-500">
            Run F02 to infer pairwise relationships between detected video events.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {edges.map((e, i) => (
              <motion.div
                key={i}
                whileHover={{ scale: 1.01 }}
                className="rounded-xl bg-[#081322] border border-cyan-500/20 p-3 flex items-center justify-between gap-2"
              >
                <div className="rounded-lg bg-[#102033] px-2.5 py-1.5 text-xs font-semibold text-white truncate max-w-[34%]">
                  {e.source || e.event_a || `Event ${i + 1}`}
                </div>
                <div className="flex flex-col items-center gap-1 shrink-0">
                  <span
                    className={`rounded-md border px-2 py-0.5 font-mono-tech text-[10px] font-bold ${relColor(
                      String(e.relation || 'UNKNOWN')
                    )}`}
                  >
                    {e.relation || 'UNKNOWN'}
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 text-[#00C8FF]" />
                  {typeof e.confidence === 'number' && (
                    <span className="font-mono-tech text-[9px] text-slate-400">
                      conf {e.confidence.toFixed(2)}
                    </span>
                  )}
                </div>
                <div className="rounded-lg bg-[#102033] px-2.5 py-1.5 text-xs font-semibold text-white truncate max-w-[34%]">
                  {e.target || e.event_b || `Event ${i + 2}`}
                </div>
              </motion.div>
            ))}
          </div>
        )}
      </div>
    </motion.div>
  );
};

/* ---------------- F03 — EVENT SEQUENCE ANALYSIS ---------------- */
export const F03SequencePage: React.FC = () => {
  const { analysisEnvelope, runSpecificFeatures } = useSceneMind();
  const f03 = analysisEnvelope?.orchestrator_result?.feature_outputs?.['03'];

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F03"
        title="Event Sequence Analysis"
        subtitle="Chronological event ordering, sequence consistency, pairwise ordering matrix, and missing-event gap hypotheses."
        icon={ListOrdered}
        onRun={() => void runSpecificFeatures(['01', '03'], 'Analyze chronological event sequence.')}
        warning="EXPERIMENTAL: Phase 6.6 Round 2 TempCompass temporal reversal evaluation produced a negative finding (Acc = 0.4878, reversal delta = -0.0122) because frozen 8-bin CLIP + 4-frame R3D-18 features are nearly direction-invariant. Active model remains V7 preserved triple scorer."
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="smx-panel p-4 space-y-3">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200">
            Sequence Consistency &amp; Directional Uncertainty
          </h3>
          {f03 ? (
            <pre className="rounded-xl bg-[#060E1A] border border-cyan-500/15 p-3 font-mono-tech text-[11px] text-cyan-100 overflow-auto max-h-[360px]">
              {JSON.stringify(f03, null, 2)}
            </pre>
          ) : (
            <div className="py-12 text-center text-xs text-slate-500">
              Run F03 to inspect chronological ordering and missing-event gap hypotheses.
            </div>
          )}
        </div>

        <div className="smx-panel p-4 space-y-3">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-amber-300">
            Research Provenance &amp; Known Directional Limitation
          </h3>
          <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4">
            <li>Active checkpoint: <span className="font-mono-tech text-cyan-300">feature_03_event_sequence_analysis_v7.pt</span> (V7 Macro-F1 = 0.6162 on ActivityNet event-start triples).</li>
            <li>Phase 3 <span className="font-mono-tech">OrderSensitiveTemporalTransformer</span> is implemented but untrained (<span className="font-mono-tech">TRAINING_BLOCKED_NO_VALID_DATA</span>).</li>
            <li>Phase 6.6 Round 2 candidate (<span className="font-mono-tech">feature_03_tempcompass_order_adapter_v1.pt</span>) was rejected (<span className="font-mono-tech">CANDIDATE_NOT_PROMOTED</span>).</li>
            <li>Requires dense optical-flow or directional video transformers (e.g., VideoMAE) in future research iterations.</li>
          </ul>
        </div>
      </div>
    </motion.div>
  );
};

/* ---------------- F04/F05 — OBJECT TRACKING & TEMPORAL MEMORY ---------------- */
export const F04F05TrackingPage: React.FC = () => {
  const {
    analysisEnvelope,
    objectTracks,
    personMetrics,
    selectedTrackId,
    setSelectedTrackId,
    runSpecificFeatures,
    requestSeek,
  } = useSceneMind();
  const f05 = analysisEnvelope?.orchestrator_result?.feature_outputs?.['05'];
  const idHyps: Array<Record<string, any>> = f05?.identity_hypotheses || [];
  const selected = objectTracks.find((t) => String(t.track_id) === String(selectedTrackId)) || objectTracks[0];

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F04/F05"
        title="Object Tracking, Temporal Memory & Relationship Graph"
        subtitle="SSDLite320 COCO detection + ByteTrack-style motion/IoU tracking + OSNet-AIN CPU ReID + V8 F04/F05 heads."
        icon={ScanEye}
        onRun={() => void runSpecificFeatures(['01', '04', '05'], 'Track objects and build temporal memory.')}
        warning="Single-camera short-term tracking & occlusion association only. Cross-camera identity recognition is NOT supported or claimed."
      />

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
        {[
          { label: 'A. Person Detections', val: personMetrics.personDetectionsTotal, sub: 'Valid frame boxes' },
          { label: 'B. Active Person Tracks', val: personMetrics.activePersonTracksNow, sub: 'At current timestamp' },
          { label: 'C. Unique Person Track IDs', val: personMetrics.uniquePersonTrackIds, sub: 'Confirmed single-cam IDs' },
          { label: 'D. Max Simultaneous Persons', val: personMetrics.maxSimultaneousPersonTracks, sub: 'Peak concurrent people' },
          { label: 'E. Track Fragmentation', val: personMetrics.trackFragmentationCount, sub: 'Association review queue' },
        ].map((m) => (
          <div key={m.label} className="smx-panel p-3">
            <div className="text-[10px] text-slate-400">{m.label}</div>
            <div className="font-mono-tech text-lg font-bold text-[#00C8FF] mt-0.5">{m.val}</div>
            <div className="text-[9px] text-slate-500">{m.sub}</div>
          </div>
        ))}
      </div>

      {personMetrics.quarantinedDetectionsCount > 0 && (
        <div className="smx-panel p-3.5 space-y-1.5 border border-amber-500/25">
          <div className="text-xs font-bold text-amber-300">
            Detection Quality Control — {personMetrics.quarantinedDetectionsCount} Quarantined Candidate(s) (LOW_CONFIDENCE_DETECTION)
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-1.5 max-h-[120px] overflow-y-auto">
            {personMetrics.quarantinedDetections.map((q, idx) => (
              <div
                key={idx}
                className="rounded-lg bg-[#081322] border border-amber-500/20 px-2.5 py-1.5 font-mono-tech text-[10px] text-slate-300"
              >
                f={q.frame_id} ({Number(q.timestamp_seconds || 0).toFixed(2)}s) ·{' '}
                <span className="text-amber-200 font-bold">{q.class_name}</span> ({Number(q.confidence || 0).toFixed(3)}) —{' '}
                {q.reason}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 smx-panel p-4 space-y-2.5">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-purple-300">
            Persistent Object Tracks ({objectTracks.length})
          </h3>
          {objectTracks.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              Run F04/F05 to populate persistent object tracks.
            </div>
          ) : (
            <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
              {objectTracks.map((tr) => {
                const active = String(tr.track_id) === String(selected?.track_id);
                return (
                  <button
                    key={String(tr.track_id)}
                    onClick={() => {
                      setSelectedTrackId(tr.track_id);
                      requestSeek(tr.start_sec ?? tr.first_timestamp ?? 0);
                    }}
                    className={`w-full text-left rounded-xl p-3 border transition ${
                      active
                        ? 'bg-[#A855F7]/20 border-[#A855F7]/60'
                        : 'bg-[#081322] border-cyan-500/15 hover:border-purple-400/40'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-bold text-white">
                      <span>
                        {tr.class_name || 'Object'} #{tr.track_id}
                      </span>
                      <span className="font-mono-tech text-[10px] text-purple-300">
                        {typeof tr.mean_confidence === 'number'
                          ? `${(tr.mean_confidence * 100).toFixed(1)}%`
                          : 'N/A'}
                      </span>
                    </div>
                    <div className="mt-1 font-mono-tech text-[10px] text-slate-400">
                      {formatSpan(tr.start_sec, tr.end_sec)} ·{' '}
                      {tr.observations?.length ? `${tr.observations.length} frames` : 'Frames N/A'} ·
                      occlusion recoveries: {tr.occlusion_gaps ?? 0}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="lg:col-span-7 space-y-4">
          <div className="smx-panel p-4">
            <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-2">
              Identity Association Hypotheses ({idHyps.length})
            </h3>
            {idHyps.length === 0 ? (
              <div className="text-xs text-slate-500 py-4">
                No long-gap identity hypotheses generated for this video (simultaneous tracks are never merged).
              </div>
            ) : (
              <div className="space-y-1.5 max-h-[160px] overflow-y-auto">
                {idHyps.map((h, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg bg-[#081322] border border-cyan-500/15 p-2 text-xs font-mono-tech text-slate-300"
                  >
                    {JSON.stringify(h)}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="smx-panel p-4">
            <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-2">
              F04 Temporal Relationship Graph View
            </h3>
            <InteractiveGraphView interactive={false} heightClass="h-[240px]" />
          </div>
        </div>
      </div>
    </motion.div>
  );
};

/* ---------------- F06 — EVENT-TO-OBJECT RELATIONSHIP ---------------- */
export const F06EventObjectPage: React.FC = () => {
  const { analysisEnvelope, runSpecificFeatures } = useSceneMind();
  const f06 = analysisEnvelope?.orchestrator_result?.feature_outputs?.['06'];
  const links: Array<Record<string, any>> = f06?.grounding_links || f06?.links || [];

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F06"
        title="Event-to-Object Relationships"
        subtitle="4-level conservative grounding: PRESENT_DURING_EVENT, SPATIALLY_ASSOCIATED, INTERACTION_CANDIDATE."
        icon={Link2}
        onRun={() => void runSpecificFeatures(['01', '05', '06'], 'Ground objects to events.')}
        warning="Safeguard enforced: SceneMindX NEVER automatically labels an event-object link as VERIFIED_SEMANTIC_INTERACTION without human review (HUMAN_ANNOTATION_PENDING)."
      />

      <div className="smx-panel p-4">
        {links.length === 0 ? (
          <div className="py-12 text-center text-xs text-slate-500">
            Run F06 to compute conservative event-to-object grounding links.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {links.map((lk, idx) => (
              <div
                key={idx}
                className="rounded-xl bg-[#081322] border border-cyan-500/20 p-3 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-white">
                    Event {lk.event_id ?? idx + 1} ↔ Object #{lk.track_id ?? lk.object_id ?? '?'}
                  </span>
                  <span className="rounded bg-amber-500/15 border border-amber-500/35 px-2 py-0.5 font-mono-tech text-[10px] text-amber-200">
                    {lk.grounding_level || 'INTERACTION_CANDIDATE'}
                  </span>
                </div>
                <div className="font-mono-tech text-[10px] text-slate-400">
                  Score: {typeof lk.score === 'number' ? lk.score.toFixed(3) : 'N/A'} · Human Verified: NO
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </motion.div>
  );
};

/* ---------------- F07 — EVENT CHAIN & SEMANTIC CAUSAL VIDEOQA ---------------- */
export const F07ChainQaPage: React.FC = () => {
  const { analysisEnvelope, runSpecificFeatures, activeVideo, isProcessing } = useSceneMind();
  const [question, setQuestion] = useState('');
  const f07 = analysisEnvelope?.orchestrator_result?.feature_outputs?.['07'];
  const chat = analysisEnvelope?.orchestrator_result?.chatbot_response;

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F07"
        title="Event Chain Analysis & Semantic Causal VideoQA"
        subtitle="V10 Event Chain successor ranker (ActivityNet Macro-F1 0.7147) + V10 NExT-QA VideoQA (Acc 0.5053)."
        icon={GitBranch}
        onRun={() => void runSpecificFeatures(['01', '07'], 'Analyze multi-step event chains.')}
        warning="Scientific disclosure: Current architecture does NOT perform validated counterfactual simulation or true causal intervention. V10 NExT-QA VideoQA showed temporal reversal invariance (reversed Acc = 0.5046)."
      />

      <div className="smx-panel p-4 space-y-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!question.trim()) return;
            void runSpecificFeatures(['01', '07', '12'], question.trim());
          }}
          className="flex gap-2"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a temporal or event-chain question about the active video..."
            className="flex-1 rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none"
          />
          <button
            type="submit"
            disabled={!activeVideo || !question.trim() || isProcessing}
            className="rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-4 py-2 text-xs font-bold text-slate-950 disabled:opacity-40"
          >
            Ask F07 VideoQA
          </button>
        </form>

        {chat?.reply && (
          <div className="rounded-xl bg-[#081322] border border-cyan-500/25 p-3 text-xs text-slate-200 whitespace-pre-wrap">
            {chat.reply}
          </div>
        )}

        {f07 ? (
          <pre className="rounded-xl bg-[#060E1A] border border-cyan-500/15 p-3 font-mono-tech text-[11px] text-cyan-100 overflow-auto max-h-[340px]">
            {JSON.stringify(f07, null, 2)}
          </pre>
        ) : (
          <div className="py-10 text-center text-xs text-slate-500">
            Run F07 to inspect ranked event chains and multi-step transitions.
          </div>
        )}
      </div>
    </motion.div>
  );
};

/* ---------------- F08 — EVENT REPLAY ---------------- */
export const F08ReplayPage: React.FC = () => {
  const { analysisEnvelope, runSpecificFeatures, requestSeek, activeVideo, isProcessing } =
    useSceneMind();
  const [query, setQuery] = useState('');
  const f08 = analysisEnvelope?.orchestrator_result?.feature_outputs?.['08'];
  const moments: Array<Record<string, any>> = f08?.moments || f08?.results || [];

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F08"
        title="Event Replay (Natural-Language Moment Search)"
        subtitle="V8 fusion text-to-moment retrieval + Phase 5 16-bin multi-modal scorer with Temporal NMS."
        icon={PlaySquare}
      />

      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (!query.trim()) return;
          void runSpecificFeatures(['08'], query.trim());
        }}
        className="smx-panel p-3 flex gap-2"
      >
        <div className="relative flex-1">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Describe the exact video moment to retrieve and replay..."
            className="w-full rounded-lg bg-[#07111F] border border-cyan-500/25 pl-9 pr-3 py-2 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none"
          />
        </div>
        <button
          type="submit"
          disabled={!activeVideo || !query.trim() || isProcessing}
          className="rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-4 py-2 text-xs font-bold text-slate-950 disabled:opacity-40"
        >
          Retrieve Moments
        </button>
      </form>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7">
          <VideoAnalysisPlayer compact />
        </div>
        <div className="lg:col-span-5 smx-panel p-4 space-y-2.5">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200">
            Ranked Replay Intervals ({moments.length})
          </h3>
          {moments.length === 0 ? (
            <div className="py-12 text-center text-xs text-slate-500">
              Enter a natural-language query above to retrieve ranked moments.
            </div>
          ) : (
            moments.map((m, idx) => (
              <button
                key={idx}
                onClick={() => requestSeek(m.start_sec ?? 0)}
                className="w-full text-left rounded-xl bg-[#081322] border border-cyan-500/20 hover:border-[#00C8FF] p-3 transition"
              >
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 font-mono-tech text-xs font-bold text-[#00C8FF]">
                    <Play className="h-3.5 w-3.5" />
                    {(m.start_sec ?? 0).toFixed(2)}s – {(m.end_sec ?? 0).toFixed(2)}s
                  </span>
                  <span className="rounded bg-cyan-500/15 px-2 py-0.5 font-mono-tech text-[10px] text-cyan-200">
                    score: {typeof m.score === 'number' ? m.score.toFixed(3) : 'N/A'}
                  </span>
                </div>
                {m.caption && <div className="mt-1 text-xs text-slate-300">{m.caption}</div>}
              </button>
            ))
          )}
        </div>
      </div>
    </motion.div>
  );
};

/* ---------------- F09 — INTERACTIVE EVENT GRAPH ---------------- */
export const F09InteractiveGraphPage: React.FC = () => {
  const { runFullAnalysis } = useSceneMind();
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <FeatureHeader
        code="F09"
        title="Interactive Event-Object Graph"
        subtitle="React Flow workspace with node selection, edge creation, Undo/Redo, temporal cycle checking, and version history."
        icon={Network}
        onRun={() => void runFullAnalysis(24)}
        runLabel="Rebuild Unified Graph"
      />
      <div className="smx-panel p-4">
        <InteractiveGraphView interactive heightClass="h-[540px]" />
      </div>
    </motion.div>
  );
};
