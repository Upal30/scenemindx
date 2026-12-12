import React, { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  Loader2,
  Play,
  Scale,
  SearchCheck,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useSceneMind } from '../context/SceneMindContext';

/* ---------------- F10 — HDEAP HYPOTHESIS INVESTIGATION ---------------- */
export const F10HdeapPage: React.FC = () => {
  const {
    activeVideo,
    hdeapEnvelope,
    analysisEnvelope,
    runHypothesisInvestigation,
    isProcessing,
    requestSeek,
    setActiveNav,
  } = useSceneMind();

  const [hypothesis, setHypothesis] = useState('');
  const [question, setQuestion] = useState('');

  const hdeap =
    hdeapEnvelope?.orchestrator_result?.feature_outputs?.['10'] ||
    analysisEnvelope?.orchestrator_result?.feature_outputs?.['10'];

  const verdict = String(hdeap?.final_verdict || hdeap?.verdict || 'INSUFFICIENT_EVIDENCE');
  const supporting: Array<Record<string, any>> = hdeap?.supporting_evidence || [];
  const counter: Array<Record<string, any>> =
    hdeap?.potential_counter_evidence || hdeap?.counter_evidence || [];
  const steps: Array<Record<string, any>> = hdeap?.investigation_history || hdeap?.steps || [];

  const verdictBadge = (v: string) => {
    if (v === 'SUPPORTED_CANDIDATE_EVIDENCE')
      return 'bg-emerald-500/20 border-emerald-500/50 text-emerald-200';
    if (v === 'CONTESTED') return 'bg-amber-500/20 border-amber-500/50 text-amber-200';
    return 'bg-slate-700/50 border-slate-500/50 text-slate-200';
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/15 border border-amber-400/40 shadow-[0_0_16px_rgba(245,158,11,0.2)]">
            <SearchCheck className="h-5 w-5 text-[#F59E0B]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded bg-amber-500/20 border border-amber-400/40 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-amber-200">
                F10 · HDEAP v2/v3
              </span>
              <h1 className="font-display text-lg font-bold text-white">
                Hypothesis-Driven Evidence Acquisition &amp; Analysis
              </h1>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              V10 NExT-GQA evidence ranker + Phase 2 duration-penalized Temporal NMS + conservative stopping policy.
            </p>
          </div>
        </div>
      </div>

      {/* Safeguard notice */}
      <div className="flex items-start gap-2 rounded-xl bg-cyan-500/10 border border-cyan-500/30 px-3.5 py-2 text-xs text-cyan-200">
        <Scale className="h-4 w-4 text-[#00C8FF] shrink-0 mt-0.5" />
        <span>
          Supported verdicts:{' '}
          <strong className="font-mono-tech">SUPPORTED_CANDIDATE_EVIDENCE</strong>,{' '}
          <strong className="font-mono-tech">CONTESTED</strong>,{' '}
          <strong className="font-mono-tech">INSUFFICIENT_EVIDENCE</strong>. HDEAP NEVER
          automatically emits <strong className="font-mono-tech">VERIFIED_CONTRADICTION</strong>{' '}
          without human verification.
        </span>
      </div>

      {/* Hypothesis Input Form */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (!hypothesis.trim()) return;
          void runHypothesisInvestigation(hypothesis.trim(), question.trim() || undefined);
        }}
        className="smx-panel p-4 space-y-3"
      >
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
          <div className="md:col-span-7">
            <label className="block text-[10px] font-semibold uppercase tracking-wider text-cyan-300 mb-1">
              Hypothesis Statement
            </label>
            <input
              type="text"
              value={hypothesis}
              onChange={(e) => setHypothesis(e.target.value)}
              placeholder="e.g., A person places an unattended bag on the bench and leaves the hallway."
              className="w-full rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none"
            />
          </div>
          <div className="md:col-span-5">
            <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
              Optional Follow-up Question
            </label>
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Optional clarifying question..."
              className="w-full rounded-lg bg-[#07111F] border border-cyan-500/20 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none"
            />
          </div>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-slate-400">
            Active video:{' '}
            <strong className="text-cyan-200">{activeVideo ? activeVideo.filename : 'None'}</strong>
          </span>
          <button
            type="submit"
            disabled={!activeVideo || !hypothesis.trim() || isProcessing}
            className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-[#F59E0B] to-[#00C8FF] px-4 py-2 text-xs font-bold text-slate-950 shadow-[0_0_16px_rgba(245,158,11,0.25)] hover:brightness-110 disabled:opacity-40"
          >
            {isProcessing ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            Run HDEAP Investigation
          </button>
        </div>
      </form>

      {/* Investigation Result */}
      {hdeap ? (
        <div className="space-y-4">
          {/* Verdict + Stopping + Uncertainty Banner */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="smx-panel p-3.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Final Investigation Verdict
              </div>
              <div className="mt-1.5">
                <span
                  className={`inline-block rounded-lg border px-2.5 py-1 font-mono-tech text-xs font-bold ${verdictBadge(
                    verdict
                  )}`}
                >
                  {verdict}
                </span>
              </div>
            </div>
            <div className="smx-panel p-3.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Stopping Reason &amp; Policy
              </div>
              <div className="mt-1.5 font-mono-tech text-xs font-semibold text-cyan-200">
                {hdeap.stopping_reason || 'rule_based_acquisition_policy_v1'}
              </div>
            </div>
            <div className="smx-panel p-3.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">
                Uncertainty Band &amp; Calibration
              </div>
              <div className="mt-1.5 font-mono-tech text-xs font-semibold text-amber-200">
                {hdeap.uncertainty_band || 'MODERATE_REQUIRES_VERIFICATION'}
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">
                NExT-GQA localization proxy Platt ECE: 0.0297 (IoU≥0.30)
              </div>
            </div>
          </div>

          {/* Supporting vs Potential Counter-Evidence */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="smx-panel p-4 space-y-2.5">
              <div className="flex items-center gap-2 text-emerald-300">
                <CheckCircle2 className="h-4 w-4" />
                <h3 className="font-display text-xs font-bold uppercase tracking-wider">
                  Supporting Evidence Candidates ({supporting.length})
                </h3>
              </div>
              {supporting.length === 0 ? (
                <div className="text-xs text-slate-500 py-4">No supporting candidates above threshold.</div>
              ) : (
                supporting.map((ev, i) => (
                  <button
                    key={i}
                    onClick={() => {
                      if (typeof ev.start_sec === 'number') {
                        requestSeek(ev.start_sec);
                        setActiveNav('dashboard');
                      }
                    }}
                    className="w-full text-left rounded-xl bg-[#081322] border border-emerald-500/25 hover:border-emerald-400 p-3 transition"
                  >
                    <div className="flex items-center justify-between font-mono-tech text-xs text-emerald-300">
                      <span className="inline-flex items-center gap-1">
                        <Play className="h-3 w-3" />
                        {(ev.start_sec ?? 0).toFixed(2)}s – {(ev.end_sec ?? 0).toFixed(2)}s
                      </span>
                      <span>score: {typeof ev.score === 'number' ? ev.score.toFixed(3) : 'N/A'}</span>
                    </div>
                    <div className="mt-1 text-xs text-slate-200">
                      {ev.rationale || ev.caption || 'Supporting evidence window'}
                    </div>
                  </button>
                ))
              )}
            </div>

            <div className="smx-panel p-4 space-y-2.5">
              <div className="flex items-center gap-2 text-amber-300">
                <HelpCircle className="h-4 w-4" />
                <h3 className="font-display text-xs font-bold uppercase tracking-wider">
                  Potential Counter-Evidence ({counter.length})
                </h3>
              </div>
              {counter.length === 0 ? (
                <div className="text-xs text-slate-500 py-4">
                  No potential counter-evidence flagged (never auto-emits VERIFIED_CONTRADICTION).
                </div>
              ) : (
                counter.map((ev, i) => (
                  <div
                    key={i}
                    className="rounded-xl bg-[#081322] border border-amber-500/30 p-3 text-xs text-amber-100"
                  >
                    <div className="font-mono-tech text-[11px]">
                      {(ev.start_sec ?? 0).toFixed(2)}s – {(ev.end_sec ?? 0).toFixed(2)}s
                    </div>
                    <div className="mt-1">{ev.rationale || 'Potential counter-evidence candidate'}</div>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Sequential Acquisition History */}
          <div className="smx-panel p-4">
            <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-2">
              Sequential Investigation History &amp; Parsed Hypothesis ({steps.length} steps)
            </h3>
            <pre className="rounded-xl bg-[#060E1A] border border-cyan-500/15 p-3 font-mono-tech text-[11px] text-slate-200 overflow-auto max-h-[260px]">
              {JSON.stringify(
                {
                  parsed_hypothesis: hdeap.parsed_hypothesis || hdeap.structured_hypothesis,
                  investigation_history: steps,
                },
                null,
                2
              )}
            </pre>
          </div>
        </div>
      ) : (
        <div className="smx-panel p-10 text-center text-xs text-slate-500">
          Enter a hypothesis above and click <strong className="text-amber-300">Run HDEAP Investigation</strong> to execute the sequential evidence acquisition workflow.
        </div>
      )}
    </motion.div>
  );
};

/* ---------------- F11 — PARTIAL AI MANIPULATION FORENSICS (MARS) ---------------- */
export const F11MarsPage: React.FC = () => {
  const { activeVideo, marsEnvelope, runManipulationScan, isProcessing } = useSceneMind();
  const mars = marsEnvelope?.orchestrator_result?.feature_outputs?.['11'];

  const frameData = useMemo(() => {
    const arr: number[] = mars?.frame_contrib || [];
    return arr.map((v, idx) => ({ frame: idx, contrib: Number(v.toFixed(4)) }));
  }, [mars]);

  // 24x24 spatial patch heatmap (mean across frames or selected peak frame)
  const patchGrid24 = useMemo(() => {
    const raw = mars?.patch_contrib;
    if (!Array.isArray(raw) || raw.length === 0) return null;
    if (Array.isArray(raw[0]) && typeof raw[0][0] === 'number') {
      return raw as number[][];
    }
    if (Array.isArray(raw[0]) && Array.isArray(raw[0][0])) {
      // Shape [T, 24, 24] -> max-pool over time for hotspot visibility
      const frames = raw as number[][][];
      const h = frames[0].length;
      const w = frames[0][0].length;
      return Array.from({ length: h }, (_, r) =>
        Array.from({ length: w }, (_, c) => {
          let mx = -Infinity;
          for (let t = 0; t < frames.length; t++) {
            mx = Math.max(mx, frames[t]?.[r]?.[c] ?? 0);
          }
          return Number.isFinite(mx) ? mx : 0;
        })
      );
    }
    return null;
  }, [mars]);

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-red-500/15 border border-red-400/40 shadow-[0_0_16px_rgba(239,68,68,0.22)]">
            <ShieldAlert className="h-5 w-5 text-[#EF4444]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded bg-red-500/20 border border-red-400/40 px-1.5 py-0.5 font-mono-tech text-[10px] font-bold text-red-200">
                F11 · MARS FP16 ONNX
              </span>
              <h1 className="font-display text-lg font-bold text-white">
                Partial AI Manipulation Forensics
              </h1>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Isolated GPU stage (forensics_mars). Localizes suspicious temporal intervals &amp; 24×24 spatial patches.
            </p>
          </div>
        </div>

        <button
          disabled={!activeVideo || isProcessing}
          onClick={() => void runManipulationScan()}
          className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-[#EF4444] to-[#A855F7] px-4 py-2 text-xs font-bold text-white shadow-[0_0_16px_rgba(239,68,68,0.3)] hover:brightness-110 disabled:opacity-40"
        >
          {isProcessing ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldAlert className="h-4 w-4" />}
          Run MARS Forensic Scan
        </button>
      </div>

      {/* Mandatory Scientific & Forensic Disclaimer */}
      <div className="flex items-start gap-2 rounded-xl bg-red-500/10 border border-red-500/35 px-3.5 py-2.5 text-xs text-red-200">
        <AlertTriangle className="h-4 w-4 text-[#EF4444] shrink-0 mt-0.5" />
        <span>
          <strong>Attribution Disclaimer (INFERENCE_ONLY · UNCALIBRATED):</strong> MARS FP16 ONNX is
          an installed pretrained model (Vector Institute, trained on FaceForensics++ &amp; GTA-V;
          not fine-tuned in SceneMindX). <span className="font-mono-tech">frame_contrib</span> and{' '}
          <span className="font-mono-tech">patch_contrib</span> are uncalibrated forensic
          attribution signals — <strong>NOT</strong> calibrated probabilities, false-positive rates,
          or legal proof of manipulation.
        </span>
      </div>

      {mars ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Video-level indicator & Frame Contribution Chart */}
          <div className="lg:col-span-7 space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div className="smx-panel p-3.5">
                <div className="text-[10px] uppercase text-slate-400">Video Attribution Score</div>
                <div className="mt-1 font-mono-tech text-xl font-bold text-[#EF4444]">
                  {typeof (mars.fake_prob ?? mars.video_score) === 'number'
                    ? Number(mars.fake_prob ?? mars.video_score).toFixed(4)
                    : 'N/A'}
                </div>
                <div className="text-[10px] text-slate-500">Uncalibrated ONNX output</div>
              </div>
              <div className="smx-panel p-3.5">
                <div className="text-[10px] uppercase text-slate-400">Suspicious Intervals</div>
                <div className="mt-1 font-mono-tech text-xl font-bold text-amber-300">
                  {mars.suspicious_intervals?.length ?? 0}
                </div>
                <div className="text-[10px] text-slate-500">Robust z-score peaks</div>
              </div>
              <div className="smx-panel p-3.5">
                <div className="text-[10px] uppercase text-slate-400">Calibration Status</div>
                <div className="mt-1 font-mono-tech text-xs font-bold text-amber-200">
                  UNCALIBRATED
                </div>
                <div className="text-[10px] text-slate-500">Needs external benchmark</div>
              </div>
            </div>

            <div className="smx-panel p-4">
              <h3 className="font-display text-xs font-bold uppercase tracking-wider text-red-200 mb-3">
                Temporal Frame Attribution (frame_contrib)
              </h3>
              {frameData.length > 0 ? (
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={frameData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />
                      <XAxis dataKey="frame" stroke="#94a3b8" fontSize={10} />
                      <YAxis stroke="#94a3b8" fontSize={10} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1726',
                          border: '1px solid rgba(239,68,68,0.4)',
                          borderRadius: 8,
                          fontSize: 11,
                        }}
                      />
                      <Area
                        type="monotone"
                        dataKey="contrib"
                        stroke="#EF4444"
                        fill="#EF4444"
                        fillOpacity={0.22}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="py-10 text-center text-xs text-slate-500">
                  No frame attribution array returned.
                </div>
              )}
            </div>
          </div>

          {/* Right: 24x24 Spatial Patch Heatmap */}
          <div className="lg:col-span-5 smx-panel p-4 flex flex-col">
            <h3 className="font-display text-xs font-bold uppercase tracking-wider text-red-200 mb-2">
              24×24 Spatial Patch Attribution Heatmap
            </h3>
            <p className="text-[11px] text-slate-400 mb-3">
              Max-pooled spatial patch intensity from MARS <span className="font-mono-tech">patch_contrib</span>.
            </p>
            {patchGrid24 ? (
              <div
                className="grid gap-[1px] bg-[#040B14] p-2 rounded-xl border border-red-500/25 aspect-square w-full max-w-[340px] mx-auto"
                style={{ gridTemplateColumns: `repeat(${patchGrid24[0].length}, minmax(0, 1fr))` }}
              >
                {patchGrid24.flat().map((val, idx) => {
                  const norm = Math.max(0, Math.min(1, Math.abs(val)));
                  return (
                    <div
                      key={idx}
                      title={`Patch #${idx}: ${val.toFixed(4)}`}
                      style={{
                        backgroundColor: `rgba(239, 68, 68, ${0.08 + norm * 0.88})`,
                      }}
                      className="rounded-[1px]"
                    />
                  );
                })}
              </div>
            ) : (
              <div className="flex-1 flex items-center justify-center rounded-xl bg-[#060E1A] border border-red-500/15 p-6 text-center text-xs text-slate-500">
                24×24 spatial patch map will render here when MARS returns <span className="font-mono-tech">patch_contrib</span>.
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="smx-panel p-10 text-center text-xs text-slate-500">
          Click <strong className="text-red-300">Run MARS Forensic Scan</strong> to analyze the active video in the isolated <span className="font-mono-tech">forensics_mars</span> GPU stage.
        </div>
      )}
    </motion.div>
  );
};
