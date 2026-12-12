import React, { useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  Cpu,
  FileBarChart2,
  RefreshCw,
  Settings,
  ShieldCheck,
  Terminal,
  Trash2,
  UserCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useSceneMind } from '../context/SceneMindContext';
import { getClientConfig, setClientConfig } from '../services/api';
import type { VerificationStatus } from '../types/scenemindx';

/* ---------------- EVIDENCE REVIEW (HITL + SESSION) ---------------- */
export const EvidenceReviewPage: React.FC = () => {
  const { fusedEvidence, researchQueue } = useSceneMind();
  const [tab, setTab] = useState<'research_queue' | 'session_evidence'>('research_queue');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');

  const sessionItems = fusedEvidence;

  const queueItems = (researchQueue?.items || []).filter(
    (it) => statusFilter === 'ALL' || it.verification_status === statusFilter
  );

  const badgeStyle = (st: VerificationStatus | string) => {
    if (st === 'HUMAN_VERIFIED') return 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
    if (st === 'REJECTED') return 'bg-red-500/20 text-red-300 border-red-500/40';
    if (st === 'NEEDS_ADJUDICATION') return 'bg-purple-500/20 text-purple-300 border-purple-500/40';
    return 'bg-amber-500/20 text-amber-200 border-amber-500/40';
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/15 border border-amber-400/40">
            <UserCheck className="h-5 w-5 text-[#F59E0B]" />
          </div>
          <div>
            <h1 className="font-display text-lg font-bold text-white">
              Evidence Review &amp; HITL Annotation Queue
            </h1>
            <p className="text-xs text-slate-400">
              Strict separation between end-user session evidence and the Phase 6.6 Round 2 research annotation queue.
            </p>
          </div>
        </div>

        <div className="flex gap-1.5">
          <button
            onClick={() => setTab('research_queue')}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold border transition ${
              tab === 'research_queue'
                ? 'bg-[#00C8FF]/20 border-[#00C8FF]/50 text-cyan-200'
                : 'bg-[#102033] border-cyan-500/15 text-slate-400'
            }`}
          >
            Research HITL Queue ({researchQueue?.total_items ?? 101})
          </button>
          <button
            onClick={() => setTab('session_evidence')}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold border transition ${
              tab === 'session_evidence'
                ? 'bg-[#00C8FF]/20 border-[#00C8FF]/50 text-cyan-200'
                : 'bg-[#102033] border-cyan-500/15 text-slate-400'
            }`}
          >
            Session Video Evidence ({sessionItems.length})
          </button>
        </div>
      </div>

      {tab === 'research_queue' ? (
        <div className="space-y-4">
          {/* Status Counters */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {(
              [
                'PREANNOTATED_UNVERIFIED',
                'HUMAN_VERIFIED',
                'REJECTED',
                'NEEDS_ADJUDICATION',
              ] as VerificationStatus[]
            ).map((st) => (
              <button
                key={st}
                onClick={() => setStatusFilter(statusFilter === st ? 'ALL' : st)}
                className={`smx-panel p-3 text-left transition ${
                  statusFilter === st ? 'smx-panel-active' : ''
                }`}
              >
                <div className="font-mono-tech text-[10px] text-slate-400 truncate">{st}</div>
                <div className="mt-1 font-mono-tech text-xl font-bold text-white">
                  {researchQueue?.status_counts?.[st] ?? (st === 'PREANNOTATED_UNVERIFIED' ? 101 : 0)}
                </div>
              </button>
            ))}
          </div>

          {/* Read-Only CLI Notice */}
          <div className="flex items-start gap-2.5 rounded-xl bg-amber-500/10 border border-amber-500/35 px-4 py-2.5 text-xs text-amber-200">
            <Terminal className="h-4 w-4 text-[#F59E0B] shrink-0 mt-0.5" />
            <div>
              <strong>Read-Only Research Queue (0 Fabricated Approvals):</strong> All{' '}
              {researchQueue?.total_items ?? 101} TempCompass items are currently{' '}
              <span className="font-mono-tech">PREANNOTATED_UNVERIFIED</span>. Write mutations are
              intentionally not exposed over unauthenticated web calls; conduct verified human
              review via{' '}
              <span className="font-mono-tech text-cyan-200">
                phase6_6/round2_completion/annotation/review_cli.py
              </span>
              .
            </div>
          </div>

          {/* Items Table */}
          <div className="smx-panel overflow-hidden">
            <div className="overflow-x-auto max-h-[440px] overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[#081322] border-b border-cyan-500/20 text-[10px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="px-3 py-2.5">Record ID</th>
                    <th className="px-3 py-2.5">Source Video</th>
                    <th className="px-3 py-2.5">Category</th>
                    <th className="px-3 py-2.5">Interval / BBox</th>
                    <th className="px-3 py-2.5">Annotator</th>
                    <th className="px-3 py-2.5">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-cyan-500/10">
                  {queueItems.slice(0, 60).map((it) => (
                    <tr key={it.record_id} className="hover:bg-[#102033]/60">
                      <td className="px-3 py-2 font-mono-tech text-[11px] text-cyan-200">
                        {it.record_id}
                      </td>
                      <td className="px-3 py-2 font-mono-tech text-[11px] text-slate-300">
                        {it.source_video_id}
                      </td>
                      <td className="px-3 py-2 text-slate-200">{it.annotation_type}</td>
                      <td className="px-3 py-2 font-mono-tech text-[10px] text-slate-400">
                        {typeof it.start_sec === 'number'
                          ? `${it.start_sec.toFixed(1)}s–${(it.end_sec ?? it.start_sec).toFixed(1)}s`
                          : it.bbox_xyxy
                          ? `bbox[${it.bbox_xyxy.map((n) => Math.round(n)).join(',')}]`
                          : 'N/A'}
                      </td>
                      <td className="px-3 py-2 font-mono-tech text-[10px] text-slate-400">
                        {it.annotator_id}
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`rounded border px-2 py-0.5 font-mono-tech text-[9px] font-semibold ${badgeStyle(
                            it.verification_status
                          )}`}
                        >
                          {it.verification_status}
                        </span>
                      </td>
                    </tr>
                  ))}
                  {queueItems.length === 0 && (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                        No items match the selected filter (or backend offline).
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : (
        <div className="smx-panel p-4 space-y-2.5">
          {sessionItems.length === 0 ? (
            <div className="py-12 text-center text-xs text-slate-500">
              No fused evidence items in the current user video session. Run analysis on a video first.
            </div>
          ) : (
            sessionItems.map((ev, i) => (
              <div
                key={ev.evidence_id || i}
                className="rounded-xl bg-[#081322] border border-cyan-500/20 p-3 text-xs space-y-1"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono-tech text-cyan-300">
                    {ev.source_feature || 'pipeline'} · {ev.polarity || 'CANDIDATE'}
                  </span>
                  <span className="font-mono-tech text-[10px] text-slate-400">
                    {typeof ev.start_sec === 'number'
                      ? `${ev.start_sec.toFixed(2)}s–${(ev.end_sec ?? ev.start_sec).toFixed(2)}s`
                      : ''}
                  </span>
                </div>
                <div className="text-slate-200">{ev.description || 'Evidence candidate item'}</div>
              </div>
            ))
          )}
        </div>
      )}
    </motion.div>
  );
};

/* ---------------- ANALYSIS REPORTS PAGE ---------------- */
export const AnalysisReportsPage: React.FC = () => {
  const { researchReports, modelSpecs } = useSceneMind();

  const calChart = [
    { name: 'F10 IoU≥0.30 (Proxy)', RawECE: 0.1309, PlattECE: 0.0297 },
    { name: 'F10 IoU≥0.50 (Proxy)', RawECE: 0.1767, PlattECE: 0.0438 },
    { name: 'F02 TempCompass (Logits)', RawECE: 0.0407, PlattECE: 0.0534 },
  ];

  const blockers: Array<Record<string, any>> = researchReports?.blockers?.blockers || [];

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#00C8FF]/15 border border-cyan-400/40">
          <FileBarChart2 className="h-5 w-5 text-[#00C8FF]" />
        </div>
        <div>
          <h1 className="font-display text-lg font-bold text-white">
            Analysis Reports, Calibration &amp; Model Registry
          </h1>
          <p className="text-xs text-slate-400">
            Live read-only view of Phase 6.5 &amp; Phase 6.6 Round 2 verified audit artifacts.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-6 smx-panel p-4">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-3">
            Held-Out Statistical Calibration (Raw vs. Platt ECE)
          </h3>
          <div className="h-[240px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={calChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} />
                <YAxis stroke="#94a3b8" fontSize={10} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0B1726',
                    border: '1px solid rgba(0,200,255,0.35)',
                    borderRadius: 8,
                    fontSize: 11,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="RawECE" fill="#F59E0B" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PlattECE" fill="#10B981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 smx-panel p-4 space-y-2.5">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-amber-300">
            Active Research Blockers ({blockers.length})
          </h3>
          <div className="space-y-2 max-h-[240px] overflow-y-auto">
            {blockers.length > 0 ? (
              blockers.map((b, i) => (
                <div
                  key={b.id || i}
                  className="rounded-lg bg-[#081322] border border-amber-500/25 p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between font-mono-tech text-[10px] text-amber-300">
                    <span>{b.id || `BLK-${i + 1}`}</span>
                    <span>{b.status || b.category}</span>
                  </div>
                  <div className="mt-1 text-slate-200">{b.description || b.detail || JSON.stringify(b)}</div>
                </div>
              ))
            ) : (
              <div className="text-xs text-slate-400">
                Connect backend to load live <span className="font-mono-tech">FINAL_BLOCKERS.json</span>.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* 12-Feature Model Registry Table */}
      <div className="smx-panel overflow-hidden">
        <div className="px-4 py-2.5 border-b border-cyan-500/15 font-display text-xs font-bold uppercase tracking-wider text-cyan-200">
          Authoritative 12-Feature Model Registry ({modelSpecs.length} Loaded)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#081322] text-[10px] uppercase tracking-wider text-slate-400 border-b border-cyan-500/15">
              <tr>
                <th className="px-3 py-2">ID</th>
                <th className="px-3 py-2">Feature</th>
                <th className="px-3 py-2">Version</th>
                <th className="px-3 py-2">Active Model</th>
                <th className="px-3 py-2">Training Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-cyan-500/10">
              {modelSpecs.map((m) => (
                <tr key={m.feature_id} className="hover:bg-[#102033]/50">
                  <td className="px-3 py-2 font-mono-tech text-cyan-300">F{m.feature_id}</td>
                  <td className="px-3 py-2 font-semibold text-white">{m.feature_name}</td>
                  <td className="px-3 py-2 font-mono-tech text-purple-300">{m.version}</td>
                  <td className="px-3 py-2 font-mono-tech text-[11px] text-slate-300">{m.model_name}</td>
                  <td className="px-3 py-2 font-mono-tech text-[10px] text-amber-200">
                    {m.training_status || 'ACTIVE'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </motion.div>
  );
};

/* ---------------- SYSTEM SETTINGS PAGE ---------------- */
export const SystemSettingsPage: React.FC = () => {
  const { health, backendOnline, refreshSystemState, releaseGpuMemory } = useSceneMind();
  const initial = getClientConfig();
  const [tenantId, setTenantId] = useState(initial.tenantId);
  const [token, setToken] = useState(initial.bearerToken || '');
  const [savedMsg, setSavedMsg] = useState('');

  const save = (e: React.FormEvent) => {
    e.preventDefault();
    setClientConfig({ tenantId: tenantId.trim() || 'default_tenant', bearerToken: token });
    setSavedMsg('Client session headers updated.');
    void refreshSystemState();
    window.setTimeout(() => setSavedMsg(''), 3000);
  };

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="max-w-4xl space-y-4">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#00C8FF]/15 border border-cyan-400/40">
          <Settings className="h-5 w-5 text-[#00C8FF]" />
        </div>
        <div>
          <h1 className="font-display text-lg font-bold text-white">System Settings &amp; GPU Orchestration</h1>
          <p className="text-xs text-slate-400">
            Configure tenant isolation, AuthHookInterface Bearer token, and 8 GB VRAM stage management.
          </p>
        </div>
      </div>

      <form onSubmit={save} className="smx-panel p-4 space-y-3">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div>
            <label className="block text-[10px] font-semibold uppercase tracking-wider text-cyan-300 mb-1">
              Tenant ID (X-Tenant-ID Header)
            </label>
            <input
              type="text"
              value={tenantId}
              onChange={(e) => setTenantId(e.target.value)}
              className="w-full rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-2 text-xs text-white"
            />
          </div>
          <div>
            <label className="block text-[10px] font-semibold uppercase tracking-wider text-cyan-300 mb-1">
              Optional Bearer Token (SCENEMINDX_API_TOKEN hook)
            </label>
            <input
              type="password"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Leave blank in anonymous local dev mode"
              className="w-full rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-2 text-xs text-white"
            />
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
          <span className="text-xs text-emerald-300">{savedMsg}</span>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => void refreshSystemState()}
              className="flex items-center gap-1.5 rounded-lg bg-[#102033] border border-cyan-500/25 px-3 py-1.5 text-xs text-cyan-200"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh Health
            </button>
            <button
              type="button"
              onClick={() => void releaseGpuMemory()}
              className="flex items-center gap-1.5 rounded-lg bg-red-500/15 border border-red-500/35 px-3 py-1.5 text-xs text-red-200"
            >
              <Trash2 className="h-3.5 w-3.5" /> Release GPU Cache
            </button>
            <button
              type="submit"
              className="rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-4 py-1.5 text-xs font-bold text-slate-950"
            >
              Save Settings
            </button>
          </div>
        </div>
      </form>

      {/* Health & Security Summary */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="smx-panel p-4 space-y-2">
          <div className="flex items-center gap-2 text-cyan-200">
            <Cpu className="h-4 w-4" />
            <h3 className="font-display text-xs font-bold uppercase">Backend &amp; GPU Telemetry</h3>
          </div>
          <div className="font-mono-tech text-[11px] text-slate-300 space-y-1">
            <div>Status: {backendOnline ? 'ONLINE' : 'OFFLINE'}</div>
            <div>Verdict: {health?.readiness_verdict || 'N/A'}</div>
            <div>Production Ready: {String(health?.production_ready ?? false)}</div>
            <div>Timeout: {health?.timeout_seconds ?? 180}s</div>
            <div>Active GPU Stage: {String(health?.gpu_telemetry?.active_stage ?? 'null')}</div>
          </div>
        </div>

        <div className="smx-panel p-4 space-y-2">
          <div className="flex items-center gap-2 text-emerald-300">
            <ShieldCheck className="h-4 w-4" />
            <h3 className="font-display text-xs font-bold uppercase">Active Pre-Web Guards</h3>
          </div>
          <ul className="text-xs text-slate-300 space-y-1 list-disc pl-4">
            <li>Upload cap: 500 MiB (.mp4/.avi/.mov/.mkv/.webm)</li>
            <li>Recursive server-path redaction (<span className="font-mono-tech">sanitize_api_payload</span>)</li>
            <li>Sequential GPU lock (Perception / MARS / Qwen3 never concurrent)</li>
            <li>Research prototype auth hook only (production OAuth2/JWT deferred)</li>
          </ul>
        </div>
      </div>

      {!backendOnline && (
        <div className="flex items-start gap-2 rounded-xl bg-amber-500/10 border border-amber-500/35 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>
            Start the thin FastAPI server on port 8000:{' '}
            <code className="font-mono-tech text-cyan-200">
              .venv\Scripts\python.exe -m uvicorn phase7_webapp.backend.server:app --host 127.0.0.1 --port 8000
            </code>
          </span>
        </div>
      )}
    </motion.div>
  );
};
