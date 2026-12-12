import React, { useCallback, useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Database,
  Loader2,
  Play,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { useSceneMind } from '../context/SceneMindContext';
import { sceneMindApi } from '../services/api';
import { VideoAnalysisPlayer } from '../components/video/VideoAnalysisPlayer';
import { InteractiveGraphView } from '../components/graph/InteractiveGraphView';
import { formatSpan } from '../utils/normalizers';

const PIPELINE_STEPS = [
  { id: 'VIDEO_ANALYSIS', label: 'Video Analysis' },
  { id: 'EVIDENCE_INDEXING', label: 'Evidence Indexing' },
  { id: 'SEMANTIC_RETRIEVAL', label: 'Semantic Retrieval' },
  { id: 'CONTEXT_CONSTRUCTION', label: 'Context Builder' },
  { id: 'F12_GENERATION', label: 'F12 Generation' },
  { id: 'GROUNDING_VALIDATION', label: 'Grounding Check' },
  { id: 'FINAL_ANSWER', label: 'Final Answer' },
];

export const F13EvidenceRagPage: React.FC = () => {
  const {
    activeVideo,
    analysisEnvelope,
    timelineEvents,
    requestSeek,
    selectEvent,
    selectTrack,
    setSelectedGraphNodeId,
    sendChatMessage,
  } = useSceneMind();

  const resolvedVideoId =
    analysisEnvelope?.orchestrator_result?.video_id || activeVideo?.video_id || activeVideo?.video_ref || '';

  const [ragHealth, setRagHealth] = useState<Record<string, any> | null>(null);
  const [ragStats, setRagStats] = useState<Record<string, any> | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Search controls
  const [searchQuery, setSearchQuery] = useState('');
  const [featureFilter, setFeatureFilter] = useState('');
  const [topK, setTopK] = useState(5);
  const [includeForensics, setIncludeForensics] = useState(false);
  const [searchResults, setSearchResults] = useState<Array<any>>([]);
  const [bilingualNote, setBilingualNote] = useState<string | null>(null);

  // Q&A controls
  const [askQuery, setAskQuery] = useState('');
  const [qaMode, setQaMode] = useState<'evidence_rag' | 'standard'>('evidence_rag');
  const [language, setLanguage] = useState<'en' | 'bn'>('en');
  const [useLiveLlm, setUseLiveLlm] = useState(false);
  const [askResponse, setAskResponse] = useState<Record<string, any> | null>(null);
  const [activeStageIdx, setActiveStageIdx] = useState<number>(-1);

  const refreshRag = useCallback(async () => {
    try {
      const [h, st] = await Promise.all([
        sceneMindApi.ragHealth(),
        sceneMindApi.ragStats(resolvedVideoId || undefined),
      ]);
      setRagHealth(h);
      setRagStats(st.stats);
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : 'Unable to reach F13 RAG service.');
    }
  }, [resolvedVideoId]);

  useEffect(() => {
    void refreshRag();
  }, [refreshRag]);

  const handleIndex = async (reindex: boolean) => {
    if (!resolvedVideoId) {
      setErrorMsg('Upload and analyze a video first.');
      return;
    }
    setErrorMsg(null);
    setBusyAction(reindex ? 'Re-indexing evidence chunks...' : 'Indexing video evidence...');
    setActiveStageIdx(1);
    try {
      await sceneMindApi.ragIndexVideo(resolvedVideoId, reindex, analysisEnvelope || undefined);
      await refreshRag();
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : 'Indexing failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleDeleteIndex = async () => {
    if (!resolvedVideoId) return;
    setErrorMsg(null);
    setBusyAction('Deleting video RAG index...');
    try {
      await sceneMindApi.ragDeleteVideo(resolvedVideoId);
      setSearchResults([]);
      setAskResponse(null);
      setActiveStageIdx(-1);
      await refreshRag();
    } catch (e: unknown) {
      setErrorMsg(e instanceof Error ? e.message : 'Delete failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    setErrorMsg(null);
    setBusyAction('Running hybrid MiniLM + SQLite FTS5 search...');
    setActiveStageIdx(2);
    try {
      const res = await sceneMindApi.ragSearch({
        query: searchQuery.trim(),
        video_id: resolvedVideoId || undefined,
        feature_id: featureFilter || undefined,
        top_k: topK,
        min_score: 0.05,
        include_forensics: includeForensics,
      });
      setSearchResults(res.results || []);
      setBilingualNote(res.bilingual_retrieval_note || null);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Evidence search failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!askQuery.trim() || !resolvedVideoId) return;
    setErrorMsg(null);
    if (qaMode === 'standard') {
      await sendChatMessage(askQuery.trim(), useLiveLlm);
      return;
    }
    setBusyAction('Retrieving evidence & generating grounded F12+F13 answer...');
    setActiveStageIdx(4);
    try {
      const res = await sceneMindApi.ragAsk({
        query: askQuery.trim(),
        video_id: resolvedVideoId,
        mode: 'evidence_rag',
        language,
        top_k: topK,
        include_forensics: includeForensics,
        use_live_llm: useLiveLlm,
      });
      setAskResponse(res.data);
      setSearchResults(res.data?.supporting_evidence || []);
      setBilingualNote(res.data?.bilingual_retrieval_note || null);
      setActiveStageIdx(6);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'RAG Q&A failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const jumpToChunk = (chunk: Record<string, any>) => {
    if (typeof chunk.start_timestamp === 'number') {
      requestSeek(chunk.start_timestamp);
    }
    if (chunk.event_id) {
      const idx = timelineEvents.findIndex((ev) => ev.event_id === chunk.event_id);
      if (idx >= 0) selectEvent(idx);
      setSelectedGraphNodeId(chunk.event_id);
    }
    if (chunk.track_id) {
      selectTrack(chunk.track_id);
    }
  };

  const isIndexed = Boolean(ragStats?.indexed);

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-4 pb-8">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#00C8FF]/15 border border-cyan-400/45 shadow-[0_0_20px_rgba(0,200,255,0.22)]">
            <Database className="h-5 w-5 text-[#00C8FF]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded bg-[#00C8FF]/20 border border-cyan-400/40 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-cyan-200">
                F13 · AUXILIARY EVIDENCE-RAG
              </span>
              <h1 className="font-display text-lg font-bold text-white">
                Lightweight Temporal Evidence-RAG
              </h1>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              CPU all-MiniLM-L6-v2 + SQLite FTS5 hybrid retrieval integrated with F12 Qwen3-1.7B (8 GB VRAM safe).
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => void handleIndex(false)}
            disabled={!resolvedVideoId || Boolean(busyAction)}
            className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-3 py-1.5 text-xs font-bold text-slate-950 disabled:opacity-40"
          >
            <Database className="h-3.5 w-3.5" /> Index Video
          </button>
          <button
            onClick={() => void handleIndex(true)}
            disabled={!resolvedVideoId || Boolean(busyAction)}
            className="flex items-center gap-1.5 rounded-lg bg-[#102033] border border-cyan-500/30 px-3 py-1.5 text-xs text-cyan-200 hover:border-[#00C8FF] disabled:opacity-40"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Re-index
          </button>
          <button
            onClick={() => void handleDeleteIndex()}
            disabled={!resolvedVideoId || !isIndexed || Boolean(busyAction)}
            className="flex items-center gap-1.5 rounded-lg bg-red-500/15 border border-red-500/35 px-3 py-1.5 text-xs text-red-200 hover:border-red-400 disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" /> Delete Index
          </button>
        </div>
      </div>

      {/* Animated 7-Stage Visual RAG Pipeline */}
      <div className="smx-panel p-3.5 overflow-x-auto">
        <div className="flex items-center justify-between min-w-[680px] gap-1.5">
          {PIPELINE_STEPS.map((st, idx) => {
            const done =
              (idx === 0 && Boolean(analysisEnvelope)) ||
              (idx === 1 && isIndexed) ||
              (activeStageIdx >= idx && activeStageIdx >= 0);
            const active = busyAction !== null && activeStageIdx === idx;
            return (
              <React.Fragment key={st.id}>
                <motion.div
                  animate={{ scale: active ? 1.04 : 1 }}
                  className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 border text-[10px] font-semibold transition ${
                    active
                      ? 'bg-[#00C8FF]/25 border-[#00C8FF] text-white shadow-[0_0_16px_rgba(0,200,255,0.4)]'
                      : done
                      ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
                      : 'bg-[#081322] border-cyan-500/15 text-slate-400'
                  }`}
                >
                  {active ? (
                    <Loader2 className="h-3 w-3 animate-spin text-[#00C8FF]" />
                  ) : done ? (
                    <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                  ) : (
                    <span className="h-2 w-2 rounded-full bg-slate-600" />
                  )}
                  <span className="whitespace-nowrap">{st.label}</span>
                </motion.div>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="h-3.5 w-3.5 text-cyan-500/40 shrink-0" />
                )}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl bg-red-500/15 border border-red-500/40 px-4 py-2.5 text-xs text-red-200 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 shrink-0" /> {errorMsg}
        </div>
      )}

      {/* A. RAG Dashboard KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-6 gap-3">
        {[
          { label: 'Selected Video', value: activeVideo?.filename || 'None', color: 'text-white' },
          {
            label: 'Indexing Status',
            value: isIndexed ? 'READY' : resolvedVideoId ? 'NOT INDEXED' : 'NO VIDEO',
            color: isIndexed ? 'text-emerald-300' : 'text-amber-300',
          },
          {
            label: 'Indexed Chunks',
            value: ragStats ? String(ragStats.total_chunks) : 'N/A',
            color: 'text-[#00C8FF]',
          },
          {
            label: 'Indexed Features',
            value: ragStats ? String(ragStats.indexed_feature_count) : 'N/A',
            color: 'text-purple-300',
          },
          {
            label: 'Last Indexed',
            value: ragStats?.last_indexed_at
              ? new Date(ragStats.last_indexed_at).toLocaleTimeString()
              : 'Not yet',
            color: 'text-sky-200',
          },
          {
            label: 'RAG Health',
            value: ragHealth?.status === 'HEALTHY' ? 'ONLINE (CPU)' : 'CHECKING',
            color: ragHealth?.status === 'HEALTHY' ? 'text-emerald-300' : 'text-slate-400',
          },
        ].map((c) => (
          <div key={c.label} className="smx-kpi-card px-3 py-2.5">
            <div className="text-[10px] text-slate-400">{c.label}</div>
            <div className={`mt-0.5 font-mono-tech text-xs font-bold truncate ${c.color}`}>
              {c.value}
            </div>
          </div>
        ))}
      </div>

      {/* Main Grid: RAG Q&A + Evidence Search */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left: RAG Q&A Interface */}
        <div className="xl:col-span-7 smx-panel p-4 space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-cyan-500/15">
            <h2 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 flex items-center gap-1.5">
              <Sparkles className="h-4 w-4 text-[#00C8FF]" /> RAG Question &amp; Answer (F12 + F13)
            </h2>
            <div className="flex items-center gap-2 text-[10px]">
              <div className="flex rounded-lg bg-[#07111F] p-0.5 border border-cyan-500/25">
                {(['evidence_rag', 'standard'] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setQaMode(m)}
                    className={`rounded-md px-2 py-0.5 font-semibold ${
                      qaMode === m ? 'bg-[#00C8FF] text-slate-950' : 'text-slate-400'
                    }`}
                  >
                    {m === 'evidence_rag' ? 'Evidence-RAG' : 'Standard F12'}
                  </button>
                ))}
              </div>
              <div className="flex rounded-lg bg-[#07111F] p-0.5 border border-cyan-500/25">
                {(['en', 'bn'] as const).map((l) => (
                  <button
                    key={l}
                    onClick={() => setLanguage(l)}
                    className={`rounded-md px-2 py-0.5 font-bold ${
                      language === l ? 'bg-purple-500 text-white' : 'text-slate-400'
                    }`}
                  >
                    {l === 'en' ? 'EN' : 'বাংলা'}
                  </button>
                ))}
              </div>
              <label className="flex items-center gap-1 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useLiveLlm}
                  onChange={(e) => setUseLiveLlm(e.target.checked)}
                  className="accent-[#00C8FF]"
                />
                Live F12 Qwen3
              </label>
            </div>
          </div>

          <form onSubmit={handleAsk} className="flex gap-2">
            <input
              type="text"
              value={askQuery}
              onChange={(e) => setAskQuery(e.target.value)}
              placeholder={
                language === 'bn'
                  ? 'ইনডেক্সকৃত ভিডিও প্রমাণ থেকে প্রশ্ন করুন...'
                  : 'Ask an evidence-grounded question about this video...'
              }
              className="flex-1 rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none"
            />
            <button
              type="submit"
              disabled={!resolvedVideoId || !askQuery.trim() || Boolean(busyAction)}
              className="rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] px-4 py-2 text-xs font-bold text-slate-950 disabled:opacity-40"
            >
              {busyAction ? <Loader2 className="h-4 w-4 animate-spin" /> : 'Ask RAG'}
            </button>
          </form>

          {bilingualNote && (
            <div className="rounded-lg bg-purple-500/10 border border-purple-500/30 px-3 py-1.5 text-[11px] text-purple-200">
              {bilingualNote}
            </div>
          )}

          {askResponse ? (
            <div className="space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 border border-emerald-500/35 px-2 py-0.5 font-mono-tech text-[10px] text-emerald-300">
                  <ShieldCheck className="h-3.5 w-3.5" /> Grounding:{' '}
                  {askResponse.grounding?.passed ? 'VALIDATED' : 'FALLBACK APPLIED'}
                </span>
                <span className="font-mono-tech text-[10px] text-slate-400">
                  Generator: {askResponse.generator_backend}
                </span>
              </div>

              <div className="rounded-xl bg-gradient-to-br from-[#102844] to-[#0B1B30] border border-[#00C8FF]/35 p-3.5 text-slate-100 leading-relaxed">
                {askResponse.direct_answer}
              </div>

              {/* Clickable Citation Timestamps */}
              {(askResponse.relevant_timestamps || []).length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {askResponse.relevant_timestamps.map((ts: any, idx: number) => (
                    <button
                      key={idx}
                      onClick={() => jumpToChunk(ts)}
                      className="inline-flex items-center gap-1 rounded-lg bg-[#081322] border border-cyan-500/35 hover:border-[#00C8FF] px-2.5 py-1 font-mono-tech text-[10px] text-cyan-200 transition"
                    >
                      <Play className="h-3 w-3 text-[#00C8FF]" />
                      F{ts.feature_id} · {formatSpan(ts.start_timestamp, ts.end_timestamp)}
                    </button>
                  ))}
                </div>
              )}

              <details className="rounded-xl bg-[#081322] border border-cyan-500/15 p-3">
                <summary className="cursor-pointer font-semibold text-cyan-200 text-[11px]">
                  Expand Detailed Evidence Breakdown &amp; Limitations
                </summary>
                <pre className="mt-2 whitespace-pre-wrap font-mono-tech text-[11px] text-slate-300">
                  {askResponse.detailed_explanation}
                </pre>
                <div className="mt-2 pt-2 border-t border-cyan-500/10 text-[11px] text-amber-200/90">
                  {askResponse.uncertainty}
                </div>
              </details>
            </div>
          ) : (
            <div className="py-8 text-center text-xs text-slate-500">
              Ask a question above to retrieve top-K evidence chunks from SQLite and generate a
              grounded answer.
            </div>
          )}
        </div>

        {/* Right: Hybrid Evidence Search & Retrieved Cards */}
        <div className="xl:col-span-5 smx-panel p-4 space-y-3">
          <h2 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 flex items-center gap-1.5">
            <Search className="h-4 w-4 text-[#00C8FF]" /> Hybrid Evidence Search ({searchResults.length})
          </h2>

          <form onSubmit={handleSearch} className="space-y-2">
            <div className="flex gap-2">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search events, objects, relations..."
                className="flex-1 rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none"
              />
              <button
                type="submit"
                disabled={!searchQuery.trim() || Boolean(busyAction)}
                className="rounded-lg bg-[#102033] border border-[#00C8FF]/45 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-[#00C8FF]/15 disabled:opacity-40"
              >
                Search
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[10px]">
              <select
                value={featureFilter}
                onChange={(e) => setFeatureFilter(e.target.value)}
                className="rounded bg-[#07111F] border border-cyan-500/25 px-2 py-1 text-slate-200"
              >
                <option value="">All Features</option>
                {['01', '02', '03', '04', '05', '06', '07', '08', '10', '11'].map((f) => (
                  <option key={f} value={f}>
                    Feature {f}
                  </option>
                ))}
              </select>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded bg-[#07111F] border border-cyan-500/25 px-2 py-1 text-slate-200"
              >
                {[3, 5, 8, 12].map((k) => (
                  <option key={k} value={k}>
                    Top-{k}
                  </option>
                ))}
              </select>
              <label className="flex items-center gap-1 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeForensics}
                  onChange={(e) => setIncludeForensics(e.target.checked)}
                  className="accent-red-500"
                />
                Include F11 Forensics
              </label>
            </div>
          </form>

          <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
            {searchResults.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-500">
                No evidence chunks retrieved yet.
              </div>
            ) : (
              searchResults.map((item: any, idx: number) => {
                const c = item.chunk || {};
                return (
                  <motion.button
                    key={c.chunk_id || idx}
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: idx * 0.03 }}
                    onClick={() => jumpToChunk(c)}
                    className="w-full text-left rounded-xl bg-[#081322] border border-cyan-500/20 hover:border-[#00C8FF] p-3 space-y-1.5 transition"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="rounded bg-[#00C8FF]/15 border border-cyan-500/35 px-1.5 py-0.5 font-mono-tech text-[9px] font-bold text-cyan-200">
                        F{c.feature_id} · {c.evidence_category}
                      </span>
                      <span className="font-mono-tech text-[10px] text-emerald-300">
                        sim {Number(item.combined_score || 0).toFixed(3)}
                      </span>
                    </div>
                    <div className="text-xs text-slate-100 leading-snug">{c.description}</div>
                    <div className="flex flex-wrap items-center justify-between gap-1 font-mono-tech text-[9px] text-slate-400">
                      <span>
                        {typeof c.start_timestamp === 'number'
                          ? formatSpan(c.start_timestamp, c.end_timestamp)
                          : 'Timestamp N/A'}
                      </span>
                      <span>
                        {c.event_id ? `Event: ${c.event_id}` : c.track_id ? `Track: ${c.track_id}` : c.verification_status}
                      </span>
                    </div>
                    <div className="font-mono-tech text-[9px] text-slate-500 truncate">
                      {c.model_provenance} · {c.verification_status}
                    </div>
                  </motion.button>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* Bottom Synchronized Video Player & Interactive Graph Integration */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-7">
          <VideoAnalysisPlayer compact />
        </div>
        <div className="xl:col-span-5 smx-panel p-4">
          <h3 className="font-display text-xs font-bold uppercase tracking-wider text-cyan-200 mb-2">
            Connected Event-Object Graph (F04/F09)
          </h3>
          <InteractiveGraphView interactive={false} heightClass="h-[380px]" />
        </div>
      </div>
    </motion.div>
  );
};
