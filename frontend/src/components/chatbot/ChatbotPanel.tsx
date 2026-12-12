import React, { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertTriangle,
  Bot,
  Check,
  Copy,
  Globe,
  Loader2,
  Play,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { useSceneMind } from '../../context/SceneMindContext';
import { formatSpan } from '../../utils/normalizers';

const QUICK_PROMPTS_EN = [
  'What happened in this video?',
  'Which objects participated?',
  'Explain event relationships',
];

const QUICK_PROMPTS_BN = [
  'এই ভিডিওতে কী ঘটেছে?',
  'কোন অবজেক্টগুলো ট্র্যাক হয়েছে?',
  'ইভেন্টগুলোর সম্পর্ক ব্যাখ্যা করুন',
];

export const ChatbotPanel: React.FC<{ fullHeight?: boolean }> = ({ fullHeight = false }) => {
  const {
    activeVideo,
    chatTurns,
    sendChatMessage,
    isProcessing,
    requestSeek,
    selectTrack,
    explanation,
    isExplaining,
    explanationLang,
    setExplanationLang,
    explanationMode,
    setExplanationMode,
    requestExplanation,
  } = useSceneMind();

  const [tab, setTab] = useState<'explain' | 'chat'>('explain');
  const [input, setInput] = useState('');
  const [useLiveLlm, setUseLiveLlm] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleSend = async (text?: string) => {
    const q = (text ?? input).trim();
    if (!q || isProcessing) return;
    setInput('');
    setTab('chat');
    await sendChatMessage(q, useLiveLlm);
  };

  const copyExplanation = () => {
    if (!explanation) return;
    const text = [
      explanation.quick_summary,
      ...(explanation.detailed_analysis || []),
      ...(explanation.limitations || []),
    ].join('\n\n');
    void navigator.clipboard?.writeText(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const prompts = explanationLang === 'bn' ? QUICK_PROMPTS_BN : QUICK_PROMPTS_EN;

  return (
    <div
      className={`smx-panel flex flex-col overflow-hidden ${
        fullHeight ? 'h-[calc(100vh-130px)]' : 'h-full min-h-[540px] max-h-[680px]'
      }`}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-cyan-500/15 bg-[#0B1726]/85">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#00C8FF]/15 border border-cyan-400/40 shadow-[0_0_12px_rgba(0,200,255,0.2)]">
            <Bot className="h-4 w-4 text-[#00C8FF]" />
          </div>
          <div>
            <h2 className="font-display text-xs font-bold tracking-wider uppercase text-white">
              SceneMindX AI Explanation Engine
            </h2>
            <div className="text-[10px] text-slate-400">
              Independent Qwen3-4B Bilingual Brain · Grounded
            </div>
          </div>
        </div>

        {/* Instant EN / BN Toggle */}
        <div className="flex items-center gap-1 rounded-lg bg-[#07111F] p-0.5 border border-cyan-500/25">
          {(['en', 'bn'] as const).map((lang) => (
            <button
              key={lang}
              onClick={() => setExplanationLang(lang)}
              className={`rounded-md px-2 py-0.5 font-mono-tech text-[10px] font-bold transition ${
                explanationLang === lang
                  ? 'bg-[#00C8FF] text-slate-950'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {lang === 'en' ? 'EN' : 'বাংলা'}
            </button>
          ))}
        </div>
      </div>

      {/* Mode Switcher Tabs: Detailed Explanation Engine vs Conversational F12 */}
      <div className="flex items-center justify-between gap-2 px-3.5 py-2 bg-[#081322]/90 border-b border-cyan-500/10">
        <div className="flex gap-1.5">
          <button
            onClick={() => setTab('explain')}
            className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
              tab === 'explain'
                ? 'bg-[#00C8FF]/20 text-cyan-200 border border-[#00C8FF]/45'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Explanation Engine
          </button>
          <button
            onClick={() => setTab('chat')}
            className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
              tab === 'chat'
                ? 'bg-[#00C8FF]/20 text-cyan-200 border border-[#00C8FF]/45'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            F12 Chat ({chatTurns.length})
          </button>
        </div>

        {tab === 'explain' ? (
          <div className="flex items-center gap-1">
            <button
              onClick={() =>
                setExplanationMode(
                  explanationMode === 'QUICK_EXPLANATION'
                    ? 'DETAILED_INVESTIGATION'
                    : 'QUICK_EXPLANATION'
                )
              }
              className="rounded-md bg-[#102033] border border-cyan-500/25 px-2 py-0.5 font-mono-tech text-[9px] text-cyan-200 hover:border-[#00C8FF]"
            >
              {explanationMode === 'QUICK_EXPLANATION' ? 'QUICK' : 'DETAILED'}
            </button>
            {explanation && (
              <button
                onClick={copyExplanation}
                title="Copy explanation"
                className="rounded-md bg-[#102033] border border-cyan-500/20 p-1 text-slate-300 hover:text-cyan-200"
              >
                {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
              </button>
            )}
          </div>
        ) : (
          <label className="flex items-center gap-1 cursor-pointer text-[10px] text-slate-300">
            <input
              type="checkbox"
              checked={useLiveLlm}
              onChange={(e) => setUseLiveLlm(e.target.checked)}
              className="accent-[#00C8FF]"
            />
            Use Qwen3-4B LLM
          </label>
        )}
      </div>

      {/* Main Content Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3.5">
        {tab === 'explain' ? (
          isExplaining ? (
            <div className="space-y-2.5 py-6">
              <div className="flex items-center gap-2 text-xs text-cyan-300">
                <Loader2 className="h-4 w-4 animate-spin" /> Generating grounded explanation...
              </div>
              <div className="h-16 rounded-xl smx-skeleton" />
              <div className="h-24 rounded-xl smx-skeleton" />
            </div>
          ) : explanation ? (
            <motion.div
              key={`${explanation.language}_${explanation.mode}`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              className="space-y-3 text-xs leading-relaxed"
            >
              {/* Grounding Badge */}
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 border border-emerald-500/35 px-2 py-0.5 font-mono-tech text-[10px] text-emerald-300">
                  <ShieldCheck className="h-3 w-3" /> Grounding Validated
                </span>
                <span className="font-mono-tech text-[9px] text-slate-500">
                  {explanation.provider_name}
                </span>
              </div>

              {/* A. Quick Summary */}
              <div className="rounded-xl bg-gradient-to-br from-[#102844] to-[#0B1B30] border border-[#00C8FF]/35 p-3.5">
                <div className="text-[10px] font-bold uppercase tracking-wider text-[#00C8FF] mb-1">
                  {explanationLang === 'bn' ? 'সংক্ষিপ্ত সারসংক্ষেপ' : 'A. Quick Summary'}
                </div>
                <p className="text-slate-100">{explanation.quick_summary}</p>
              </div>

              {/* B. Detailed Analysis */}
              <div className="rounded-xl bg-[#081322] border border-cyan-500/15 p-3.5 space-y-1.5">
                <div className="text-[10px] font-bold uppercase tracking-wider text-cyan-300">
                  {explanationLang === 'bn' ? 'বিস্তারিত বিশ্লেষণ' : 'B. Detailed Analysis'}
                </div>
                <ul className="space-y-1.5 text-slate-200 list-disc pl-4">
                  {(explanation.detailed_analysis || []).map((line: string, i: number) => (
                    <li key={i}>{line}</li>
                  ))}
                </ul>
              </div>

              {/* C. Interactive Evidence Breakdown */}
              {(explanation.evidence_breakdown || []).length > 0 && (
                <div className="rounded-xl bg-[#081322] border border-cyan-500/15 p-3.5 space-y-2">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-purple-300">
                    {explanationLang === 'bn' ? 'প্রমাণ ও রেফারেন্স' : 'C. Evidence Breakdown'}
                  </div>
                  <div className="space-y-1.5 max-h-[180px] overflow-y-auto pr-1">
                    {explanation.evidence_breakdown.slice(0, 8).map((ref: any, idx: number) => (
                      <button
                        key={idx}
                        onClick={() => {
                          if (typeof ref.start_seconds === 'number') requestSeek(ref.start_seconds);
                          if (ref.ref_type === 'object') selectTrack(ref.entity_id);
                        }}
                        className="w-full text-left rounded-lg bg-[#102033]/80 border border-cyan-500/15 hover:border-[#00C8FF] px-2.5 py-1.5 flex items-center justify-between gap-2 transition"
                      >
                        <div className="min-w-0">
                          <span className="font-mono-tech text-[9px] text-cyan-300 uppercase mr-1.5">
                            [{ref.ref_type}] {ref.entity_id}
                          </span>
                          <span className="text-[11px] text-slate-200 truncate block">
                            {ref.label}
                          </span>
                        </div>
                        {typeof ref.start_seconds === 'number' && (
                          <span className="shrink-0 inline-flex items-center gap-1 rounded bg-[#00C8FF]/15 px-1.5 py-0.5 font-mono-tech text-[9px] text-cyan-200">
                            <Play className="h-2.5 w-2.5" />
                            {formatSpan(ref.start_seconds, ref.end_seconds)}
                          </span>
                        )}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* D & E. Why Generated + Confidence/Uncertainty */}
              <details className="rounded-xl bg-[#081322] border border-cyan-500/15 p-3">
                <summary className="cursor-pointer text-[10px] font-bold uppercase tracking-wider text-sky-300">
                  {explanationLang === 'bn'
                    ? 'কেন এই ফলাফল & অনিশ্চয়তা'
                    : 'D–E. Why Generated & Confidence / Uncertainty'}
                </summary>
                <div className="mt-2 space-y-2 text-[11px] text-slate-300">
                  {(explanation.why_generated || []).map((w: string, i: number) => (
                    <p key={`w_${i}`}>• {w}</p>
                  ))}
                  {(explanation.confidence_and_uncertainty || []).map((c: string, i: number) => (
                    <p key={`c_${i}`} className="text-amber-200/90">
                      • {c}
                    </p>
                  ))}
                </div>
              </details>

              {/* F. Limitations */}
              <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-3 space-y-1">
                <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-amber-300">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  {explanationLang === 'bn' ? 'সীমাবদ্ধতা' : 'F. Scientific Limitations'}
                </div>
                {(explanation.limitations || []).map((l: string, i: number) => (
                  <p key={i} className="text-[11px] text-amber-100/90">
                    • {l}
                  </p>
                ))}
              </div>
            </motion.div>
          ) : (
            <div className="flex flex-col items-center justify-center h-full text-center px-4 py-8 gap-3">
              <div className="h-12 w-12 rounded-2xl border border-cyan-400/35 bg-[#102033] flex items-center justify-center">
                <Sparkles className="h-6 w-6 text-[#00C8FF]" />
              </div>
              <div className="text-xs font-bold text-white">
                Independent Bilingual Explanation Engine
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed max-w-xs">
                Run video analysis to automatically generate a 7-section evidence-grounded
                explanation in English or Bengali (বাংলা).
              </p>
              {activeVideo && (
                <button
                  onClick={() => void requestExplanation()}
                  className="rounded-lg bg-[#102033] border border-cyan-500/35 px-3 py-1.5 text-xs text-cyan-200 hover:border-[#00C8FF]"
                >
                  Generate Explanation
                </button>
              )}
            </div>
          )
        ) : (
          /* F12 Conversational Chat Feed */
          <div className="space-y-3">
            {chatTurns.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-400 space-y-2">
                <Globe className="h-6 w-6 text-[#00C8FF] mx-auto" />
                <div>Ask F12 in English or Bengali (বাংলা).</div>
                <div className="text-[10px] text-slate-500">
                  Explains structured SceneMindX JSON outputs only; never invents raw-pixel claims.
                </div>
              </div>
            ) : (
              <AnimatePresence initial={false}>
                {chatTurns.map((turn) => (
                  <motion.div
                    key={turn.id}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className={`flex flex-col ${turn.role === 'user' ? 'items-end' : 'items-start'}`}
                  >
                    <div
                      className={`max-w-[94%] rounded-xl px-3.5 py-2.5 text-xs leading-relaxed ${
                        turn.role === 'user'
                          ? 'bg-gradient-to-r from-[#2585FF]/35 to-[#00C8FF]/25 border border-[#00C8FF]/45 text-white'
                          : 'bg-[#102033]/95 border border-cyan-500/20 text-slate-100'
                      }`}
                    >
                      {turn.injectionDetected && (
                        <div className="mb-1.5 flex items-center gap-1 rounded bg-amber-500/15 border border-amber-500/40 px-2 py-0.5 text-[10px] text-amber-300">
                          <ShieldAlert className="h-3 w-3" /> Prompt injection sanitized
                        </div>
                      )}
                      <div className="whitespace-pre-wrap">{turn.content}</div>
                      {turn.clipPreview && (
                        <button
                          onClick={() => requestSeek(turn.clipPreview!.startSec)}
                          className="mt-2.5 w-full flex items-center justify-between gap-2 rounded-lg bg-[#07111F] border border-cyan-400/40 px-2.5 py-1.5 text-left hover:border-[#00C8FF]"
                        >
                          <span className="text-[11px] text-cyan-100 truncate">
                            {turn.clipPreview.label}
                          </span>
                          <span className="shrink-0 inline-flex items-center gap-1 rounded bg-[#00C8FF]/20 px-2 py-0.5 font-mono-tech text-[10px] text-cyan-200">
                            <Play className="h-3 w-3" />
                            {formatSpan(turn.clipPreview.startSec, turn.clipPreview.endSec)}
                          </span>
                        </button>
                      )}
                      {turn.routedFeatures && turn.routedFeatures.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          {turn.routedFeatures.map((fid) => (
                            <span
                              key={fid}
                              className="rounded bg-[#07111F] px-1.5 py-0.5 font-mono-tech text-[9px] text-cyan-300 border border-cyan-500/20"
                            >
                              F{fid}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                    <span className="mt-1 px-1 font-mono-tech text-[9px] text-slate-500">
                      {turn.timestamp}
                    </span>
                  </motion.div>
                ))}
              </AnimatePresence>
            )}
            {isProcessing && (
              <div className="flex items-center gap-2 text-xs text-cyan-300 px-2">
                <Loader2 className="h-3.5 w-3.5 animate-spin" /> Thinking...
              </div>
            )}
          </div>
        )}
      </div>

      {/* Suggested Follow-up Chips */}
      <div className="px-3.5 pt-2 pb-1.5 flex flex-wrap gap-1.5 border-t border-cyan-500/10 bg-[#081322]/75">
        {prompts.map((chip) => (
          <button
            key={chip}
            disabled={!activeVideo || isProcessing}
            onClick={() => void handleSend(chip)}
            className="rounded-lg border border-cyan-500/20 bg-[#102033]/85 px-2.5 py-1 text-[10px] font-medium text-cyan-200 hover:border-[#00C8FF]/60 disabled:opacity-40 transition"
          >
            {chip}
          </button>
        ))}
      </div>

      {/* Input Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void handleSend();
        }}
        className="p-3 bg-[#081322] border-t border-cyan-500/15 flex items-center gap-2"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={!activeVideo || isProcessing}
          placeholder={
            activeVideo
              ? explanationLang === 'bn'
                ? 'ভিডিও সম্পর্কে প্রশ্ন করুন...'
                : 'Ask about events, objects, or hypotheses...'
              : 'Upload a video first...'
          }
          className="flex-1 rounded-lg bg-[#07111F] border border-cyan-500/25 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-[#00C8FF] focus:outline-none disabled:opacity-50"
        />
        <button
          type="submit"
          disabled={!activeVideo || !input.trim() || isProcessing}
          className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-r from-[#00C8FF] to-[#2585FF] text-slate-950 shadow-[0_0_14px_rgba(0,200,255,0.3)] hover:brightness-110 disabled:opacity-40"
          aria-label="Send message"
        >
          {isProcessing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
        </button>
      </form>
    </div>
  );
};
