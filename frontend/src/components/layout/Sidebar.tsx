import React from 'react';
import { motion } from 'framer-motion';
import {
  Activity,
  Bot,
  ChevronLeft,
  ChevronRight,
  Clock,
  Cpu,
  Database,
  FileBarChart2,
  Film,
  GitBranch,
  GitCompareArrows,
  LayoutDashboard,
  Link2,
  ListOrdered,
  Network,
  PlaySquare,
  ScanEye,
  SearchCheck,
  Settings,
  ShieldAlert,
  UploadCloud,
  UserCheck,
} from 'lucide-react';
import { useSceneMind } from '../../context/SceneMindContext';
import type { NavSectionId } from '../../types/scenemindx';

interface NavItem {
  id: NavSectionId;
  label: string;
  badge?: string;
  icon: React.FC<{ className?: string }>;
}

const NAV_GROUPS: Array<{ title: string; items: NavItem[] }> = [
  {
    title: 'OVERVIEW',
    items: [
      { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
      { id: 'library', label: 'Video Library', icon: Film },
      { id: 'upload', label: 'Upload & Analyze', icon: UploadCloud },
    ],
  },
  {
    title: 'VIDEO INTELLIGENCE',
    items: [
      { id: 'f01_timeline', label: 'Automatic Event Timeline', badge: 'F01', icon: Clock },
      { id: 'f02_multi_event', label: 'Multi-Event Reasoning', badge: 'F02', icon: GitCompareArrows },
      { id: 'f03_sequence', label: 'Event Sequence Analysis', badge: 'F03', icon: ListOrdered },
      { id: 'f04_f05_tracking', label: 'Object Tracking & Memory', badge: 'F04/05', icon: ScanEye },
      { id: 'f06_event_object', label: 'Event-to-Object Links', badge: 'F06', icon: Link2 },
      { id: 'f07_chain_qa', label: 'Event Chain & VideoQA', badge: 'F07', icon: GitBranch },
      { id: 'f08_replay', label: 'Event Replay', badge: 'F08', icon: PlaySquare },
      { id: 'f09_graph', label: 'Interactive Event Graph', badge: 'F09', icon: Network },
    ],
  },
  {
    title: 'INVESTIGATION',
    items: [
      { id: 'f10_hdeap', label: 'Hypothesis Investigation', badge: 'F10', icon: SearchCheck },
      { id: 'f11_mars', label: 'AI Manipulation Forensics', badge: 'F11', icon: ShieldAlert },
      { id: 'evidence_review', label: 'Evidence Review', badge: 'HITL', icon: UserCheck },
    ],
  },
  {
    title: 'EVIDENCE-RAG — F13',
    items: [
      { id: 'f13_evidence_rag', label: 'Evidence-RAG Workspace', badge: 'F13', icon: Database },
    ],
  },
  {
    title: 'AI INTERACTION',
    items: [
      { id: 'f12_chatbot', label: 'AI Investigation Assistant', badge: 'F12', icon: Bot },
    ],
  },
  {
    title: 'SYSTEM',
    items: [
      { id: 'reports', label: 'Analysis Reports', icon: FileBarChart2 },
      { id: 'settings', label: 'System Settings', icon: Settings },
    ],
  },
];

export const Sidebar: React.FC = () => {
  const { activeNav, setActiveNav, sidebarCollapsed, setSidebarCollapsed, backendOnline, health } =
    useSceneMind();

  return (
    <motion.aside
      animate={{ width: sidebarCollapsed ? 76 : 252 }}
      transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
      className="relative flex h-full shrink-0 flex-col border-r border-cyan-500/15 bg-[#081322]/95 backdrop-blur-xl select-none z-20"
    >
      {/* Brand Header matching reference video */}
      <div className="flex items-center justify-between px-4 py-4 border-b border-cyan-500/10">
        <button
          onClick={() => setActiveNav('dashboard')}
          className="flex items-center gap-3 text-left focus:outline-none group"
        >
          <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#00C8FF]/25 via-[#2585FF]/20 to-[#A855F7]/25 border border-cyan-400/40 shadow-[0_0_18px_rgba(0,200,255,0.28)]">
            <Cpu className="h-5 w-5 text-[#00C8FF] group-hover:scale-110 transition-transform" />
            <span className="absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full bg-[#00C8FF] shadow-[0_0_10px_#00C8FF]" />
          </div>
          {!sidebarCollapsed && (
            <motion.div
              initial={{ opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              className="leading-tight"
            >
              <div className="font-display text-base font-bold tracking-tight text-white">
                SceneMind <span className="text-[#00C8FF]">X</span>
              </div>
              <div className="text-[10px] font-medium tracking-widest uppercase text-cyan-300/65">
                Video Intelligence
              </div>
            </motion.div>
          )}
        </button>

        <button
          onClick={() => setSidebarCollapsed((c) => !c)}
          aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-500/20 bg-[#102033]/80 text-slate-300 hover:text-[#00C8FF] hover:border-cyan-400/50 transition-colors"
        >
          {sidebarCollapsed ? (
            <ChevronRight className="h-4 w-4" />
          ) : (
            <ChevronLeft className="h-4 w-4" />
          )}
        </button>
      </div>

      {/* Navigation Sections */}
      <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-4">
        {NAV_GROUPS.map((group) => (
          <div key={group.title}>
            {!sidebarCollapsed && (
              <div className="px-2.5 pb-1.5 text-[10px] font-semibold tracking-[0.14em] text-slate-400/80 uppercase">
                {group.title}
              </div>
            )}
            <div className="space-y-1">
              {group.items.map((item) => {
                const Icon = item.icon;
                const isActive = activeNav === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => setActiveNav(item.id)}
                    title={sidebarCollapsed ? `${item.label} ${item.badge || ''}` : undefined}
                    className={`relative flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-xs font-medium transition-colors ${
                      isActive
                        ? 'text-white'
                        : 'text-slate-300/80 hover:text-white hover:bg-[#102033]/60'
                    }`}
                  >
                    {isActive && (
                      <motion.div
                        layoutId="sidebar-active-pill"
                        transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                        className="absolute inset-0 rounded-lg bg-gradient-to-r from-[#00C8FF]/20 via-[#2585FF]/16 to-transparent border border-[#00C8FF]/40 shadow-[0_0_16px_rgba(0,200,255,0.16)]"
                      />
                    )}
                    {isActive && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full bg-[#00C8FF] shadow-[0_0_10px_#00C8FF]" />
                    )}
                    <Icon
                      className={`relative z-10 h-4 w-4 shrink-0 ${
                        isActive ? 'text-[#00C8FF]' : 'text-slate-400'
                      }`}
                    />
                    {!sidebarCollapsed && (
                      <>
                        <span className="relative z-10 truncate flex-1 text-left">
                          {item.label}
                        </span>
                        {item.badge && (
                          <span
                            className={`relative z-10 rounded px-1.5 py-0.5 font-mono-tech text-[9px] font-semibold ${
                              isActive
                                ? 'bg-[#00C8FF]/25 text-cyan-200 border border-cyan-400/40'
                                : 'bg-slate-800/80 text-slate-400 border border-slate-700/70'
                            }`}
                          >
                            {item.badge}
                          </span>
                        )}
                      </>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Bottom Holographic AI Engine Status Card (inspired by reference video bottom-left) */}
      <div className="p-3 border-t border-cyan-500/10">
        <div className="relative overflow-hidden rounded-xl border border-cyan-400/20 bg-gradient-to-br from-[#0E223A] via-[#0A182B] to-[#131936] p-3">
          <div className="pointer-events-none absolute -right-4 -top-4 h-16 w-16 rounded-full bg-[#00C8FF]/15 blur-xl" />
          <div className="flex items-center gap-2.5">
            <div className="relative flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#00C8FF]/15 border border-cyan-400/35">
              <Activity className="h-4 w-4 text-[#00C8FF]" />
              <span
                className={`absolute -bottom-0.5 -right-0.5 h-2.5 w-2.5 rounded-full border border-[#081322] ${
                  backendOnline
                    ? 'bg-[#10B981] shadow-[0_0_8px_#10B981]'
                    : 'bg-[#F59E0B] shadow-[0_0_8px_#F59E0B]'
                }`}
              />
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0 flex-1">
                <div className="font-display text-xs font-bold text-white truncate">
                  SceneMind <span className="text-[#00C8FF]">X</span>{' '}
                  <span className="font-mono-tech text-[10px] font-normal text-slate-400">
                    Phase 7
                  </span>
                </div>
                <div className="text-[10px] text-slate-400 truncate">
                  {backendOnline
                    ? `API Online · ${health?.model_registry_ok ? '12/12 Models' : 'Registry Check'}`
                    : 'Backend Offline (Start FastAPI)'}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </motion.aside>
  );
};
