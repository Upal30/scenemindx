import React from 'react';
import { motion } from 'framer-motion';
import {
  Activity,
  Box,
  Clock,
  GitCompareArrows,
  SearchCheck,
  Timer,
  Users,
} from 'lucide-react';
import { useSceneMind } from '../../context/SceneMindContext';

function formatDuration(sec: number | null | undefined): string {
  if (!sec || !Number.isFinite(sec) || sec <= 0) return '--:--';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export const KpiStrip: React.FC = () => {
  const {
    analysisEnvelope,
    activeVideo,
    timelineEvents,
    objectTracks,
    personMetrics,
    unifiedGraph,
    fusedEvidence,
    isProcessing,
  } = useSceneMind();

  const orch = analysisEnvelope?.orchestrator_result;
  const eventRelations = unifiedGraph.edges.length;
  const evidenceCandidates = fusedEvidence.length;

  const statusLabel = isProcessing
    ? 'RUNNING'
    : analysisEnvelope?.status === 'OK'
    ? 'ANALYZED'
    : activeVideo
    ? 'LOADED'
    : 'IDLE';

  const durationSec = orch?.video_duration_seconds ?? activeVideo?.duration_seconds ?? null;

  const cards = [
    {
      label: 'Event Proposals',
      value: orch ? String(timelineEvents.length) : '—',
      sub: 'F01 Unverified Proposals',
      icon: Clock,
      glow: '#00C8FF',
      textColor: 'text-[#00C8FF]',
    },
    {
      label: 'Tracked Objects',
      value: orch ? String(objectTracks.length) : '—',
      sub:
        orch && personMetrics.quarantinedDetectionsCount > 0
          ? `F05 Confirmed · ${personMetrics.quarantinedDetectionsCount} low-conf filtered`
          : 'F05 Confirmed Tracks',
      icon: Box,
      glow: '#2585FF',
      textColor: 'text-[#38BDF8]',
    },
    {
      label: 'Person Track IDs',
      value: orch ? String(personMetrics.uniquePersonTrackIds) : '—',
      sub: orch
        ? `Max Simul: ${personMetrics.maxSimultaneousPersonTracks} · Active: ${personMetrics.activePersonTracksNow}${
            personMetrics.trackFragmentationCount > 0
              ? ` · Frag: ${personMetrics.trackFragmentationCount}`
              : ''
          }`
        : 'Single-Cam OSNet',
      icon: Users,
      glow: '#A855F7',
      textColor: 'text-[#C084FC]',
    },
    {
      label: 'Event Relationships',
      value: orch ? String(eventRelations) : '—',
      sub: 'F02/F04 Graph',
      icon: GitCompareArrows,
      glow: '#00C8FF',
      textColor: 'text-cyan-300',
    },
    {
      label: 'Evidence Candidates',
      value: orch ? String(evidenceCandidates) : '—',
      sub: 'Unverified Pool',
      icon: SearchCheck,
      glow: '#F59E0B',
      textColor: 'text-[#FBBF24]',
    },
    {
      label: 'Analysis Status',
      value: statusLabel,
      sub: orch ? `${orch.execution_plan?.selected_features?.length || 0} Features` : 'Sequential 8GB',
      icon: Activity,
      glow: statusLabel === 'ANALYZED' ? '#10B981' : statusLabel === 'RUNNING' ? '#F59E0B' : '#2585FF',
      textColor:
        statusLabel === 'ANALYZED'
          ? 'text-[#10B981]'
          : statusLabel === 'RUNNING'
          ? 'text-[#F59E0B]'
          : 'text-sky-300',
    },
    {
      label: 'Video Duration',
      value: formatDuration(durationSec),
      sub: activeVideo ? activeVideo.extension.toUpperCase().replace('.', '') : 'No Video',
      icon: Timer,
      glow: '#10B981',
      textColor: 'text-emerald-300',
    },
  ];

  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 gap-2.5">
      {cards.map((card, i) => {
        const Icon = card.icon;
        return (
          <motion.div
            key={card.label}
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.04, duration: 0.28 }}
            whileHover={{ y: -2 }}
            style={{ '--kpi-glow': card.glow } as React.CSSProperties}
            className="smx-kpi-card px-3 py-2.5 flex items-center gap-2.5"
          >
            <div
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-white/10"
              style={{
                background: `radial-gradient(circle, ${card.glow}24 0%, transparent 75%)`,
                boxShadow: `0 0 14px ${card.glow}22`,
              }}
            >
              <Icon className={`h-4 w-4 ${card.textColor}`} />
            </div>
            <div className="min-w-0 flex-1">
              <div className="text-[10px] font-medium text-slate-400 truncate">
                {card.label}
              </div>
              <motion.div
                key={card.value}
                initial={{ opacity: 0.4, scale: 0.96 }}
                animate={{ opacity: 1, scale: 1 }}
                className={`font-mono-tech text-base font-bold leading-tight ${card.textColor} truncate`}
              >
                {card.value}
              </motion.div>
              <div className="text-[9px] text-slate-500 truncate">{card.sub}</div>
            </div>
          </motion.div>
        );
      })}
    </div>
  );
};
