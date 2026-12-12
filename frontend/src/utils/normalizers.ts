/**
 * Exact normalizers mapping real Phase 4/5/6/6.5 backend Pydantic fields
 * to strongly-typed UI objects. Never invents 0.0s timestamps or 0 frames.
 */

import type {
  EvidenceItem,
  GraphEdgeData,
  GraphNodeData,
  HardenedExecutionEnvelope,
  ObjectTrack,
  PersonCountingMetrics,
  TimelineEvent,
  TrackObservation,
} from '../types/scenemindx';

export function formatTimestamp(sec: number | null | undefined): string {
  if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) {
    return 'Timestamp unavailable';
  }
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

export function formatSpan(
  start: number | null | undefined,
  end: number | null | undefined
): string {
  if (
    typeof start !== 'number' ||
    !Number.isFinite(start) ||
    typeof end !== 'number' ||
    !Number.isFinite(end)
  ) {
    return 'Timestamp unavailable';
  }
  return `${start.toFixed(1)}s – ${end.toFixed(1)}s`;
}

export function normalizeTimelineEvents(
  envelope: HardenedExecutionEnvelope | null
): TimelineEvent[] {
  const raw: any[] =
    envelope?.orchestrator_result?.feature_outputs?.['01']?.timeline || [];
  return raw.map((ev, idx) => {
    const startSec =
      typeof ev.start_seconds === 'number'
        ? ev.start_seconds
        : typeof ev.start_sec === 'number'
        ? ev.start_sec
        : typeof ev.start_time === 'number'
        ? ev.start_time
        : undefined;

    const endSec =
      typeof ev.end_seconds === 'number'
        ? ev.end_seconds
        : typeof ev.end_sec === 'number'
        ? ev.end_sec
        : typeof ev.end_time === 'number'
        ? ev.end_time
        : undefined;

    const score =
      typeof ev.boundary_score === 'number'
        ? ev.boundary_score
        : typeof ev.confidence === 'number'
        ? ev.confidence
        : typeof ev.score === 'number'
        ? ev.score
        : undefined;

    return {
      ...ev,
      event_id: String(ev.event_id || `ev_${idx + 1}`),
      start_sec: startSec,
      end_sec: endSec,
      score,
      confidence: typeof ev.confidence === 'number' ? ev.confidence : score,
      caption: ev.description || ev.caption || ev.top_action || `Event Proposal #${idx + 1}`,
      action_label: ev.top_action || ev.action_label || ev.dominant_action,
      observed_objects: Array.isArray(ev.observed_objects) ? ev.observed_objects : [],
      provenance: Array.isArray(ev.source_models)
        ? ev.source_models.join(' + ')
        : ev.provenance || 'feature_01_automatic_event_timeline_v8',
    };
  });
}

export function normalizeObjectTracks(
  envelope: HardenedExecutionEnvelope | null
): ObjectTrack[] {
  const raw: any[] =
    envelope?.orchestrator_result?.feature_outputs?.['05']?.tracks || [];
  return raw.map((tr, idx) => {
    const rawHist: any[] = Array.isArray(tr.bbox_history)
      ? tr.bbox_history
      : Array.isArray(tr.observations)
      ? tr.observations
      : [];

    const observations: TrackObservation[] = rawHist.map((o) => ({
      frame_index: o.frame_id ?? o.frame_index,
      timestamp:
        typeof o.timestamp_seconds === 'number'
          ? o.timestamp_seconds
          : typeof o.timestamp === 'number'
          ? o.timestamp
          : undefined,
      bbox_xyxy: Array.isArray(o.bbox_xyxy) ? o.bbox_xyxy : undefined,
      confidence: typeof o.confidence === 'number' ? o.confidence : undefined,
      class_name: tr.object_class || tr.class_name,
    }));

    return {
      ...tr,
      track_id: tr.track_id ?? `trk_${idx + 1}`,
      class_name: tr.object_class || tr.class_name || 'object',
      super_category: tr.super_category || 'common_object',
      start_sec:
        typeof tr.first_timestamp === 'number'
          ? tr.first_timestamp
          : typeof tr.start_sec === 'number'
          ? tr.start_sec
          : undefined,
      end_sec:
        typeof tr.last_timestamp === 'number'
          ? tr.last_timestamp
          : typeof tr.end_sec === 'number'
          ? tr.end_sec
          : undefined,
      mean_confidence:
        typeof tr.mean_detection_confidence === 'number'
          ? tr.mean_detection_confidence
          : typeof tr.track_confidence === 'number'
          ? tr.track_confidence
          : typeof tr.mean_confidence === 'number'
          ? tr.mean_confidence
          : undefined,
      status: tr.track_status || tr.status || 'ACTIVE',
      occlusion_gaps:
        typeof tr.occlusion_recoveries === 'number'
          ? tr.occlusion_recoveries
          : typeof tr.occlusion_gaps === 'number'
          ? tr.occlusion_gaps
          : 0,
      observations,
    };
  });
}

export function normalizeUnifiedGraph(
  envelope: HardenedExecutionEnvelope | null
): { nodes: GraphNodeData[]; edges: GraphEdgeData[] } {
  const g: any =
    envelope?.orchestrator_result?.cross_feature_reasoning?.unified_graph;
  if (!g) return { nodes: [], edges: [] };

  const rawNodes: any[] = Array.isArray(g.nodes)
    ? g.nodes
    : g.nodes && typeof g.nodes === 'object'
    ? Object.values(g.nodes)
    : [];

  const nodes: GraphNodeData[] = rawNodes.map((n, idx) => ({
    id: String(n.node_id ?? n.id ?? `node_${idx + 1}`),
    node_type: String(n.node_type || 'event'),
    label: String(n.label || n.node_id || n.id || `Node ${idx + 1}`),
    start_sec:
      typeof n.start_seconds === 'number'
        ? n.start_seconds
        : typeof n.start_sec === 'number'
        ? n.start_sec
        : undefined,
    end_sec:
      typeof n.end_seconds === 'number'
        ? n.end_seconds
        : typeof n.end_sec === 'number'
        ? n.end_sec
        : undefined,
    metadata: {
      ...(n.metadata || {}),
      source_features: n.source_features || [],
    },
  }));

  const rawEdges: any[] = Array.isArray(g.edges) ? g.edges : [];
  const edges: GraphEdgeData[] = rawEdges
    .map((e) => ({
      source: String(e.source_id ?? e.source ?? ''),
      target: String(e.target_id ?? e.target ?? ''),
      relation: String(e.relation || 'RELATED'),
      confidence: typeof e.confidence === 'number' ? e.confidence : undefined,
      is_verified: Boolean(e.is_verified),
      evidence_ref: e.source_feature ? `F${e.source_feature}` : e.evidence_ref,
    }))
    .filter((e) => e.source && e.target);

  return { nodes, edges };
}

export function normalizeFusedEvidence(
  envelope: HardenedExecutionEnvelope | null
): EvidenceItem[] {
  const ef: any =
    envelope?.orchestrator_result?.cross_feature_reasoning?.evidence_fusion;
  if (!ef) return [];

  const buckets: any[] = [
    ...(Array.isArray(ef.supporting_evidence) ? ef.supporting_evidence : []),
    ...(Array.isArray(ef.potential_counter_signals) ? ef.potential_counter_signals : []),
    ...(Array.isArray(ef.verified_contradictions) ? ef.verified_contradictions : []),
    ...(Array.isArray(ef.neutral_context) ? ef.neutral_context : []),
    ...(Array.isArray(ef.fused_evidence) ? ef.fused_evidence : []),
  ];

  return buckets.map((e, idx) => ({
    ...e,
    evidence_id: String(e.evidence_id || `evi_${idx + 1}`),
    source_feature: e.source_feature ? `F${String(e.source_feature).replace(/^F/i, '')}` : 'Pipeline',
    start_sec:
      typeof e.start_seconds === 'number'
        ? e.start_seconds
        : typeof e.start_sec === 'number'
        ? e.start_sec
        : undefined,
    end_sec:
      typeof e.end_seconds === 'number'
        ? e.end_seconds
        : typeof e.end_sec === 'number'
        ? e.end_sec
        : undefined,
    score:
      typeof e.model_confidence === 'number'
        ? e.model_confidence
        : typeof e.score === 'number'
        ? e.score
        : undefined,
    polarity: String(e.polarity || e.category || 'CANDIDATE'),
    description: String(e.summary || e.description || e.rationale || 'Evidence candidate'),
    is_verified: Boolean(e.is_verified && !e.requires_human_verification),
  }));
}

export function normalizePersonMetrics(
  envelope: HardenedExecutionEnvelope | null,
  objectTracks: ObjectTrack[],
  currentTime: number
): PersonCountingMetrics {
  const orch: any = envelope?.orchestrator_result;
  const f05: any = orch?.feature_outputs?.['05'] || {};
  const diag: any = orch?.perception_diagnostics || {};
  const pm: any = f05?.person_metrics || diag?.person_metrics || {};
  const trkDiag: any = f05?.tracking_diagnostics || diag?.tracking_diagnostics || {};

  const personTracks = objectTracks.filter(
    (t) =>
      String(t.class_name || '').toLowerCase() === 'person' ||
      String(t.super_category || '').toLowerCase() === 'person'
  );

  // Dynamic (B) Active Person Tracks at current playhead timestamp
  const activePersonTracksNow = personTracks.filter((pt) => {
    const s = typeof pt.start_sec === 'number' ? pt.start_sec : 0;
    const e = typeof pt.end_sec === 'number' ? pt.end_sec : s;
    return currentTime >= s - 0.35 && currentTime <= e + 0.35;
  }).length;

  const fallbackDets = personTracks.reduce(
    (acc, pt) => acc + (pt.observations?.length ?? 0),
    0
  );

  // Fallback max simultaneous calculation across observation timestamps if backend metric absent
  let fallbackMaxSimul = personTracks.length > 0 ? 1 : 0;
  if (typeof pm.max_simultaneous_person_tracks !== 'number' && personTracks.length > 1) {
    const allTs = new Set<number>();
    for (const pt of personTracks) {
      for (const o of pt.observations || []) {
        if (typeof o.timestamp === 'number') allTs.add(o.timestamp);
      }
    }
    for (const ts of allTs) {
      const cnt = personTracks.filter((pt) => {
        const s = typeof pt.start_sec === 'number' ? pt.start_sec : 0;
        const e = typeof pt.end_sec === 'number' ? pt.end_sec : s;
        return ts >= s - 0.05 && ts <= e + 0.05;
      }).length;
      if (cnt > fallbackMaxSimul) fallbackMaxSimul = cnt;
    }
  }

  const quarantined: Array<Record<string, any>> = Array.isArray(
    f05?.quarantined_low_confidence_detections
  )
    ? f05.quarantined_low_confidence_detections
    : Array.isArray(diag?.quarantined_low_confidence_detections)
    ? diag.quarantined_low_confidence_detections
    : [];

  const unconfirmedSingle: Array<Record<string, any>> = Array.isArray(
    trkDiag?.unconfirmed_single_frame_tracks
  )
    ? trkDiag.unconfirmed_single_frame_tracks
    : [];

  const potentialDups: Array<Record<string, any>> = Array.isArray(
    trkDiag?.potential_duplicate_tracks
  )
    ? trkDiag.potential_duplicate_tracks
    : [];

  const nativeRes: [number, number] | null =
    Array.isArray(diag?.native_resolution) && diag.native_resolution.length === 2
      ? [Number(diag.native_resolution[0]), Number(diag.native_resolution[1])]
      : null;

  return {
    personDetectionsTotal:
      typeof pm.person_detections_total === 'number'
        ? pm.person_detections_total
        : fallbackDets,
    activePersonTracksNow,
    uniquePersonTrackIds:
      typeof pm.unique_person_track_ids === 'number'
        ? pm.unique_person_track_ids
        : personTracks.length,
    personTrackIdList: Array.isArray(pm.person_track_id_list)
      ? pm.person_track_id_list.map(String)
      : personTracks.map((t) => String(t.track_id)),
    maxSimultaneousPersonTracks:
      typeof pm.max_simultaneous_person_tracks === 'number'
        ? pm.max_simultaneous_person_tracks
        : fallbackMaxSimul,
    trackFragmentationCount:
      typeof pm.track_fragmentation_count === 'number'
        ? pm.track_fragmentation_count
        : potentialDups.length,
    quarantinedDetectionsCount: quarantined.length,
    quarantinedDetections: quarantined,
    unconfirmedSingleFrameTracks: unconfirmedSingle,
    potentialDuplicateTracks: potentialDups,
    nativeResolution: nativeRes,
  };
}
