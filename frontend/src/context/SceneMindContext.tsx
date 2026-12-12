import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { sceneMindApi } from '../services/api';
import {
  normalizeFusedEvidence,
  normalizeObjectTracks,
  normalizePersonMetrics,
  normalizeTimelineEvents,
  normalizeUnifiedGraph,
} from '../utils/normalizers';
import type {
  ChatTurn,
  EvidenceItem,
  FeatureModelSpec,
  GraphEdgeData,
  GraphNodeData,
  HardenedExecutionEnvelope,
  NavSectionId,
  ObjectTrack,
  PersonCountingMetrics,
  ResearchAnnotationQueueResponse,
  SystemHealthResponse,
  TimelineEvent,
  UploadedVideoRecord,
} from '../types/scenemindx';

interface SceneMindContextValue {
  activeNav: NavSectionId;
  setActiveNav: (nav: NavSectionId) => void;
  sidebarCollapsed: boolean;
  setSidebarCollapsed: React.Dispatch<React.SetStateAction<boolean>>;
  assistantOpen: boolean;
  setAssistantOpen: React.Dispatch<React.SetStateAction<boolean>>;

  // Backend status & registry
  health: SystemHealthResponse | null;
  backendOnline: boolean;
  modelSpecs: FeatureModelSpec[];
  researchQueue: ResearchAnnotationQueueResponse | null;
  researchReports: Record<string, any> | null;
  refreshSystemState: () => Promise<void>;

  // Video library & active video
  videos: UploadedVideoRecord[];
  activeVideo: UploadedVideoRecord | null;
  setActiveVideo: (video: UploadedVideoRecord | null) => void;
  uploadAndSelectVideo: (file: File) => Promise<UploadedVideoRecord>;

  // Real analysis state
  analysisEnvelope: HardenedExecutionEnvelope | null;
  marsEnvelope: HardenedExecutionEnvelope | null;
  hdeapEnvelope: HardenedExecutionEnvelope | null;
  isProcessing: boolean;
  processingLabel: string;
  lastError: string | null;
  clearError: () => void;

  // Actions
  runFullAnalysis: (maxSampledFrames?: number) => Promise<void>;
  runHypothesisInvestigation: (hypothesis: string, question?: string) => Promise<void>;
  runManipulationScan: () => Promise<void>;
  runSpecificFeatures: (featureIds: string[], query?: string) => Promise<void>;
  sendChatMessage: (question: string, useLiveLlm?: boolean) => Promise<void>;
  releaseGpuMemory: () => Promise<void>;

  // Independent Explanation Engine state
  explanation: any | null;
  isExplaining: boolean;
  explanationLang: 'en' | 'bn';
  setExplanationLang: (l: 'en' | 'bn') => void;
  explanationMode: 'QUICK_EXPLANATION' | 'DETAILED_INVESTIGATION';
  setExplanationMode: (m: 'QUICK_EXPLANATION' | 'DETAILED_INVESTIGATION') => void;
  requestExplanation: (opts?: {
    question?: string;
    language?: 'en' | 'bn';
    mode?: 'QUICK_EXPLANATION' | 'DETAILED_INVESTIGATION';
    focusEventId?: string | null;
    focusTrackId?: string | null;
  }) => Promise<void>;

  // Interconnected selection state
  currentTime: number;
  setCurrentTime: (t: number) => void;
  seekRequest: number | null;
  requestSeek: (t: number) => void;
  selectedEventIndex: number | null;
  setSelectedEventIndex: (idx: number | null) => void;
  selectEvent: (idx: number) => void;
  selectedTrackId: string | number | null;
  setSelectedTrackId: (id: string | number | null) => void;
  selectTrack: (trackId: string | number) => void;
  selectedGraphNodeId: string | null;
  setSelectedGraphNodeId: (id: string | null) => void;

  // Normalized real arrays from backend
  timelineEvents: TimelineEvent[];
  objectTracks: ObjectTrack[];
  personMetrics: PersonCountingMetrics;
  unifiedGraph: { nodes: GraphNodeData[]; edges: GraphEdgeData[] };
  fusedEvidence: EvidenceItem[];
  chatTurns: ChatTurn[];
}

const SceneMindContext = createContext<SceneMindContextValue | null>(null);

export const SceneMindProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activeNav, setActiveNav] = useState<NavSectionId>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(true);

  const [health, setHealth] = useState<SystemHealthResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [modelSpecs, setModelSpecs] = useState<FeatureModelSpec[]>([]);
  const [researchQueue, setResearchQueue] = useState<ResearchAnnotationQueueResponse | null>(null);
  const [researchReports, setResearchReports] = useState<Record<string, any> | null>(null);

  const [videos, setVideos] = useState<UploadedVideoRecord[]>([]);
  const [activeVideo, setActiveVideo] = useState<UploadedVideoRecord | null>(null);

  const [analysisEnvelope, setAnalysisEnvelope] = useState<HardenedExecutionEnvelope | null>(null);
  const [marsEnvelope, setMarsEnvelope] = useState<HardenedExecutionEnvelope | null>(null);
  const [hdeapEnvelope, setHdeapEnvelope] = useState<HardenedExecutionEnvelope | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingLabel, setProcessingLabel] = useState('');
  const [lastError, setLastError] = useState<string | null>(null);

  const [explanation, setExplanation] = useState<any | null>(null);
  const [isExplaining, setIsExplaining] = useState(false);
  const [explanationLang, setExplanationLang] = useState<'en' | 'bn'>('en');
  const [explanationMode, setExplanationMode] = useState<'QUICK_EXPLANATION' | 'DETAILED_INVESTIGATION'>(
    'DETAILED_INVESTIGATION'
  );

  const [currentTime, setCurrentTime] = useState(0);
  const [seekRequest, setSeekRequest] = useState<number | null>(null);
  const [selectedEventIndex, setSelectedEventIndex] = useState<number | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<string | number | null>(null);
  const [selectedGraphNodeId, setSelectedGraphNodeId] = useState<string | null>(null);
  const [chatTurns, setChatTurns] = useState<ChatTurn[]>([]);

  const clearError = useCallback(() => setLastError(null), []);
  const requestSeek = useCallback((t: number) => {
    if (Number.isFinite(t) && t >= 0) {
      setSeekRequest(t + Math.random() * 1e-6); // ensure repeated clicks re-trigger seek
      setCurrentTime(t);
    }
  }, []);

  // Normalized real backend outputs (zero fabricated data!)
  const timelineEvents = useMemo(() => normalizeTimelineEvents(analysisEnvelope), [analysisEnvelope]);
  const objectTracks = useMemo(() => normalizeObjectTracks(analysisEnvelope), [analysisEnvelope]);
  const personMetrics = useMemo(
    () => normalizePersonMetrics(analysisEnvelope, objectTracks, currentTime),
    [analysisEnvelope, objectTracks, currentTime]
  );
  const unifiedGraph = useMemo(() => normalizeUnifiedGraph(analysisEnvelope), [analysisEnvelope]);
  const fusedEvidence = useMemo(() => normalizeFusedEvidence(analysisEnvelope), [analysisEnvelope]);

  const selectEvent = useCallback(
    (idx: number) => {
      setSelectedEventIndex(idx);
      const ev = timelineEvents[idx];
      if (!ev) return;
      if (typeof ev.start_sec === 'number') requestSeek(ev.start_sec);
      if (ev.event_id) setSelectedGraphNodeId(ev.event_id);
    },
    [timelineEvents, requestSeek]
  );

  const selectTrack = useCallback(
    (trackId: string | number) => {
      setSelectedTrackId(trackId);
      const tr = objectTracks.find((t) => String(t.track_id) === String(trackId));
      if (!tr) return;
      if (typeof tr.start_sec === 'number') requestSeek(tr.start_sec);
      setSelectedGraphNodeId(String(tr.track_id));
    },
    [objectTracks, requestSeek]
  );

  const refreshSystemState = useCallback(async () => {
    try {
      const [h, reg, vids, q, reps] = await Promise.all([
        sceneMindApi.getHealth(),
        sceneMindApi.getModelRegistry(),
        sceneMindApi.listVideos(),
        sceneMindApi.getResearchAnnotationQueue(101),
        sceneMindApi.getResearchReports(),
      ]);
      setHealth(h);
      setBackendOnline(true);
      setModelSpecs(reg.features || []);
      setVideos(vids.videos || []);
      setResearchQueue(q);
      setResearchReports(reps);
      if (!activeVideo && vids.videos?.length) {
        setActiveVideo(vids.videos[0]);
      }
    } catch {
      setBackendOnline(false);
    }
  }, [activeVideo]);

  useEffect(() => {
    void refreshSystemState();
  }, [refreshSystemState]);

  const requestExplanation = useCallback(
    async (opts?: {
      question?: string;
      language?: 'en' | 'bn';
      mode?: 'QUICK_EXPLANATION' | 'DETAILED_INVESTIGATION';
      focusEventId?: string | null;
      focusTrackId?: string | null;
    }) => {
      const env = analysisEnvelope || hdeapEnvelope || marsEnvelope;
      const vidId = env?.orchestrator_result?.video_id || activeVideo?.video_id || activeVideo?.video_ref;
      if (!vidId || !env) return;
      setIsExplaining(true);
      try {
        const res = await sceneMindApi.explainAnalysis({
          video_id: vidId,
          question: opts?.question,
          language: opts?.language ?? explanationLang,
          mode: opts?.mode ?? explanationMode,
          focus_event_id: opts?.focusEventId ?? null,
          focus_track_id: opts?.focusTrackId ?? null,
          analysis_payload: env,
        });
        setExplanation(res.explanation);
      } catch (err: unknown) {
        setLastError(err instanceof Error ? err.message : 'Explanation service error.');
      } finally {
        setIsExplaining(false);
      }
    },
    [analysisEnvelope, hdeapEnvelope, marsEnvelope, activeVideo, explanationLang, explanationMode]
  );

  // Auto-generate grounded explanation whenever fresh analysis completes or language/mode toggles
  useEffect(() => {
    if (analysisEnvelope?.status === 'OK') {
      void requestExplanation({ language: explanationLang, mode: explanationMode });
    }
  }, [analysisEnvelope, explanationLang, explanationMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const uploadAndSelectVideo = useCallback(async (file: File) => {
    setLastError(null);
    setIsProcessing(true);
    setProcessingLabel(`Validating & uploading ${file.name}...`);
    try {
      const res = await sceneMindApi.uploadVideo(file);
      const vid = res.video;
      setVideos((prev) => [vid, ...prev.filter((v) => v.video_ref !== vid.video_ref)]);
      setActiveVideo(vid);
      setAnalysisEnvelope(null);
      setMarsEnvelope(null);
      setHdeapEnvelope(null);
      setExplanation(null);
      setSelectedEventIndex(null);
      setSelectedTrackId(null);
      setSelectedGraphNodeId(null);
      setChatTurns([]);
      return vid;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Upload failed.';
      setLastError(msg);
      throw err;
    } finally {
      setIsProcessing(false);
      setProcessingLabel('');
    }
  }, []);

  const runFullAnalysis = useCallback(
    async (maxSampledFrames = 24) => {
      if (!activeVideo) {
        setLastError('Upload or select a video first.');
        return;
      }
      setLastError(null);
      setIsProcessing(true);
      setProcessingLabel('Running sequential GPU perception & 12-feature orchestration...');
      try {
        const res = await sceneMindApi.analyzeVideo(activeVideo.video_ref, maxSampledFrames);
        setAnalysisEnvelope(res.data);
        const orch = res.data.orchestrator_result;
        if (orch) {
          setActiveVideo((prev) =>
            prev
              ? {
                ...prev,
                video_id: orch.video_id,
                duration_seconds: orch.video_duration_seconds,
                analyzed: true,
              }
              : prev
          );
          if (orch.chatbot_response?.reply) {
            setChatTurns((prev) => [
              ...prev,
              {
                id: `turn_${Date.now()}`,
                role: 'assistant',
                content: orch.chatbot_response!.reply,
                timestamp: new Date().toLocaleTimeString(),
                language: orch.chatbot_response?.language || 'en',
                routedFeatures: orch.execution_plan?.selected_features,
              },
            ]);
          }
        }
        await refreshSystemState();
      } catch (err: unknown) {
        setLastError(err instanceof Error ? err.message : 'Full analysis failed.');
      } finally {
        setIsProcessing(false);
        setProcessingLabel('');
      }
    },
    [activeVideo, refreshSystemState]
  );

  const runHypothesisInvestigation = useCallback(
    async (hypothesis: string, question?: string) => {
      if (!activeVideo) {
        setLastError('Upload or select a video first.');
        return;
      }
      setLastError(null);
      setIsProcessing(true);
      setProcessingLabel('Running HDEAP (F10) hypothesis-driven evidence acquisition...');
      try {
        const res = await sceneMindApi.investigateHypothesis(
          activeVideo.video_ref,
          hypothesis,
          question
        );
        setHdeapEnvelope(res.data);
        if (!analysisEnvelope) setAnalysisEnvelope(res.data);
        await refreshSystemState();
      } catch (err: unknown) {
        setLastError(err instanceof Error ? err.message : 'HDEAP investigation failed.');
      } finally {
        setIsProcessing(false);
        setProcessingLabel('');
      }
    },
    [activeVideo, analysisEnvelope, refreshSystemState]
  );

  const runManipulationScan = useCallback(async () => {
    if (!activeVideo) {
      setLastError('Upload or select a video first.');
      return;
    }
    setLastError(null);
    setIsProcessing(true);
    setProcessingLabel('Running MARS FP16 ONNX (F11) partial manipulation localization...');
    try {
      const res = await sceneMindApi.runManipulationForensics(activeVideo.video_ref);
      setMarsEnvelope(res.data);
      await refreshSystemState();
    } catch (err: unknown) {
      setLastError(err instanceof Error ? err.message : 'MARS forensic scan failed.');
    } finally {
      setIsProcessing(false);
      setProcessingLabel('');
    }
  }, [activeVideo, refreshSystemState]);

  const runSpecificFeatures = useCallback(
    async (featureIds: string[], query = 'Analyze requested features.') => {
      if (!activeVideo) {
        setLastError('Upload or select a video first.');
        return;
      }
      setLastError(null);
      setIsProcessing(true);
      setProcessingLabel(`Executing Feature(s) ${featureIds.join(', ')}...`);
      try {
        const res = await sceneMindApi.runFeatures(activeVideo.video_ref, featureIds, query);
        setAnalysisEnvelope((prev) => {
          if (!prev?.orchestrator_result || !res.data.orchestrator_result) return res.data;
          return {
            ...res.data,
            orchestrator_result: {
              ...prev.orchestrator_result,
              ...res.data.orchestrator_result,
              feature_outputs: {
                ...prev.orchestrator_result.feature_outputs,
                ...res.data.orchestrator_result.feature_outputs,
              },
            },
          };
        });
        await refreshSystemState();
      } catch (err: unknown) {
        setLastError(err instanceof Error ? err.message : 'Feature execution failed.');
      } finally {
        setIsProcessing(false);
        setProcessingLabel('');
      }
    },
    [activeVideo, refreshSystemState]
  );

  const sendChatMessage = useCallback(
    async (question: string, useLiveLlm = false) => {
      if (!activeVideo) {
        setLastError('Upload or select a video first to query the AI Investigation Assistant.');
        return;
      }
      setChatTurns((prev) => [
        ...prev,
        {
          id: `u_${Date.now()}`,
          role: 'user',
          content: question,
          timestamp: new Date().toLocaleTimeString(),
        },
      ]);
      setLastError(null);
      setIsProcessing(true);
      setProcessingLabel(
        useLiveLlm
          ? 'Routing query & generating Qwen3-1.7B 4-bit response...'
          : 'Routing query & building grounded response...'
      );
      try {
        const res = await sceneMindApi.askVideo(activeVideo.video_ref, question, useLiveLlm);
        const env = res.data;
        const orch = env.orchestrator_result;
        if (!analysisEnvelope && orch) setAnalysisEnvelope(env);
        const replyText =
          orch?.chatbot_response?.reply ||
          env.message ||
          'No structured response returned by backend.';
        const normEvs = normalizeTimelineEvents(env);
        const ev0 = normEvs[0];
        setChatTurns((prev) => [
          ...prev,
          {
            id: `a_${Date.now()}`,
            role: 'assistant',
            content: replyText,
            timestamp: new Date().toLocaleTimeString(),
            language: orch?.chatbot_response?.language || orch?.execution_plan?.detected_language,
            routedFeatures: orch?.execution_plan?.selected_features,
            citations: orch?.chatbot_response?.citations,
            injectionDetected: env.injection_detected,
            clipPreview:
              ev0 && typeof ev0.start_sec === 'number' && typeof ev0.end_sec === 'number'
                ? {
                  startSec: ev0.start_sec,
                  endSec: ev0.end_sec,
                  label: ev0.caption || ev0.event_id || 'Event Proposal #1',
                }
                : undefined,
          },
        ]);
        // Also refresh independent Explanation Engine focused on this question
        void requestExplanation({ question });
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Assistant request failed.';
        setLastError(msg);
        setChatTurns((prev) => [
          ...prev,
          {
            id: `err_${Date.now()}`,
            role: 'assistant',
            content: `Error: ${msg}`,
            timestamp: new Date().toLocaleTimeString(),
          },
        ]);
      } finally {
        setIsProcessing(false);
        setProcessingLabel('');
      }
    },
    [activeVideo, analysisEnvelope, requestExplanation]
  );

  const releaseGpuMemory = useCallback(async () => {
    try {
      await sceneMindApi.releaseGpu();
      await refreshSystemState();
    } catch (err: unknown) {
      setLastError(err instanceof Error ? err.message : 'Failed to release GPU cache.');
    }
  }, [refreshSystemState]);

  return (
    <SceneMindContext.Provider
      value={{
        activeNav,
        setActiveNav,
        sidebarCollapsed,
        setSidebarCollapsed,
        assistantOpen,
        setAssistantOpen,
        health,
        backendOnline,
        modelSpecs,
        researchQueue,
        researchReports,
        refreshSystemState,
        videos,
        activeVideo,
        setActiveVideo,
        uploadAndSelectVideo,
        analysisEnvelope,
        marsEnvelope,
        hdeapEnvelope,
        isProcessing,
        processingLabel,
        lastError,
        clearError,
        runFullAnalysis,
        runHypothesisInvestigation,
        runManipulationScan,
        runSpecificFeatures,
        sendChatMessage,
        releaseGpuMemory,
        explanation,
        isExplaining,
        explanationLang,
        setExplanationLang,
        explanationMode,
        setExplanationMode,
        requestExplanation,
        currentTime,
        setCurrentTime,
        seekRequest,
        requestSeek,
        selectedEventIndex,
        setSelectedEventIndex,
        selectEvent,
        selectedTrackId,
        setSelectedTrackId,
        selectTrack,
        selectedGraphNodeId,
        setSelectedGraphNodeId,
        timelineEvents,
        objectTracks,
        personMetrics,
        unifiedGraph,
        fusedEvidence,
        chatTurns,
      }}
    >
      {children}
    </SceneMindContext.Provider>
  );
};

export function useSceneMind() {
  const ctx = useContext(SceneMindContext);
  if (!ctx) throw new Error('useSceneMind must be used inside SceneMindProvider');
  return ctx;
}
