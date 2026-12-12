/**
 * Centralized SceneMindX Phase 7 API Client.
 * Connects strictly to the real PreWebHardenedAPI FastAPI wrapper (/api/v1/*).
 */

import type {
  FeatureModelSpec,
  HardenedExecutionEnvelope,
  ResearchAnnotationQueueResponse,
  SystemHealthResponse,
  UploadedVideoRecord,
} from '../types/scenemindx';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '';
export const ALLOWED_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.webm'];
export const MAX_UPLOAD_BYTES = 500 * 1024 * 1024; // 500 MiB (matches PreWebHardenedAPI)
const DEFAULT_TIMEOUT_MS = 180_000; // 180s (matches PreWebHardenedAPI.DEFAULT_TIMEOUT_SECONDS)

export interface ClientConfig {
  tenantId: string;
  bearerToken?: string;
}

let clientConfig: ClientConfig = {
  tenantId: 'default_tenant',
  bearerToken: '',
};

export function setClientConfig(next: Partial<ClientConfig>) {
  clientConfig = { ...clientConfig, ...next };
}

export function getClientConfig(): ClientConfig {
  return { ...clientConfig };
}

function buildHeaders(json = true): Record<string, string> {
  const headers: Record<string, string> = {
    'X-Tenant-ID': clientConfig.tenantId || 'default_tenant',
  };
  if (json) headers['Content-Type'] = 'application/json';
  if (clientConfig.bearerToken?.trim()) {
    headers['Authorization'] = `Bearer ${clientConfig.bearerToken.trim()}`;
  }
  return headers;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs = DEFAULT_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: controller.signal,
    });
    const text = await res.text();
    const data = text ? JSON.parse(text) : {};
    if (!res.ok) {
      const detail =
        data?.detail || data?.error || `HTTP ${res.status} ${res.statusText}`;
      throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    }
    return data as T;
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s.`);
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export function validateVideoFileClient(file: File): string | null {
  const name = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext));
  if (!hasAllowedExt) {
    return `Unsupported file type. Allowed formats: ${ALLOWED_EXTENSIONS.join(', ')}`;
  }
  if (file.size <= 0) {
    return 'Selected file is empty (0 bytes).';
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File exceeds the 500 MiB upload limit (${(file.size / 1024 / 1024).toFixed(1)} MiB).`;
  }
  return null;
}

export function getVideoStreamUrl(videoRef: string): string {
  const tid = encodeURIComponent(clientConfig.tenantId || 'default_tenant');
  return `${API_BASE}/api/v1/video/${encodeURIComponent(videoRef)}/stream?tenant_id=${tid}`;
}

export const sceneMindApi = {
  getHealth: () =>
    requestJson<SystemHealthResponse>('/api/v1/system/health', { method: 'GET' }, 15_000),

  getModelRegistry: () =>
    requestJson<{ status_code: number; features: FeatureModelSpec[] }>(
      '/api/v1/models/registry',
      { method: 'GET' },
      15_000
    ),

  listVideos: () =>
    requestJson<{ status_code: number; videos: UploadedVideoRecord[] }>(
      '/api/v1/videos',
      { method: 'GET', headers: buildHeaders(false) },
      15_000
    ),

  uploadVideo: async (file: File) => {
    const validationErr = validateVideoFileClient(file);
    if (validationErr) throw new Error(validationErr);
    const form = new FormData();
    form.append('file', file);
    return requestJson<{ status_code: number; video: UploadedVideoRecord }>(
      '/api/v1/video/upload',
      {
        method: 'POST',
        headers: buildHeaders(false),
        body: form,
      },
      120_000
    );
  },

  analyzeVideo: (videoRef: string, maxSampledFrames = 16) =>
    requestJson<{
      status_code: number;
      job_id: string;
      video_ref: string;
      data: HardenedExecutionEnvelope;
    }>('/api/v1/video/analyze', {
      method: 'POST',
      headers: buildHeaders(true),
      body: JSON.stringify({
        video_ref: videoRef,
        max_sampled_frames: maxSampledFrames,
      }),
    }),

  askVideo: (videoRef: string, question: string, useLiveLlm = false) =>
    requestJson<{
      status_code: number;
      job_id: string;
      video_ref: string;
      data: HardenedExecutionEnvelope;
    }>('/api/v1/video/ask', {
      method: 'POST',
      headers: buildHeaders(true),
      body: JSON.stringify({
        video_ref: videoRef,
        question,
        use_live_llm: useLiveLlm,
      }),
    }),

  investigateHypothesis: (videoRef: string, hypothesis: string, question?: string) =>
    requestJson<{
      status_code: number;
      job_id: string;
      video_ref: string;
      data: HardenedExecutionEnvelope;
    }>('/api/v1/video/hypothesis', {
      method: 'POST',
      headers: buildHeaders(true),
      body: JSON.stringify({
        video_ref: videoRef,
        hypothesis,
        question: question || undefined,
      }),
    }),

  runManipulationForensics: (videoRef: string) =>
    requestJson<{
      status_code: number;
      job_id: string;
      video_ref: string;
      data: HardenedExecutionEnvelope;
    }>('/api/v1/video/manipulation', {
      method: 'POST',
      headers: buildHeaders(true),
      body: JSON.stringify({ video_ref: videoRef }),
    }),

  runFeatures: (
    videoRef: string,
    featureIds: string[],
    query = 'Analyze this video.',
    hypothesis?: string,
    useLiveLlm = false
  ) =>
    requestJson<{
      status_code: number;
      job_id: string;
      video_ref: string;
      data: HardenedExecutionEnvelope;
    }>('/api/v1/video/features', {
      method: 'POST',
      headers: buildHeaders(true),
      body: JSON.stringify({
        video_ref: videoRef,
        feature_ids: featureIds,
        query,
        hypothesis: hypothesis || undefined,
        use_live_llm: useLiveLlm,
      }),
    }),

  getVideoEvidence: (videoId: string) =>
    requestJson<{ status_code: number; video_id: string; evidence: unknown[] }>(
      `/api/v1/video/${encodeURIComponent(videoId)}/evidence`,
      { method: 'GET', headers: buildHeaders(false) },
      15_000
    ),

  releaseGpu: () =>
    requestJson<{ status_code: number; gpu_state: Record<string, unknown> }>(
      '/api/v1/system/release-gpu',
      { method: 'POST', headers: buildHeaders(true) },
      15_000
    ),

  getResearchAnnotationQueue: (limit = 101) =>
    requestJson<ResearchAnnotationQueueResponse>(
      `/api/v1/research/annotation-queue?limit=${limit}`,
      { method: 'GET' },
      15_000
    ),

  getResearchReports: () =>
    requestJson<Record<string, any>>(
      '/api/v1/research/reports',
      { method: 'GET' },
      15_000
    ),

  explainAnalysis: (params: {
    video_id: string;
    question?: string;
    language: 'en' | 'bn';
    mode: 'QUICK_EXPLANATION' | 'DETAILED_INVESTIGATION';
    focus_event_id?: string | null;
    focus_track_id?: string | null;
    analysis_payload?: unknown;
  }) =>
    requestJson<{ status_code: number; explanation: any }>(
      '/api/v1/explain',
      {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify(params),
      },
      30_000
    ),

  generateIndependentExplanation: (params: {
    video_id: string;
    user_query: string;
    session_id?: string;
    explicit_language?: 'en' | 'bn';
    use_llm?: boolean;
    analysis_payload?: unknown;
  }) =>
    requestJson<{ status_code: number; data: any }>(
      '/api/v1/explanation/generate',
      {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify(params),
      },
      120_000
    ),

  getExplanationHealth: () =>
    requestJson<Record<string, any>>(
      '/api/v1/explanation/health',
      { method: 'GET' },
      10_000
    ),

  // Feature 13 — Evidence-RAG Endpoints (/api/v1/rag/*)
  ragHealth: () =>
    requestJson<Record<string, any>>('/api/v1/rag/health', { method: 'GET' }, 10_000),

  ragStats: (videoId?: string) =>
    requestJson<{ status_code: number; stats: Record<string, any> }>(
      videoId ? `/api/v1/rag/stats?video_id=${encodeURIComponent(videoId)}` : '/api/v1/rag/stats',
      { method: 'GET', headers: buildHeaders(false) },
      15_000
    ),

  ragIndexVideo: (videoId: string, reindex = false, analysisPayload?: unknown) =>
    requestJson<{ status_code: number; index: Record<string, any> }>(
      '/api/v1/rag/index',
      {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify({
          video_id: videoId,
          reindex,
          analysis_payload: analysisPayload || undefined,
        }),
      },
      60_000
    ),

  ragSearch: (params: {
    query: string;
    video_id?: string;
    feature_id?: string;
    top_k?: number;
    min_score?: number;
    include_forensics?: boolean;
  }) =>
    requestJson<{
      status_code: number;
      query: string;
      total_results: number;
      bilingual_retrieval_note?: string | null;
      results: Array<{
        chunk: Record<string, any>;
        vector_score: number;
        keyword_score: number;
        combined_score: number;
      }>;
    }>(
      '/api/v1/rag/search',
      {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify(params),
      },
      30_000
    ),

  ragAsk: (params: {
    query: string;
    video_id: string;
    mode?: 'standard' | 'evidence_rag';
    language?: 'en' | 'bn';
    top_k?: number;
    include_forensics?: boolean;
    use_live_llm?: boolean;
  }) =>
    requestJson<{ status_code: number; data: Record<string, any> }>(
      '/api/v1/rag/ask',
      {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify(params),
      },
      120_000
    ),

  ragDeleteVideo: (videoId: string) =>
    requestJson<{ status_code: number; video_id: string; deleted_chunks: number }>(
      `/api/v1/rag/videos/${encodeURIComponent(videoId)}`,
      { method: 'DELETE', headers: buildHeaders(false) },
      15_000
    ),
};
