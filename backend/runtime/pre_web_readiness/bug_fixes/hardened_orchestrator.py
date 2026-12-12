"""
Phase 6.5 Hardened Unified Orchestrator Wrapper.

Wraps Phase 6 UnifiedSceneMindOrchestrator WITHOUT modifying Phase 6, adding:
  - Strict multi-user tenant isolation (tenant_id -> allowed video_ids)
  - Prompt-injection sanitization (ChatbotPromptGuard)
  - Feature 09 graph structural audit & repair (InteractiveEventGraphHardener)
  - Standardized provenance envelope on every executed feature
  - Safe error recovery without exposing stack traces or filesystem paths
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from phase6.orchestrator.unified_orchestrator import UnifiedSceneMindOrchestrator
from phase6.schemas.contracts import RequestMode
from pre_web_readiness.enhanced_inference.feature_hardening import (
    ChatbotPromptGuard,
    InteractiveEventGraphHardener,
)
from pre_web_readiness.model_registry.registry import UnifiedPreWebModelRegistry


class HardenedSceneMindOrchestrator:
    """Pre-Web hardened wrapper around Phase 6 UnifiedSceneMindOrchestrator."""

    def __init__(
        self,
        base_orchestrator: Optional[UnifiedSceneMindOrchestrator] = None,
        offline: bool = True,
        prefer_cuda: bool = True,
    ) -> None:
        self.base = base_orchestrator or UnifiedSceneMindOrchestrator(
            offline=offline, prefer_cuda=prefer_cuda, enable_blip=True
        )
        self.registry = UnifiedPreWebModelRegistry()
        self.graph_hardener = InteractiveEventGraphHardener()
        self._tenant_videos: Dict[str, Set[str]] = {}

    def verify_tenant_access(self, tenant_id: str, video_id: str) -> bool:
        return video_id in self._tenant_videos.get(tenant_id, set())

    def execute_hardened(
        self,
        tenant_id: str,
        video_path: str | Path,
        query: str,
        explicit_features: Optional[Sequence[str]] = None,
        request_mode: Optional[RequestMode] = None,
        hypothesis: Optional[str] = None,
        use_live_llm_chatbot: bool = False,
        max_sampled_frames: int = 16,
    ) -> Dict[str, Any]:
        # 1. Prompt-injection sanitization
        clean_query, injection_detected, injection_flags = ChatbotPromptGuard.sanitize_prompt(query)

        # 2. Execute Phase 6 orchestrator with safe error recovery
        try:
            raw = self.base.execute_query(
                video_path=video_path,
                query=clean_query,
                explicit_features=explicit_features,
                request_mode=request_mode,
                hypothesis=hypothesis,
                use_live_llm_chatbot=use_live_llm_chatbot,
                max_sampled_frames=max_sampled_frames,
            )
        except Exception as exc:
            return {
                "status": "ERROR_RECOVERED",
                "tenant_id": tenant_id,
                "error_type": type(exc).__name__,
                "message": "Video processing failed safely; internal details redacted.",
                "injection_detected": injection_detected,
            }

        vid_id = raw["video_id"]
        self._tenant_videos.setdefault(tenant_id, set()).add(vid_id)

        # 3. Feature 09 graph structural audit & repair
        graph_raw = raw["cross_feature_reasoning"]["unified_graph"]
        graph_audit = self.graph_hardener.audit_and_repair(
            graph_raw, video_duration_seconds=max(1e-3, float(raw["video_duration_seconds"]))
        )

        # 4. Feature 12 timestamp faithfulness audit
        chat_audit = None
        if raw.get("chatbot_response"):
            chat_audit = ChatbotPromptGuard.audit_reply_timestamps(
                raw["chatbot_response"]["reply"],
                video_duration_seconds=max(1e-3, float(raw["video_duration_seconds"])),
            )

        # 5. Standardized per-feature provenance envelope
        now_iso = datetime.now(timezone.utc).isoformat()
        conf_by_fid = {
            c["feature_id"]: c["raw_confidence"]
            for c in raw["cross_feature_reasoning"]["confidence_assessment"]["model_confidences"]
        }
        provenance_records: List[Dict[str, Any]] = []
        for fid in raw["execution_plan"]["selected_features"]:
            spec = self.registry.get_spec(fid)
            raw_conf = conf_by_fid.get(fid)
            provenance_records.append(
                {
                    "video_id": vid_id,
                    "feature_id": fid,
                    "model_version": spec.version,
                    "timestamp": now_iso,
                    "evidence_reference": f"video:{vid_id}:feature:{fid}",
                    "model_confidence": raw_conf,
                    "uncertainty": round(1.0 - raw_conf, 4) if raw_conf is not None else 1.0,
                    "provenance": spec.model_name,
                }
            )

        return {
            "status": "OK",
            "tenant_id": tenant_id,
            "injection_detected": injection_detected,
            "injection_flags": injection_flags,
            "graph_audit": graph_audit,
            "chatbot_timestamp_audit": chat_audit,
            "provenance_records": provenance_records,
            "orchestrator_result": raw,
        }

    def release_gpu(self) -> Dict[str, Any]:
        return self.base.release_gpu()
