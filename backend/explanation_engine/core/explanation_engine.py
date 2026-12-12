"""
Part 5 — Main SceneMindXExplanationEngine Orchestrator.

Pipeline:
  USER QUESTION -> QUERY UNDERSTANDING -> FEATURE OUTPUT NORMALIZATION ->
  EVIDENCE VALIDATION -> DUPLICATE EVENT REMOVAL -> CONTEXT CONSTRUCTION ->
  PRETRAINED EXPLANATION LLM (Qwen3-4B-Instruct-2507 / Ollama / External) ->
  CLAIM VERIFICATION -> BILINGUAL NATURAL RESPONSE (+ Conversation Memory)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from core.bilingual_engine import detect_query_language
from core.context_builder import build_llm_messages
from core.conversation_memory import ConversationMemoryStore
from core.query_understanding import understand_query
from core.response_planner import build_grounded_fallback_response
from grounding.claim_verifier import verify_explanation_claims
from grounding.duplicate_remover import deduplicate_events
from grounding.evidence_normalizer import normalize_evidence_packet
from grounding.evidence_validator import validate_evidence_packet
from models.model_loader import ExplanationModelLoader
from models.model_registry import ExplanationModelRegistry

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)
_PARTIAL_DIRECT_RE = re.compile(r'"direct_answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)
_PARTIAL_SUMMARY_RE = re.compile(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = _JSON_BLOCK_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Graceful extraction if LLM JSON output hit max_new_tokens before closing brace
    dm = _PARTIAL_DIRECT_RE.search(text)
    if dm:
        sm = _PARTIAL_SUMMARY_RE.search(text)
        direct_val = json.loads(f'"{dm.group(1)}"')
        summary_val = json.loads(f'"{sm.group(1)}"') if sm else direct_val
        return {"direct_answer": direct_val, "summary": summary_val}
    return None


class SceneMindXExplanationEngine:
    """Independent pretrained LLM explanation brain for SceneMindX."""

    def __init__(
        self,
        prefer_provider: str = "auto",
        auto_unload_gpu: bool = True,
    ) -> None:
        self.registry = ExplanationModelRegistry()
        self.loader = ExplanationModelLoader(prefer_provider=prefer_provider)
        self.memory = ConversationMemoryStore(ttl_seconds=3600.0)
        self.auto_unload_gpu = auto_unload_gpu

    def explain(
        self,
        raw_analysis_payload: Dict[str, Any],
        user_query: str,
        session_id: str = "default_session",
        video_id: Optional[str] = None,
        explicit_language: Optional[str] = None,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        # 1. Language detection (English, Bengali, Banglish)
        lang_info = detect_query_language(user_query, explicit_language)
        resp_lang = lang_info["response_language"]

        # 2. Structured evidence normalization
        packet = normalize_evidence_packet(
            raw_payload=raw_analysis_payload,
            user_query=user_query,
            response_language=resp_lang,
            video_id_override=video_id,
        )
        resolved_vid = packet["video_id"]

        # 3. Video-isolated session memory
        mem = self.memory.get_or_reset_for_video(session_id, resolved_vid, resp_lang)

        # 4. Query understanding (12 intents + follow-up / ordinal resolution)
        query_info = understand_query(user_query, has_prior_turn=len(mem.turns) > 0)

        # 5. Evidence validation & critical zero-evidence guard
        ev_val = validate_evidence_packet(packet)
        honest_status = ev_val["honest_evidence_status"]

        # 6. Semantic + temporal duplicate event removal
        consolidated_events, dedup_stats = deduplicate_events(packet["events"])

        # 7. Context construction & pretrained LLM generation (Stage A)
        response_dict: Optional[Dict[str, Any]] = None
        provider_meta: Dict[str, Any] = {"provider": "deterministic_grounded_fallback", "model_id": "rule_planner_v1"}
        fallback_reason: Optional[str] = None

        if use_llm:
            messages = build_llm_messages(
                packet=packet,
                consolidated_events=consolidated_events,
                dedup_stats=dedup_stats,
                query_info=query_info,
                honest_status=honest_status,
                memory=mem,
            )
            llm_out = self.loader.generate(messages, auto_unload=self.auto_unload_gpu)
            if llm_out is not None:
                raw_text, meta = llm_out
                parsed = _extract_json_object(raw_text)
                if parsed and parsed.get("direct_answer"):
                    # 8. Stage B: Deterministic claim verification
                    claim_audit = verify_explanation_claims(parsed, packet)
                    if claim_audit["passed"]:
                        response_dict = parsed
                        provider_meta = meta
                    else:
                        fallback_reason = f"ClaimVerifier rejected LLM output: {claim_audit['violations']}"
                else:
                    # Wrap natural non-JSON LLM text safely and verify it!
                    wrapped = build_grounded_fallback_response(
                        packet, consolidated_events, dedup_stats, query_info, honest_status, mem
                    )
                    if raw_text and len(raw_text.strip()) >= 12:
                        wrapped["direct_answer"] = raw_text.strip()
                        wrapped["summary"] = raw_text.strip()[:300]
                        claim_audit = verify_explanation_claims(wrapped, packet)
                        if claim_audit["passed"]:
                            response_dict = wrapped
                            provider_meta = meta
                        else:
                            fallback_reason = f"ClaimVerifier rejected free-text LLM output: {claim_audit['violations']}"
            else:
                fallback_reason = "No local/external LLM provider available at call time."

        # 9. Deterministic grounded fallback if LLM unavailable or rejected
        if response_dict is None:
            response_dict = build_grounded_fallback_response(
                packet, consolidated_events, dedup_stats, query_info, honest_status, mem
            )
            claim_audit = verify_explanation_claims(response_dict, packet)

        # Ensure required keys exist cleanly
        response_dict.setdefault("answer_language", resp_lang)
        response_dict["evidence_status"] = honest_status

        # 10. Update strict video-isolated conversation memory
        focused_eid = None
        if query_info["referenced_event_index"] is not None and consolidated_events:
            try:
                focused_eid = consolidated_events[query_info["referenced_event_index"]]["event_id"]
            except IndexError:
                focused_eid = consolidated_events[-1]["event_id"]
        elif consolidated_events:
            focused_eid = consolidated_events[0]["event_id"]

        self.memory.record_turn(
            session_id=session_id,
            video_id=resolved_vid,
            user_query=user_query,
            assistant_answer=str(response_dict.get("direct_answer") or ""),
            intent=query_info["intent"],
            language=resp_lang,
            referenced_event_id=focused_eid,
            events_snapshot=consolidated_events,
        )

        return {
            "video_id": resolved_vid,
            "session_id": session_id,
            "query_understanding": query_info,
            "language_detection": lang_info,
            "deduplication": dedup_stats,
            "consolidated_events": consolidated_events,
            "evidence_validation": ev_val,
            "claim_verification": claim_audit,
            "provider": provider_meta,
            "fallback_reason": fallback_reason,
            "explanation": response_dict,
        }

    def unload_model(self) -> Dict[str, Any]:
        return self.loader.unload()
