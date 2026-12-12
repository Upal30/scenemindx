"""Builds compact, deduplicated, intent-aware prompt messages for the explanation LLM."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from config.settings import ENGINE_ROOT, MAX_CONTEXT_CHARS
from core.conversation_memory import SessionVideoMemory

_SYSTEM_PROMPT = (ENGINE_ROOT / "prompts" / "system_prompt.txt").read_text(encoding="utf-8")
_EN_PROMPT = (ENGINE_ROOT / "prompts" / "english_prompt.txt").read_text(encoding="utf-8")
_BN_PROMPT = (ENGINE_ROOT / "prompts" / "bengali_prompt.txt").read_text(encoding="utf-8")
_INV_PROMPT = (ENGINE_ROOT / "prompts" / "investigation_prompt.txt").read_text(encoding="utf-8")

RESPONSE_SCHEMA_INSTRUCTION = """Return ONLY a valid JSON object with these exact keys:
{
  "answer_language": "en or bn",
  "direct_answer": "Natural conversational answer directly addressing the user's question first",
  "summary": "Brief synthesis of relevant findings",
  "key_observations": ["List of grounded observations with real timestamps"],
  "timeline_explanation": ["Chronological notes if relevant"],
  "event_relationships": ["Actual graph/temporal relations if present"],
  "object_explanation": ["Tracked objects/tracks if relevant"],
  "supporting_evidence": ["Only genuine evidence candidates; empty if evidence_candidates_count is 0"],
  "uncertainties": ["Uncalibrated confidence / missing causal proof / unknown intent"],
  "limitations": ["Relevant SceneMindX model limitations"],
  "evidence_status": "Exact honest status from evidence packet",
  "follow_up_suggestion": "One helpful next question in the same language"
}"""


def build_llm_messages(
    packet: Dict[str, Any],
    consolidated_events: List[Dict[str, Any]],
    dedup_stats: Dict[str, Any],
    query_info: Dict[str, Any],
    honest_status: str,
    memory: SessionVideoMemory,
) -> List[Dict[str, str]]:
    lang = packet.get("response_language", "en")
    lang_prompt = _BN_PROMPT if lang == "bn" else _EN_PROMPT

    system_content = "\n\n".join(
        [
            _SYSTEM_PROMPT.strip(),
            lang_prompt.strip(),
            _INV_PROMPT.strip() if query_info["intent"] in {"HYPOTHESIS_INVESTIGATION", "VIDEO_MANIPULATION_ANALYSIS"} else "",
            RESPONSE_SCHEMA_INSTRUCTION,
        ]
    ).strip()

    compact_packet = {
        "video_id": packet["video_id"],
        "video_duration": packet["video_duration"],
        "user_query": packet["user_query"],
        "detected_intent": query_info["intent"],
        "referenced_event_index": query_info["referenced_event_index"],
        "asks_intention_or_why": query_info["asks_intention_or_why"],
        "honest_evidence_status": honest_status,
        "evidence_candidates_count": packet["evidence_candidates_count"],
        "deduplication_summary": dedup_stats,
        "consolidated_events": consolidated_events[:8],
        "objects_and_tracks": packet["objects"][:8],
        "graph_relations": packet["graph_relations"][:10],
        "event_chains": packet["event_chains"][:5],
        "hdeap_results": packet["hdeap_results"],
        "manipulation_results": packet["manipulation_results"],
        "confidence_information": packet["confidence_information"],
        "warnings": packet["warnings"],
        "prior_context": {
            "last_referenced_event_id": memory.last_referenced_event_id,
            "last_referenced_track_id": memory.last_referenced_track_id,
            "recent_turns": memory.turns[-3:],
        },
    }

    ctx_json = json.dumps(compact_packet, ensure_ascii=False)
    if len(ctx_json) > MAX_CONTEXT_CHARS:
        ctx_json = ctx_json[:MAX_CONTEXT_CHARS] + "...(truncated)"

    user_content = (
        f"User Question ({lang}): {packet['user_query']}\n\n"
        f"Structured SceneMindX Evidence Packet:\n{ctx_json}"
    )

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
