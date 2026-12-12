"""
Phase 6 Feature 12 — Bilingual (English & Bengali) Evidence-Grounded Chatbot Adapter.

Integrates Qwen3-1.7B + QLoRA (4-bit NF4) via Phase 1 EnhancedChatbotRunner under
UnifiedGPUOrchestrator (exclusive stage 'chatbot_qwen' -> immediate unload).

Strict grounding rules:
  - Receives ONLY deterministic structured evidence (timestamps, events, tracks, chains,
    HDEAP items, and separate MARS indicators).
  - Never fabricates objects, actions, timestamps, or evidence.
  - Supports English, Bengali, and follow-up conversational history.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from inference.chatbot_v6_enhanced import EnhancedChatbotRunner
from phase6.gpu_orchestrator.gpu_orchestrator import UnifiedGPUOrchestrator
from phase6.schemas.contracts import QueryLanguage
from pretrained.registry import ModelRegistry


class UnifiedChatbotAdapter:
    """Evidence-grounded bilingual natural-language interface (Qwen3-1.7B + deterministic fallback)."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_orch: Optional[UnifiedGPUOrchestrator] = None,
        offline: bool = True,
        prefer_4bit: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.gpu_orch = gpu_orch or UnifiedGPUOrchestrator()
        self._runner = EnhancedChatbotRunner(
            registry=self.registry,
            gpu_manager=self.gpu_orch.gpu,
            offline=offline,
            prefer_4bit=prefer_4bit,
        )

    @staticmethod
    def _build_compact_evidence_payload(
        video_id: str,
        reasoning_output: Dict[str, Any],
    ) -> Dict[str, Any]:
        fused = reasoning_output.get("fused_evidence", {})
        conf = reasoning_output.get("confidence_assessment", {})
        return {
            "video_id": video_id,
            "fusion_status": fused.get("fusion_status"),
            "supporting_evidence": fused.get("supporting_evidence", [])[:6],
            "potential_counter_signals": fused.get("potential_counter_signals", [])[:3],
            "separate_manipulation_forensics": fused.get("separate_manipulation_forensics"),
            "reliability_band": conf.get("overall_reliability_band"),
            "uncertainty_reasons": conf.get("uncertainty_reasons", [])[:4],
        }

    @staticmethod
    def _deterministic_grounded_reply(
        question: str,
        language: QueryLanguage,
        payload: Dict[str, Any],
    ) -> str:
        sup = payload.get("supporting_evidence", [])
        counter = payload.get("potential_counter_signals", [])
        mars = payload.get("separate_manipulation_forensics")
        status = payload.get("fusion_status", "INSUFFICIENT_EVIDENCE")

        if language == QueryLanguage.BENGALI:
            if not sup and not mars:
                return (
                    "পর্যাপ্ত প্রমাণ পাওয়া যায়নি (INSUFFICIENT_EVIDENCE)। "
                    "ভিডিওর দৃশ্যমান প্রমাণের অভাবে নিশ্চিত উত্তর দেওয়া সম্ভব নয়।"
                )
            lines = [f"প্রমাণ-ভিত্তিক বিশ্লেষণ ({status}):"]
            for it in sup[:4]:
                lines.append(
                    f"- [{it['start_seconds']:.2f}s–{it['end_seconds']:.2f}s] "
                    f"(Feature {it['source_feature']}): {it['description']}"
                )
            if counter:
                lines.append("সম্ভাব্য বিপরীত সংকেত পাওয়া গেছে — মানুষের যাচাইকরণ প্রয়োজন।")
            if mars and mars.get("available"):
                lines.append(
                    f"ম্যানিপুলেশন সূচক (MARS, আলাদা ফরেনসিক সিগন্যাল): "
                    f"video_fake_probability={mars.get('video_fake_probability')} (এটি নিশ্চিত প্রমাণ নয়)।"
                )
            lines.append("দ্রষ্টব্য: সময়ের ক্রম বা সহ-অবস্থান কার্যকারণ প্রমাণ করে না।")
            return "\n".join(lines)

        if not sup and not mars:
            return (
                "INSUFFICIENT_EVIDENCE: Available video evidence is insufficient to answer "
                f"'{question}' reliably without fabricating observations."
            )
        lines = [f"Evidence-grounded summary ({status}):"]
        for it in sup[:4]:
            lines.append(
                f"- [{it['start_seconds']:.2f}s-{it['end_seconds']:.2f}s] "
                f"(Feature {it['source_feature']}): {it['description']}"
            )
        if counter:
            lines.append(
                f"- Note: {len(counter)} potential counter-signal(s) flagged for human verification."
            )
        if mars and mars.get("available"):
            lines.append(
                f"- Separate MARS manipulation indicator: video_fake_probability="
                f"{mars.get('video_fake_probability')} (forensic indicator only, not proof)."
            )
        lines.append(
            "Uncertainty note: Model confidences are uncalibrated, and temporal order does not prove causality."
        )
        return "\n".join(lines)

    def answer(
        self,
        video_id: str,
        question: str,
        language: QueryLanguage,
        reasoning_output: Dict[str, Any],
        history: Optional[List[Dict[str, str]]] = None,
        use_live_llm: bool = False,
        max_new_tokens: int = 220,
    ) -> Dict[str, Any]:
        payload = self._build_compact_evidence_payload(video_id, reasoning_output)
        cited_spans = [
            [e["start_seconds"], e["end_seconds"]]
            for e in payload.get("supporting_evidence", [])
        ]

        if use_live_llm:
            avail, _ = self._runner.is_available()
            if avail:
                self.gpu_orch.acquire_stage("chatbot_qwen")
                self.gpu_orch.register_unloader("chatbot_qwen", self._runner.unload)
                try:
                    reply_text, citation_check = self._runner.generate_reply(
                        question=question,
                        analysis_payload=payload,
                        history=history,
                        max_new_tokens=max_new_tokens,
                    )
                    return {
                        "backend": "qwen3_1_7b_qlora_4bit",
                        "language": language.value,
                        "reply": reply_text,
                        "cited_timestamps": cited_spans,
                        "citation_verification": (
                            citation_check.__dict__
                            if hasattr(citation_check, "__dict__")
                            else str(citation_check)
                        ),
                        "fusion_status": payload.get("fusion_status"),
                    }
                finally:
                    self._runner.unload()
                    self.gpu_orch.release_stage("chatbot_qwen")

        det_reply = self._deterministic_grounded_reply(question, language, payload)
        return {
            "backend": "deterministic_evidence_grounded_template",
            "language": language.value,
            "reply": det_reply,
            "cited_timestamps": cited_spans,
            "citation_verification": {"all_timestamps_grounded": True},
            "fusion_status": payload.get("fusion_status"),
        }
