"""
Feature 13 — F12 Intelligent Chatbot Integration (Sequential 8 GB VRAM Safe).

Reuses the EXISTING F12 Qwen3-1.7B runner via UnifiedGPUOrchestrator — never loads
a second copy of Qwen and never runs concurrently with perception or MARS stages.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from feature_13_rag.schemas import RetrievedEvidence


def build_deterministic_rag_answer(
    query: str,
    retrieved: List[RetrievedEvidence],
    language: str = "en",
) -> Tuple[str, str]:
    """Generate a strictly grounded direct answer + detailed explanation from retrieved chunks."""
    bn = language == "bn"
    if not retrieved:
        if bn:
            return (
                "এই প্রশ্নের জন্য ইনডেক্সকৃত ভিডিও প্রমাণ পর্যাপ্ত নয় (INSUFFICIENT_EVIDENCE)।",
                "নির্বাচিত ভিডিওর SQLite ইনডেক্সে এই প্রশ্নের সাথে প্রাসঙ্গিক কোনো প্রমাণ পাওয়া যায়নি। অনুগ্রহ করে নিশ্চিত করুন যে ভিডিওটি বিশ্লেষণ ও ইনডেক্স করা হয়েছে।",
            )
        return (
            f"INSUFFICIENT_EVIDENCE: No relevant indexed evidence was retrieved for '{query}'.",
            "The SQLite Evidence-RAG store returned zero chunks above the relevance threshold for this video. Ensure the video has been analyzed and indexed, or try a broader query.",
        )

    top = retrieved[0].chunk
    span_top = (
        f"{top.start_timestamp:.1f}s–{top.end_timestamp:.1f}s"
        if top.start_timestamp is not None and top.end_timestamp is not None
        else ("সময়সীমা অনুপলব্ধ" if bn else "timestamp unavailable")
    )

    if bn:
        direct = (
            f"ইনডেক্সকৃত প্রমাণ অনুযায়ী ({len(retrieved)}টি প্রাসঙ্গিক অংশ, শীর্ষ উৎস F{top.feature_id}, {span_top}): "
            f"{top.description}।"
        )
        lines = [f"প্রশ্ন: {query}", f"মোট পুনরুদ্ধারকৃত প্রমাণ: {len(retrieved)}টি (হাইব্রিড MiniLM + FTS5 অনুসন্ধান):"]
        for i, r in enumerate(retrieved, start=1):
            c = r.chunk
            sp = (
                f"{c.start_timestamp:.1f}s–{c.end_timestamp:.1f}s"
                if c.start_timestamp is not None and c.end_timestamp is not None
                else "সময়সীমা অনুপলব্ধ"
            )
            lines.append(
                f"{i}. [F{c.feature_id} | {sp} | sim={r.combined_score:.2f}] {c.description} ({c.verification_status})"
            )
        return direct, "\n".join(lines)

    direct = (
        f"Based on {len(retrieved)} retrieved evidence item(s) (top match from Feature {top.feature_id} at {span_top}): "
        f"{top.description}"
    )
    lines = [
        f"Query: {query}",
        f"Retrieved {len(retrieved)} grounded evidence chunk(s) via hybrid CPU MiniLM + SQLite FTS5 search:",
    ]
    for i, r in enumerate(retrieved, start=1):
        c = r.chunk
        sp = (
            f"{c.start_timestamp:.1f}s–{c.end_timestamp:.1f}s"
            if c.start_timestamp is not None and c.end_timestamp is not None
            else "timestamp unavailable"
        )
        lines.append(
            f"{i}. [F{c.feature_id} | {sp} | sim={r.combined_score:.2f} | {c.verification_status}] "
            f"{c.description} (Provenance: {c.model_provenance})"
        )
    return direct, "\n".join(lines)


def generate_with_existing_f12(
    query: str,
    context_payload: Dict[str, Any],
    retrieved: List[RetrievedEvidence],
    language: str = "en",
    use_live_llm: bool = False,
    existing_chatbot_adapter: Optional[Any] = None,
) -> Tuple[str, str, str]:
    """
    Generate RAG answer reusing the EXISTING F12 Qwen3-1.7B adapter when use_live_llm=True.
    Returns (direct_answer, detailed_explanation, generator_backend_name).
    """
    det_direct, det_detail = build_deterministic_rag_answer(query, retrieved, language)

    if use_live_llm and existing_chatbot_adapter is not None and retrieved:
        runner = getattr(existing_chatbot_adapter, "_runner", None)
        gpu_orch = getattr(existing_chatbot_adapter, "gpu_orch", None)
        if runner is not None and gpu_orch is not None:
            avail, _ = runner.is_available()
            if avail:
                gpu_orch.acquire_stage("chatbot_qwen")
                gpu_orch.register_unloader("chatbot_qwen", runner.unload)
                try:
                    reply_text, _ = runner.generate_reply(
                        question=query,
                        analysis_payload=context_payload,
                        max_new_tokens=220,
                    )
                    if reply_text and reply_text.strip():
                        return reply_text.strip(), det_detail, "f12_qwen3_1_7b_qlora_4bit_rag"
                except Exception:
                    pass
                finally:
                    runner.unload()
                    gpu_orch.release_stage("chatbot_qwen")

    return det_direct, det_detail, "f13_grounded_synthesizer_cpu"
