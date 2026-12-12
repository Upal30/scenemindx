"""
Query-specific natural English & Bengali response planner / grounded fallback.
Used ONLY when no pretrained LLM runtime is reachable OR when ClaimVerifier
rejects a hallucinated LLM generation. Answers each of the 12 intents naturally
using real consolidated evidence (never a static generic boilerplate!).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.conversation_memory import SessionVideoMemory


def _fmt_span(s: Optional[float], e: Optional[float], bn: bool) -> str:
    if s is None or e is None:
        return "সময়সীমা অনুপলব্ধ" if bn else "Timestamp unavailable"
    return f"{s:.1f}s–{e:.1f}s"


def build_grounded_fallback_response(
    packet: Dict[str, Any],
    consolidated_events: List[Dict[str, Any]],
    dedup_stats: Dict[str, Any],
    query_info: Dict[str, Any],
    honest_status: str,
    memory: SessionVideoMemory,
) -> Dict[str, Any]:
    lang = packet.get("response_language", "en")
    bn = lang == "bn"
    intent = query_info["intent"]
    dur = float(packet.get("video_duration") or 0.0)
    objs = packet.get("objects") or []
    rels = packet.get("graph_relations") or []
    ev_cands = packet.get("evidence_candidates") or []
    ev_count = int(packet.get("evidence_candidates_count") or 0)
    mars = packet.get("manipulation_results") or {}
    hdeap = packet.get("hdeap_results") or {}

    # Resolve focused event for EVENT_EXPLANATION / FOLLOW_UP_QUESTION
    focused_ev = None
    ref_idx = query_info.get("referenced_event_index")
    if ref_idx is not None and consolidated_events:
        try:
            focused_ev = consolidated_events[ref_idx]
        except IndexError:
            focused_ev = consolidated_events[-1]
    elif memory.last_referenced_event_id and consolidated_events:
        focused_ev = next(
            (e for e in consolidated_events if e["event_id"] == memory.last_referenced_event_id),
            None,
        )

    # Build intent-specific direct_answer (answers the user's ACTUAL question!)
    if intent == "VIDEO_MANIPULATION_ANALYSIS":
        if mars and (mars.get("fake_prob") is not None or mars.get("video_score") is not None):
            score = mars.get("fake_prob") if mars.get("fake_prob") is not None else mars.get("video_score")
            intervals = mars.get("suspicious_intervals") or []
            if bn:
                direct = (
                    f"MARS ফরেনসিক মডেল (Feature 11) ভিডিওটির জন্য আন-ক্যালিব্রেটেড অ্যাট্রিবিউশন স্কোর {score} "
                    f"এবং {len(intervals)}টি সন্দেহজনক সময়সীমা চিহ্নিত করেছে। তবে এটি কোনো ক্যালিব্রেটেড সম্ভাবনা "
                    f"বা নিশ্চিত ম্যানিপুলেশনের প্রমাণ নয়।"
                )
            else:
                direct = (
                    f"Feature 11 (MARS FP16 ONNX) produced an uncalibrated forensic attribution score of {score} "
                    f"with {len(intervals)} flagged interval(s). This is an attribution indicator only — NOT "
                    f"confirmed manipulation or legal proof."
                )
        else:
            direct = (
                "এই ভিডিওটির জন্য এখনো Feature 11 (MARS) ফরেনসিক বিশ্লেষণ চালানো হয়নি।"
                if bn
                else "Feature 11 (MARS) manipulation forensics has not been executed on this video yet."
            )

    elif intent == "HYPOTHESIS_INVESTIGATION":
        if ev_count == 0:
            direct = (
                f"এই ভিডিওতে কোনো যাচাইকৃত প্রমাণ প্রার্থী (Evidence Candidates: 0) পাওয়া যায়নি। "
                f"ফলে কোনো হাইপোথিসিস নিশ্চিতভাবে সমর্থিত বা খণ্ডিত বলা যাচ্ছে না; তবে মডেল {len(consolidated_events)}টি স্বতন্ত্র Event প্রস্তাব শনাক্ত করেছে।"
                if bn
                else f"Zero verified evidence candidates were found (Evidence Candidates: 0), so no hypothesis can be marked as supported. However, the model proposed {len(consolidated_events)} distinct event segment(s) as unverified observations."
            )
        else:
            verdict = hdeap.get("final_verdict") or honest_status
            direct = (
                f"HDEAP বিশ্লেষণে {ev_count}টি প্রমাণ প্রার্থী পাওয়া গেছে (অবস্থা: {verdict})। "
                f"চূড়ান্ত বিরোধিতা বা সত্যতা নির্ধারণের জন্য মানুষের যাচাইকরণ প্রয়োজন।"
                if bn
                else f"HDEAP investigation retrieved {ev_count} evidence candidate(s) with status {verdict}. Human review is required before treating any candidate as verified proof or contradiction."
            )

    elif intent in {"OBJECT_IDENTIFICATION", "OBJECT_HISTORY"}:
        if objs:
            names = ", ".join(
                f"{o['class_name']} ({o['track_id']}, {_fmt_span(o['timestamps'][0], o['timestamps'][1], bn)})"
                for o in objs[:6]
            )
            direct = (
                f"মডেল-ভিত্তিক ট্র্যাকিংয়ে (Feature 05) {len(objs)}টি অবজেক্ট শনাক্ত হয়েছে: {names}।"
                if bn
                else f"Feature 05 tracked {len(objs)} object(s) in this video: {names}."
            )
        else:
            direct = (
                "বর্তমান বিশ্লেষণে কোনো অবজেক্ট বা ব্যক্তির ট্র্যাক পাওয়া যায়নি।"
                if bn
                else "No tracked objects or person tracks were detected in the current analysis output."
            )

    elif intent in {"EVENT_RELATIONSHIP", "TEMPORAL_ORDER"}:
        if rels:
            rel_txt = "; ".join(
                f"{r['source_entity']} {r['relationship_type']} {r['target_entity']}"
                for r in rels[:5]
            )
            direct = (
                f"গ্রাফ ও টেম্পোরাল বিশ্লেষণে {len(rels)}টি সম্পর্ক পাওয়া গেছে: {rel_txt}। "
                f"মনে রাখবেন, সময়ের ক্রম একা কার্যকারণ (causality) প্রমাণ করে না।"
                if bn
                else f"The unified graph identified {len(rels)} relationship(s): {rel_txt}. Note that chronological order alone does not prove causality."
            )
        elif len(consolidated_events) >= 2:
            e1, e2 = consolidated_events[0], consolidated_events[1]
            direct = (
                f"সময়ের ক্রমানুসারে প্রথমে ({_fmt_span(e1['start_timestamp'], e1['end_timestamp'], bn)}) '{e1['description']}' "
                f"এবং পরে ({_fmt_span(e2['start_timestamp'], e2['end_timestamp'], bn)}) '{e2['description']}' প্রস্তাবিত হয়েছে। "
                f"তবে এদের মধ্যে কার্যকারণ সম্পর্ক প্রমাণিত নয়।"
                if bn
                else f"Chronologically, '{e1['description']}' ({_fmt_span(e1['start_timestamp'], e1['end_timestamp'], bn)}) precedes '{e2['description']}' ({_fmt_span(e2['start_timestamp'], e2['end_timestamp'], bn)}). No causal link is established from temporal order alone."
            )
        else:
            direct = (
                "একাধিক ইভেন্টের সম্পর্ক ব্যাখ্যার জন্য পর্যাপ্ত স্বতন্ত্র ইভেন্ট বা গ্রাফ এজ নেই।"
                if bn
                else "There are not enough distinct events or graph edges to establish multi-event relationships."
            )

    elif intent == "EVENT_CHAIN_EXPLANATION" or query_info.get("asks_intention_or_why"):
        direct = (
            f"বর্তমান দৃশ্যমান মডেল আউটপুট থেকে কোনো ব্যক্তির উদ্দেশ্য বা ঘটনার কারণ নিশ্চিতভাবে বলা সম্ভব নয়। "
            f"মডেল কেবল {len(consolidated_events)}টি স্বতন্ত্র ঘটনা প্রস্তাব করেছে, কোনো কার্যকারণ প্রমাণ করেনি।"
            if bn
            else f"The current visual analysis cannot establish why the event occurred or any person's intention. SceneMindX only observed {len(consolidated_events)} consolidated event proposal(s) and does not perform validated causal inference."
        )

    elif intent == "CONFIDENCE_EXPLANATION":
        direct = (
            "বর্তমান অধিকাংশ মডিউলের স্কোর (F01, F03–F09, F11) আন-ক্যালিব্রেটেড র-স্কোর — এগুলোকে প্রকৃত সম্ভাবনা হিসেবে ধরা যাবে না। "
            "শুধুমাত্র F02 (TempCompass) এবং F10 (NExT-GQA প্রক্সি) হেল্ড-আউট ক্যালিব্রেটেড।"
            if bn
            else "Most module scores (F01, F03–F09, F11) are uncalibrated raw scores and must not be interpreted as calibrated probabilities. Only F02 (TempCompass yes_no) and F10 (NExT-GQA localization conciseness proxy) have held-out calibration."
        )

    elif intent in {"EVENT_EXPLANATION", "FOLLOW_UP_QUESTION"} and focused_ev is not None:
        span = _fmt_span(focused_ev["start_timestamp"], focused_ev["end_timestamp"], bn)
        direct = (
            f"নির্বাচিত ইভেন্ট {focused_ev['event_id']} ({span}): {focused_ev['description']}।"
            + (
                f" (এটি {focused_ev['merged_count']}টি পুনরাবৃত্ত প্রস্তাব একত্রিত করে তৈরি)"
                if focused_ev["merged_count"] > 1
                else ""
            )
            if bn
            else f"Focused event {focused_ev['event_id']} ({span}): {focused_ev['description']}."
            + (
                f" (Consolidated from {focused_ev['merged_count']} overlapping duplicate proposals.)"
                if focused_ev["merged_count"] > 1
                else ""
            )
        )

    else:
        # GENERAL_VIDEO_SUMMARY / MOMENT_RETRIEVAL
        if consolidated_events:
            parts = [
                f"'{ev['description']}' ({_fmt_span(ev['start_timestamp'], ev['end_timestamp'], bn)})"
                for ev in consolidated_events[:4]
            ]
            if bn:
                direct = (
                    f"{dur:.1f} সেকেন্ডের ভিডিওটি বিশ্লেষণ করে {len(consolidated_events)}টি স্বতন্ত্র Event প্রস্তাব পাওয়া গেছে "
                    f"({dedup_stats['duplicates_merged']}টি পুনরাবৃত্ত ক্যাপশন একত্রিত করা হয়েছে): "
                    + "; ".join(parts)
                    + "।"
                )
            else:
                direct = (
                    f"Across this {dur:.1f}s clip, SceneMindX consolidated {dedup_stats['input_count']} raw proposals into "
                    f"{len(consolidated_events)} distinct model-detected event(s): "
                    + "; ".join(parts)
                    + "."
                )
        else:
            direct = (
                "এই ভিডিওটির জন্য এখনো কোনো ইভেন্ট প্রস্তাব পাওয়া যায়নি।"
                if bn
                else "No model-detected event proposals are available for this video yet."
            )

    key_obs = [
        f"[{_fmt_span(ev['start_timestamp'], ev['end_timestamp'], bn)}] ({ev['event_id']}): {ev['description']}"
        for ev in consolidated_events[:5]
    ]
    timeline_exp = [
        f"{ev['event_id']} ({_fmt_span(ev['start_timestamp'], ev['end_timestamp'], bn)}): {ev['description']} [merged {ev['merged_count']} proposal(s)]"
        for ev in consolidated_events[:5]
    ]
    rel_exp = [
        f"{r['source_entity']} -[{r['relationship_type']}]-> {r['target_entity']} ({r['verification_status']})"
        for r in rels[:6]
    ]
    obj_exp = [
        f"{o['class_name']} ({o['track_id']}): {_fmt_span(o['timestamps'][0], o['timestamps'][1], bn)}"
        for o in objs[:6]
    ]
    sup_ev = (
        [
            f"{e.get('evidence_id', 'evi')}: {e.get('description') or e.get('summary') or e.get('polarity')}"
            for e in ev_cands[:5]
        ]
        if ev_count > 0
        else []
    )

    uncertainties = (
        [
            "মডেল কনফিডেন্স স্কোরগুলো আন-ক্যালিব্রেটেড এবং সময়ের ক্রম কার্যকারণ প্রমাণ করে না।",
            "কোনো যাচাইকৃত প্রমাণ প্রার্থী নেই (Evidence Candidates: 0)।" if ev_count == 0 else "প্রমাণ প্রার্থীদের মানুষের যাচাইকরণ প্রয়োজন।",
        ]
        if bn
        else [
            "Model confidence scores are uncalibrated raw scores; temporal order does not prove causality or intention.",
            "Zero verified investigation evidence candidates exist (Evidence Candidates: 0); proposals are model detections only."
            if ev_count == 0
            else "Retrieved evidence candidates require human verification.",
        ]
    )

    limitations = (
        [
            "F03/F07 টেম্পোরাল রিভার্সাল ইনভ্যারিয়েন্স সীমাবদ্ধতা রয়েছে।",
            "F10-এ মানব-যাচাইকৃত বিরোধিতা লেবেল নেই; F11 শুধুমাত্র প্রিট্রেইনড অ্যাট্রিবিউশন।",
        ]
        if bn
        else [
            "F03 and F07 have temporal reversal invariance limitations on frozen 8-bin features.",
            "F10 has no human-verified contradiction labels; F11 MARS is inference-only without local external validation.",
        ]
    )

    follow_up = (
        "আপনি চাইলে আমি প্রতিটি ইভেন্ট Timestamp অনুযায়ী আলাদাভাবে ব্যাখ্যা করতে পারি।"
        if bn
        else "Would you like me to break down a specific event by timestamp or inspect the tracked objects?"
    )

    return {
        "answer_language": lang,
        "direct_answer": direct,
        "summary": direct,
        "key_observations": key_obs,
        "timeline_explanation": timeline_exp,
        "event_relationships": rel_exp,
        "object_explanation": obj_exp,
        "supporting_evidence": sup_ev,
        "uncertainties": uncertainties,
        "limitations": limitations,
        "evidence_status": honest_status,
        "follow_up_suggestion": follow_up,
    }
