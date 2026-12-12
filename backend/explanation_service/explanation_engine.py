"""
SceneMindX Independent Explanation Engine.

Converts sanitized structured JSON outputs from SceneMindX's 12 features into
clear, detailed, evidence-grounded bilingual (English & Bengali) explanations
without touching original V6–V10 checkpoints or loading additional GPU models.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from explanation_service.grounding_validator import validate_explanation_grounding
from explanation_service.language_handler import fmt_span, resolve_language
from explanation_service.providers.base_provider import BaseExplanationProvider
from explanation_service.providers.pretrained_llm_provider import ExternalAPIExplanationProvider
from explanation_service.schemas import (
    EvidenceReferenceItem,
    ExplanationLanguage,
    ExplanationMode,
    ExplanationRequest,
    ExplanationResponse,
)


class SceneMindExplanationEngine:
    """Auxiliary explanation service with strict grounding validation & deterministic fallback."""

    def __init__(self, provider: Optional[BaseExplanationProvider] = None) -> None:
        self.provider: BaseExplanationProvider = provider or ExternalAPIExplanationProvider()

    @staticmethod
    def _build_evidence_breakdown(orch: Dict[str, Any]) -> List[EvidenceReferenceItem]:
        refs: List[EvidenceReferenceItem] = []
        feats = orch.get("feature_outputs", {})

        for ev in feats.get("01", {}).get("timeline", [])[:8]:
            refs.append(
                EvidenceReferenceItem(
                    ref_type="event",
                    entity_id=str(ev.get("event_id", "ev")),
                    label=str(ev.get("description") or ev.get("top_action") or "Event proposal"),
                    start_seconds=ev.get("start_seconds"),
                    end_seconds=ev.get("end_seconds"),
                    source_feature="01",
                    raw_score=ev.get("boundary_score") or ev.get("confidence"),
                    is_calibrated=False,
                )
            )

        for tr in feats.get("05", {}).get("tracks", [])[:8]:
            refs.append(
                EvidenceReferenceItem(
                    ref_type="object",
                    entity_id=str(tr.get("track_id", "trk")),
                    label=f"{tr.get('object_class', 'object')} ({len(tr.get('bbox_history', []))} frames)",
                    start_seconds=tr.get("first_timestamp"),
                    end_seconds=tr.get("last_timestamp"),
                    source_feature="05",
                    raw_score=tr.get("mean_detection_confidence"),
                    is_calibrated=False,
                )
            )

        graph = orch.get("cross_feature_reasoning", {}).get("unified_graph", {})
        for edge in graph.get("edges", [])[:8]:
            refs.append(
                EvidenceReferenceItem(
                    ref_type="relation",
                    entity_id=f"{edge.get('source_id')}->{edge.get('target_id')}",
                    label=f"{edge.get('source_id')} {edge.get('relation')} {edge.get('target_id')}",
                    relation=str(edge.get("relation")),
                    source_feature=str(edge.get("source_feature", "04")),
                    raw_score=edge.get("confidence"),
                    is_calibrated=False,
                )
            )

        fusion = orch.get("cross_feature_reasoning", {}).get("evidence_fusion", {})
        for item in (fusion.get("supporting_evidence", []) + fusion.get("potential_counter_signals", []))[:6]:
            refs.append(
                EvidenceReferenceItem(
                    ref_type="evidence",
                    entity_id=str(item.get("evidence_id", "evi")),
                    label=str(item.get("summary") or item.get("description") or item.get("polarity", "CANDIDATE")),
                    start_seconds=item.get("start_seconds"),
                    end_seconds=item.get("end_seconds"),
                    relation=str(item.get("polarity", "CANDIDATE")),
                    source_feature=str(item.get("source_feature", "10")),
                    raw_score=item.get("model_confidence"),
                    is_calibrated=False,
                )
            )

        return refs

    def _deterministic_explain(
        self,
        req: ExplanationRequest,
        lang: ExplanationLanguage,
    ) -> Dict[str, Any]:
        orch = req.analysis_payload.get("orchestrator_result", req.analysis_payload)
        dur = float(orch.get("video_duration_seconds") or 0.0)
        feats = orch.get("feature_outputs", {})
        timeline = feats.get("01", {}).get("timeline", [])
        tracks = feats.get("05", {}).get("tracks", [])
        p_metrics = (
            feats.get("05", {}).get("person_metrics")
            or orch.get("perception_diagnostics", {}).get("person_metrics")
            or {}
        )
        quarantined_dets = (
            feats.get("05", {}).get("quarantined_low_confidence_detections")
            or orch.get("perception_diagnostics", {}).get("quarantined_low_confidence_detections")
            or []
        )
        graph = orch.get("cross_feature_reasoning", {}).get("unified_graph", {})
        edges = graph.get("edges", [])
        fusion = orch.get("cross_feature_reasoning", {}).get("evidence_fusion", {})
        supporting = fusion.get("supporting_evidence", [])
        counter = fusion.get("potential_counter_signals", [])
        mars = feats.get("11")
        selected_feats = orch.get("execution_plan", {}).get("selected_features", list(feats.keys()))

        bn = lang == ExplanationLanguage.BN

        # Focus filtering if user clicked a specific event or track
        focus_ev = next((e for e in timeline if str(e.get("event_id")) == str(req.focus_event_id)), None)
        focus_tr = next((t for t in tracks if str(t.get("track_id")) == str(req.focus_track_id)), None)

        if bn:
            quick_summary = (
                f"ভিডিও ({dur:.1f}s) বিশ্লেষণে {len(timeline)}টি ইভেন্ট প্রস্তাব, "
                f"{len(tracks)}টি অবজেক্ট ট্র্যাক, {len(edges)}টি গ্রাফ সম্পর্ক এবং "
                f"{len(supporting)}টি সহায়ক প্রমাণ প্রার্থী সনাক্ত করা হয়েছে।"
            )
            if focus_ev:
                quick_summary += (
                    f" নির্বাচিত ইভেন্ট {focus_ev.get('event_id')} "
                    f"({fmt_span(focus_ev.get('start_seconds'), focus_ev.get('end_seconds'), lang)}): "
                    f"{focus_ev.get('description', '')}"
                )
            elif focus_tr:
                quick_summary += (
                    f" নির্বাচিত অবজেক্ট {focus_tr.get('object_class')} ({focus_tr.get('track_id')}) "
                    f"{len(focus_tr.get('bbox_history', []))}টি ফ্রেমে ট্র্যাক করা হয়েছে।"
                )
        else:
            quick_summary = (
                f"Analysis of this {dur:.1f}s video identified {len(timeline)} event proposal(s), "
                f"{len(tracks)} object track(s), {len(edges)} graph relationship(s), and "
                f"{len(supporting)} supporting evidence candidate(s) across features {', '.join('F'+str(f) for f in selected_feats) or 'N/A'}."
            )
            if focus_ev:
                quick_summary += (
                    f" Focused on {focus_ev.get('event_id')} "
                    f"({fmt_span(focus_ev.get('start_seconds'), focus_ev.get('end_seconds'), lang)}): "
                    f"{focus_ev.get('description', 'Event proposal')}."
                )
            elif focus_tr:
                quick_summary += (
                    f" Focused on {focus_tr.get('object_class', 'object')} ({focus_tr.get('track_id')}), "
                    f"tracked across {len(focus_tr.get('bbox_history', []))} frame(s)."
                )

        detailed: List[str] = []
        if timeline:
            for ev in timeline[:6]:
                span = fmt_span(ev.get("start_seconds"), ev.get("end_seconds"), lang)
                desc = ev.get("description") or ev.get("top_action") or "Event proposal"
                objs = ", ".join(ev.get("observed_objects") or [])
                if bn:
                    detailed.append(
                        f"ইভেন্ট {ev.get('event_id')} ({span}): {desc}।"
                        + (f" দৃশ্যমান অবজেক্ট: {objs}।" if objs else "")
                    )
                else:
                    detailed.append(
                        f"Event {ev.get('event_id')} ({span}): {desc}."
                        + (f" Observed objects: {objs}." if objs else "")
                    )
        else:
            detailed.append(
                "কোনো F01 ইভেন্ট প্রস্তাব পাওয়া যায়নি।" if bn else "No F01 event proposals were returned in this payload."
            )

        if tracks:
            cls_summary = ", ".join(
                f"{t.get('object_class', 'object')} ({t.get('track_id')}, {len(t.get('bbox_history', []))} frames)"
                for t in tracks[:5]
            )
            detailed.append(
                f"ট্র্যাক করা অবজেক্টসমূহ (F05): {cls_summary}।"
                if bn
                else f"Tracked objects (F05 ByteTrack + OSNet): {cls_summary}."
            )
            if p_metrics:
                u_p = p_metrics.get("unique_person_track_ids", 0)
                m_p = p_metrics.get("max_simultaneous_person_tracks", 0)
                d_p = p_metrics.get("person_detections_total", 0)
                f_p = p_metrics.get("track_fragmentation_count", 0)
                detailed.append(
                    f"ব্যক্তি গণনা বিশ্লেষণ: স্বতন্ত্র ব্যক্তি ট্র্যাক ID = {u_p}, একই সময়ে সর্বাধিক দৃশ্যমান ব্যক্তি = {m_p}, মোট ব্যক্তি ডিটেকশন ফ্রেম = {d_p}, ট্র্যাক খণ্ডিতকরণ পর্যালোচনা = {f_p}।"
                    if bn
                    else (
                        f"Person count differentiation: Unique Person Track IDs = {u_p}, "
                        f"Max Simultaneous Person Tracks = {m_p}, Frame-level Person Detections = {d_p}, "
                        f"Fragmentation Review Count = {f_p}."
                    )
                )
        if quarantined_dets:
            q_classes = sorted({str(q.get("class_name", "unknown")) for q in quarantined_dets})
            detailed.append(
                f"ডিটেকশন কোয়ালিটি কন্ট্রোল: {len(quarantined_dets)}টি কম-আত্মবিশ্বাসের/ডুপ্লিকেট ডিটেকশন ({', '.join(q_classes)}) মূল ট্র্যাক থেকে পৃথক রাখা হয়েছে (LOW_CONFIDENCE_DETECTION)।"
                if bn
                else (
                    f"Detection Quality Control: Quarantined {len(quarantined_dets)} low-confidence or duplicate-anchor "
                    f"SSDLite320 candidate(s) ({', '.join(q_classes)}) as LOW_CONFIDENCE_DETECTION."
                )
            )

        if edges:
            rel_sample = "; ".join(
                f"{e.get('source_id')} -[{e.get('relation')}]-> {e.get('target_id')}"
                for e in edges[:5]
            )
            detailed.append(
                f"ইভেন্ট ও অবজেক্ট সম্পর্ক (F02/F04/F06): {rel_sample}।"
                if bn
                else f"Temporal & object relationships (F02/F04/F06): {rel_sample}."
            )

        if supporting or counter:
            detailed.append(
                f"প্রমাণ ফিউশন (F10): {len(supporting)}টি সহায়ক প্রার্থী এবং {len(counter)}টি সম্ভাব্য পাল্টা-সংকেত (যাচাইকৃত বিরোধিতা স্বয়ংক্রিয়ভাবে ঘোষণা করা হয় না)।"
                if bn
                else f"Evidence Fusion (F10): {len(supporting)} supporting candidate(s) and {len(counter)} potential counter-signal(s) (human review required before any contradiction verdict)."
            )

        if mars:
            fp = mars.get("fake_prob")
            detailed.append(
                f"MARS ফরেনসিক অ্যাট্রিবিউশন (F11, পৃথক রাখা হয়েছে): স্কোর={fp} (এটি ক্যালিব্রেটেড সম্ভাবনা বা আইনি প্রমাণ নয়)।"
                if bn
                else f"MARS Forensic Attribution (F11, kept strictly separate from semantic evidence): raw attribution={fp} (uncalibrated attribution, NOT probability or proof)."
            )

        why_generated = (
            [
                "F01 CLIP ViT-B/32 এবং R3D-18 টেম্পোরাল পরিবর্তন-বিন্দু (change-point) এবং BLIP ক্যাপশন ব্যবহার করে ইভেন্ট প্রস্তাব তৈরি করেছে।",
                "F05 SSDLite320 ডিটেকশন, ByteTrack মোশন এবং OSNet-AIN অ্যাপিয়ারেন্স ব্যবহার করে একক-ক্যামেরা ট্র্যাক তৈরি করেছে।",
                "Phase 6 UnifiedEventObjectGraph এবং EvidenceFusionEngine সমস্ত ফলাফল একত্রিত করেছে কিন্তু ফরেনসিক ও সেমান্টিক স্কোর আলাদা রেখেছে।",
            ]
            if bn
            else [
                "F01 combined CLIP ViT-B/32 + R3D-18 multimodal change-point novelty with Temporal NMS and Phase 4 BLIP/R3D descriptors.",
                "F05 linked detections using SSDLite320 COCO boxes, ByteTrack motion continuity, and OSNet-AIN CPU appearance embeddings.",
                "Phase 6 UnifiedEventObjectGraph and EvidenceFusionEngine merged candidate relations while keeping unverified links and MARS forensics strictly isolated.",
            ]
        )

        confidence_notes = (
            [
                "সতর্কতা: অধিকাংশ মডিউলের স্কোর (F01, F03–F09, F11) আন-ক্যালিব্রেটেড র-স্কোর — এগুলোকে প্রকৃত সম্ভাবনা হিসেবে ব্যাখ্যা করা যাবে না।",
                "শুধুমাত্র F02 (TempCompass yes_no) এবং F10 (NExT-GQA প্রক্সি লোকালাইজেশন) হেল্ড-আউট ক্যালিব্রেশন সম্পন্ন করেছে।",
            ]
            if bn
            else [
                "Important: Most module scores (F01, F03–F09, F11) are uncalibrated raw scores and must NOT be interpreted as calibrated probabilities.",
                "Only F02 (Round 2 TempCompass yes_no, Platt ECE 0.0534) and F10 (NExT-GQA localization conciseness proxy, Platt ECE 0.0297 at IoU>=0.30) have held-out calibration.",
            ]
        )

        limitations = (
            [
                "F03 এবং F07 টেম্পোরাল রিভার্সাল ইনভ্যারিয়েন্স সীমাবদ্ধতা প্রদর্শন করে (হিমায়িত ৮-বিন ফিচার)।",
                "F10-এ মানব-যাচাইকৃত বিরোধিতা লেবেল নেই; স্বয়ংক্রিয়ভাবে বিরোধিতা নিশ্চিত করা যায় না।",
                "F11 শুধুমাত্র প্রিট্রেইনড ইনফারেন্স (বহিরাগত বেঞ্চমার্ক ভ্যালিডেশন বাকি); F05 শুধুমাত্র একক-ক্যামেরা ট্র্যাকিং।",
            ]
            if bn
            else [
                "F03 and F07 exhibit temporal reversal invariance limitations due to frozen 8-bin CLIP + short-clip R3D-18 features.",
                "F10 has no human-verified contradiction annotations and never auto-declares contradictions; F06 never auto-verifies semantic interactions.",
                "F11 (MARS ONNX) is inference-only without local external benchmark validation; F05 is single-camera short-term tracking only.",
            ]
        )

        followups = (
            [
                "এই ভিডিওতে কোন অবজেক্টগুলো সবচেয়ে বেশি সময় উপস্থিত ছিল?",
                "প্রথম ইভেন্টের পরে কী ঘটেছে এবং এর প্রমাণ কী?",
                "কোনো অংশে সম্ভাব্য AI ম্যানিপুলেশন অ্যাট্রিবিউশন আছে কি?",
            ]
            if bn
            else [
                "Which objects participated in the strongest event proposal?",
                "How do the detected events relate chronologically, and what remains uncertain?",
                "Run an HDEAP hypothesis check on the main action in this video.",
            ]
        )

        if req.mode == ExplanationMode.QUICK:
            detailed = detailed[:2]
            why_generated = why_generated[:1]
            limitations = limitations[:2]

        return {
            "quick_summary": quick_summary,
            "detailed_analysis": detailed,
            "why_generated": why_generated,
            "confidence_and_uncertainty": confidence_notes,
            "limitations": limitations,
            "suggested_followups": followups,
        }

    def explain(self, req: ExplanationRequest) -> ExplanationResponse:
        lang = resolve_language(req.language, req.question)
        orch = req.analysis_payload.get("orchestrator_result", req.analysis_payload)
        evidence_refs = self._build_evidence_breakdown(orch)

        provider_name = "deterministic_grounded_engine_v1"
        fallback_triggered = False
        sections: Optional[Dict[str, Any]] = None

        if self.provider.is_available():
            candidate = self.provider.generate_sections(
                payload=req.analysis_payload,
                question=req.question,
                language=lang,
                mode=req.mode,
            )
            if candidate:
                blocks = [
                    str(candidate.get("quick_summary", "")),
                    *[str(x) for x in candidate.get("detailed_analysis", [])],
                    *[str(x) for x in candidate.get("why_generated", [])],
                    *[str(x) for x in candidate.get("confidence_and_uncertainty", [])],
                ]
                audit = validate_explanation_grounding(
                    blocks, req.analysis_payload, self.provider.provider_name
                )
                if audit.passed:
                    sections = candidate
                    provider_name = self.provider.provider_name
                    return ExplanationResponse(
                        video_id=req.video_id,
                        language=lang,
                        mode=req.mode,
                        provider_name=provider_name,
                        quick_summary=str(sections.get("quick_summary", "")),
                        detailed_analysis=[str(x) for x in sections.get("detailed_analysis", [])],
                        evidence_breakdown=evidence_refs,
                        why_generated=[str(x) for x in sections.get("why_generated", [])],
                        confidence_and_uncertainty=[
                            str(x) for x in sections.get("confidence_and_uncertainty", [])
                        ],
                        limitations=[str(x) for x in sections.get("limitations", [])],
                        suggested_followups=[str(x) for x in sections.get("suggested_followups", [])],
                        grounding_audit=audit,
                    )
                fallback_triggered = True

        sections = self._deterministic_explain(req, lang)
        blocks = [
            sections["quick_summary"],
            *sections["detailed_analysis"],
            *sections["why_generated"],
            *sections["confidence_and_uncertainty"],
        ]
        audit = validate_explanation_grounding(blocks, req.analysis_payload, provider_name)
        audit.fallback_triggered = fallback_triggered

        return ExplanationResponse(
            video_id=req.video_id,
            language=lang,
            mode=req.mode,
            provider_name=provider_name,
            quick_summary=sections["quick_summary"],
            detailed_analysis=sections["detailed_analysis"],
            evidence_breakdown=evidence_refs,
            why_generated=sections["why_generated"],
            confidence_and_uncertainty=sections["confidence_and_uncertainty"],
            limitations=sections["limitations"],
            suggested_followups=sections["suggested_followups"],
            grounding_audit=audit,
        )
