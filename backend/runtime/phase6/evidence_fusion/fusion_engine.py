"""
Phase 6 Evidence Fusion & Contradiction Resolution Engine.

Implements:
  1. Evidence Deduplication (temporal IoU + same source/polarity)
  2. Evidence Provenance preservation
  3. Chronological Timestamp Alignment
  4. Supporting Evidence Aggregation
  5. Potential Counter-signal Detection (NEVER auto-classifies low similarity as contradiction)
  6. Contradiction Verification Requests
  7. Separation of MARS manipulation signals from semantic event evidence
  8. Explicit INSUFFICIENT_EVIDENCE verdict when supporting evidence is lacking
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
from phase6.schemas.contracts import FusedEvidenceItem, ManipulationAnalysisResult


def _tiou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return float(inter / union) if union > 1e-6 else 0.0


class EvidenceFusionEngine:
    """Deduplicates, aligns, and adjudicates cross-feature evidence without fabricating claims."""

    def __init__(self, dedup_iou_threshold: float = 0.75) -> None:
        self.dedup_iou_threshold = dedup_iou_threshold

    def deduplicate(self, items: Sequence[FusedEvidenceItem]) -> List[FusedEvidenceItem]:
        """Remove near-duplicate evidence items from the same feature & polarity."""
        ordered = sorted(items, key=lambda x: x.model_confidence, reverse=True)
        kept: List[FusedEvidenceItem] = []
        for cand in ordered:
            dup = False
            for prev in kept:
                if (
                    prev.video_id == cand.video_id
                    and prev.source_feature == cand.source_feature
                    and prev.polarity == cand.polarity
                    and _tiou((prev.start_seconds, prev.end_seconds), (cand.start_seconds, cand.end_seconds))
                    >= self.dedup_iou_threshold
                ):
                    dup = True
                    break
            if not dup:
                kept.append(cand)
        kept.sort(key=lambda x: (x.start_seconds, x.end_seconds))
        return kept

    def fuse(
        self,
        video_id: str,
        items: Sequence[FusedEvidenceItem],
        manipulation_result: Optional[ManipulationAnalysisResult] = None,
    ) -> Dict[str, Any]:
        # Strict per-video filter (ignore foreign video_id if ever passed)
        scoped = [it for it in items if it.video_id == video_id]
        deduped = self.deduplicate(scoped)

        supporting = [e for e in deduped if e.polarity == "SUPPORTING"]
        potential_counter = [e for e in deduped if e.polarity == "POTENTIAL_COUNTER"]
        verified_contra = [
            e for e in deduped if e.polarity == "VERIFIED_CONTRADICTION" and not e.requires_human_verification
        ]
        neutral = [e for e in deduped if e.polarity == "NEUTRAL"]

        # Contradiction verification requests for any potential counter-evidence
        verification_requests = [
            {
                "evidence_id": e.evidence_id,
                "span_seconds": [e.start_seconds, e.end_seconds],
                "source_feature": e.source_feature,
                "reason": "Potential counter-signal detected; requires human verification before marking contradicted.",
            }
            for e in potential_counter
        ]

        if verified_contra:
            fusion_status = "CONTRADICTED_BY_VERIFIED_EVIDENCE"
        elif supporting and not potential_counter:
            fusion_status = "SUPPORTED_CANDIDATE_EVIDENCE"
        elif supporting and potential_counter:
            fusion_status = "CONFLICTING_SIGNALS_REQUIRES_HUMAN_REVIEW"
        else:
            fusion_status = "INSUFFICIENT_EVIDENCE"

        return {
            "video_id": video_id,
            "fusion_status": fusion_status,
            "total_input_items": len(scoped),
            "deduplicated_count": len(deduped),
            "supporting_evidence": [e.model_dump() for e in supporting],
            "potential_counter_signals": [e.model_dump() for e in potential_counter],
            "verified_contradictions": [e.model_dump() for e in verified_contra],
            "neutral_context": [e.model_dump() for e in neutral],
            "contradiction_verification_requests": verification_requests,
            # Manipulation evidence kept strictly separate from semantic event evidence!
            "separate_manipulation_forensics": (
                manipulation_result.model_dump() if manipulation_result is not None else None
            ),
            "safeguards": {
                "low_similarity_never_contradiction": True,
                "manipulation_kept_separate_from_event_evidence": True,
            },
        }
