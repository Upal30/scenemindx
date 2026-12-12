"""
Phase 6 Cross-Feature Reasoning Engine.

Combines compatible outputs from Features 01–11 without losing provenance:
  - Extracts FusedEvidenceItems from every executed feature
  - Builds the UnifiedEventObjectGraph
  - Runs EvidenceFusionEngine & SceneMindXConfidenceEngine
  - Checks cross-feature timestamp consistency
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import uuid

from phase6.confidence_engine.confidence import SceneMindXConfidenceEngine
from phase6.event_object_graph.graph_fusion import UnifiedEventObjectGraph
from phase6.evidence_fusion.fusion_engine import EvidenceFusionEngine
from phase6.schemas.contracts import FusedEvidenceItem, ManipulationAnalysisResult


class CrossFeatureReasoningEngine:
    """Combines multi-feature outputs with strict provenance, graph fusion, and uncertainty checks."""

    def __init__(self) -> None:
        self.evidence_fusion = EvidenceFusionEngine()
        self.confidence_engine = SceneMindXConfidenceEngine()

    def extract_evidence_items(
        self,
        video_id: str,
        feature_outputs: Dict[str, Any],
    ) -> List[FusedEvidenceItem]:
        items: List[FusedEvidenceItem] = []

        # Feature 01 timeline events
        for ev in feature_outputs.get("01", {}).get("timeline", []):
            items.append(
                FusedEvidenceItem(
                    evidence_id=f"cf_01_{ev['event_id']}",
                    video_id=video_id,
                    source_feature="01",
                    source_model="Phase5EventTimeline",
                    evidence_kind="event_visual",
                    start_seconds=float(ev["start_seconds"]),
                    end_seconds=float(ev["end_seconds"]),
                    description=str(ev.get("description", "")),
                    model_confidence=float(ev.get("confidence", 0.5)),
                    polarity="SUPPORTING",
                )
            )

        # Feature 06 event-object links
        for lk in feature_outputs.get("06", {}).get("links", []):
            items.append(
                FusedEvidenceItem(
                    evidence_id=f"cf_06_{lk['grounding_id']}",
                    video_id=video_id,
                    source_feature="06",
                    source_model="Phase5EventObject",
                    evidence_kind="object_track",
                    start_seconds=float(lk["event_start_seconds"]),
                    end_seconds=float(lk["event_end_seconds"]),
                    description=f"{lk['object_class']} ({lk['track_id']}) -> {lk['event_id']} [{lk['grounding_level']}]",
                    model_confidence=float(lk.get("confidence", 0.5)),
                    polarity="SUPPORTING",
                )
            )

        # Feature 08 retrieved moments
        for m in feature_outputs.get("08", {}).get("retrieved_moments", []):
            items.append(
                FusedEvidenceItem(
                    evidence_id=f"cf_08_rank{m['rank']}_{uuid.uuid4().hex[:4]}",
                    video_id=video_id,
                    source_feature="08",
                    source_model="Phase5EventReplay",
                    evidence_kind="event_visual",
                    start_seconds=float(m["start_seconds"]),
                    end_seconds=float(m["end_seconds"]),
                    description=f"Retrieved replay moment #{m['rank']}: {'; '.join(m.get('matched_captions', [])[:2])}",
                    model_confidence=max(0.0, min(1.0, 0.5 + float(m.get("combined_score", 0.0)))),
                    polarity="SUPPORTING",
                )
            )

        # Feature 10 HDEAP supporting & potential counter-evidence
        f10 = feature_outputs.get("10", {})
        for s in f10.get("supporting_evidence", []):
            items.append(
                FusedEvidenceItem(
                    evidence_id=f"cf_10_{s['evidence_id']}",
                    video_id=video_id,
                    source_feature="10",
                    source_model="Phase5HDEAPv3",
                    evidence_kind="hdeap_support",
                    start_seconds=float(s["start_seconds"]),
                    end_seconds=float(s["end_seconds"]),
                    description=str(s.get("rationale", "HDEAP supporting segment")),
                    model_confidence=float(s.get("confidence", 0.5)),
                    polarity="SUPPORTING",
                )
            )
        for c in f10.get("potential_counter_evidence", []):
            items.append(
                FusedEvidenceItem(
                    evidence_id=f"cf_10_{c['evidence_id']}",
                    video_id=video_id,
                    source_feature="10",
                    source_model="Phase5HDEAPv3",
                    evidence_kind="hdeap_counter",
                    start_seconds=float(c["start_seconds"]),
                    end_seconds=float(c["end_seconds"]),
                    description=str(c.get("rationale", "HDEAP potential counter-evidence")),
                    model_confidence=float(c.get("confidence", 0.5)),
                    polarity="POTENTIAL_COUNTER",
                    requires_human_verification=True,
                )
            )
        return items

    def reason(
        self,
        video_id: str,
        video_duration_seconds: float,
        expected_features: Sequence[str],
        feature_outputs: Dict[str, Any],
        manipulation_result: Optional[ManipulationAnalysisResult] = None,
    ) -> Dict[str, Any]:
        raw_items = self.extract_evidence_items(video_id, feature_outputs)
        fused = self.evidence_fusion.fuse(
            video_id=video_id,
            items=raw_items,
            manipulation_result=manipulation_result,
        )
        graph = UnifiedEventObjectGraph.build_from_feature_outputs(
            video_id=video_id,
            feature_outputs=feature_outputs,
        )
        confidence = self.confidence_engine.assess(
            expected_features=expected_features,
            feature_outputs=feature_outputs,
            fused_evidence=fused,
        )

        # Verify all evidence timestamps stay within [0, video_duration_seconds]
        ts_violations = [
            e["evidence_id"]
            for e in fused["supporting_evidence"] + fused["potential_counter_signals"]
            if e["start_seconds"] < 0.0 or e["end_seconds"] > video_duration_seconds + 1e-2
        ]

        return {
            "video_id": video_id,
            "fused_evidence": fused,
            "unified_graph": graph.to_dict(),
            "confidence_assessment": confidence.model_dump(),
            "timestamp_consistency_ok": len(ts_violations) == 0,
            "timestamp_violations": ts_violations,
        }
