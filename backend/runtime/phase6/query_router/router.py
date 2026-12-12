"""
Phase 6 Intelligent Query Router & Dependency-Aware Execution Planner.

Supports:
  - English and Bengali queries (auto-detects Bengali Unicode range U+0980-U+09FF)
  - Registered 12-feature manifest validation (never blindly trusts arbitrary feature IDs)
  - Dependency resolution (topological execution order with GPU stage grouping)
  - Minimal feature execution (avoids running all 12 features for narrow queries)
  - Fallback & uncertainty-aware routing
"""

from __future__ import annotations

import re
import uuid
from typing import Dict, List, Optional, Sequence, Set

from phase6.schemas.contracts import (
    ExecutionPlan,
    ExecutionStep,
    QueryLanguage,
    RequestMode,
)

# Registered 12-feature manifest with explicit upstream dependencies & GPU stages
FEATURE_MANIFEST: Dict[str, Dict[str, object]] = {
    "01": {"name": "Automatic Event Timeline", "depends_on": [], "gpu_stage": "perception"},
    "02": {"name": "Multi-Event Reasoning", "depends_on": ["01"], "gpu_stage": "perception"},
    "03": {"name": "Event Sequence Analysis", "depends_on": ["01"], "gpu_stage": "perception"},
    "04": {"name": "Temporal Relationship Graph", "depends_on": ["01"], "gpu_stage": "cpu_reasoning"},
    "05": {"name": "Object-Centric Temporal Memory", "depends_on": [], "gpu_stage": "perception"},
    "06": {"name": "Event-to-Object Relationship", "depends_on": ["01", "05"], "gpu_stage": "perception"},
    "07": {"name": "Event Chain Analysis", "depends_on": ["01", "03"], "gpu_stage": "perception"},
    "08": {"name": "Event Replay", "depends_on": ["01"], "gpu_stage": "perception"},
    "09": {"name": "Interactive Event Graph", "depends_on": ["04", "06"], "gpu_stage": "cpu_reasoning"},
    "10": {"name": "HDEAP Hypothesis Investigation", "depends_on": ["01", "06"], "gpu_stage": "perception"},
    "11": {"name": "Partial AI Manipulation Detection (MARS)", "depends_on": [], "gpu_stage": "forensics_mars"},
    "12": {"name": "Intelligent Chatbot (Qwen3-1.7B)", "depends_on": [], "gpu_stage": "chatbot_qwen"},
}

# Stage execution order keeps heavy GPU stages strictly sequential
STAGE_PRIORITY = {
    "perception": 1,
    "cpu_reasoning": 2,
    "forensics_mars": 3,
    "chatbot_qwen": 4,
}


def detect_query_language(text: str) -> QueryLanguage:
    has_bn = bool(re.search(r"[\u0980-\u09FF]", text))
    has_en = bool(re.search(r"[A-Za-z]", text))
    if has_bn and has_en:
        return QueryLanguage.MIXED
    if has_bn:
        return QueryLanguage.BENGALI
    return QueryLanguage.ENGLISH


class IntelligentQueryRouter:
    """Deterministic, manifest-validated intent router & dependency execution planner."""

    def validate_requested_features(self, requested: Sequence[str]) -> tuple[List[str], List[str]]:
        """Filter requested feature IDs strictly against FEATURE_MANIFEST."""
        valid: List[str] = []
        warnings: List[str] = []
        for raw in requested:
            fid = str(raw).strip().zfill(2)
            if fid in FEATURE_MANIFEST:
                if fid not in valid:
                    valid.append(fid)
            else:
                warnings.append(f"Rejected unregistered feature ID '{raw}' (not in manifest).")
        return valid, warnings

    def resolve_dependencies(self, target_features: Sequence[str]) -> List[str]:
        """Expand upstream dependencies and order by GPU stage + feature ID."""
        resolved: Set[str] = set()

        def _add(fid: str) -> None:
            if fid in resolved or fid not in FEATURE_MANIFEST:
                return
            for dep in FEATURE_MANIFEST[fid]["depends_on"]:  # type: ignore[index]
                _add(str(dep))
            resolved.add(fid)

        for f in target_features:
            _add(str(f).zfill(2))

        return sorted(
            resolved,
            key=lambda fid: (
                STAGE_PRIORITY.get(str(FEATURE_MANIFEST[fid]["gpu_stage"]), 9),
                int(fid),
            ),
        )

    def build_plan(
        self,
        query: str,
        explicit_features: Optional[Sequence[str]] = None,
        request_mode: Optional[RequestMode] = None,
        include_chatbot_explanation: bool = False,
    ) -> ExecutionPlan:
        q_low = query.lower()
        lang = detect_query_language(query)
        warnings: List[str] = []
        intents: List[str] = []
        selected: Set[str] = set()
        fallback_used = False

        if explicit_features:
            valid, w = self.validate_requested_features(explicit_features)
            warnings.extend(w)
            selected.update(valid)
            intents.append("explicit_feature_request")
            mode = request_mode or (
                RequestMode.SINGLE_FEATURE if len(valid) == 1 else RequestMode.MULTI_FEATURE
            )
            conf = 0.95 if valid else 0.30
        else:
            # Rule-based multilingual (EN + BN) intent classification
            if any(k in q_low for k in ["manipulat", "deepfake", "ai generated", "ai-generated", "fake", "tamper", "forge", "mars", "নকল", "বিকৃত", "ম্যানিপুলেট"]):
                intents.append("manipulation_detection")
                selected.add("11")

            if any(k in q_low for k in ["hypothesis", "support", "verify", "contradict", "prove", "claim", "evidence for", "হাইপোথিসিস", "প্রমাণ", "সমর্থন"]):
                intents.append("hypothesis_investigation")
                selected.update(["10", "01", "06"])

            if any(k in q_low for k in ["interact", "object", "bag", "backpack", "car", "person", "who", "which object", "involved", "ব্যাগ", "বস্তু", "কে", "মানুষ"]):
                intents.append("object_event_interaction")
                selected.update(["04", "05", "06"])

            if any(k in q_low for k in ["before", "after", "sequence", "order", "chain", "next", "led to", "first", "then", "আগে", "পরে", "ক্রম", "ধারা"]):
                intents.append("temporal_sequence_and_chain")
                selected.update(["01", "03", "07", "08"])

            if any(k in q_low for k in ["show me", "when did", "replay", "find the moment", "timestamp", "কখন", "দেখাও"]):
                intents.append("moment_replay")
                selected.update(["01", "08"])

            if any(k in q_low for k in ["what happened", "summarize", "summary", "overview", "কি হয়েছে", "কী ঘটেছে", "সারাংশ"]):
                intents.append("general_event_summary")
                selected.update(["01", "02", "03"])

            if any(k in q_low for k in ["everything", "explain all", "full analysis", "সব কিছু", "বিস্তারিত ব্যাখ্যা"]):
                intents.append("full_explanation")
                selected.update(["01", "02", "03", "05", "06", "07", "12"])

            if not selected:
                # Safe conservative fallback routing for ambiguous queries
                fallback_used = True
                intents.append("fallback_general_understanding")
                selected.update(["01", "02", "03"])
                warnings.append("Ambiguous query; applied conservative fallback routing (F01, F02, F03).")

            if include_chatbot_explanation:
                selected.add("12")

            if request_mode is not None:
                mode = request_mode
            elif "hypothesis_investigation" in intents:
                mode = RequestMode.HYPOTHESIS_INVESTIGATION
            elif "full_explanation" in intents:
                mode = RequestMode.FULL_ANALYSIS
            elif len(selected) == 1:
                mode = RequestMode.SINGLE_FEATURE
            else:
                mode = RequestMode.MULTI_FEATURE

            conf = 0.45 if fallback_used else min(0.92, 0.65 + 0.08 * len(intents))

        ordered_ids = self.resolve_dependencies(sorted(selected))
        steps = [
            ExecutionStep(
                step_order=idx,
                feature_id=fid,
                feature_name=str(FEATURE_MANIFEST[fid]["name"]),
                gpu_stage=str(FEATURE_MANIFEST[fid]["gpu_stage"]),
                depends_on=list(FEATURE_MANIFEST[fid]["depends_on"]),  # type: ignore[arg-type]
                reason=(
                    f"Required by intents {intents}"
                    if fid in selected
                    else f"Upstream dependency for requested features"
                ),
            )
            for idx, fid in enumerate(ordered_ids, start=1)
        ]

        return ExecutionPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:10]}",
            query=query,
            detected_language=lang,
            request_mode=mode,
            detected_intents=intents,
            selected_features=ordered_ids,
            steps=steps,
            routing_confidence=round(float(conf), 4),
            fallback_used=fallback_used,
            validated_against_manifest=True,
            warnings=warnings,
        )
