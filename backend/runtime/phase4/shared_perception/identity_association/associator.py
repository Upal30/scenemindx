"""
Phase 4 Object Identity Association Module (OSNet-AIN + Spatio-Temporal Continuity).

Connects compatible single-camera tracklets across short gaps into uncertainty-aware
Object Identity Hypotheses.

STRICT SAFEGUARDS:
  - Never merges two tracks solely because they look visually similar: requires
    temporal non-overlap (two simultaneous objects CANNOT be the same identity),
    same object class, plausible spatial motion displacement, and appearance consistency.
  - Explicitly separates single-camera identity hypotheses from cross-camera ReID.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np
from pydantic import BaseModel, Field

from phase4.shared_perception.object_tracking.tracker import ObjectTrackRecord


class ObjectIdentityHypothesis(BaseModel):
    """Uncertainty-aware association hypothesis connecting compatible tracklets."""

    identity_hypothesis_id: str
    object_class: str
    member_track_ids: List[str]
    association_score: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    appearance_similarity: float
    motion_plausibility: float
    temporal_gap_seconds: float
    requires_human_verification: bool = True
    disclaimer: str = (
        "Single-camera identity hypothesis only (NOT verified long-term or cross-camera ReID)."
    )


def _cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _box_center(b: tuple) -> tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


class ObjectIdentityAssociationModule:
    """Connects temporally disjoint, spatially plausible, visually consistent tracklets."""

    def __init__(
        self,
        max_gap_seconds: float = 8.0,
        min_appearance_sim: float = 0.72,
        min_motion_plausibility: float = 0.35,
        min_association_score: float = 0.62,
    ) -> None:
        self.max_gap_seconds = max_gap_seconds
        self.min_appearance_sim = min_appearance_sim
        self.min_motion_plausibility = min_motion_plausibility
        self.min_association_score = min_association_score

    def associate_tracklets(
        self,
        tracks: Sequence[ObjectTrackRecord],
        track_embeddings: Optional[Dict[str, np.ndarray]] = None,
        image_diag_pixels: float = 400.0,
    ) -> List[ObjectIdentityHypothesis]:
        """Form uncertainty-aware identity hypotheses without merging simultaneous objects."""
        emb_store = track_embeddings or {}
        ordered = sorted(tracks, key=lambda t: (t.first_timestamp, t.last_timestamp))

        # Union-Find over track indices, with strict non-overlap & plausibility checks
        groups: List[List[ObjectTrackRecord]] = []
        group_metrics: List[Dict[str, float]] = []

        for tr in ordered:
            best_g = -1
            best_score = -1.0
            best_info: Dict[str, float] = {}

            tr_emb = emb_store.get(tr.appearance_embedding_ref or "")
            tr_first_c = _box_center(tr.bbox_history[0].bbox_xyxy)

            for g_idx, members in enumerate(groups):
                last_tr = members[-1]
                # 1. Must share class
                if last_tr.object_class != tr.object_class:
                    continue
                # 2. Strict non-overlap: simultaneous tracks CANNOT be merged as same object!
                gap = tr.first_timestamp - last_tr.last_timestamp
                if gap <= 0.0 or gap > self.max_gap_seconds:
                    continue

                # 3. Appearance similarity (must not merge without visual support)
                last_emb = emb_store.get(last_tr.appearance_embedding_ref or "")
                app_sim = _cos(last_emb, tr_emb)
                if app_sim < self.min_appearance_sim:
                    continue

                # 4. Motion plausibility (spatial distance normalized by gap & image diagonal)
                last_c = _box_center(last_tr.bbox_history[-1].bbox_xyxy)
                dist = float(np.hypot(tr_first_c[0] - last_c[0], tr_first_c[1] - last_c[1]))
                norm_speed = dist / max(1.0, image_diag_pixels * max(0.5, gap))
                motion_plaus = max(0.0, min(1.0, 1.0 - norm_speed))
                if motion_plaus < self.min_motion_plausibility:
                    continue

                conf_factor = 0.5 * (last_tr.track_confidence + tr.track_confidence)
                assoc = 0.50 * app_sim + 0.30 * motion_plaus + 0.20 * conf_factor
                if assoc >= self.min_association_score and assoc > best_score:
                    best_score = assoc
                    best_g = g_idx
                    best_info = {
                        "assoc": assoc,
                        "app": app_sim,
                        "motion": motion_plaus,
                        "gap": gap,
                    }

            if best_g >= 0:
                groups[best_g].append(tr)
                group_metrics[best_g] = best_info
            else:
                groups.append([tr])
                group_metrics.append(
                    {
                        "assoc": tr.track_confidence,
                        "app": 1.0,
                        "motion": 1.0,
                        "gap": 0.0,
                    }
                )

        hypotheses: List[ObjectIdentityHypothesis] = []
        for idx, (members, info) in enumerate(zip(groups, group_metrics), start=1):
            assoc = round(float(max(0.0, min(1.0, info["assoc"]))), 4)
            # Higher uncertainty whenever multiple disconnected tracklets are linked
            unc = round(float(min(0.90, max(0.15, (1.0 - assoc) + (0.15 if len(members) > 1 else 0.0)))), 4)
            hypotheses.append(
                ObjectIdentityHypothesis(
                    identity_hypothesis_id=f"idhyp_{idx:04d}",
                    object_class=members[0].object_class,
                    member_track_ids=[m.track_id for m in members],
                    association_score=assoc,
                    uncertainty=unc,
                    appearance_similarity=round(float(info["app"]), 4),
                    motion_plausibility=round(float(info["motion"]), 4),
                    temporal_gap_seconds=round(float(info["gap"]), 4),
                    requires_human_verification=len(members) > 1,
                )
            )
        return hypotheses
