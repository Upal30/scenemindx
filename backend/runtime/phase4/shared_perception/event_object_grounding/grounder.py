"""
Phase 4 Event-to-Object Visual Grounding Module.

Connects detected events with object detections & tracks while strictly distinguishing:
  1. PRESENT_DURING_EVENT           (temporal co-occurrence only)
  2. SPATIALLY_ASSOCIATED           (temporal overlap + semantic/caption compatibility)
  3. INTERACTION_CANDIDATE          (spatial box proximity/overlap between two tracks + motion/action)
  4. VERIFIED_SEMANTIC_INTERACTION  (requires explicit human verification; NEVER auto-claimed from co-occurrence!)
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field

from phase4.shared_perception.object_detection.detector import box_iou_xyxy
from phase4.shared_perception.object_tracking.tracker import ObjectTrackRecord
from phase4.shared_perception.video_captioning.captioner import AggregatedEventCaption


class GroundingLevel(str, Enum):
    PRESENT_DURING_EVENT = "PRESENT_DURING_EVENT"
    SPATIALLY_ASSOCIATED = "SPATIALLY_ASSOCIATED"
    INTERACTION_CANDIDATE = "INTERACTION_CANDIDATE"
    VERIFIED_SEMANTIC_INTERACTION = "VERIFIED_SEMANTIC_INTERACTION"


class EventObjectGroundingLink(BaseModel):
    grounding_id: str
    event_id: str
    event_start_seconds: float
    event_end_seconds: float
    track_id: str
    object_class: str
    super_category: str
    grounding_level: GroundingLevel
    temporal_overlap_ratio: float = Field(..., ge=0.0, le=1.0)
    semantic_compatibility: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    partner_track_id: Optional[str] = None
    requires_human_verification: bool = True
    rationale: str = ""
    disclaimer: str = (
        "Object co-occurrence during an event does NOT establish a verified semantic interaction."
    )


def _overlap_ratio(ev_span: Tuple[float, float], tr_span: Tuple[float, float]) -> float:
    ev_dur = max(1e-4, ev_span[1] - ev_span[0])
    # Single-frame track point-in-interval check
    if abs(tr_span[1] - tr_span[0]) < 1e-4:
        if ev_span[0] - 1e-3 <= tr_span[0] <= ev_span[1] + 1e-3:
            return float(min(1.0, 0.25 / ev_dur))
        return 0.0
    inter = max(0.0, min(ev_span[1], tr_span[1]) - max(ev_span[0], tr_span[0]))
    return float(min(1.0, inter / ev_dur))


def _boxes_spatially_close(
    b1: Tuple[float, float, float, float],
    b2: Tuple[float, float, float, float],
    max_center_dist_ratio: float = 1.25,
) -> bool:
    if box_iou_xyxy(b1, b2) > 0.02:
        return True
    c1 = (0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3]))
    c2 = (0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3]))
    dist = float(np.hypot(c1[0] - c2[0], c1[1] - c2[1]))
    scale = max(
        1.0,
        0.5 * (np.hypot(b1[2] - b1[0], b1[3] - b1[1]) + np.hypot(b2[2] - b2[0], b2[3] - b2[1])),
    )
    return (dist / scale) <= max_center_dist_ratio


class EventObjectGrounder:
    """Grounds temporal events to tracked objects with strict interaction safeguards."""

    def ground_events_to_objects(
        self,
        events: Sequence[AggregatedEventCaption],
        tracks: Sequence[ObjectTrackRecord],
    ) -> List[EventObjectGroundingLink]:
        links: List[EventObjectGroundingLink] = []
        link_idx = 1

        for ev in events:
            ev_span = (ev.start_seconds, ev.end_seconds)
            desc_lower = ev.event_description.lower()

            # 1. Find all temporally overlapping tracks
            overlapping_tracks: List[Tuple[ObjectTrackRecord, float]] = []
            for tr in tracks:
                ov = _overlap_ratio(ev_span, (tr.first_timestamp, tr.last_timestamp))
                if ov > 0.0:
                    overlapping_tracks.append((tr, ov))

            # 2. Check pairwise spatial proximity for interaction candidates (actor-object or object-object)
            partner_map: Dict[str, str] = {}
            for i in range(len(overlapping_tracks)):
                tr_a, _ = overlapping_tracks[i]
                for j in range(i + 1, len(overlapping_tracks)):
                    tr_b, _ = overlapping_tracks[j]
                    # Check if they co-occur on at least one common frame within the event in close proximity
                    a_by_f = {
                        o.frame_id: o.bbox_xyxy
                        for o in tr_a.bbox_history
                        if ev.start_seconds - 0.25 <= o.timestamp_seconds <= ev.end_seconds + 0.25
                    }
                    b_by_f = {
                        o.frame_id: o.bbox_xyxy
                        for o in tr_b.bbox_history
                        if ev.start_seconds - 0.25 <= o.timestamp_seconds <= ev.end_seconds + 0.25
                    }
                    common_frames = set(a_by_f.keys()) & set(b_by_f.keys())
                    if any(_boxes_spatially_close(a_by_f[f], b_by_f[f]) for f in common_frames):
                        partner_map[tr_a.track_id] = tr_b.track_id
                        partner_map[tr_b.track_id] = tr_a.track_id

            # 3. Assign conservative grounding level (NEVER auto-emit VERIFIED_SEMANTIC_INTERACTION!)
            for tr, ov in overlapping_tracks:
                mentioned = tr.object_class.lower() in desc_lower
                sem_compat = 0.75 if mentioned else (0.55 if tr.super_category == "person" else 0.35)
                partner = partner_map.get(tr.track_id)

                if partner is not None and (mentioned or tr.super_category == "person"):
                    level = GroundingLevel.INTERACTION_CANDIDATE
                    rationale = (
                        f"Track {tr.track_id} ({tr.object_class}) overlaps {ev.event_id} "
                        f"(ratio={ov:.2f}) in spatial proximity with {partner}; flagged as "
                        "interaction candidate (requires human verification)."
                    )
                elif mentioned:
                    level = GroundingLevel.SPATIALLY_ASSOCIATED
                    rationale = (
                        f"Track {tr.track_id} ({tr.object_class}) overlaps {ev.event_id} "
                        f"(ratio={ov:.2f}) and matches visual description."
                    )
                else:
                    level = GroundingLevel.PRESENT_DURING_EVENT
                    rationale = (
                        f"Track {tr.track_id} ({tr.object_class}) is temporally present during "
                        f"{ev.event_id} (ratio={ov:.2f}); co-occurrence only."
                    )

                conf = round(float(min(0.85, 0.40 * ov + 0.35 * tr.track_confidence + 0.25 * sem_compat)), 4)
                links.append(
                    EventObjectGroundingLink(
                        grounding_id=f"gnd_{link_idx:04d}",
                        event_id=ev.event_id,
                        event_start_seconds=ev.start_seconds,
                        event_end_seconds=ev.end_seconds,
                        track_id=tr.track_id,
                        object_class=tr.object_class,
                        super_category=tr.super_category,
                        grounding_level=level,
                        temporal_overlap_ratio=round(ov, 4),
                        semantic_compatibility=round(sem_compat, 4),
                        confidence=conf,
                        partner_track_id=partner,
                        requires_human_verification=True,
                        rationale=rationale,
                    )
                )
                link_idx += 1

        return links
