"""
Phase 4 Multi-Object Tracking (ByteTrack-Style Two-Stage IoU + Motion + OSNet Appearance).

Strictly distinguishes:
  - Detection ID (single-frame observation)
  - Track ID (short-term continuous single-camera tracklet)
  - Object Identity Hypothesis (handled separately in identity_association/)

Does NOT claim guaranteed long-term identity persistence or cross-camera ReID.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field

from phase4.shared_perception.object_detection.detector import DetectionRecord, box_iou_xyxy


class TrackStatus(str, Enum):
    ACTIVE = "ACTIVE"
    LOST_OCCLUDED = "LOST_OCCLUDED"
    FINISHED = "FINISHED"


class TrackObservation(BaseModel):
    detection_id: str
    frame_id: int
    timestamp_seconds: float
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float


class ObjectTrackRecord(BaseModel):
    """Structured single-camera tracklet record."""

    track_id: str
    object_class: str
    super_category: str = "common_object"
    first_timestamp: float
    last_timestamp: float
    bbox_history: List[TrackObservation] = Field(default_factory=list)
    appearance_embedding_ref: Optional[str] = None
    mean_detection_confidence: float = Field(..., ge=0.0, le=1.0)
    track_confidence: float = Field(..., ge=0.0, le=1.0)
    track_status: TrackStatus = TrackStatus.ACTIVE
    occlusion_recoveries: int = 0
    scope_disclaimer: str = (
        "Single-camera short-term tracklet only; long-term identity persistence is NOT guaranteed."
    )


def _cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _predict_next_box(history: List[TrackObservation]) -> Tuple[float, float, float, float]:
    """Simple constant-velocity bounding box motion extrapolation."""
    if len(history) < 2:
        return history[-1].bbox_xyxy
    b1 = history[-2].bbox_xyxy
    b2 = history[-1].bbox_xyxy
    return (
        b2[0] + 0.5 * (b2[0] - b1[0]),
        b2[1] + 0.5 * (b2[1] - b1[1]),
        b2[2] + 0.5 * (b2[2] - b1[2]),
        b2[3] + 0.5 * (b2[3] - b1[3]),
    )


class ByteStyleMultiObjectTracker:
    """
    Lightweight ByteTrack-inspired two-stage tracker with short-term occlusion
    buffer and optional OSNet-AIN appearance re-association.
    """

    def __init__(
        self,
        high_conf_thresh: float = 0.50,
        low_conf_thresh: float = 0.25,
        iou_match_thresh: float = 0.25,
        appearance_match_thresh: float = 0.65,
        max_lost_frames: int = 15,
    ) -> None:
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.iou_match_thresh = iou_match_thresh
        self.appearance_match_thresh = appearance_match_thresh
        self.max_lost_frames = max_lost_frames

    def track(
        self,
        detections: Sequence[DetectionRecord],
        appearance_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[List[ObjectTrackRecord], Dict[str, np.ndarray]]:
        """
        Associate detections across frames into single-camera ObjectTrackRecords.
        Returns (tracks, track_appearance_store).
        """
        emb_map = appearance_embeddings or {}
        by_frame: Dict[int, List[DetectionRecord]] = {}
        for d in detections:
            by_frame.setdefault(d.frame_id, []).append(d)

        active: List[dict] = []
        lost: List[dict] = []
        finished: List[dict] = []
        next_tid = 1

        def _make_state(det: DetectionRecord, tid_num: int) -> dict:
            tid = f"trk_{tid_num:04d}"
            emb = emb_map.get(det.detection_id)
            return {
                "track_id": tid,
                "object_class": det.class_name,
                "super_category": det.super_category,
                "history": [
                    TrackObservation(
                        detection_id=det.detection_id,
                        frame_id=det.frame_id,
                        timestamp_seconds=det.timestamp_seconds,
                        bbox_xyxy=det.bbox_xyxy,
                        confidence=det.confidence,
                    )
                ],
                "last_frame_id": det.frame_id,
                "embedding": emb.copy() if emb is not None else None,
                "status": TrackStatus.ACTIVE,
                "occlusion_recoveries": 0,
            }

        def _update_state(st: dict, det: DetectionRecord, recovered: bool = False) -> None:
            st["history"].append(
                TrackObservation(
                    detection_id=det.detection_id,
                    frame_id=det.frame_id,
                    timestamp_seconds=det.timestamp_seconds,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                )
            )
            st["last_frame_id"] = det.frame_id
            st["status"] = TrackStatus.ACTIVE
            if recovered:
                st["occlusion_recoveries"] += 1
            emb = emb_map.get(det.detection_id)
            if emb is not None:
                if st["embedding"] is None:
                    st["embedding"] = emb.copy()
                else:
                    merged = 0.7 * st["embedding"] + 0.3 * emb
                    nrm = float(np.linalg.norm(merged))
                    st["embedding"] = merged / nrm if nrm > 1e-8 else merged

        def _greedy_match(
            track_pool: List[dict],
            det_pool: List[DetectionRecord],
            allow_appearance_only: bool = False,
        ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
            candidates: List[Tuple[float, int, int]] = []
            for ti, st in enumerate(track_pool):
                pred_box = _predict_next_box(st["history"])
                for di, det in enumerate(det_pool):
                    if det.class_name != st["object_class"]:
                        continue
                    iou_val = box_iou_xyxy(pred_box, det.bbox_xyxy)
                    app_sim = _cosine_sim(st["embedding"], emb_map.get(det.detection_id))
                    if iou_val >= self.iou_match_thresh:
                        score = 0.70 * iou_val + 0.30 * max(0.0, app_sim)
                        candidates.append((score, ti, di))
                    elif allow_appearance_only and app_sim >= self.appearance_match_thresh:
                        candidates.append((0.60 * app_sim, ti, di))

            candidates.sort(key=lambda x: x[0], reverse=True)
            used_t, used_d, matches = set(), set(), []
            for _, ti, di in candidates:
                if ti not in used_t and di not in used_d:
                    used_t.add(ti)
                    used_d.add(di)
                    matches.append((ti, di))
            unmatched_t = [i for i in range(len(track_pool)) if i not in used_t]
            unmatched_d = [i for i in range(len(det_pool)) if i not in used_d]
            return matches, unmatched_t, unmatched_d

        for fid in sorted(by_frame.keys()):
            dets = by_frame[fid]
            high_dets = [d for d in dets if d.confidence >= self.high_conf_thresh]
            low_dets = [d for d in dets if self.low_conf_thresh <= d.confidence < self.high_conf_thresh]

            # Stage 1: Match active tracks to high-confidence detections
            m1, un_act, un_high = _greedy_match(active, high_dets, allow_appearance_only=False)
            for ti, di in m1:
                _update_state(active[ti], high_dets[di])

            # Stage 2 (ByteTrack): Match remaining active tracks to low-confidence detections
            rem_active = [active[i] for i in un_act]
            m2, un_act2, _ = _greedy_match(rem_active, low_dets, allow_appearance_only=False)
            for ti, di in m2:
                _update_state(rem_active[ti], low_dets[di])

            # Move still-unmatched active tracks into short-term lost/occluded buffer
            newly_lost = []
            for idx in un_act2:
                st = rem_active[idx]
                st["status"] = TrackStatus.LOST_OCCLUDED
                newly_lost.append(st)
            kept_active = [active[ti] for ti, _ in m1] + [rem_active[ti] for ti, _ in m2]

            # Stage 3: Re-associate remaining high-confidence detections with lost/occluded tracks
            rem_high = [high_dets[i] for i in un_high]
            m3, un_lost, un_high2 = _greedy_match(lost, rem_high, allow_appearance_only=True)
            recovered_tracks = []
            for ti, di in m3:
                _update_state(lost[ti], rem_high[di], recovered=True)
                recovered_tracks.append(lost[ti])

            # Age lost tracks
            next_lost = []
            for idx in un_lost:
                st = lost[idx]
                if fid - st["last_frame_id"] > self.max_lost_frames:
                    st["status"] = TrackStatus.FINISHED
                    finished.append(st)
                else:
                    next_lost.append(st)
            next_lost.extend(newly_lost)

            # Initialize new tracks for remaining unmatched high-confidence detections
            for idx in un_high2:
                kept_active.append(_make_state(rem_high[idx], next_tid))
                next_tid += 1

            active = kept_active + recovered_tracks
            lost = next_lost

        all_states = finished + active + lost
        records: List[ObjectTrackRecord] = []
        track_embs: Dict[str, np.ndarray] = {}

        for st in sorted(all_states, key=lambda x: x["history"][0].timestamp_seconds):
            hist = st["history"]
            mean_conf = sum(o.confidence for o in hist) / len(hist)
            # Track confidence reflects both detection strength and temporal continuity
            continuity_factor = min(1.0, 0.55 + 0.08 * len(hist))
            trk_conf = min(0.95, mean_conf * continuity_factor)
            emb_ref = None
            if st["embedding"] is not None:
                emb_ref = f"emb_{st['track_id']}"
                track_embs[emb_ref] = st["embedding"]

            records.append(
                ObjectTrackRecord(
                    track_id=st["track_id"],
                    object_class=st["object_class"],
                    super_category=st["super_category"],
                    first_timestamp=hist[0].timestamp_seconds,
                    last_timestamp=hist[-1].timestamp_seconds,
                    bbox_history=hist,
                    appearance_embedding_ref=emb_ref,
                    mean_detection_confidence=round(float(mean_conf), 4),
                    track_confidence=round(float(trk_conf), 4),
                    track_status=st["status"],
                    occlusion_recoveries=int(st["occlusion_recoveries"]),
                )
            )
        return records, track_embs
