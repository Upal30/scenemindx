"""
SceneMindX Phase 7 — Inference-Time Perception, Tracking, Coordinate Scaling & Event Grounding QC.

PURPOSE:
  Upgrades the live SceneMindX inference pipeline at runtime WITHOUT modifying any
  original V6–V10 checkpoint, Kaggle notebook, or SHA256-locked Phase 1–6.5 Python source file.

FIXES IMPLEMENTED (GENERAL CV PRINCIPLES — ZERO HARDCODED COUNTS):
  1. Native-Resolution BBox Scaling:
     VideoDecoder caps detection frames at max_det_side=640 (e.g., 720x1280 -> 360x640,
     1280x720 -> 640x360). OSNet crops are extracted in resized frame coordinates first,
     and ALL DetectionRecords and ObjectTrackRecord.bbox_history boxes are then rescaled
     back to exact native video dimensions (meta.width x meta.height).

  2. Object Detection Quality Control (SSDLite320 COCO_V1):
     - Verified COCO_V1 class index mapping (1=person, 7=train, 18=dog; no off-by-one).
     - Class-aware minimum confidence thresholds calibrated to suppress low-confidence
       SSDLite320 background noise while retaining distant/foreshortened persons.
     - Cross-class duplicate-anchor suppression (e.g., low-conf 'dog' at IoU 0.80 with
       0.98-conf 'person' on the exact same anchor box, or 'bicycle' at IoU 0.93 with
       'motorcycle').
     - Full-frame scene-background anchor anomaly guard (rejects large-transport boxes
       covering >=65% of the entire camera frame at <0.72 confidence that merely enclose
       a static surveillance scene + foreground person).
     - Vehicle sub-part container disambiguation (prevents low-conf 'suitcase' on a
       parked motorcycle saddlebag/seat from spawning a separate object track).
     - Quarantines filtered raw detections into diagnostic records tagged
       LOW_CONFIDENCE_DETECTION rather than silently discarding audit history.

  3. Multi-Object Tracking Quality Control (ByteStyle + OSNet-AIN):
     - Fixes raw frame-ID aging bug (`fid - last_frame_id > 15` failed whenever sampled
       frame stride was 20–30 frames at 30 fps) by aging lost tracks via elapsed seconds
       and sampled step count.
     - Fixes same-frame `newly_lost` split bug where an active track missing the strict
       0.25 IoU gate (due to perspective foreshortening when a person runs toward/away
       from a fixed camera) could not re-associate via OSNet appearance + spatial
       containment in the same frame and immediately spawned a duplicate person track.
     - Enforces temporal support (`min_hits >= 2`) for confirmed ObjectTrackRecords while
       quarantining isolated 1-frame unassociated detections as UNCERTAIN_TRACK_ASSOCIATION.
     - Post-track non-overlapping single-camera fragment consolidation + borderline
       POTENTIAL_DUPLICATE_TRACK flagging (never merges simultaneous overlapping tracks).

  4. Five Distinct Person-Counting Metrics:
     A. person_detections_total (valid frame-level person detections)
     B. active_person_tracks_timeline (per-sampled-timestamp active person track count)
     C. unique_person_track_ids (distinct confirmed person track IDs across video)
     D. max_simultaneous_person_tracks (max concurrent active person tracks at any timestamp)
     E. track_fragmentation_count (potential duplicate / unconfirmed fragmented person tracks)

  5. Strict Separation of Detection, Tracking, BLIP Captions, R3D-18 Actions & F01 Proposals:
     - Sanitizes degenerate repeated token loops in BLIP captions.
     - Gates low-confidence (<0.35) Kinetics-400 R3D-18 top-1 action labels on out-of-vocabulary
       surveillance scenes so 'pumping gas' (0.197) or 'unloading truck' (0.288) are never
       asserted as confirmed event actions.
     - Separates image-level BLIP captions from confirmed detector/tracker grounding, prevents
       unverified caption nouns ('vending machine') from becoming asserted facts or objects,
       removes redundant sub-window duplicate proposals, and attaches UNVERIFIED_EVENT_PROPOSAL.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phase4.inference.shared_perception_engine import (
    SharedPerceptionEngine,
    UnifiedPerceptionOutput,
    _sha256_file,
)
from phase4.shared_perception.action_recognition.recognizer import TemporalActionRecord
from phase4.shared_perception.evidence_store.store import (
    VisualEvidenceRecord,
    VisualEvidenceStore,
)
from phase4.shared_perception.object_detection.detector import (
    COCO_CATEGORIES,
    DetectionRecord,
    box_iou_xyxy,
)
from phase4.shared_perception.object_tracking.tracker import (
    ObjectTrackRecord,
    TrackObservation,
    TrackStatus,
)
from phase4.shared_perception.video_captioning.captioner import (
    AggregatedEventCaption,
    FrameCaptionRecord,
    deduplicate_captions,
)
from phase5.feature_01.inference.timeline_engine import (
    Phase5EventTimelineEngine,
    TimelineEventProposal,
    _tiou,
    _unit,
)
from phase5.shared_modules.intelligence_bus import Phase5VideoContext
from phase5.shared_modules.model_selection import Phase5TrainingStatus
from shared_engine.video_decoder import VideoDecoder

# Diagnostic state constants (Section 7)
DIAG_LOW_CONFIDENCE_DETECTION = "LOW_CONFIDENCE_DETECTION"
DIAG_UNCERTAIN_TRACK_ASSOCIATION = "UNCERTAIN_TRACK_ASSOCIATION"
DIAG_POTENTIAL_DUPLICATE_TRACK = "POTENTIAL_DUPLICATE_TRACK"
DIAG_UNVERIFIED_EVENT_PROPOSAL = "UNVERIFIED_EVENT_PROPOSAL"
DIAG_LOW_CONFIDENCE_ACTION = "LOW_CONFIDENCE_ACTION_SUPPRESSED"

# Class-aware confidence thresholds for SSDLite320 (COCO_V1)
LARGE_TRANSPORT_CLASSES = {"train", "airplane", "boat", "bus", "truck"}
WHEELED_VEHICLE_CLASSES = {"car", "motorcycle", "bicycle"}
ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}
SUBPART_CONTAINER_CLASSES = {"suitcase", "handbag"}

R3D_ACTION_CONFIDENCE_GATE = 0.55
BLIP_HIGH_CONFIDENCE_CAPTION_GATE = 0.52


def class_confidence_threshold(class_name: str) -> float:
    low = class_name.lower()
    if low == "person":
        return 0.46
    if low in LARGE_TRANSPORT_CLASSES:
        return 0.62
    if low in ANIMAL_CLASSES:
        return 0.50
    if low in WHEELED_VEHICLE_CLASSES:
        return 0.48
    if low == "backpack":
        return 0.45
    return 0.48


def _box_area(b: Tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_containment(
    inner: Tuple[float, float, float, float],
    outer: Tuple[float, float, float, float],
) -> float:
    """Fraction of `inner` box area covered by `outer`."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a_in = _box_area(inner)
    return float(inter / a_in) if a_in > 1e-6 else 0.0


def _box_center(b: Tuple[float, float, float, float]) -> Tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def _cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _rescale_bbox(
    b: Tuple[float, float, float, float],
    sx: float,
    sy: float,
    max_w: int,
    max_h: int,
) -> Tuple[float, float, float, float]:
    x1 = round(max(0.0, min(float(max_w), b[0] * sx)), 2)
    y1 = round(max(0.0, min(float(max_h), b[1] * sy)), 2)
    x2 = round(max(x1 + 1e-2, min(float(max_w), b[2] * sx)), 2)
    y2 = round(max(y1 + 1e-2, min(float(max_h), b[3] * sy)), 2)
    return (x1, y1, x2, y2)


def sanitize_blip_caption_text(text: str) -> str:
    """Collapse degenerate single-word or 2-gram repetition loops in BLIP decoding."""
    tokens = text.strip().split()
    if len(tokens) <= 3:
        return text.strip()

    cleaned: List[str] = []
    for tok in tokens:
        # Collapse consecutive identical words ('virtual virtual virtual...')
        if len(cleaned) >= 1 and cleaned[-1].lower() == tok.lower():
            continue
        # Collapse immediate A B A B A B loops after 1 repeat
        if (
            len(cleaned) >= 3
            and cleaned[-2].lower() == tok.lower()
            and cleaned[-3].lower() == cleaned[-1].lower()
        ):
            continue
        cleaned.append(tok)

    result = " ".join(cleaned).strip()
    # Collapse exact duplicated clauses separated by ', showing ' if identical
    result = re.sub(r"^(.{8,}?),\s*showing\s+\1$", r"\1", result, flags=re.IGNORECASE)
    return result


def filter_detections_with_qc(
    raw_detections: Sequence[DetectionRecord],
) -> Tuple[List[DetectionRecord], List[Dict[str, Any]]]:
    """
    Apply principled class-aware confidence, cross-class duplicate-anchor NMS,
    full-frame background-anchor anomaly filtering, and vehicle-subpart checks.
    Returns (accepted_detections, quarantined_diagnostic_records).
    """
    by_frame: Dict[int, List[DetectionRecord]] = {}
    for d in raw_detections:
        by_frame.setdefault(d.frame_id, []).append(d)

    accepted: List[DetectionRecord] = []
    quarantined: List[Dict[str, Any]] = []

    for fid in sorted(by_frame.keys()):
        frame_dets = sorted(by_frame[fid], key=lambda d: d.confidence, reverse=True)
        kept_frame: List[DetectionRecord] = []

        # Identify strong foreground persons/vehicles in this frame for geometric context
        strong_persons = [
            d for d in frame_dets if d.class_name == "person" and d.confidence >= 0.75
        ]
        strong_vehicles = [
            d
            for d in frame_dets
            if d.class_name in (WHEELED_VEHICLE_CLASSES | LARGE_TRANSPORT_CLASSES)
            and d.confidence >= 0.72
        ]

        for cand in frame_dets:
            cid = COCO_CATEGORIES.index(cand.class_name) if cand.class_name in COCO_CATEGORIES else -1
            min_thr = class_confidence_threshold(cand.class_name)
            frame_area = max(1.0, float(cand.image_width * cand.image_height))
            cand_area = _box_area(cand.bbox_xyxy)
            area_ratio = cand_area / frame_area
            width_ratio = (cand.bbox_xyxy[2] - cand.bbox_xyxy[0]) / max(1.0, float(cand.image_width))

            reject_reason: Optional[str] = None

            # 1. Class-aware confidence threshold
            if cand.confidence < min_thr:
                reject_reason = (
                    f"confidence {cand.confidence:.3f} below class threshold {min_thr:.2f} for '{cand.class_name}'"
                )

            # 2. Full-frame background anchor misfire for large outdoor transport classes
            if (
                reject_reason is None
                and cand.class_name in LARGE_TRANSPORT_CLASSES
                and area_ratio >= 0.65
                and width_ratio >= 0.88
                and cand.confidence < 0.72
                and any(_box_containment(p.bbox_xyxy, cand.bbox_xyxy) >= 0.85 for p in strong_persons)
            ):
                reject_reason = (
                    f"full-frame background anchor anomaly ('{cand.class_name}' covers {area_ratio*100:.1f}% "
                    f"of frame at conf={cand.confidence:.3f} enclosing foreground person)"
                )

            # 3. Cross-class duplicate-anchor suppression (same anchor box predicted with a weak secondary label)
            if reject_reason is None:
                for higher in kept_frame:
                    if higher.class_name == cand.class_name:
                        continue
                    iou_val = box_iou_xyxy(higher.bbox_xyxy, cand.bbox_xyxy)
                    if iou_val >= 0.65 and (higher.confidence - cand.confidence) >= 0.22:
                        reject_reason = (
                            f"cross-class duplicate anchor with '{higher.class_name}' "
                            f"(IoU={iou_val:.3f}, higher_conf={higher.confidence:.3f} vs {cand.confidence:.3f})"
                        )
                        break

            # 4. Vehicle sub-part ambiguity (e.g., motorcycle saddlebag/seat misclassified as 'suitcase' < 0.58)
            if (
                reject_reason is None
                and cand.class_name in SUBPART_CONTAINER_CLASSES
                and cand.confidence < 0.58
            ):
                for veh in strong_vehicles:
                    if _box_containment(cand.bbox_xyxy, veh.bbox_xyxy) >= 0.85:
                        reject_reason = (
                            f"sub-part container ambiguity inside '{veh.class_name}' "
                            f"(containment>=0.85, conf={cand.confidence:.3f} < 0.58)"
                        )
                        break

            if reject_reason is not None:
                quarantined.append(
                    {
                        "detection_id": cand.detection_id,
                        "frame_id": cand.frame_id,
                        "timestamp_seconds": cand.timestamp_seconds,
                        "class_id": cid,
                        "class_name": cand.class_name,
                        "confidence": cand.confidence,
                        "bbox_xyxy": list(cand.bbox_xyxy),
                        "diagnostic_state": DIAG_LOW_CONFIDENCE_DETECTION,
                        "reason": reject_reason,
                    }
                )
            else:
                kept_frame.append(cand)

        accepted.extend(kept_frame)

    return accepted, quarantined


def _predict_next_box_damped(
    history: List[TrackObservation],
) -> Tuple[float, float, float, float]:
    if len(history) < 2:
        return history[-1].bbox_xyxy
    b1 = history[-2].bbox_xyxy
    b2 = history[-1].bbox_xyxy
    dt = max(1e-3, history[-1].timestamp_seconds - history[-2].timestamp_seconds)
    # Damp velocity extrapolation on sparse (~1s) sampling so boxes don't overshoot
    damp = 0.35 if dt >= 0.5 else 0.50
    return (
        b2[0] + damp * (b2[0] - b1[0]),
        b2[1] + damp * (b2[1] - b1[1]),
        b2[2] + damp * (b2[2] - b1[2]),
        b2[3] + damp * (b2[3] - b1[3]),
    )


class RefinedByteStyleTracker:
    """
    Upgraded single-camera ByteTrack + OSNet-AIN tracker with:
      - Timestamp & sampled-step lost-track aging (frame-rate independent)
      - Perspective foreshortening & same-frame re-association fix
      - Minimum supporting detections (`min_hits >= 2`) for confirmed tracks
      - Post-track non-overlapping single-camera fragment consolidation
      - Rich association & fragmentation diagnostics
    """

    def __init__(
        self,
        high_conf_thresh: float = 0.50,
        low_conf_thresh: float = 0.35,
        iou_match_thresh: float = 0.22,
        appearance_match_thresh: float = 0.58,
        max_lost_seconds: float = 4.5,
        max_lost_steps: int = 6,
        min_confirmed_hits: int = 2,
    ) -> None:
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.iou_match_thresh = iou_match_thresh
        self.appearance_match_thresh = appearance_match_thresh
        self.max_lost_seconds = max_lost_seconds
        self.max_lost_steps = max_lost_steps
        self.min_confirmed_hits = min_confirmed_hits
        self.last_diagnostics: Dict[str, Any] = {}

    def track(
        self,
        detections: Sequence[DetectionRecord],
        appearance_embeddings: Optional[Dict[str, np.ndarray]] = None,
        image_diag_pixels: Optional[float] = None,
    ) -> Tuple[List[ObjectTrackRecord], Dict[str, np.ndarray]]:
        emb_map = appearance_embeddings or {}
        by_frame: Dict[int, List[DetectionRecord]] = {}
        for d in detections:
            by_frame.setdefault(d.frame_id, []).append(d)

        sorted_fids = sorted(by_frame.keys())
        if image_diag_pixels is None:
            if detections:
                image_diag_pixels = float(
                    np.hypot(detections[0].image_width, detections[0].image_height)
                )
            else:
                image_diag_pixels = 1000.0
        diag = max(100.0, float(image_diag_pixels))

        active: List[dict] = []
        lost: List[dict] = []
        finished: List[dict] = []
        association_log: List[Dict[str, Any]] = []
        next_tid = 1

        def _make_state(det: DetectionRecord, tid_num: int, step_idx: int) -> dict:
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
                "last_timestamp": det.timestamp_seconds,
                "last_step_idx": step_idx,
                "embedding": emb.copy() if emb is not None else None,
                "status": TrackStatus.ACTIVE,
                "occlusion_recoveries": 0,
            }

        def _update_state(
            st: dict,
            det: DetectionRecord,
            step_idx: int,
            recovered: bool = False,
            match_mode: str = "iou",
            match_score: float = 0.0,
        ) -> None:
            prev_step = st["last_step_idx"]
            st["history"].append(
                TrackObservation(
                    detection_id=det.detection_id,
                    frame_id=det.frame_id,
                    timestamp_seconds=det.timestamp_seconds,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                )
            )
            if recovered and (step_idx - prev_step) > 1:
                st["occlusion_recoveries"] += 1
            st["last_frame_id"] = det.frame_id
            st["last_timestamp"] = det.timestamp_seconds
            st["last_step_idx"] = step_idx
            st["status"] = TrackStatus.ACTIVE

            emb = emb_map.get(det.detection_id)
            if emb is not None:
                if st["embedding"] is None:
                    st["embedding"] = emb.copy()
                else:
                    merged = 0.72 * st["embedding"] + 0.28 * emb
                    nrm = float(np.linalg.norm(merged))
                    st["embedding"] = merged / nrm if nrm > 1e-8 else merged

            association_log.append(
                {
                    "frame_id": det.frame_id,
                    "timestamp_seconds": det.timestamp_seconds,
                    "track_id": st["track_id"],
                    "class_name": det.class_name,
                    "match_mode": match_mode,
                    "match_score": round(float(match_score), 4),
                }
            )

        def _greedy_match(
            track_pool: List[dict],
            det_pool: List[DetectionRecord],
            allow_reassoc: bool = False,
        ) -> Tuple[List[Tuple[int, int, str, float]], List[int], List[int]]:
            candidates: List[Tuple[float, int, int, str]] = []
            for ti, st in enumerate(track_pool):
                last_obs = st["history"][-1]
                pred_box = _predict_next_box_damped(st["history"])
                for di, det in enumerate(det_pool):
                    if det.class_name != st["object_class"]:
                        continue
                    # Never match two detections from the exact same frame onto one track
                    if det.frame_id <= st["last_frame_id"]:
                        continue

                    dt = max(1e-3, det.timestamp_seconds - last_obs.timestamp_seconds)
                    iou_pred = box_iou_xyxy(pred_box, det.bbox_xyxy)
                    iou_last = box_iou_xyxy(last_obs.bbox_xyxy, det.bbox_xyxy)
                    iou_val = max(iou_pred, iou_last)
                    contain = max(
                        _box_containment(det.bbox_xyxy, pred_box),
                        _box_containment(det.bbox_xyxy, last_obs.bbox_xyxy),
                    )
                    c_prev = _box_center(last_obs.bbox_xyxy)
                    c_det = _box_center(det.bbox_xyxy)
                    norm_dist = float(np.hypot(c_det[0] - c_prev[0], c_det[1] - c_prev[1])) / diag
                    app_sim = _cosine_sim(st["embedding"], emb_map.get(det.detection_id))
                    has_emb = (st["embedding"] is not None) and (det.detection_id in emb_map)

                    if iou_val >= self.iou_match_thresh:
                        # Standard spatial IoU + appearance match
                        if has_emb and app_sim < 0.35:
                            continue
                        sc = 0.65 * iou_val + 0.35 * (max(0.0, app_sim) if has_emb else iou_val)
                        candidates.append((sc, ti, di, "iou+appearance"))
                    elif (
                        dt <= 2.5
                        and (contain >= 0.45 or iou_val >= 0.08)
                        and norm_dist <= 0.28
                        and (not has_emb or app_sim >= 0.52)
                    ):
                        # Rapid perspective scale shift (e.g. person running toward/away from camera)
                        spatial_sc = max(iou_val, 0.55 * contain)
                        app_sc = app_sim if has_emb else 0.65
                        sc = 0.45 * spatial_sc + 0.35 * app_sc + 0.20 * (1.0 - norm_dist)
                        candidates.append((sc, ti, di, "perspective_containment+appearance"))
                    elif allow_reassoc and dt <= self.max_lost_seconds:
                        max_plausible_dist = min(0.55, 0.24 * max(1.0, dt))
                        if has_emb and app_sim >= self.appearance_match_thresh and norm_dist <= max_plausible_dist:
                            sc = 0.65 * app_sim + 0.35 * (1.0 - norm_dist)
                            candidates.append((sc, ti, di, "osnet_reassociation"))
                        elif not has_emb and norm_dist <= 0.16 and dt <= 3.0:
                            sc = 0.55 * (1.0 - norm_dist)
                            candidates.append((sc, ti, di, "short_gap_spatial_continuity"))

            candidates.sort(key=lambda x: x[0], reverse=True)
            used_t, used_d = set(), set()
            matches: List[Tuple[int, int, str, float]] = []
            for sc, ti, di, mode in candidates:
                if ti not in used_t and di not in used_d:
                    used_t.add(ti)
                    used_d.add(di)
                    matches.append((ti, di, mode, sc))
            unmatched_t = [i for i in range(len(track_pool)) if i not in used_t]
            unmatched_d = [i for i in range(len(det_pool)) if i not in used_d]
            return matches, unmatched_t, unmatched_d

        for step_idx, fid in enumerate(sorted_fids):
            dets = by_frame[fid]
            frame_ts = dets[0].timestamp_seconds
            high_dets = [d for d in dets if d.confidence >= self.high_conf_thresh]
            low_dets = [d for d in dets if self.low_conf_thresh <= d.confidence < self.high_conf_thresh]

            # Stage 1: Match active tracks to high-confidence detections
            m1, un_act, un_high = _greedy_match(active, high_dets, allow_reassoc=False)
            for ti, di, mode, sc in m1:
                _update_state(active[ti], high_dets[di], step_idx, recovered=False, match_mode=mode, match_score=sc)

            # Stage 2: Match remaining active tracks to lower-confidence detections
            rem_active = [active[i] for i in un_act]
            m2, un_act2, _ = _greedy_match(rem_active, low_dets, allow_reassoc=False)
            for ti, di, mode, sc in m2:
                _update_state(rem_active[ti], low_dets[di], step_idx, recovered=False, match_mode=mode, match_score=sc)

            # Move still-unmatched active tracks into newly_lost BEFORE Stage 3 so same-frame
            # appearance/spatial fallback can recover rapid motion without spawning a split ID!
            newly_lost = []
            for idx in un_act2:
                st = rem_active[idx]
                st["status"] = TrackStatus.LOST_OCCLUDED
                newly_lost.append(st)

            kept_active = [active[ti] for ti, _, _, _ in m1] + [rem_active[ti] for ti, _, _, _ in m2]

            # Stage 3: Re-associate remaining high-conf detections against lost + newly_lost
            reassoc_pool = lost + newly_lost
            rem_high = [high_dets[i] for i in un_high]
            m3, un_reassoc, un_high2 = _greedy_match(reassoc_pool, rem_high, allow_reassoc=True)
            recovered_tracks = []
            for ti, di, mode, sc in m3:
                _update_state(
                    reassoc_pool[ti],
                    rem_high[di],
                    step_idx,
                    recovered=True,
                    match_mode=mode,
                    match_score=sc,
                )
                recovered_tracks.append(reassoc_pool[ti])

            # Age remaining lost tracks using frame-rate-independent seconds & step count
            next_lost = []
            for idx in un_reassoc:
                st = reassoc_pool[idx]
                dt_lost = frame_ts - st["last_timestamp"]
                steps_lost = step_idx - st["last_step_idx"]
                if dt_lost > self.max_lost_seconds or steps_lost > self.max_lost_steps:
                    st["status"] = TrackStatus.FINISHED
                    finished.append(st)
                else:
                    next_lost.append(st)

            # Initialize new tracks ONLY for genuinely unmatched high-confidence detections
            for idx in un_high2:
                st_new = _make_state(rem_high[idx], next_tid, step_idx)
                kept_active.append(st_new)
                association_log.append(
                    {
                        "frame_id": rem_high[idx].frame_id,
                        "timestamp_seconds": rem_high[idx].timestamp_seconds,
                        "track_id": st_new["track_id"],
                        "class_name": rem_high[idx].class_name,
                        "match_mode": "new_track_init",
                        "match_score": round(float(rem_high[idx].confidence), 4),
                    }
                )
                next_tid += 1

            active = kept_active + recovered_tracks
            lost = next_lost

        all_states = sorted(
            finished + active + lost,
            key=lambda x: (x["history"][0].timestamp_seconds, x["track_id"]),
        )

        # Post-track single-camera non-overlapping tracklet consolidation
        consolidated_states: List[dict] = []
        consolidated_merges: List[Dict[str, Any]] = []
        potential_duplicates: List[Dict[str, Any]] = []

        for st in all_states:
            merged_into_existing = False
            for prev in consolidated_states:
                if prev["object_class"] != st["object_class"]:
                    continue
                gap = st["history"][0].timestamp_seconds - prev["history"][-1].timestamp_seconds
                # NEVER merge temporally overlapping tracks (simultaneous distinct objects/people!)
                if gap <= 0.0 or gap > 3.5:
                    continue

                c_prev = _box_center(prev["history"][-1].bbox_xyxy)
                c_cur = _box_center(st["history"][0].bbox_xyxy)
                norm_dist = float(np.hypot(c_cur[0] - c_prev[0], c_cur[1] - c_prev[1])) / diag
                has_emb = (prev["embedding"] is not None) and (st["embedding"] is not None)
                app_sim = _cosine_sim(prev["embedding"], st["embedding"]) if has_emb else 0.0

                if (has_emb and app_sim >= 0.66 and norm_dist <= 0.34) or (
                    not has_emb and norm_dist <= 0.18 and gap <= 2.0
                ):
                    prev["history"].extend(st["history"])
                    prev["history"].sort(key=lambda o: o.frame_id)
                    prev["last_frame_id"] = prev["history"][-1].frame_id
                    prev["last_timestamp"] = prev["history"][-1].timestamp_seconds
                    prev["occlusion_recoveries"] += 1 + st["occlusion_recoveries"]
                    if has_emb:
                        m_emb = 0.65 * prev["embedding"] + 0.35 * st["embedding"]
                        nrm = float(np.linalg.norm(m_emb))
                        prev["embedding"] = m_emb / nrm if nrm > 1e-8 else m_emb
                    consolidated_merges.append(
                        {
                            "primary_track_id": prev["track_id"],
                            "merged_track_id": st["track_id"],
                            "object_class": st["object_class"],
                            "gap_seconds": round(float(gap), 4),
                            "appearance_similarity": round(float(app_sim), 4),
                            "normalized_distance": round(float(norm_dist), 4),
                        }
                    )
                    merged_into_existing = True
                    break
                elif (has_emb and 0.48 <= app_sim < 0.66 and norm_dist <= 0.48) or (
                    not has_emb and 0.18 < norm_dist <= 0.35 and gap <= 3.0
                ):
                    potential_duplicates.append(
                        {
                            "track_a": prev["track_id"],
                            "track_b": st["track_id"],
                            "object_class": st["object_class"],
                            "gap_seconds": round(float(gap), 4),
                            "appearance_similarity": round(float(app_sim), 4),
                            "normalized_distance": round(float(norm_dist), 4),
                            "diagnostic_state": DIAG_POTENTIAL_DUPLICATE_TRACK,
                        }
                    )

            if not merged_into_existing:
                consolidated_states.append(st)

        # Require min_confirmed_hits (>=2 frames) when video has >=3 sampled frames
        min_req = self.min_confirmed_hits if len(sorted_fids) >= 3 else 1
        confirmed_records: List[ObjectTrackRecord] = []
        unconfirmed_single_frame: List[Dict[str, Any]] = []
        track_embs: Dict[str, np.ndarray] = {}

        for st in consolidated_states:
            hist = st["history"]
            mean_conf = sum(o.confidence for o in hist) / len(hist)
            if len(hist) < min_req:
                unconfirmed_single_frame.append(
                    {
                        "track_id": st["track_id"],
                        "object_class": st["object_class"],
                        "super_category": st["super_category"],
                        "frame_id": hist[0].frame_id,
                        "timestamp_seconds": hist[0].timestamp_seconds,
                        "confidence": round(float(mean_conf), 4),
                        "bbox_xyxy": list(hist[0].bbox_xyxy),
                        "hits": len(hist),
                        "diagnostic_state": DIAG_UNCERTAIN_TRACK_ASSOCIATION,
                        "reason": (
                            f"Single-frame unassociated detection (hits={len(hist)} < min_hits={min_req}); "
                            "held out from confirmed persistent tracks."
                        ),
                    }
                )
                continue

            continuity_factor = min(1.0, 0.58 + 0.07 * len(hist))
            trk_conf = min(0.96, mean_conf * continuity_factor)
            emb_ref = None
            if st["embedding"] is not None:
                emb_ref = f"emb_{st['track_id']}"
                track_embs[emb_ref] = st["embedding"]

            confirmed_records.append(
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

        self.last_diagnostics = {
            "association_decisions": association_log,
            "consolidated_tracklets": consolidated_merges,
            "potential_duplicate_tracks": potential_duplicates,
            "unconfirmed_single_frame_tracks": unconfirmed_single_frame,
        }
        return confirmed_records, track_embs


def compute_person_and_object_metrics(
    raw_detections: Sequence[DetectionRecord],
    accepted_detections: Sequence[DetectionRecord],
    confirmed_tracks: Sequence[ObjectTrackRecord],
    sampled_timestamps: Sequence[float],
    tracker_diagnostics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute the 5 distinct person-counting concepts required by Section 4:
      A. person_detections_total (valid frame-level person detections)
      B. active_person_tracks_by_timestamp (active valid person tracks per sampled timestamp)
      C. unique_person_track_ids (distinct confirmed person tracking IDs across video)
      D. max_simultaneous_person_tracks (peak concurrent active person tracks at any timestamp)
      E. track_fragmentation_count (potentially duplicated or unconfirmed fragmented person tracks)
    """
    person_dets = [d for d in accepted_detections if d.class_name == "person"]
    raw_person_dets = [d for d in raw_detections if d.class_name == "person"]
    person_tracks = [
        t
        for t in confirmed_tracks
        if t.object_class == "person" or t.super_category == "person"
    ]

    # Compute exact concurrent active person tracks at every sampled timestamp
    active_timeline: List[Dict[str, Any]] = []
    max_simul = 0
    for ts in sampled_timestamps:
        active_ids: List[str] = []
        for pt in person_tracks:
            # Active at timestamp ts if the person track spans ts (within short sampling tolerance)
            if (pt.first_timestamp - 0.05) <= ts <= (pt.last_timestamp + 0.05):
                active_ids.append(pt.track_id)
        cnt = len(active_ids)
        if cnt > max_simul:
            max_simul = cnt
        active_timeline.append(
            {
                "timestamp_seconds": round(float(ts), 4),
                "active_person_tracks": cnt,
                "active_track_ids": active_ids,
            }
        )

    pot_dups_person = [
        d
        for d in tracker_diagnostics.get("potential_duplicate_tracks", [])
        if d.get("object_class") == "person"
    ]
    unconf_person = [
        u
        for u in tracker_diagnostics.get("unconfirmed_single_frame_tracks", [])
        if u.get("object_class") == "person"
    ]
    frag_count = len(pot_dups_person) + len(unconf_person)

    return {
        "person_detections_total": len(person_dets),
        "raw_person_detections_before_qc": len(raw_person_dets),
        "unique_person_track_ids": len(person_tracks),
        "person_track_id_list": [t.track_id for t in person_tracks],
        "max_simultaneous_person_tracks": max_simul,
        "track_fragmentation_count": frag_count,
        "consolidated_person_fragments_recovered": sum(
            1
            for m in tracker_diagnostics.get("consolidated_tracklets", [])
            if m.get("object_class") == "person"
        ),
        "active_person_tracks_timeline": active_timeline,
        "counting_disclaimer": (
            "Unique Person Track IDs reflect single-camera short-term tracklets (ByteTrack + OSNet-AIN). "
            "Maximum Simultaneous Person Tracks measures peak concurrent people visible at the same timestamp. "
            "Cross-camera person identity recognition is not supported."
        ),
    }


def build_grounded_event_descriptions(
    event_windows: Sequence[Tuple[str, float, float]],
    frame_captions: Sequence[FrameCaptionRecord],
    action_records: Sequence[TemporalActionRecord],
    confirmed_tracks: Sequence[ObjectTrackRecord],
    accepted_detections: Sequence[DetectionRecord],
) -> List[AggregatedEventCaption]:
    """
    Strictly separates confirmed detector/tracker evidence from image-level BLIP captions
    and gates low-confidence (<0.35) R3D-18 Kinetics-400 actions.
    """
    results: List[AggregatedEventCaption] = []
    confirmed_classes_all = {t.object_class for t in confirmed_tracks}

    for ev_id, s, e in event_windows:
        ev_caps = [c for c in frame_captions if s - 0.5 <= c.timestamp_seconds <= e + 0.5]
        cleaned_texts = [sanitize_blip_caption_text(c.caption_text) for c in ev_caps]
        dedup = deduplicate_captions(cleaned_texts)
        mean_cap_conf = (
            sum(c.confidence for c in ev_caps) / len(ev_caps) if ev_caps else 0.0
        )

        # Only report objects supported by QC-accepted detections (preferring confirmed tracks)
        ev_track_objs = sorted(
            {
                t.object_class
                for t in confirmed_tracks
                if t.last_timestamp >= (s - 0.15) and t.first_timestamp <= (e + 0.15)
            }
        )
        ev_det_objs = sorted(
            {
                d.class_name
                for d in accepted_detections
                if (s - 0.20) <= d.timestamp_seconds <= (e + 0.20)
                and (d.class_name in confirmed_classes_all or d.confidence >= 0.60)
            }
        )
        ev_objs = sorted(set(ev_track_objs) | set(ev_det_objs))

        ev_acts = [a for a in action_records if a.end_seconds >= s and a.start_seconds <= e]
        top_act_ctx: Optional[str] = None
        if ev_acts:
            best_act = max(ev_acts, key=lambda a: a.top1_confidence)
            if best_act.top1_confidence >= R3D_ACTION_CONFIDENCE_GATE:
                top_act_ctx = (
                    f"{best_act.top1_action} (R3D-18 Kinetics-400 score={best_act.top1_confidence:.2f})"
                )

        # Build honest, grounded event summary without promoting low-confidence caption/action guesses
        parts: List[str] = []
        if ev_objs:
            parts.append(f"Tracked/detected objects: {', '.join(ev_objs)}")
        if top_act_ctx:
            parts.append(f"Action candidate: {top_act_ctx}")
        if dedup:
            qualifier = (
                "BLIP frame caption"
                if mean_cap_conf >= BLIP_HIGH_CONFIDENCE_CAPTION_GATE
                else f"Unverified BLIP frame caption (conf={mean_cap_conf:.2f})"
            )
            parts.append(f"{qualifier}: {'; '.join(dedup[:2])}")
        if not parts:
            parts.append(f"Visual temporal proposal [{s:.2f}s–{e:.2f}s] (no high-confidence label)")

        models = sorted(
            set(
                ([c.source_model for c in ev_caps] if ev_caps else [])
                + (["torchvision.r3d_18"] if top_act_ctx else [])
                + (["ssdlite320_mobilenet_v3_large_coco"] if ev_objs else [])
            )
        )
        conf = round(float(max(0.25, min(0.85, mean_cap_conf if ev_caps else 0.35))), 4)
        results.append(
            AggregatedEventCaption(
                event_id=ev_id,
                start_seconds=round(float(s), 4),
                end_seconds=round(float(e), 4),
                frame_captions=ev_caps,
                deduplicated_captions=dedup,
                top_action_context=top_act_ctx,
                observed_objects=ev_objs,
                event_description=" | ".join(parts),
                confidence=conf,
                source_models=models,
            )
        )
    return results


class QualityControlledPerceptionEngine(SharedPerceptionEngine):
    """
    Drop-in SharedPerceptionEngine replacement preserving 8 GB VRAM sequential
    unloading while adding native-resolution bbox scaling, detection QC,
    tracker re-association/consolidation, and per-video diagnostic metadata.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tracker = RefinedByteStyleTracker()  # type: ignore[assignment]
        self.diagnostics_by_video: Dict[str, Dict[str, Any]] = {}

    def process_video(
        self,
        video_path: Any,
        evidence_db_path: Any = None,
        max_sampled_frames: int = 24,
        caption_stride: int = 4,
        run_shared_phase1_rep: bool = True,
        mock_detections: Optional[Sequence[DetectionRecord]] = None,
        event_windows: Optional[Sequence[Tuple[str, float, float]]] = None,
    ) -> UnifiedPerceptionOutput:
        from pathlib import Path

        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video not found: {vpath}")

        vram_log: List[Dict[str, Any]] = []
        timings: Dict[str, float] = {}

        # Stage 1: Single-pass Video Decoding
        t0 = time.perf_counter()
        v_sha = _sha256_file(vpath)
        decoded = VideoDecoder(max_detection_frames=max_sampled_frames).decode(vpath)
        frames_rgb = decoded.sampled_frames_rgb
        frame_ids = list(decoded.sampled_frame_indices)
        timestamps = list(decoded.sampled_timestamps)
        meta = decoded.metadata
        dur = max(1e-3, float(meta.duration_seconds))
        timings["1_video_decoding"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_1_decoded", vram_log)

        # Stage 2: Shared Visual Features (CLIP + R3D-18 bins -> unload)
        t0 = time.perf_counter()
        shared_rep = None
        if run_shared_phase1_rep:
            shared_rep = self.shared_video_engine.process_video(vpath, run_detection=False)
            self.gpu.unload_all()
        timings["2_shared_visual_features"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_2_shared_features_released", vram_log)

        # Stage 3: SSDLite320 Detection + Inference-Time Detection QC (-> unload)
        t0 = time.perf_counter()
        if mock_detections is not None:
            raw_detections_resized = list(mock_detections)
        else:
            raw_detections_resized = self.detector.detect_frames(frames_rgb, frame_ids, timestamps)
            self.detector.unload()

        # Extract OSNet-AIN crops BEFORE rescaling bbox_xyxy from det_frame to native meta.width x meta.height!
        det_embs: Dict[str, np.ndarray] = {}
        osnet = self._get_osnet_cpu()
        if osnet is not None and raw_detections_resized:
            frame_lookup = {fid: fr for fid, fr in zip(frame_ids, frames_rgb)}
            person_dets_raw = [
                d
                for d in raw_detections_resized
                if d.class_name == "person" and d.frame_id in frame_lookup
            ]
            crops, crop_ids = [], []
            for d in person_dets_raw:
                fr = frame_lookup[d.frame_id]
                x1, y1, x2, y2 = [int(round(v)) for v in d.bbox_xyxy]
                crop = fr[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
                if crop.size > 0:
                    crops.append(crop)
                    crop_ids.append(d.detection_id)
            if crops:
                embs = osnet.encode_crops(crops)
                for cid, vec in zip(crop_ids, embs):
                    det_embs[cid] = vec

        # Rescale ALL raw detections to exact native video dimensions (meta.width x meta.height)
        native_w, native_h = int(meta.width), int(meta.height)
        raw_detections_native: List[DetectionRecord] = []
        for d in raw_detections_resized:
            sx = native_w / max(1.0, float(d.image_width))
            sy = native_h / max(1.0, float(d.image_height))
            scaled_box = _rescale_bbox(d.bbox_xyxy, sx, sy, native_w, native_h)
            raw_detections_native.append(
                d.model_copy(
                    update={
                        "bbox_xyxy": scaled_box,
                        "image_width": native_w,
                        "image_height": native_h,
                    }
                )
            )

        detections, quarantined_detections = filter_detections_with_qc(raw_detections_native)
        timings["3_object_detection"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_3_detection_released", vram_log)

        # Stage 4: Refined ByteStyle Multi-Object Tracking + Identity Association
        t0 = time.perf_counter()
        diag_px = float(np.hypot(native_w, native_h))
        assert isinstance(self.tracker, RefinedByteStyleTracker)
        tracks, track_embs = self.tracker.track(
            detections, appearance_embeddings=det_embs, image_diag_pixels=diag_px
        )
        identity_hyps = self.identity_assoc.associate_tracklets(
            tracks, track_embeddings=track_embs, image_diag_pixels=diag_px
        )
        timings["4_tracking_and_identity"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_4_tracking_identity", vram_log)

        # Stage 5: Action Recognition (R3D-18 Kinetics-400 -> unload)
        t0 = time.perf_counter()
        actions = self.action_recognizer.recognize_actions(frames_rgb, frame_ids, timestamps)
        self.action_recognizer.unload()
        timings["5_action_recognition"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_5_action_released", vram_log)

        # Stage 6: Frame Captioning (BLIP-base FP16 -> unload + repetition sanitizer)
        t0 = time.perf_counter()
        cap_idxs = list(range(0, len(frames_rgb), max(1, caption_stride)))
        cap_frames = [frames_rgb[i] for i in cap_idxs]
        cap_fids = [frame_ids[i] for i in cap_idxs]
        cap_ts = [timestamps[i] for i in cap_idxs]
        raw_captions = self.captioner.caption_frames(
            cap_frames, cap_fids, cap_ts, allow_fallback_if_missing=True
        )
        self.captioner.unload()
        frame_captions = [
            c.model_copy(update={"caption_text": sanitize_blip_caption_text(c.caption_text)})
            for c in raw_captions
        ]
        timings["6_frame_captioning"] = round(time.perf_counter() - t0, 3)
        self._record_vram("p4_6_blip_released", vram_log)

        # Stage 7: Grounded Temporal Event Descriptions
        t0 = time.perf_counter()
        if event_windows is None:
            n_ev = 4
            edges = np.linspace(0.0, dur, n_ev + 1)
            event_windows = [
                (f"evt_{i + 1:03d}", float(edges[i]), float(edges[i + 1])) for i in range(n_ev)
            ]
        event_descriptions = build_grounded_event_descriptions(
            event_windows=event_windows,
            frame_captions=frame_captions,
            action_records=actions,
            confirmed_tracks=tracks,
            accepted_detections=detections,
        )
        timings["7_event_aggregation"] = round(time.perf_counter() - t0, 3)

        # Stage 8: Conservative 4-Level Event-to-Object Grounding (confirmed tracks only)
        t0 = time.perf_counter()
        grounding_links = self.grounder.ground_events_to_objects(event_descriptions, tracks)
        timings["8_event_object_grounding"] = round(time.perf_counter() - t0, 3)

        # Stage 9: Visual Evidence Storage
        t0 = time.perf_counter()
        store_path_str: Optional[str] = None
        if evidence_db_path is not None:
            store = VisualEvidenceStore(evidence_db_path)
            ev_records: List[VisualEvidenceRecord] = []
            for ed in event_descriptions:
                ev_records.append(
                    VisualEvidenceRecord(
                        evidence_id=f"evi_{meta.video_id}_{ed.event_id}",
                        video_id=meta.video_id,
                        video_sha256=v_sha,
                        evidence_type="event_caption",
                        start_seconds=ed.start_seconds,
                        end_seconds=ed.end_seconds,
                        frame_indices=[c.frame_id for c in ed.frame_captions],
                        caption=ed.event_description,
                        detected_objects=ed.observed_objects,
                        action_label=ed.top_action_context,
                        model_confidence=ed.confidence,
                        source_model="+".join(ed.source_models) or "phase4_caption_aggregator",
                    )
                )
            for tr in tracks:
                ev_records.append(
                    VisualEvidenceRecord(
                        evidence_id=f"evi_{meta.video_id}_{tr.track_id}",
                        video_id=meta.video_id,
                        video_sha256=v_sha,
                        evidence_type="object_track",
                        start_seconds=tr.first_timestamp,
                        end_seconds=tr.last_timestamp,
                        frame_indices=[o.frame_id for o in tr.bbox_history],
                        bbox_xyxy=list(tr.bbox_history[0].bbox_xyxy),
                        track_id=tr.track_id,
                        detected_objects=[tr.object_class],
                        caption=f"Track {tr.track_id} ({tr.object_class}, {len(tr.bbox_history)} obs)",
                        model_confidence=tr.track_confidence,
                        source_model="SSDLite320+RefinedByteStyle+OSNet",
                    )
                )
            store.insert_many(ev_records)
            store_path_str = str(store.db_path)
        timings["9_evidence_storage"] = round(time.perf_counter() - t0, 3)

        # Compute comprehensive person metrics & action/detection/tracking diagnostics
        person_metrics = compute_person_and_object_metrics(
            raw_detections=raw_detections_native,
            accepted_detections=detections,
            confirmed_tracks=tracks,
            sampled_timestamps=timestamps,
            tracker_diagnostics=self.tracker.last_diagnostics,
        )
        action_diagnostics = [
            {
                "clip_id": a.clip_id,
                "start_seconds": a.start_seconds,
                "end_seconds": a.end_seconds,
                "raw_kinetics_top1": a.top1_action,
                "raw_kinetics_confidence": a.top1_confidence,
                "accepted_for_event_grounding": a.top1_confidence >= R3D_ACTION_CONFIDENCE_GATE,
                "diagnostic_state": (
                    "MODEL_PREDICTED_ACTION"
                    if a.top1_confidence >= R3D_ACTION_CONFIDENCE_GATE
                    else DIAG_LOW_CONFIDENCE_ACTION
                ),
                "vocabulary_note": (
                    "Kinetics-400 (400 human activity classes; lacks specialized CCTV/ATM/forensic classes)."
                ),
            }
            for a in actions
        ]

        self.diagnostics_by_video[meta.video_id] = {
            "video_id": meta.video_id,
            "native_resolution": [native_w, native_h],
            "num_sampled_frames": len(frame_ids),
            "raw_detections_count": len(raw_detections_native),
            "accepted_detections_count": len(detections),
            "quarantined_low_confidence_detections": quarantined_detections,
            "confirmed_tracks_count": len(tracks),
            "person_metrics": person_metrics,
            "tracking_diagnostics": self.tracker.last_diagnostics,
            "action_diagnostics": action_diagnostics,
            "frame_captions_diagnostic": [
                {
                    "frame_id": c.frame_id,
                    "timestamp_seconds": c.timestamp_seconds,
                    "caption_text": c.caption_text,
                    "confidence": c.confidence,
                    "is_image_level_caption": True,
                    "high_confidence_gate_passed": c.confidence >= BLIP_HIGH_CONFIDENCE_CAPTION_GATE,
                }
                for c in frame_captions
            ],
        }

        self.release_gpu()
        self._record_vram("p4_final_all_released", vram_log)

        return UnifiedPerceptionOutput(
            video_id=meta.video_id,
            video_path=str(vpath.resolve()),
            video_sha256=v_sha,
            video_duration_seconds=dur,
            fps=float(meta.fps),
            image_width=native_w,
            image_height=native_h,
            sampled_frame_ids=frame_ids,
            sampled_timestamps=timestamps,
            shared_video_rep=shared_rep,
            detections=detections,
            tracks=tracks,
            identity_hypotheses=identity_hyps,
            actions=actions,
            frame_captions=frame_captions,
            event_descriptions=event_descriptions,
            grounding_links=grounding_links,
            evidence_store_path=store_path_str,
            stage_vram_telemetry=vram_log,
            stage_timings_sec=timings,
        )


class RefinedEventTimelineEngine(Phase5EventTimelineEngine):
    """
    Upgraded Feature 01 Automatic Event Timeline Engine:
      - Eliminates redundant overlapping sub-proposals that merely duplicate an
        adjacent segment's caption and object set.
      - Strictly separates confirmed tracked/detected objects, image-level BLIP
        frame captions, and R3D-18 Kinetics-400 action candidates.
      - Suppresses low-confidence (<0.35) Kinetics-400 actions (such as 'pumping gas'
        at 0.197 or 'unloading truck' at 0.288) from being asserted as event actions.
      - Avoids presenting low-confidence unverified BLIP nouns ('vending machine' at
        conf 0.41) as factual event labels; emits neutral, grounded descriptions with
        explicit UNVERIFIED_EVENT_PROPOSAL diagnostic metadata.
    """

    def build_timeline(
        self,
        ctx: Phase5VideoContext,
        nms_iou_threshold: float = 0.42,
        max_events: int = 5,
    ) -> Dict[str, Any]:
        rep = ctx.perception.shared_video_rep
        assert rep is not None
        dur = max(1e-3, ctx.video_duration_seconds)
        vis_bins = np.asarray(rep.visual_bins_16, dtype=np.float32)  # [16, 1024]
        bounds = list(rep.bin_bounds_16)
        n = len(bounds)

        novelty = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            c_sim = float(np.dot(_unit(vis_bins[i, :512]), _unit(vis_bins[i - 1, :512])))
            r_sim = float(np.dot(_unit(vis_bins[i, 512:]), _unit(vis_bins[i - 1, 512:])))
            novelty[i] = max(0.0, 1.0 - 0.5 * (c_sim + r_sim))

        # Keep genuine change-point splits above minimal novelty floor to avoid over-fragmenting static shots
        novelty_floor = max(0.045, float(np.percentile(novelty[1:], 65)) * 0.75) if n > 2 else 0.0
        split_candidates = [
            k
            for k in sorted(range(2, n - 1), key=lambda idx: float(novelty[idx]), reverse=True)
            if float(novelty[k]) >= novelty_floor
        ]
        # Avoid splits that are only 1 bin apart unless novelty is genuinely sharp (>= 0.14)
        filtered_splits: List[int] = []
        for cand in split_candidates:
            if any(abs(cand - prev) <= 1 and float(novelty[cand]) < 0.14 for prev in filtered_splits):
                continue
            filtered_splits.append(cand)
            if len(filtered_splits) >= 3:
                break

        splits = sorted({0, n} | set(filtered_splits))
        raw_props: List[Tuple[float, float, float]] = []
        for a, b in zip(splits, splits[1:]):
            if b <= a:
                continue
            s_sec = float(bounds[a][0])
            e_sec = float(bounds[b - 1][1])
            b_sc = float(min(0.92, 0.45 + 0.5 * max(novelty[a], novelty[b - 1])))
            raw_props.append((s_sec, e_sec, b_sc))

        raw_props.sort(key=lambda x: x[2], reverse=True)
        kept: List[Tuple[float, float, float]] = []
        for s, e, sc in raw_props:
            if any(_tiou((s, e), (ks, ke)) > nms_iou_threshold for ks, ke, _ in kept):
                continue
            kept.append((s, e, sc))
            if len(kept) >= max_events:
                break
        kept.sort(key=lambda x: (x[0], x[1]))

        confirmed_tracks = ctx.perception.tracks
        confirmed_classes = {t.object_class for t in confirmed_tracks}

        timeline_dicts: List[Dict[str, Any]] = []
        for idx, (s, e, sc) in enumerate(kept, start=1):
            # 1. Confirmed tracked & detected objects active during [s, e]
            active_tracks = [
                t
                for t in confirmed_tracks
                if t.last_timestamp >= (s - 0.15) and t.first_timestamp <= (e + 0.15)
            ]
            objs = sorted(
                {t.object_class for t in active_tracks}
                | {
                    d.class_name
                    for d in ctx.perception.detections
                    if (s - 0.20) <= d.timestamp_seconds <= (e + 0.20)
                    and (d.class_name in confirmed_classes or d.confidence >= 0.60)
                }
            )

            # 2. Separate BLIP image-level captions (cleaned & deduplicated)
            ev_caps = [
                c
                for c in ctx.perception.frame_captions
                if (s - 0.5) <= c.timestamp_seconds <= (e + 0.5)
            ]
            dedup_caps = deduplicate_captions([sanitize_blip_caption_text(c.caption_text) for c in ev_caps])
            max_cap_conf = max((c.confidence for c in ev_caps), default=0.0)

            # 3. Gate R3D-18 Kinetics-400 action interpretation
            acts = [
                a for a in ctx.perception.actions if a.end_seconds >= s and a.start_seconds <= e
            ]
            best_act = max(acts, key=lambda a: a.top1_confidence) if acts else None
            raw_act_label = best_act.top1_action if best_act else None
            raw_act_conf = best_act.top1_confidence if best_act else 0.0

            if best_act and best_act.top1_confidence >= R3D_ACTION_CONFIDENCE_GATE:
                top_act = best_act.top1_action
                act_verified_gate = True
            else:
                top_act = "uncertain_action"
                act_verified_gate = False

            # 4. Describe motion/spatial posture of primary tracked objects during [s, e]
            motion_cue = ""
            person_trks = [t for t in active_tracks if t.object_class == "person"]
            if person_trks:
                pt = person_trks[0]
                seg_obs = [
                    o for o in pt.bbox_history if (s - 0.25) <= o.timestamp_seconds <= (e + 0.25)
                ]
                if len(seg_obs) >= 2:
                    a0 = _box_area(seg_obs[0].bbox_xyxy)
                    a1 = _box_area(seg_obs[-1].bbox_xyxy)
                    c0 = _box_center(seg_obs[0].bbox_xyxy)
                    c1 = _box_center(seg_obs[-1].bbox_xyxy)
                    disp = float(np.hypot(c1[0] - c0[0], c1[1] - c0[1]))
                    diag_px = float(np.hypot(ctx.perception.image_width, ctx.perception.image_height))
                    if a0 > 1e-3 and (a1 / a0) <= 0.55:
                        motion_cue = "moving away into background"
                    elif a0 > 1e-3 and (a1 / a0) >= 1.75:
                        motion_cue = "approaching foreground"
                    elif (disp / max(1.0, diag_px)) >= 0.12:
                        motion_cue = "moving across scene"
                    else:
                        motion_cue = "active in foreground"
                else:
                    motion_cue = "visible in scene"

            # 5. Construct neutral, evidence-grounded event proposal description
            if person_trks:
                tid_list = ", ".join(t.track_id for t in person_trks[:2])
                base_desc = f"Tracked person ({tid_list}) {motion_cue} [{s:.1f}s–{e:.1f}s]"
                other_objs = [o for o in objs if o != "person"]
                if other_objs:
                    base_desc += f" with {', '.join(other_objs)}"
            elif objs:
                base_desc = f"Tracked {', '.join(objs)} observed during [{s:.1f}s–{e:.1f}s]"
            else:
                base_desc = f"Temporal change-point segment [{s:.1f}s–{e:.1f}s]"

            if act_verified_gate and best_act is not None:
                base_desc += f" · Action cue: {best_act.top1_action} ({best_act.top1_confidence:.2f})"
            if dedup_caps and max_cap_conf >= BLIP_HIGH_CONFIDENCE_CAPTION_GATE:
                base_desc += f" · Frame caption: {dedup_caps[0]}"

            prop = TimelineEventProposal(
                event_id=f"tl_evt_{idx:03d}",
                start_seconds=round(s, 4),
                end_seconds=round(e, 4),
                boundary_score=round(sc, 4),
                confidence=round(min(0.82, sc * 0.88), 4),
                description=base_desc,
                top_action=top_act,
                observed_objects=objs,
                source_models=["CLIP-ViT-B/32", "R3D-18", "BLIP-base", "SSDLite320"],
            )
            d = prop.model_dump()
            # Attach separated provenance & diagnostic fields (Section 6 & 7)
            d["diagnostic_state"] = DIAG_UNVERIFIED_EVENT_PROPOSAL
            d["verification_status"] = DIAG_UNVERIFIED_EVENT_PROPOSAL
            d["tracked_object_ids"] = [t.track_id for t in active_tracks]
            d["blip_frame_captions"] = dedup_caps
            d["blip_max_confidence"] = round(float(max_cap_conf), 4)
            d["action_interpretation"] = {
                "displayed_action": top_act,
                "action_gate_passed": act_verified_gate,
                "raw_kinetics400_top1": raw_act_label,
                "raw_kinetics400_confidence": round(float(raw_act_conf), 4),
                "confidence_threshold": R3D_ACTION_CONFIDENCE_GATE,
            }
            timeline_dicts.append(d)

        return {
            "feature": "feature_01_automatic_event_timeline_phase5_qc",
            "video_id": ctx.video_id,
            "video_duration_seconds": dur,
            "training_status": Phase5TrainingStatus.TRAINING_BLOCKED_NO_VALID_DATA.value,
            "num_events": len(timeline_dicts),
            "timeline": timeline_dicts,
            "localization_disclaimer": (
                "Unsupervised multimodal change-point proposals (UNVERIFIED_EVENT_PROPOSAL); "
                "low-confidence (<0.35) Kinetics-400 actions and low-confidence BLIP captions "
                "are separated from confirmed detector/tracker grounding."
            ),
        }


def install_perception_qc_into_hardened_api(hardened_api: Any) -> Any:
    """
    Inject QualityControlledPerceptionEngine and RefinedEventTimelineEngine into an
    initialized PreWebHardenedAPI instance, and enrich execute_hardened() outputs with
    person_metrics and perception_diagnostics without modifying Phase 1–6.5 source files.
    """
    base_orch = hardened_api.orchestrator.base
    bus = base_orch.bus

    qc_perception = QualityControlledPerceptionEngine(
        registry=bus.registry,
        gpu_manager=bus.gpu,
        shared_video_engine=bus.shared_video_engine,
        offline=True,
        prefer_cuda=(bus.gpu.device == "cuda"),
        enable_blip=bus.perception_engine.enable_blip,
    )
    bus.perception_engine = qc_perception
    bus._context_cache.clear()

    # Patch Phase5EventTimelineEngine inside phase6.orchestrator.unified_orchestrator namespace at runtime
    import phase6.orchestrator.unified_orchestrator as uo_mod

    uo_mod.Phase5EventTimelineEngine = RefinedEventTimelineEngine  # type: ignore[misc]

    # Wrap hardened_api.orchestrator.execute_hardened to attach person_metrics & perception_diagnostics
    orig_execute = hardened_api.orchestrator.execute_hardened

    def _enriched_execute_hardened(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        # Upgrade default 16-frame sparse sampling to 24 frames for smoother tracking unless caller asked higher
        if kwargs.get("max_sampled_frames", 16) == 16:
            kwargs["max_sampled_frames"] = 24
        res = orig_execute(*args, **kwargs)
        if res.get("status") == "OK":
            orch = res.get("orchestrator_result", {})
            vid_id = orch.get("video_id")
            diag = qc_perception.diagnostics_by_video.get(vid_id)
            if diag is not None:
                orch["perception_diagnostics"] = diag
                f05 = orch.get("feature_outputs", {}).get("05")
                if isinstance(f05, dict):
                    f05["person_metrics"] = diag["person_metrics"]
                    f05["tracking_diagnostics"] = diag["tracking_diagnostics"]
                    f05["quarantined_low_confidence_detections"] = diag[
                        "quarantined_low_confidence_detections"
                    ]
        return res

    hardened_api.orchestrator.execute_hardened = _enriched_execute_hardened
    return hardened_api
