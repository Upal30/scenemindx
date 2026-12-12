"""Module B — Multi-Scale Evidence Candidate Generation.

Reuses the Phase 1 SharedVideoRepresentation (zero redundant video decoding) and
all available frozen encoders (CLIP ViT-B/32, R3D-18, all-MiniLM-L6-v2, SSDLite320,
OSNet-AIN) plus untouched V10 & V8 HDEAP checkpoints to generate multi-scale
temporal evidence candidates with preserved timestamps.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from inference.checkpoint_loader import (
    load_v7_v8_head,
    load_v10_checkpoint,
    predict_v7_v8,
    score_v10_model,
)
from inference.feature_math import (
    cos_sim,
    evidence_features,
    hdeap_v8_feature,
    iou,
    pool,
    relative_features,
    temporal_aux,
    unit,
)
from phase2.feature_10_hdeap.evidence_engine.schemas import (
    EvidenceCandidate,
    HDEAPBudgetConfig,
    StructuredHypothesis,
)
from pretrained.registry import ModelRegistry
from shared_engine.representation_bus import SharedVideoEngine, SharedVideoRepresentation


def _multiscale_16bin_windows(
    max_single_frac: float = 0.45, min_single_frac: float = 0.05
) -> List[Tuple[float, float, str]]:
    """Generate fine & mid-scale temporal windows over 16 bins (no degenerate 100%-video window)."""
    n = 16
    out: List[Tuple[float, float, str]] = []
    # Widths 1, 2, 3, 4, 6, 8 bins -> 6.25% to 50% of video
    for w in (1, 2, 3, 4, 6, 8):
        frac = w / n
        if frac < min_single_frac - 1e-6 or frac > max(max_single_frac, 0.50) + 1e-6:
            continue
        scale_tag = "fine_16bin" if w <= 3 else "mid_16bin"
        for i in range(n - w + 1):
            out.append((i / n, (i + w) / n, scale_tag))
    return out


class MultiScaleCandidateGenerator:
    """Module B: Generates & featurizes multi-scale candidate evidence intervals."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        engine: Optional[SharedVideoEngine] = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.engine = engine
        self._v10_ck = None
        self._v8_bundle = None

    def _load_v10(self):
        if self._v10_ck is None:
            p = self.registry.feature_checkpoint("10")
            if p and p.is_file():
                self._v10_ck = load_v10_checkpoint(p)
        return self._v10_ck

    def _load_v8(self):
        if self._v8_bundle is None:
            p = self.registry.feature_checkpoint("10", proxy=True)
            if p and p.is_file():
                dev = self.engine.gpu.device if self.engine else "cpu"
                self._v8_bundle = load_v7_v8_head(p, device=dev)
        return self._v8_bundle

    def generate(
        self,
        structured_hyp: StructuredHypothesis,
        rep: SharedVideoRepresentation,
        budget: Optional[HDEAPBudgetConfig] = None,
        competing_hypothesis: Optional[str] = None,
    ) -> List[EvidenceCandidate]:
        if self.engine is None:
            raise RuntimeError("SharedVideoEngine is required for MultiScaleCandidateGenerator.")
        cfg = budget or HDEAPBudgetConfig()
        dur = max(rep.metadata.duration_seconds, 1e-6)
        v16 = rep.visual_bins_16
        v8 = rep.visual_bins_8
        dev = self.engine.gpu.device

        # 1. Collect multi-scale candidate intervals (16-bin grid + F01 events + object-track spans)
        raw_windows: List[Tuple[float, float, str]] = _multiscale_16bin_windows(
            max_single_frac=cfg.max_single_window_fraction,
            min_single_frac=cfg.min_single_window_fraction,
        )
        for ev in rep.events:
            frac = ev.norm_end - ev.norm_start
            if cfg.min_single_window_fraction <= frac <= 0.65:
                raw_windows.append((ev.norm_start, ev.norm_end, "event_proposal"))

        # Add object-track active spans (padded slightly if single-frame)
        target_terms = [
            t.lower()
            for t in [structured_hyp.main_actor, structured_hyp.target_object]
            if t
        ]
        for tr in rep.tracks:
            s_n = max(0.0, (tr.start_seconds - 0.15) / dur)
            e_n = min(1.0, (tr.end_seconds + 0.15) / dur)
            if e_n - s_n < cfg.min_single_window_fraction:
                mid = (s_n + e_n) / 2.0
                half = cfg.min_single_window_fraction / 2.0
                s_n, e_n = max(0.0, mid - half), min(1.0, mid + half)
            if e_n > s_n and (e_n - s_n) <= 0.65:
                raw_windows.append((s_n, e_n, "object_track_span"))

        # Deduplicate near-identical raw windows (IoU > 0.92)
        dedup_windows: List[Tuple[float, float, str]] = []
        for s_n, e_n, src in raw_windows:
            if not (0.0 <= s_n < e_n <= 1.0):
                continue
            if any(iou((s_n, e_n), (ps, pe)) > 0.92 for ps, pe, _ in dedup_windows):
                continue
            dedup_windows.append((float(s_n), float(e_n), src))

        # 2. Encode hypothesis, expected criteria, and conflicting observations via CLIP + MiniLM
        hyp_text = structured_hyp.raw_hypothesis
        q_text = structured_hyp.question or f"Does the video show: {hyp_text}?"
        exp_texts = structured_hyp.expected_visual_evidence or [hyp_text]
        conflict_texts = list(structured_hyp.conflicting_observations)
        if competing_hypothesis:
            conflict_texts.insert(0, competing_hypothesis.strip())

        all_clip_texts = list(dict.fromkeys([hyp_text, q_text, f"{q_text} {hyp_text}"] + exp_texts + conflict_texts))
        clip_lookup = dict(zip(all_clip_texts, self.engine.encode_texts_clip(all_clip_texts)))
        hyp_clip = clip_lookup[hyp_text]
        q_clip = clip_lookup[q_text]
        qh_clip = clip_lookup[f"{q_text} {hyp_text}"]
        exp_clips = np.stack([clip_lookup[t] for t in exp_texts], axis=0)
        conflict_clips = (
            np.stack([clip_lookup[t] for t in conflict_texts], axis=0)
            if conflict_texts
            else np.empty((0, 512), dtype=np.float32)
        )

        # MiniLM semantic text encoding for object/tag relevance
        hyp_minilm = self.engine.encode_texts_minilm([hyp_text])[0]

        # 3. Precompute V10 human-evidence scores over the 8-bin grid (projected by max-IoU to multi-scale windows)
        v10_ck = self._load_v10()
        v10_wins: List[Tuple[float, float]] = []
        v10_scores: Optional[np.ndarray] = None
        if v10_ck is not None:
            x_ev, _, v10_wins = evidence_features(v8, q_clip, qh_clip)
            v10_scores = score_v10_model(
                v10_ck["model"], relative_features(x_ev, ["q"] * len(x_ev)), device=dev
            )

        # 4. Precompute V8 two-hypothesis discriminative scores if competing/conflict text exists
        v8_bundle = self._load_v8()
        v8_scores: Optional[np.ndarray] = None
        v8_ref_conflict = conflict_clips[0] if len(conflict_clips) > 0 else None
        if v8_bundle is not None and v8_ref_conflict is not None and dedup_windows:
            xs_v8 = np.stack(
                [hdeap_v8_feature(v16, hyp_clip, v8_ref_conflict, s, e) for s, e, _ in dedup_windows],
                axis=0,
            )
            aux_v8 = np.stack(
                [temporal_aux(v16, s, e, hyp_clip, v8_ref_conflict) for s, e, _ in dedup_windows],
                axis=0,
            )
            probs_v8, _ = predict_v7_v8(v8_bundle, xs_v8, aux_v8)
            v8_scores = probs_v8[:, 1]

        # 5. Frame-bin similarity arrays for temporal context contrast & motion consistency
        bin_clip = unit(v16[:, :512])
        bin_mot = unit(v16[:, 512:])
        bin_sim_hyp = bin_clip @ hyp_clip
        bin_centers = (np.arange(len(v16)) + 0.5) / len(v16)
        global_mot = unit(bin_mot.mean(0))

        # Pre-encode unique detected object labels with MiniLM for semantic relevance
        unique_det_labels = sorted({d.label for d in rep.detections})
        label_minilm_sim: Dict[str, float] = {}
        if unique_det_labels:
            lab_embs = self.engine.encode_texts_minilm(unique_det_labels)
            for lab, emb in zip(unique_det_labels, lab_embs):
                label_minilm_sim[lab] = float(cos_sim(emb, hyp_minilm))

        candidates: List[EvidenceCandidate] = []
        for idx, (s_n, e_n, scale_src) in enumerate(dedup_windows, 1):
            s_sec = round(float(s_n * dur), 4)
            e_sec = round(float(e_n * dur), 4)
            pooled = pool(v16, s_n, e_n)
            vis_vec = pooled[:512]
            mot_vec = pooled[512:]

            vis_sim = float(cos_sim(vis_vec, hyp_clip))
            exp_sim = float(np.max(exp_clips @ vis_vec))

            conf_sim = 0.0
            conf_text = None
            if len(conflict_clips) > 0:
                c_sims = conflict_clips @ vis_vec
                best_ci = int(np.argmax(c_sims))
                conf_sim = float(c_sims[best_ci])
                conf_text = conflict_texts[best_ci]

            # Temporal context contrast: inside-window mean similarity minus outside-window mean
            inside = (bin_centers >= s_n) & (bin_centers < e_n)
            if not inside.any():
                inside[int(np.argmin(np.abs(bin_centers - (s_n + e_n) / 2.0)))] = True
            in_mean = float(bin_sim_hyp[inside].mean())
            out_mean = float(bin_sim_hyp[~inside].mean()) if (~inside).any() else in_mean
            ctx_contrast = float(in_mean - out_mean)

            # Motion consistency: coherence of interior motion bins relative to pooled motion + boundary change
            in_mot = bin_mot[inside]
            mot_coherence = float(np.mean(in_mot @ mot_vec)) if len(in_mot) > 0 else 0.5
            mot_distinct = float(1.0 - cos_sim(mot_vec, global_mot))
            mot_score = float(np.clip(0.65 * mot_coherence + 0.35 * mot_distinct, 0.0, 1.0))

            # Object participation & semantic relevance via SSDLite320 + MiniLM (+ OSNet if person track)
            dets = rep.detections_in_interval(s_sec, e_sec)
            det_labels = sorted({d.label for d in dets})
            ov_events = [e.event_id for e in rep.events_in_interval(s_sec, e_sec)]

            obj_part = 0.0
            sem_rel = 0.0
            provenance = ["clip_vit_b32", "r3d_18"]
            if det_labels:
                provenance.append("ssdlite320")
                provenance.append("all_minilm_l6_v2")
                sem_rel = float(max(label_minilm_sim.get(lab, 0.0) for lab in det_labels))
                # Direct match bonus if actor or target object appears in detections
                direct_hits = sum(
                    1 for t in target_terms if any(t in lab.lower() or lab.lower() in t for lab in det_labels)
                )
                obj_part = min(1.0, 0.5 * sem_rel + 0.25 * direct_hits + 0.10 * min(len(dets), 3) / 3.0)
                if any(d.has_osnet_embedding for d in dets):
                    provenance.append("osnet_ain_msmt17")
            else:
                # Fallback semantic relevance from visual-text alignment if no COCO object detected
                sem_rel = float(np.clip(vis_sim, 0.0, 1.0))

            # Map V10 score by best-IoU 8-bin window
            v10_sc: Optional[float] = None
            if v10_scores is not None and v10_wins:
                best_j = int(np.argmax([iou((s_n, e_n), w8) for w8 in v10_wins]))
                v10_sc = round(float(v10_scores[best_j]), 5)
                provenance.append("feature_10_hdeap_human_evidence_v10")

            v8_sc: Optional[float] = None
            if v8_scores is not None:
                v8_sc = round(float(v8_scores[idx - 1]), 5)
                provenance.append("feature_10_hdeap_v8")

            candidates.append(
                EvidenceCandidate(
                    candidate_id=f"cand_{idx:03d}",
                    start_seconds=s_sec,
                    end_seconds=e_sec,
                    norm_start=round(s_n, 5),
                    norm_end=round(e_n, 5),
                    duration_fraction=round(float(e_n - s_n), 5),
                    scale_source=scale_src,
                    visual_similarity=round(vis_sim, 5),
                    expected_evidence_similarity=round(exp_sim, 5),
                    conflicting_visual_similarity=round(conf_sim, 5),
                    matched_conflict_text=conf_text,
                    motion_consistency=round(mot_score, 5),
                    semantic_relevance=round(sem_rel, 5),
                    object_participation=round(obj_part, 5),
                    temporal_context_contrast=round(ctx_contrast, 5),
                    v10_ranker_score=v10_sc,
                    v8_discriminative_score=v8_sc,
                    detected_objects=det_labels,
                    overlapping_event_ids=ov_events,
                    model_provenance=list(dict.fromkeys(provenance)),
                )
            )

        return candidates
