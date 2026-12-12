"""
Phase 6 Feature 11 — MARS Partial AI Manipulation Detection Adapter.

Wraps Phase 1 EnhancedMARSRunner under UnifiedGPUOrchestrator (stage 'forensics_mars'),
preserving:
  - video_fake_probability
  - frame_contributions
  - 24x24 patch attribution shape/summary
  - suspicious_timestamps
  - spatial_hotspots
  - model_provenance

Manipulation outputs are kept strictly separate from semantic event evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from inference.mars_v6_enhanced import EnhancedMARSRunner
from phase6.gpu_orchestrator.gpu_orchestrator import UnifiedGPUOrchestrator
from phase6.schemas.contracts import ManipulationAnalysisResult
from pretrained.registry import ModelRegistry


class UnifiedMARSAdapter:
    """Sequential-GPU wrapper for Feature 11 MARS ONNX forensics."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_orch: Optional[UnifiedGPUOrchestrator] = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.gpu_orch = gpu_orch or UnifiedGPUOrchestrator()
        self._runner = EnhancedMARSRunner(registry=self.registry, gpu_manager=self.gpu_orch.gpu)

    def analyze(self, video_id: str, video_path: str | Path) -> ManipulationAnalysisResult:
        if not self._runner.is_available():
            return ManipulationAnalysisResult(
                video_id=video_id,
                available=False,
                error="MARS ONNX checkpoint unavailable.",
            )
        self.gpu_orch.acquire_stage("forensics_mars")
        self.gpu_orch.register_unloader("forensics_mars", self._runner.unload)
        try:
            raw: Dict[str, Any] = self._runner.analyze_video(
                video_path, include_full_patch_maps=False
            )
            fake_prob = raw.get("video_fake_probability")
            if fake_prob is None:
                fake_prob = raw.get("fake_probability")

            frame_contribs = [
                float(x) for x in raw.get("frame_contributions", raw.get("frame_scores", []))
            ]
            susp_spans: List[Tuple[float, float]] = []
            for seg in raw.get("suspicious_segments", raw.get("suspicious_timestamps", [])):
                if isinstance(seg, dict) and "start_seconds" in seg and "end_seconds" in seg:
                    susp_spans.append((float(seg["start_seconds"]), float(seg["end_seconds"])))
                elif isinstance(seg, (list, tuple)) and len(seg) >= 2:
                    susp_spans.append((float(seg[0]), float(seg[1])))

            hotspots = list(raw.get("spatial_hotspots", raw.get("top_spatial_hotspots", [])))
            patch_shape = raw.get("patch_map_shape") or [max(1, len(frame_contribs)), 24, 24]

            return ManipulationAnalysisResult(
                video_id=video_id,
                available=True,
                video_fake_probability=round(float(fake_prob), 4) if fake_prob is not None else None,
                frame_contributions=frame_contribs[:64],
                patch_attribution_shape=list(patch_shape),
                suspicious_timestamps=susp_spans,
                spatial_hotspots=hotspots[:10],
            )
        except Exception as exc:
            return ManipulationAnalysisResult(
                video_id=video_id,
                available=False,
                error=f"MARS inference failed: {exc}",
            )
        finally:
            self._runner.unload()
            self.gpu_orch.release_stage("forensics_mars")
