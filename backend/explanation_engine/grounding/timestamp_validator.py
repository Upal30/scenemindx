"""Timestamp validator ensuring no hallucinated or out-of-range timestamps appear."""

from __future__ import annotations

import re
from typing import Any, Dict, List

_TIMESTAMP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s\b")


def validate_timestamps_in_text(text: str, video_duration: float) -> Dict[str, Any]:
    """Check all numeric timestamps (e.g. 4.5s) against actual video duration."""
    found = [float(m.group(1)) for m in _TIMESTAMP_RE.finditer(text or "")]
    invalid: List[float] = []
    if video_duration > 0.0:
        for t in found:
            if t < 0.0 or t > video_duration + 0.5:
                invalid.append(t)
    return {
        "valid": len(invalid) == 0,
        "found_timestamps": found,
        "invalid_timestamps": invalid,
        "video_duration": video_duration,
    }
