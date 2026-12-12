"""HTTP/in-process API adapter for SceneMindX_Explanation_Engine."""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, Optional


class ExplanationHTTPAdapter:
    """Optional HTTP client if Explanation API runs on a separate port (e.g. 8001)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8001") -> None:
        self.base_url = base_url.rstrip("/")

    def generate(self, payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/api/v1/explanation/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self, timeout: int = 5) -> Optional[Dict[str, Any]]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/v1/explanation/health", timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
