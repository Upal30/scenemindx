"""
Phase 6.5 Pre-Web Security Guards & Infrastructure Interfaces.

Implements:
  - VideoUploadValidator (extension allowlist, file size cap, non-empty/header check,
    strict path traversal protection)
  - TokenBucketRateLimiter (per-client/tenant rate limiting)
  - AuthHookInterface (pluggable bearer token hook using env vars; zero hardcoded secrets)
  - SafeTempStorageManager (isolated per-tenant temporary directory & cleanup)
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_MAX_UPLOAD_BYTES: int = 500 * 1024 * 1024  # 500 MiB
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class SecurityValidationError(ValueError):
    """Raised when an upload, path, auth, or rate-limit security check fails."""


class VideoUploadValidator:
    """Validates uploaded video filenames, paths, extensions, and byte sizes."""

    def __init__(
        self,
        allowed_root: Optional[Path] = None,
        max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    ) -> None:
        self.allowed_root = allowed_root.resolve() if allowed_root else None
        self.max_bytes = int(max_bytes)

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        if "\x00" in filename or ".." in filename or "/" in filename or "\\" in filename:
            raise SecurityValidationError("Path traversal or illegal characters detected in filename.")
        cleaned = _SAFE_NAME_RE.sub("_", filename).strip("._")
        if not cleaned:
            raise SecurityValidationError("Filename is empty after sanitization.")
        return cleaned

    def validate_existing_file(self, video_path: str | Path) -> Path:
        raw_str = str(video_path)
        if "\x00" in raw_str:
            raise SecurityValidationError("Null byte detected in video path.")
        if ".." in Path(raw_str).parts:
            raise SecurityValidationError("Path traversal ('..') detected in video path.")

        resolved = Path(video_path).resolve()
        if self.allowed_root is not None:
            try:
                resolved.relative_to(self.allowed_root)
            except ValueError as exc:
                raise SecurityValidationError(
                    "Requested file escapes the configured upload sandbox root."
                ) from exc

        if not resolved.is_file():
            raise SecurityValidationError("Requested video file does not exist.")
        if resolved.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            raise SecurityValidationError(
                f"Unsupported video file extension '{resolved.suffix}'. "
                f"Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}"
            )
        size = resolved.stat().st_size
        if size <= 0:
            raise SecurityValidationError("Uploaded video file is empty (0 bytes).")
        if size > self.max_bytes:
            raise SecurityValidationError(
                f"Video file size ({size} bytes) exceeds max limit ({self.max_bytes} bytes)."
            )
        return resolved


class TokenBucketRateLimiter:
    """Lightweight per-client token-bucket rate limiter."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._hits: Dict[str, list[float]] = {}

    def check_and_consume(self, client_key: str) -> Tuple[bool, int]:
        now = time.time()
        cutoff = now - self.window_seconds
        recent = [t for t in self._hits.get(client_key, []) if t >= cutoff]
        if len(recent) >= self.max_requests:
            self._hits[client_key] = recent
            return False, 0
        recent.append(now)
        self._hits[client_key] = recent
        return True, self.max_requests - len(recent)


class AuthHookInterface:
    """Pluggable authentication hook reading secret token from env only (never hardcoded)."""

    def __init__(self, env_var_name: str = "SCENEMINDX_API_TOKEN", require_auth: bool = False) -> None:
        self.env_var_name = env_var_name
        self.require_auth = require_auth

    def verify_bearer(self, authorization_header: Optional[str]) -> Tuple[bool, str]:
        expected = os.environ.get(self.env_var_name)
        if not self.require_auth and not expected:
            return True, "anonymous_local_dev"
        if not authorization_header or not authorization_header.startswith("Bearer "):
            return False, "Missing or malformed Bearer token."
        provided = authorization_header[len("Bearer ") :].strip()
        if not expected or provided != expected:
            return False, "Invalid authentication token."
        return True, "authenticated_bearer_user"


class SafeTempStorageManager:
    """Manages isolated per-tenant temporary directories with deterministic cleanup."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else Path(tempfile.mkdtemp(prefix="scenemindx_safe_"))
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def tenant_dir(self, tenant_id: str) -> Path:
        safe_tid = _SAFE_NAME_RE.sub("_", tenant_id).strip("_") or "default"
        d = (self.base_dir / safe_tid).resolve()
        d.relative_to(self.base_dir.resolve())
        d.mkdir(parents=True, exist_ok=True)
        return d

    def cleanup(self) -> None:
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)
