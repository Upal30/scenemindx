"""
Independent lazy-loaded LLM runtime for SceneMindX Explanation Engine.

Supports:
  1. Official Qwen/Qwen3-4B-Instruct-2507 in 4-bit NF4 (Transformers + bitsandbytes on CUDA)
     with explicit load() / unload() and GPU VRAM telemetry.
  2. Ollama CUDA runtime (e.g., qwen3.5:4b) with keep_alive="0" for immediate VRAM release.
  3. Optional external OpenAI-compatible LLM API via environment variables only.
  4. CPU fallback if CUDA is unavailable.

Never touches original SceneMindX V6–V10 checkpoints or Qwen3-1.7B QLoRA adapter.
"""

from __future__ import annotations

import gc
import json
import re
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    EXTERNAL_API_KEY,
    EXTERNAL_API_MODEL,
    EXTERNAL_API_URL,
    GENERATION_TEMPERATURE,
    HF_CACHE_DIR,
    MAX_NEW_TOKENS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_NAME,
    PRIMARY_MODEL_ID,
    REQUEST_TIMEOUT_SECONDS,
    configure_e_drive_caches,
)
from models.model_registry import _check_hf_model_cached, _check_ollama_available

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_private_reasoning(text: str) -> str:
    """Ensure private chain-of-thought (<think>...</think>) is never exposed."""
    cleaned = _THINK_RE.sub("", text or "").strip()
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


def get_gpu_vram_mb() -> Dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False, "allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}
        return {
            "cuda_available": True,
            "device_name": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2),
        }
    except Exception:
        return {"cuda_available": False, "allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}


class ExplanationModelLoader:
    """Thread-safe, lazy-loaded, explicitly unloadable explanation LLM manager."""

    def __init__(self, prefer_provider: str = "auto") -> None:
        configure_e_drive_caches()
        self.prefer_provider = prefer_provider
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_provider: Optional[str] = None
        self._last_vram_telemetry: Dict[str, Any] = get_gpu_vram_mb()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def loaded_provider(self) -> Optional[str]:
        return self._loaded_provider

    def last_telemetry(self) -> Dict[str, Any]:
        return dict(self._last_vram_telemetry)

    def load_transformers_4bit(self, local_files_only: bool = True) -> bool:
        """Load Qwen/Qwen3-4B-Instruct-2507 in 4-bit NF4 on CUDA (or CPU fallback)."""
        with self._lock:
            if self._model is not None and self._loaded_provider == "transformers_4bit":
                return True
            hf_info = _check_hf_model_cached(PRIMARY_MODEL_ID)
            if local_files_only and not hf_info["cached"]:
                return False

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            source = hf_info["snapshot_dir"] or PRIMARY_MODEL_ID
            use_cuda = torch.cuda.is_available()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()

            tok = AutoTokenizer.from_pretrained(
                source,
                cache_dir=str(HF_CACHE_DIR),
                local_files_only=local_files_only,
            )
            if use_cuda:
                q_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    source,
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=local_files_only,
                    quantization_config=q_cfg,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    source,
                    cache_dir=str(HF_CACHE_DIR),
                    local_files_only=local_files_only,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                )
            model.eval()
            self._tokenizer = tok
            self._model = model
            self._loaded_provider = "transformers_4bit"
            self._last_vram_telemetry = get_gpu_vram_mb()
            return True

    def unload(self) -> Dict[str, Any]:
        """Explicitly release model weights from GPU VRAM and system RAM."""
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._loaded_provider = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
            self._last_vram_telemetry = get_gpu_vram_mb()
            return self._last_vram_telemetry

    def _generate_transformers(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
    ) -> Tuple[str, Dict[str, Any]]:
        import torch

        t0 = time.perf_counter()
        if not self.load_transformers_4bit(local_files_only=True):
            raise RuntimeError("Qwen/Qwen3-4B-Instruct-2507 is not cached locally on E: drive.")

        with self._lock:
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._tokenizer(prompt_text, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.05,
                "pad_token_id": self._tokenizer.eos_token_id,
            }
            if temperature > 0.05:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9

            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, **gen_kwargs)

            new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            raw_text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            self._last_vram_telemetry = get_gpu_vram_mb()

        elapsed = round(time.perf_counter() - t0, 3)
        return strip_private_reasoning(raw_text), {
            "provider": "transformers_4bit",
            "model_id": PRIMARY_MODEL_ID,
            "latency_sec": elapsed,
            "vram": self._last_vram_telemetry,
        }

    def _generate_ollama(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
    ) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        body = {
            "model": OLLAMA_MODEL_NAME,
            "messages": messages,
            "stream": False,
            "keep_alive": "0",  # Immediate VRAM release after generation
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_new_tokens,
            },
        }
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = strip_private_reasoning(data.get("message", {}).get("content", ""))
        return text, {
            "provider": "ollama_cuda",
            "model_id": OLLAMA_MODEL_NAME,
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    def _generate_external(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
    ) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        body = {
            "model": EXTERNAL_API_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_new_tokens,
        }
        req = urllib.request.Request(
            EXTERNAL_API_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {EXTERNAL_API_KEY}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = strip_private_reasoning(data["choices"][0]["message"]["content"])
        return text, {
            "provider": "external_api",
            "model_id": EXTERNAL_API_MODEL,
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = GENERATION_TEMPERATURE,
        auto_unload: bool = True,
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Try configured LLM providers in priority order; return None if none available."""
        order = (
            [self.prefer_provider]
            if self.prefer_provider != "auto"
            else ["transformers_4bit", "ollama_cuda", "external_api"]
        )

        for provider in order:
            try:
                if provider == "transformers_4bit" and _check_hf_model_cached(PRIMARY_MODEL_ID)["cached"]:
                    try:
                        return self._generate_transformers(messages, max_new_tokens, temperature)
                    finally:
                        if auto_unload:
                            self.unload()
                elif provider == "ollama_cuda" and _check_ollama_available()["preferred_present"]:
                    return self._generate_ollama(messages, max_new_tokens, temperature)
                elif provider == "external_api" and EXTERNAL_API_URL and EXTERNAL_API_KEY:
                    return self._generate_external(messages, max_new_tokens, temperature)
            except Exception:
                continue
        return None
