"""Enhanced Qwen3-1.7B + QLoRA chatbot helper for Feature 12.

Fixes vs original feature_12_chatbot_inference_fixed.py (original file untouched):
1. Fixes literal escaped '\\n' bug -> real newline formatting.
2. Restores exact training SYSTEM_PROMPT and 'Structured analysis payload:\\n' user message contract from V6 Cell 25.
3. Loads bundled offline Qwen/Qwen3-1.7B snapshot + untouched LoRA adapter without network access.
4. Uses 4-bit NF4 quantization on 8 GB RTX 3070 (with clean FP16/CPU fallback) and SequentialGPUManager staging.
5. Guards context payload size and verifies generated timestamps against the actual supplied payload.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pretrained.registry import ModelRegistry, configure_offline_cache
from shared_engine.gpu_manager import SequentialGPUManager
from shared_engine.schemas import CitationCheckResult

# Exact system prompt used during V6 Cell 25 LoRA training
TRAINING_ALIGNED_SYSTEM_PROMPT = (
    "You are the SceneMindX assistant inside a video-forensics web application. "
    "Explain the supplied analysis clearly and naturally. Reply in the user's language, "
    "Bangla or English. Use only the structured analysis payload and feature knowledge. "
    "Never invent a timestamp, object, event, score, confidence, model result or source. "
    "If a field is missing, say it is not available. Distinguish a model score from a "
    "calibrated probability. A suspicious segment is a forensic signal, not proof that "
    "a video is fake. Mention uncertainty and recommend checking the original source "
    "and independent evidence. Do not claim a proxy benchmark solves the full research problem."
)


def format_grounded_user_prompt(
    question: str, analysis_payload: Optional[Dict[str, Any]], max_payload_chars: int = 6000
) -> str:
    """Format user prompt cleanly with real newlines matching V6 training structure."""
    payload_str = json.dumps(analysis_payload or {}, ensure_ascii=False, indent=None)
    if len(payload_str) > max_payload_chars:
        payload_str = payload_str[:max_payload_chars] + "... [truncated]"
    return f"{str(question).strip()}\nStructured analysis payload:\n{payload_str}"


def _collect_payload_numbers(obj: Any, out: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(round(float(obj), 2))
        out.add(round(float(obj), 1))
        out.add(round(float(obj), 0))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_payload_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_payload_numbers(v, out)


def verify_response_citations(
    reply: str, analysis_payload: Optional[Dict[str, Any]], tolerance: float = 0.25
) -> CitationCheckResult:
    """Deterministic verifier checking cited timestamps in chatbot output against actual payload."""
    allowed_nums: Set[float] = set()
    _collect_payload_numbers(analysis_payload or {}, allowed_nums)

    # Extract explicit timestamp mentions like "1.25s", "1.25 seconds", "0.0 - 2.5s"
    ts_matches = re.findall(r"(?<!\w)(\d+(?:\.\d+)?)\s*(?:s\b|sec\b|secs\b|seconds\b)", reply, flags=re.IGNORECASE)
    found: List[float] = []
    unverified: List[float] = []
    for m in ts_matches:
        val = float(m)
        if any(abs(val - ref) <= tolerance for ref in allowed_nums):
            found.append(val)
        else:
            unverified.append(val)

    notes: List[str] = []
    if unverified:
        notes.append(
            f"Unverified timestamp(s) mentioned that do not match payload values: {unverified}"
        )
    return CitationCheckResult(
        passed=(len(unverified) == 0),
        cited_timestamps_found=found,
        unverified_timestamps=unverified,
        notes=notes,
    )


class EnhancedChatbotRunner:
    """Memory-managed Qwen3-1.7B + V6 QLoRA chatbot runner."""

    STAGE_NAME = "chatbot_qwen"

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        offline: bool = True,
        prefer_4bit: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        configure_offline_cache(self.registry.bundle_root, offline=offline)
        self.gpu = gpu_manager or SequentialGPUManager(prefer_cuda=True)
        self.offline = offline
        self.prefer_4bit = prefer_4bit

        self.tokenizer = None
        self.model = None
        self.quantization_mode: str = "unloaded"

    def is_available(self) -> Tuple[bool, Dict[str, bool]]:
        base_snap = self.registry.qwen3_snapshot()
        adapter_dir = self.registry.feature_checkpoint("12")
        avail = {
            "qwen3_base_bundled": bool(base_snap and base_snap.is_dir()),
            "lora_adapter_bundled": bool(adapter_dir and adapter_dir.is_dir()),
        }
        return all(avail.values()), avail

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        ok, avail = self.is_available()
        if not ok:
            raise FileNotFoundError(f"Chatbot assets missing: {avail}")

        self.gpu.enter_stage(self.STAGE_NAME)
        self.gpu.register_unloader(self.STAGE_NAME, self.unload)

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_src = str(self.registry.qwen3_snapshot())
        adapter_dir = str(self.registry.feature_checkpoint("12"))

        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_dir, use_fast=True, local_files_only=self.offline
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        use_cuda = self.gpu.device == "cuda"
        base = None
        load_common: Dict[str, Any] = {"local_files_only": self.offline, "use_kernels": False}
        self._last_4bit_error: Optional[str] = None
        if use_cuda and self.prefer_4bit:
            try:
                from transformers import BitsAndBytesConfig

                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    base_src,
                    quantization_config=qcfg,
                    device_map="auto",
                    **load_common,
                )
                self.quantization_mode = "4bit_nf4_cuda"
            except Exception as exc:
                self._last_4bit_error = repr(exc)
                base = None

        if base is None:
            if use_cuda:
                base = AutoModelForCausalLM.from_pretrained(
                    base_src,
                    dtype=torch.float16,
                    device_map="auto",
                    **load_common,
                )
                self.quantization_mode = "fp16_cuda"
            else:
                base = AutoModelForCausalLM.from_pretrained(
                    base_src,
                    dtype=torch.float32,
                    **load_common,
                )
                self.quantization_mode = "fp32_cpu"

        self.model = PeftModel.from_pretrained(
            base, adapter_dir, local_files_only=self.offline
        ).eval()
        self.gpu.record(f"loaded:qwen3_1_7b_lora({self.quantization_mode})")

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        self.quantization_mode = "unloaded"

    def render_messages(
        self,
        question: str,
        analysis_payload: Optional[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[List[Dict[str, str]], str]:
        user_text = format_grounded_user_prompt(question, analysis_payload)
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": TRAINING_ALIGNED_SYSTEM_PROMPT}
        ]
        if history:
            for msg in history[-6:]:
                role = str(msg.get("role", "user"))
                if role in ("user", "assistant"):
                    messages.append({"role": role, "content": str(msg.get("content", ""))})
        messages.append({"role": "user", "content": user_text})

        if self.tokenizer is None:
            return messages, user_text

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return messages, prompt

    def generate_reply(
        self,
        question: str,
        analysis_payload: Optional[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: int = 320,
    ) -> Tuple[str, CitationCheckResult]:
        self.load()
        assert self.model is not None and self.tokenizer is not None
        import torch

        _, prompt = self.render_messages(question, analysis_payload, history)
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=3584
        )
        dev = next(self.model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.30,
                top_p=0.85,
                repetition_penalty=1.08,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        # Strip any accidental <think>...</think> block if Qwen3 emits one
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()

        citation_check = verify_response_citations(reply, analysis_payload)
        if not citation_check.passed:
            reply += (
                "\n\n[Grounding Warning: Some numeric timestamps in this explanation could not "
                "be matched to the verified SceneMindX payload and require direct inspection.]"
            )
        return reply, citation_check
