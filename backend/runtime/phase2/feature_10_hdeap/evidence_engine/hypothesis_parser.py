"""Module A — Hypothesis Understanding (Qwen3-1.7B text-only parser + deterministic fallback).

Extracts structured visual/temporal criteria from a natural-language hypothesis:
- main_actor, action, target_object
- expected_visual_evidence, temporal_conditions
- supporting_criteria, conflicting_observations

STRICT GUARDRAIL: Qwen3-1.7B is text-only and NEVER sees video frames. It only
decomposes the hypothesis text into checkable visual criteria and must never claim
to have observed video evidence.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from inference.chatbot_v6_enhanced import EnhancedChatbotRunner
from phase2.feature_10_hdeap.evidence_engine.schemas import StructuredHypothesis
from pretrained.registry import ModelRegistry
from shared_engine.gpu_manager import SequentialGPUManager

PARSER_SYSTEM_PROMPT = (
    "You are a text-only hypothesis decomposition assistant for a video investigation system. "
    "You have NOT seen any video and must NEVER claim to have observed anything in a video. "
    "Given a natural-language hypothesis, output ONLY a valid JSON object with these exact keys:\n"
    "{\n"
    '  "main_actor": string or null,\n'
    '  "action": string or null,\n'
    '  "target_object": string or null,\n'
    '  "expected_visual_evidence": [short visual phrases to check in video],\n'
    '  "temporal_conditions": [temporal words or ordering conditions if any],\n'
    '  "supporting_criteria": [what visual observations would support the hypothesis],\n'
    '  "conflicting_observations": [what visual observations would genuinely conflict with the hypothesis]\n'
    "}\n"
    "Output JSON only. No markdown fences or extra commentary."
)

COMMON_ACTORS = [
    "person", "man", "woman", "boy", "girl", "child", "pedestrian", "driver",
    "worker", "player", "dog", "cat", "car", "bicycle", "cyclist", "someone", "people",
]
COMMON_OBJECTS = [
    "table", "cup", "bottle", "phone", "laptop", "bag", "backpack", "box", "chair",
    "door", "car", "bicycle", "ball", "book", "knife", "bowl", "plate", "cloth",
    "object", "package", "umbrella", "bench", "handbag", "suitcase", "tv", "screen",
]
TEMPORAL_MARKERS = [
    "before", "after", "while", "during", "then", "first", "finally", "beginning",
    "middle", "end", "until", "previously", "subsequently", "simultaneously",
]
ANTONYM_ACTIONS = {
    "remove": "place or leave the object untouched",
    "removed": "placed or left the object untouched",
    "pick": "put down or leave untouched",
    "picked": "put down or left untouched",
    "open": "close or keep closed",
    "opened": "closed or kept closed",
    "enter": "exit or remain outside",
    "entered": "exited or remained outside",
    "sit": "stand or walk away",
    "sat": "stood or walked away",
    "run": "stand still or sit",
    "walk": "stand still or sit",
    "fall": "remain upright and standing",
    "fell": "remained upright and standing",
    "drop": "hold securely without dropping",
    "dropped": "held securely without dropping",
    "take": "leave behind or return",
    "took": "left behind or returned",
}


def parse_hypothesis_rule_based(
    hypothesis: str, question: Optional[str] = None
) -> StructuredHypothesis:
    """Fast, deterministic text-only hypothesis parser (zero GPU usage)."""
    h = hypothesis.strip()
    hl = h.lower()
    words = re.findall(r"[a-z0-9]+", hl)

    actor = next((a for a in COMMON_ACTORS if re.search(rf"\b{re.escape(a)}s?\b", hl)), None)
    obj = next(
        (o for o in COMMON_OBJECTS if o != actor and re.search(rf"\b{re.escape(o)}s?\b", hl)),
        None,
    )

    # Extract action phrase between actor and object or main verb
    action = None
    for verb in ANTONYM_ACTIONS:
        if re.search(rf"\b{re.escape(verb)}\b", hl):
            action = verb
            break
    if action is None:
        m = re.search(r"\b(is|was|are|were)\s+([a-z]+ing)\b", hl)
        if m:
            action = m.group(2)
        elif len(words) >= 3:
            action = " ".join(words[1:4])

    temporal = [t for t in TEMPORAL_MARKERS if re.search(rf"\b{re.escape(t)}\b", hl)]

    expected: List[str] = [h]
    if actor and action and obj:
        expected.append(f"{actor} {action} {obj}")
    elif actor and action:
        expected.append(f"{actor} {action}")
    if obj:
        expected.append(f"visible {obj} in scene")

    supporting: List[str] = [f"Visual segment clearly showing: {h}"]
    if actor:
        supporting.append(f"Actor '{actor}' present during candidate segment")
    if obj:
        supporting.append(f"Target object '{obj}' visible and involved")

    conflicts: List[str] = []
    if action and action in ANTONYM_ACTIONS:
        opp = ANTONYM_ACTIONS[action]
        conflicts.append(
            f"{actor or 'subject'} {opp}" + (f" ({obj})" if obj else "")
        )
    else:
        conflicts.append(f"scene clearly showing opposite of: {h}")

    return StructuredHypothesis(
        raw_hypothesis=h,
        question=(question or f"Does the video support the hypothesis: {h}?").strip(),
        main_actor=actor,
        action=action,
        target_object=obj,
        expected_visual_evidence=list(dict.fromkeys(expected)),
        temporal_conditions=temporal,
        supporting_criteria=supporting,
        conflicting_observations=conflicts,
        parser_backend="rule_based_fallback",
    )


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class HypothesisParser:
    """Module A: Structured hypothesis parser backed by offline Qwen3-1.7B (text-only) + rule fallback."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        gpu_manager: Optional[SequentialGPUManager] = None,
        offline: bool = True,
        prefer_4bit: bool = True,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.gpu = gpu_manager or SequentialGPUManager(prefer_cuda=True)
        self.offline = offline
        self.prefer_4bit = prefer_4bit
        self._runner = EnhancedChatbotRunner(
            registry=self.registry,
            gpu_manager=self.gpu,
            offline=offline,
            prefer_4bit=prefer_4bit,
        )

    def parse(
        self,
        hypothesis: str,
        question: Optional[str] = None,
        use_llm: bool = True,
        unload_after: bool = True,
    ) -> StructuredHypothesis:
        fallback = parse_hypothesis_rule_based(hypothesis, question=question)
        if not use_llm:
            return fallback

        ok, _ = self._runner.is_available()
        if not ok:
            return fallback

        try:
            self._runner.load()
            assert self._runner.model is not None and self._runner.tokenizer is not None
            import torch

            messages = [
                {"role": "system", "content": PARSER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Hypothesis: {hypothesis.strip()}"},
            ]
            try:
                prompt = self._runner.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = self._runner.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            inputs = self._runner.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            dev = next(self._runner.model.parameters()).device
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self._runner.model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=False,
                    pad_token_id=self._runner.tokenizer.pad_token_id,
                )
            gen = self._runner.tokenizer.decode(
                out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            parsed = _extract_json_block(gen)
            if not parsed:
                return fallback

            def _str_or_none(v: Any) -> Optional[str]:
                if v is None:
                    return None
                s = str(v).strip()
                return s if s and s.lower() != "null" else None

            def _str_list(v: Any, default: List[str]) -> List[str]:
                if isinstance(v, list):
                    cleaned = [str(x).strip() for x in v if str(x).strip()]
                    if cleaned:
                        return cleaned[:5]
                return default

            return StructuredHypothesis(
                raw_hypothesis=hypothesis.strip(),
                question=(question or fallback.question).strip(),
                main_actor=_str_or_none(parsed.get("main_actor")) or fallback.main_actor,
                action=_str_or_none(parsed.get("action")) or fallback.action,
                target_object=_str_or_none(parsed.get("target_object")) or fallback.target_object,
                expected_visual_evidence=_str_list(
                    parsed.get("expected_visual_evidence"), fallback.expected_visual_evidence
                ),
                temporal_conditions=_str_list(
                    parsed.get("temporal_conditions"), fallback.temporal_conditions
                ),
                supporting_criteria=_str_list(
                    parsed.get("supporting_criteria"), fallback.supporting_criteria
                ),
                conflicting_observations=_str_list(
                    parsed.get("conflicting_observations"), fallback.conflicting_observations
                ),
                parser_backend=f"qwen3_1_7b_text_only({self._runner.quantization_mode})",
            )
        except Exception:
            return fallback
        finally:
            if unload_after:
                self.gpu.unload_stage(self._runner.STAGE_NAME)
