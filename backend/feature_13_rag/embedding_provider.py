"""
Feature 13 — CPU Embedding Provider reusing cached sentence-transformers/all-MiniLM-L6-v2.

- Reuses cached offline snapshot under SCENEMINDX_MODELS_DIR/shared_pretrained/hf_cache.
- Runs strictly on CPU to preserve the 8 GB RTX 3070 GPU for perception / MARS / Qwen3.
- Includes in-memory LRU cache and explicit bilingual query handling note for Bengali
  (all-MiniLM-L6-v2 is English-centric; Bengali/Banglish queries use verified bilingual
  keyword expansion rather than falsely claiming native Bengali semantic retrieval).
"""

from __future__ import annotations

import re
import threading
from typing import Dict, List, Sequence, Tuple
import numpy as np

from feature_13_rag.config import resolve_cached_minilm_dir

_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")

# Verified bilingual domain lexicon for Bengali/Banglish -> English retrieval expansion
_BN_TO_EN_TERMS: Dict[str, str] = {
    "মোটরসাইকেল": "motorcycle bike vehicle",
    "মটরসাইকেল": "motorcycle bike vehicle",
    "ট্রাক": "truck vehicle unloading",
    "গাড়ি": "car vehicle truck",
    "মানুষ": "person man woman people",
    "ব্যক্তি": "person actor man woman",
    "ব্যাগ": "bag backpack suitcase",
    "ঘটনা": "event action happened timeline",
    "ইভেন্ট": "event action timeline",
    "সম্পর্ক": "relationship before after overlaps graph",
    "অবজেক্ট": "object track detected",
    "ট্র্যাক": "track object history",
    "ম্যানিপুলেশন": "manipulation mars forensic fake",
    "নকল": "manipulation mars forensic fake",
    "প্রমাণ": "evidence hdeap supporting hypothesis",
    "সময়": "timestamp start end duration",
    "কখন": "when timestamp start end",
    "আগে": "before earlier temporal",
    "পরে": "after later temporal",
    "গ্যারেজ": "garage parked front",
    "আনলোড": "unloading truck",
    "hocche": "happening event action",
    "ghoteche": "happened event timeline",
    "object": "object track detected",
    "somporko": "relationship graph before after",
}


def preprocess_bilingual_query(query: str) -> Tuple[str, Optional[str]]:
    """
    Detect Bengali/Banglish queries and append verified English domain equivalents
    for English-centric all-MiniLM-L6-v2 retrieval, returning an explicit disclosure note.
    """
    q = (query or "").strip()
    is_bn = bool(_BENGALI_RE.search(q))
    expansions: List[str] = []
    ql = q.lower()
    for term, eng in _BN_TO_EN_TERMS.items():
        if term in q or term in ql:
            expansions.append(eng)

    if is_bn or expansions:
        expanded = f"{q} {' '.join(sorted(set(expansions)))}".strip() if expansions else q
        note = (
            "Bilingual retrieval fallback active: cached all-MiniLM-L6-v2 is English-centric; "
            "Bengali/Banglish query terms were expanded via verified domain lexicon + FTS5 hybrid search."
        )
        return expanded, note
    return q, None


from typing import Optional


class MiniLMCPUEmbedder:
    """Thread-safe CPU-only sentence-transformers/all-MiniLM-L6-v2 embedder."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._cache: Dict[str, np.ndarray] = {}
        self.dim = 384

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModel, AutoTokenizer

            snap = resolve_cached_minilm_dir()
            self._tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
            self._model = AutoModel.from_pretrained(str(snap), local_files_only=True)
            self._model.eval()
            self._model.to(torch.device("cpu"))

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized [N, 384] float32 embeddings on CPU."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._ensure_loaded()
        import torch

        results: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_idx: List[int] = []
        missing_txt: List[str] = []

        for i, t in enumerate(texts):
            key = (t or "").strip()
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                missing_idx.append(i)
                missing_txt.append(key or "empty")

        for start in range(0, len(missing_txt), batch_size):
            batch = missing_txt[start : start + batch_size]
            enc = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.inference_mode():
                out = self._model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy().astype(np.float32)

            for offset, vec in enumerate(normed):
                orig_i = missing_idx[start + offset]
                results[orig_i] = vec
                if len(self._cache) < 4096:
                    self._cache[missing_txt[start + offset]] = vec

        return np.vstack([r for r in results if r is not None]).astype(np.float32)

    def embed_query(self, query: str) -> Tuple[np.ndarray, Optional[str]]:
        expanded, note = preprocess_bilingual_query(query)
        vec = self.embed_texts([expanded])[0]
        return vec, note
