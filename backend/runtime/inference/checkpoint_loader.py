"""Safe weights_only=True checkpoint loader and predictor for V7, V8, and V10 heads."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from inference.feature_math import compact_features


class V7Head(nn.Module):
    def __init__(self, shape, classes: int, hidden: int = 128, dropout: float = 0.30) -> None:
        super().__init__()
        self.tokens, self.dim = int(shape[0]), int(shape[1])
        self.proj = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.tokens > 1:
            self.pos = nn.Parameter(torch.zeros(1, self.tokens, hidden))
            nn.init.normal_(self.pos, std=0.02)
            self.temporal = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    hidden,
                    4,
                    hidden * 2,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=False,
                    activation="gelu",
                ),
                1,
            )
        self.out = nn.Sequential(
            nn.Linear(hidden * self.tokens, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        if self.tokens > 1:
            h = self.temporal(h + self.pos)
        return self.out(h.flatten(1))


class V8Head(nn.Module):
    def __init__(
        self, shape, compact_dim: int, classes: int, hidden: int = 64, dropout: float = 0.35
    ) -> None:
        super().__init__()
        t, d = map(int, shape)
        self.t = t
        self.raw = nn.Sequential(
            nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.compact = nn.Sequential(
            nn.Linear(compact_dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.15)
        )
        pairs = t * (t - 1) // 2
        self.head = nn.Sequential(
            nn.Linear(hidden * (t + 2 * pairs) + 48, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, classes),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = self.raw(x)
        q = [h.flatten(1)]
        for i in range(self.t):
            for j in range(i + 1, self.t):
                q.extend([h[:, j] - h[:, i], h[:, i] * h[:, j]])
        q.append(self.compact(a))
        return self.head(torch.cat(q, dim=-1))


class RankNet(nn.Module):
    def __init__(self, dim: int, hidden: int = 96, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _to_np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _load_catboost_from_bytes(raw_bytes: bytes, ranker: bool = False):
    from catboost import CatBoostClassifier, CatBoostRanker

    model = CatBoostRanker() if ranker else CatBoostClassifier()
    with tempfile.TemporaryDirectory() as td:
        cbm_path = Path(td) / "model.cbm"
        cbm_path.write_bytes(raw_bytes)
        model.load_model(str(cbm_path))
    return model


def load_v7_v8_head(path: str | Path, device: Optional[str] = None) -> Dict[str, Any]:
    """Safely load a V7 or V8 .pt checkpoint using weights_only=True."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    version = ck.get("version")

    if version == "SceneMindX_V7":
        m = V7Head(ck["input_shape"], len(ck["classes"]), ck["hidden"], ck["dropout"])
        m.load_state_dict(ck["state_dict"], strict=True)
        return {"kind": "v7", "model": m.to(dev).eval(), "ck": ck, "device": dev}

    if version == "SceneMindX_V8":
        bundle: Dict[str, Any] = {"kind": "v8", "ck": ck, "device": dev}
        method = ck["method"]
        if method in ("neural", "fusion"):
            m = V8Head(
                ck["input_shape"],
                ck["compact_dim"],
                len(ck["classes"]),
                ck["hidden"],
                ck["dropout"],
            )
            m.load_state_dict(ck["neural_state"], strict=True)
            bundle["model"] = m.to(dev).eval()
        if method in ("tree", "fusion"):
            bundle["tree"] = _load_catboost_from_bytes(
                ck["tree_bytes"].numpy().tobytes(), ranker=False
            )
        return bundle

    raise ValueError(f"Unsupported checkpoint version in {path}: {version}")


@torch.inference_mode()
def predict_v7_v8(
    bundle: Dict[str, Any], raw: np.ndarray, aux: Optional[np.ndarray] = None, batch: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    ck = bundle["ck"]
    x = np.asarray(raw, np.float32)
    if x.ndim == 2 and ck["input_shape"][0] == 1:
        x = x[:, None, :]
    if list(x.shape[1:]) != list(ck["input_shape"]):
        raise ValueError(
            f"Raw input shape mismatch: got {list(x.shape[1:])}, expected {list(ck['input_shape'])}"
        )

    if bundle["kind"] == "v7":
        dev = bundle["device"]
        mu = _to_np(ck["mean"]).astype(np.float32)
        sd = _to_np(ck["std"]).astype(np.float32)
        out = []
        for i in range(0, len(x), batch):
            xx = np.clip((x[i : i + batch] - mu) / sd, -8.0, 8.0).astype(np.float32)
            out.append(bundle["model"](torch.from_numpy(xx).to(dev)).softmax(-1).cpu().numpy())
        probs = np.concatenate(out, axis=0)
        thr = ck.get("threshold")
        pred = (probs[:, 1] >= thr).astype(int) if thr is not None else probs.argmax(1)
        return probs, pred

    a = compact_features(int(ck["feature_id"]), x, aux)
    if a.shape[1] != int(ck["compact_dim"]):
        raise ValueError(
            f"Compact dim mismatch: got {a.shape[1]}, expected {ck['compact_dim']}"
        )
    a_norm = np.clip(
        (a - _to_np(ck["a_mean"]).astype(np.float32)) / _to_np(ck["a_std"]).astype(np.float32),
        -8.0,
        8.0,
    ).astype(np.float32)

    method = ck["method"]
    p = None
    if method in ("neural", "fusion"):
        out = []
        dev = bundle["device"]
        mu = _to_np(ck["x_mean"]).astype(np.float32)
        sd = _to_np(ck["x_std"]).astype(np.float32)
        for i in range(0, len(x), batch):
            xx = torch.from_numpy(
                np.clip((x[i : i + batch] - mu) / sd, -8.0, 8.0).astype(np.float32)
            ).to(dev)
            aa = torch.from_numpy(a_norm[i : i + batch]).to(dev)
            out.append(bundle["model"](xx, aa).softmax(-1).cpu().numpy())
        p = np.concatenate(out, axis=0)
    if method in ("tree", "fusion"):
        q = np.asarray(bundle["tree"].predict_proba(a_norm, thread_count=2), np.float32)
        p = q if p is None else float(ck["neural_weight"]) * p + (1.0 - float(ck["neural_weight"])) * q
    if method == "linear":
        logits = a_norm @ _to_np(ck["linear_coef"]).T + _to_np(ck["linear_intercept"])
        if logits.shape[1] == 1:
            logits = np.concatenate([np.zeros_like(logits), logits], axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)

    if p is None or not np.isfinite(p).all():
        raise ValueError("Invalid non-finite prediction output")
    thr = ck.get("threshold")
    pred = (p[:, 1] >= thr).astype(int) if thr is not None else p.argmax(1)
    return p, pred


def load_v10_checkpoint(path: str | Path) -> Dict[str, Any]:
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if ck.get("version") not in ("SceneMindX_V9", "SceneMindX_V10"):
        raise ValueError(f"Expected V9/V10 checkpoint, got {ck.get('version')}")
    return ck


@torch.inference_mode()
def score_v10_model(
    model_dict: Dict[str, Any], x: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    kind = model_dict["kind"]
    x_arr = np.asarray(x, np.float32)
    if kind == "blend":
        total = np.zeros(len(x_arr), dtype=np.float32)
        for w, member in zip(model_dict["weights"], model_dict["members"]):
            total += float(w) * score_v10_model(member, x_arr, device=device)
        return total
    if kind == "majority":
        return np.full(len(x_arr), float(model_dict["value"]), np.float32)
    if x_arr.ndim != 2 or x_arr.shape[1] != int(model_dict["dim"]):
        raise ValueError(
            f"V10 feature dimension mismatch: got {x_arr.shape}, expected (*, {model_dict['dim']})"
        )
    z = np.clip(
        (x_arr - _to_np(model_dict["mean"]).astype(np.float32))
        / _to_np(model_dict["std"]).astype(np.float32),
        -8.0,
        8.0,
    ).astype(np.float32)

    if kind == "linear":
        logits = z @ _to_np(model_dict["coef"]).reshape(-1) + float(model_dict["intercept"])
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32)
    if kind == "tree":
        is_ranker = bool(model_dict.get("ranker"))
        cb = _load_catboost_from_bytes(_to_np(model_dict["model_bytes"]).tobytes(), ranker=is_ranker)
        if is_ranker:
            raw_pred = np.asarray(cb.predict(z, thread_count=2), np.float32)
            return (1.0 / (1.0 + np.exp(-np.clip(raw_pred, -40.0, 40.0)))).astype(np.float32)
        return np.asarray(cb.predict_proba(z, thread_count=2)[:, 1], np.float32)
    if kind == "neural":
        m = RankNet(int(model_dict["dim"]), int(model_dict["hidden"]), float(model_dict["dropout"]))
        m.load_state_dict(model_dict["state"], strict=True)
        dev = torch.device(device)
        m.to(dev).eval()
        out = []
        for j in range(0, len(z), 512):
            out.append(torch.sigmoid(m(torch.from_numpy(z[j : j + 512]).to(dev))).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)
    raise ValueError(f"Unknown V10 model kind: {kind}")
