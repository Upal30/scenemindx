"""
Shared Temporal Position Encoding Modules (PyTorch).

Encodes continuous normalized event boundaries (norm_start, norm_end, norm_center,
norm_duration) into order-sensitive sinusoidal + learned linear embeddings, plus
pairwise relative temporal geometry for order-sensitive Transformers and pair heads.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class SinusoidalTemporalPositionEncoder(nn.Module):
    """
    Order-sensitive continuous temporal position encoder.

    Input:  temporal_boxes [..., 4] = (norm_start, norm_end, norm_center, norm_duration) in [0, 1]
    Output: pos_emb [..., d_model]
    """

    def __init__(self, d_model: int = 256, num_frequencies: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_frequencies = num_frequencies
        # 4 scalar coordinates * (1 raw + 2 * num_frequencies sin/cos)
        in_dim = 4 * (1 + 2 * num_frequencies)
        freqs = torch.pow(2.0, torch.linspace(0.0, math.log2(64.0), num_frequencies)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, temporal_boxes: torch.Tensor) -> torch.Tensor:
        # temporal_boxes: [..., 4]
        x = temporal_boxes.clamp(0.0, 1.0)
        angles = x.unsqueeze(-1) * self.freqs  # [..., 4, F]
        sin_feat = torch.sin(angles)
        cos_feat = torch.cos(angles)
        combined = torch.cat([x.unsqueeze(-1), sin_feat, cos_feat], dim=-1)  # [..., 4, 1+2F]
        flat = combined.reshape(*x.shape[:-1], -1)
        return self.proj(flat)


def compute_pairwise_temporal_features(temporal_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute antisymmetric and symmetric pairwise temporal geometry features [B, N, N, 8]
    from temporal_boxes [B, N, 4] = (norm_start, norm_end, norm_center, norm_duration).

    Features per pair (i, j):
      0: center_j - center_i             (signed chronological offset)
      1: start_j - end_i                 (signed gap: >0 means i strictly before j)
      2: start_i - end_j                 (signed reverse gap: >0 means i strictly after j)
      3: temporal IoU(i, j)              (overlap degree in [0, 1])
      4: overlap_duration / max(dur_i, dur_j)
      5: log((dur_j + eps) / (dur_i + eps))
      6: indicator(center_i < center_j)  (soft order cue)
      7: abs(center_j - center_i)        (temporal distance)
    """
    s = temporal_boxes[..., 0]  # [B, N]
    e = temporal_boxes[..., 1]
    c = temporal_boxes[..., 2]
    d = temporal_boxes[..., 3].clamp(min=1e-4)

    s_i, s_j = s.unsqueeze(-1), s.unsqueeze(-2)
    e_i, e_j = e.unsqueeze(-1), e.unsqueeze(-2)
    c_i, c_j = c.unsqueeze(-1), c.unsqueeze(-2)
    d_i, d_j = d.unsqueeze(-1), d.unsqueeze(-2)

    inter = (torch.minimum(e_i, e_j) - torch.maximum(s_i, s_j)).clamp(min=0.0)
    union = (torch.maximum(e_i, e_j) - torch.minimum(s_i, s_j)).clamp(min=1e-4)
    tiou = inter / union
    ov_ratio = inter / torch.maximum(d_i, d_j)

    f0 = c_j - c_i
    f1 = s_j - e_i
    f2 = s_i - e_j
    f3 = tiou
    f4 = ov_ratio
    f5 = torch.log(d_j / d_i).clamp(-3.0, 3.0)
    f6 = torch.sigmoid(10.0 * (c_j - c_i))
    f7 = torch.abs(c_j - c_i)

    return torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=-1)
