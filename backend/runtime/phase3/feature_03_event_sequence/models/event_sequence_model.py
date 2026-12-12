"""
Feature 03 — Event Sequence Analysis PyTorch Architecture.

Implements:
  A. Temporal Position Encoder (shared SinusoidalTemporalPositionEncoder + order index embedding)
  B. OrderSensitiveTemporalTransformer
  C. PairwiseEventOrderingHead (antisymmetric before/after/overlap logits)
  D. SequenceConsistencyHead (chronological vs reversed/shuffled detection)
  E. TemporalTransitionAnalyzerHead + Separate Uncertain Next-Event Predictor
"""

from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn

from phase3.feature_02_multi_event.models.multi_event_model import EventRepresentationModule
from phase3.shared_temporal_engine.temporal_position import compute_pairwise_temporal_features

ORDER_LABELS = ["BEFORE", "AFTER", "OVERLAPS"]


class OrderSensitiveTemporalTransformer(nn.Module):
    """Module B: Order-sensitive Transformer encoding chronological event progression."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        max_events: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.order_emb = nn.Embedding(max_events, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        event_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = event_tokens.shape
        pos_ids = torch.arange(N, device=event_tokens.device).clamp(max=self.order_emb.num_embeddings - 1)
        x = event_tokens + self.order_emb(pos_ids).unsqueeze(0)
        return self.norm(self.encoder(x, src_key_padding_mask=key_padding_mask))


class PairwiseEventOrderingHead(nn.Module):
    """Module C: Predicts pairwise ordering (BEFORE / AFTER / OVERLAPS) and scalar order score."""

    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        # Antisymmetric difference (h_j - h_i) + pair concat + 8 pairwise temporal geom features
        in_dim = d_model * 3 + 8
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, len(ORDER_LABELS)),
        )

    def forward(self, ctx_tokens: torch.Tensor, temporal_boxes: torch.Tensor) -> torch.Tensor:
        B, N, D = ctx_tokens.shape
        h_i = ctx_tokens.unsqueeze(2).expand(B, N, N, D)
        h_j = ctx_tokens.unsqueeze(1).expand(B, N, N, D)
        geom = compute_pairwise_temporal_features(temporal_boxes)
        feat = torch.cat([h_i, h_j, h_j - h_i, geom], dim=-1)
        return self.net(feat)  # [B, N, N, 3]


class EventSequenceAnalysisModel(nn.Module):
    """Unified Phase 3 Feature 03 PyTorch Model (A + B + C + Consistency + Transition + Next-Event)."""

    def __init__(
        self,
        clip_dim: int = 512,
        r3d_dim: int = 512,
        text_dim: int = 384,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "clip_dim": clip_dim,
            "r3d_dim": r3d_dim,
            "text_dim": text_dim,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        self.event_encoder = EventRepresentationModule(
            clip_dim=clip_dim, r3d_dim=r3d_dim, text_dim=text_dim, d_model=d_model, dropout=dropout
        )
        self.temporal_transformer = OrderSensitiveTemporalTransformer(
            d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout
        )
        self.pairwise_order_head = PairwiseEventOrderingHead(d_model=d_model, dropout=dropout)

        # Module D: Sequence consistency binary logit (1=chronologically consistent, 0=reversed/shuffled)
        self.consistency_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Module E: Adjacent transition smoothness & missing-event gap anomaly logit
        self.transition_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),  # [continuity_logit, missing_event_gap_logit]
        )

        # Separate uncertain next-event predictor (predicts next token + log-variance uncertainty)
        self.next_event_proj = nn.Linear(d_model, d_model)
        self.next_event_uncertainty = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )

    def forward(
        self,
        clip_feats: torch.Tensor,      # [B, N, 512]
        r3d_feats: torch.Tensor,       # [B, N, 512]
        text_feats: torch.Tensor,      # [B, N, 384]
        temporal_boxes: torch.Tensor,  # [B, N, 4]
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        tokens = self.event_encoder(clip_feats, r3d_feats, text_feats, temporal_boxes)
        ctx = self.temporal_transformer(tokens, key_padding_mask=key_padding_mask)  # [B, N, D]
        order_logits = self.pairwise_order_head(ctx, temporal_boxes)                # [B, N, N, 3]

        # Sequence consistency pooling: [mean_pool, last - first]
        mean_pool = ctx.mean(dim=1)
        direction_pool = ctx[:, -1, :] - ctx[:, 0, :]
        consistency_logit = self.consistency_head(torch.cat([mean_pool, direction_pool], dim=-1)).squeeze(-1)

        # Adjacent transitions [B, max(0, N-1), 2]
        if ctx.shape[1] >= 2:
            t_cur = ctx[:, :-1, :]
            t_nxt = ctx[:, 1:, :]
            transition_logits = self.transition_head(torch.cat([t_cur, t_nxt, t_nxt - t_cur], dim=-1))
        else:
            transition_logits = torch.zeros((ctx.shape[0], 0, 2), device=ctx.device, dtype=ctx.dtype)

        # Separate uncertain next-event prediction from final token
        last_tok = ctx[:, -1, :]
        next_event_emb = self.next_event_proj(last_tok)
        next_event_unc = torch.sigmoid(self.next_event_uncertainty(last_tok)).squeeze(-1)

        return {
            "contextual_tokens": ctx,
            "pairwise_order_logits": order_logits,
            "consistency_logit": consistency_logit,
            "transition_logits": transition_logits,
            "next_event_embedding": next_event_emb,
            "next_event_uncertainty": next_event_unc,
        }
