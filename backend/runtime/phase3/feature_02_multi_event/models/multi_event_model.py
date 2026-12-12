"""
Feature 02 — Multi-Event Reasoning PyTorch Architecture.

Implements:
  A. EventRepresentationModule: Fuses frozen CLIP (512), R3D-18 (512), MiniLM (384),
     and SinusoidalTemporalPositionEncoder(temporal_boxes) into unified event tokens.
  B. EventPairRelationshipModule: Classifies directed/symmetric event pairs into
     {BEFORE, AFTER, OVERLAPS, CO_OCCURS, INTERACTS, UNKNOWN} + dependency score.
  C. MultiEventReasoningHead: Relational Transformer + query-conditioned attention
     pooling for multi-event comparison and evidence-grounded QA.
"""

from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn

from phase3.shared_temporal_engine.schemas import EventRelationType
from phase3.shared_temporal_engine.temporal_position import (
    SinusoidalTemporalPositionEncoder,
    compute_pairwise_temporal_features,
)

RELATION_LABELS = [e.value for e in EventRelationType]
NUM_RELATIONS = len(RELATION_LABELS)


class EventRepresentationModule(nn.Module):
    """Module A: Multimodal event token encoder over frozen pretrained embeddings."""

    def __init__(
        self,
        clip_dim: int = 512,
        r3d_dim: int = 512,
        text_dim: int = 384,
        d_model: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.clip_proj = nn.Sequential(nn.Linear(clip_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.r3d_proj = nn.Sequential(nn.Linear(r3d_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.text_proj = nn.Sequential(nn.Linear(text_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_enc = SinusoidalTemporalPositionEncoder(d_model=d_model)
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        clip_feats: torch.Tensor,      # [B, N, 512]
        r3d_feats: torch.Tensor,       # [B, N, 512]
        text_feats: torch.Tensor,      # [B, N, 384]
        temporal_boxes: torch.Tensor,  # [B, N, 4]
    ) -> torch.Tensor:
        h_c = self.clip_proj(clip_feats)
        h_r = self.r3d_proj(r3d_feats)
        h_t = self.text_proj(text_feats)
        h_pos = self.pos_enc(temporal_boxes)
        fused = self.fusion(torch.cat([h_c, h_r, h_t], dim=-1))
        return fused + h_pos


class EventPairRelationshipModule(nn.Module):
    """Module B: Pairwise event relationship classifier + non-causal dependency scorer."""

    def __init__(self, d_model: int = 256, num_relations: int = NUM_RELATIONS, dropout: float = 0.1) -> None:
        super().__init__()
        pair_in_dim = d_model * 4 + 8  # [h_i, h_j, h_i - h_j, h_i * h_j, temporal_geom(8)]
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )
        self.relation_head = nn.Linear(d_model // 2, num_relations)
        self.dependency_head = nn.Linear(d_model // 2, 1)

    def forward(
        self,
        event_tokens: torch.Tensor,    # [B, N, D]
        temporal_boxes: torch.Tensor,  # [B, N, 4]
    ) -> Dict[str, torch.Tensor]:
        B, N, D = event_tokens.shape
        h_i = event_tokens.unsqueeze(2).expand(B, N, N, D)
        h_j = event_tokens.unsqueeze(1).expand(B, N, N, D)
        geom = compute_pairwise_temporal_features(temporal_boxes)  # [B, N, N, 8]
        pair_feat = torch.cat([h_i, h_j, h_i - h_j, h_i * h_j, geom], dim=-1)
        hidden = self.pair_mlp(pair_feat)
        return {
            "relation_logits": self.relation_head(hidden),                 # [B, N, N, 6]
            "dependency_logits": self.dependency_head(hidden).squeeze(-1), # [B, N, N]
        }


class MultiEventReasoningHead(nn.Module):
    """Module C: Contextual relational Transformer + query-grounded event relevance scorer."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        query_dim: int = 384,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.query_proj = nn.Sequential(nn.Linear(query_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.relevance_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        event_tokens: torch.Tensor,                   # [B, N, D]
        query_emb: Optional[torch.Tensor] = None,     # [B, 384]
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ctx = self.transformer(event_tokens, src_key_padding_mask=key_padding_mask)
        out: Dict[str, torch.Tensor] = {"contextual_tokens": ctx}
        if query_emb is not None:
            q = self.query_proj(query_emb).unsqueeze(1).expand_as(ctx)
            rel_logits = self.relevance_head(torch.cat([ctx, q], dim=-1)).squeeze(-1)  # [B, N]
            out["query_event_logits"] = rel_logits
        return out


class MultiEventReasoningModel(nn.Module):
    """Unified Phase 3 Feature 02 PyTorch Model (A + B + C)."""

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
        self.reasoning_head = MultiEventReasoningHead(
            d_model=d_model, nhead=nhead, num_layers=num_layers, query_dim=text_dim, dropout=dropout
        )
        self.pair_module = EventPairRelationshipModule(d_model=d_model, dropout=dropout)

    def forward(
        self,
        clip_feats: torch.Tensor,
        r3d_feats: torch.Tensor,
        text_feats: torch.Tensor,
        temporal_boxes: torch.Tensor,
        query_emb: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        tokens = self.event_encoder(clip_feats, r3d_feats, text_feats, temporal_boxes)
        reason_out = self.reasoning_head(tokens, query_emb=query_emb, key_padding_mask=key_padding_mask)
        pair_out = self.pair_module(reason_out["contextual_tokens"], temporal_boxes)
        return {
            "event_tokens": tokens,
            "contextual_tokens": reason_out["contextual_tokens"],
            "relation_logits": pair_out["relation_logits"],
            "dependency_logits": pair_out["dependency_logits"],
            **(
                {"query_event_logits": reason_out["query_event_logits"]}
                if "query_event_logits" in reason_out
                else {}
            ),
        }
