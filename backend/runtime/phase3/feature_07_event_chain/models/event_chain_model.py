"""
Feature 07 — Event Chain Analysis PyTorch Architecture.

Implements:
  A. MultiHopTemporalReasoner (multi-hop causal-masked / forward message passing over events)
  B. EventTransitionScorer (directed transition logits A -> B + relation type logits)
  C. ChainRankingModule (scores candidate multi-step chains & verifies chain consistency)
"""

from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn

from phase3.feature_02_multi_event.models.multi_event_model import EventRepresentationModule
from phase3.shared_temporal_engine.temporal_position import compute_pairwise_temporal_features

CHAIN_RELATION_TYPES = [
    "TEMPORAL_SUCCESSION",
    "SHARED_OBJECT_PROGRESSION",
    "OVERLAPPING_CONTINUATION",
    "DEPENDENCY_HYPOTHESIS",
]


class MultiHopTemporalReasoner(nn.Module):
    """Module B: Multi-hop temporal message-passing Transformer over ordered events."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_hops: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_hops = num_hops
        self.hop_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 2,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_hops)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        event_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = event_tokens
        for layer in self.hop_layers:
            h = layer(h, src_key_padding_mask=key_padding_mask)
        return self.norm(h)


class EventTransitionScorer(nn.Module):
    """Module C: Scores directed event transitions A -> B and non-causal relation types."""

    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        in_dim = d_model * 3 + 8
        self.shared = nn.Sequential(
            nn.Linear(in_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.transition_logit = nn.Linear(d_model // 2, 1)
        self.relation_type_head = nn.Linear(d_model // 2, len(CHAIN_RELATION_TYPES))

    def forward(self, hop_tokens: torch.Tensor, temporal_boxes: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, D = hop_tokens.shape
        h_i = hop_tokens.unsqueeze(2).expand(B, N, N, D)
        h_j = hop_tokens.unsqueeze(1).expand(B, N, N, D)
        geom = compute_pairwise_temporal_features(temporal_boxes)
        hidden = self.shared(torch.cat([h_i, h_j, h_j - h_i, geom], dim=-1))
        return {
            "transition_logits": self.transition_logit(hidden).squeeze(-1),  # [B, N, N]
            "chain_relation_logits": self.relation_type_head(hidden),        # [B, N, N, 4]
        }


class ChainRankingModule(nn.Module):
    """Module D: Scores multi-step event chains (pooled path representations) for ranking."""

    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.chain_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),  # [chain_rank_logit, chain_consistency_logit]
        )

    def forward(self, chain_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        chain_tokens: [B, K, D] representing a candidate K-step event chain.
        Returns rank_logit [B] and consistency_logit [B].
        """
        first_tok = chain_tokens[:, 0, :]
        last_tok = chain_tokens[:, -1, :]
        mean_tok = chain_tokens.mean(dim=1)
        out = self.chain_mlp(torch.cat([first_tok, mean_tok, last_tok], dim=-1))
        return {
            "chain_rank_logit": out[:, 0],
            "chain_consistency_logit": out[:, 1],
        }


class EventChainAnalysisModel(nn.Module):
    """Unified Phase 3 Feature 07 Multi-Hop Event Chain PyTorch Model."""

    def __init__(
        self,
        clip_dim: int = 512,
        r3d_dim: int = 512,
        text_dim: int = 384,
        d_model: int = 256,
        nhead: int = 4,
        num_hops: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "clip_dim": clip_dim,
            "r3d_dim": r3d_dim,
            "text_dim": text_dim,
            "d_model": d_model,
            "nhead": nhead,
            "num_hops": num_hops,
            "dropout": dropout,
        }
        self.event_encoder = EventRepresentationModule(
            clip_dim=clip_dim, r3d_dim=r3d_dim, text_dim=text_dim, d_model=d_model, dropout=dropout
        )
        self.multi_hop_reasoner = MultiHopTemporalReasoner(
            d_model=d_model, nhead=nhead, num_hops=num_hops, dropout=dropout
        )
        self.transition_scorer = EventTransitionScorer(d_model=d_model, dropout=dropout)
        self.chain_ranker = ChainRankingModule(d_model=d_model, dropout=dropout)

    def forward(
        self,
        clip_feats: torch.Tensor,
        r3d_feats: torch.Tensor,
        text_feats: torch.Tensor,
        temporal_boxes: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        tokens = self.event_encoder(clip_feats, r3d_feats, text_feats, temporal_boxes)
        hop_tokens = self.multi_hop_reasoner(tokens, key_padding_mask=key_padding_mask)
        trans_out = self.transition_scorer(hop_tokens, temporal_boxes)
        chain_out = self.chain_ranker(hop_tokens)
        return {
            "hop_tokens": hop_tokens,
            "transition_logits": trans_out["transition_logits"],
            "chain_relation_logits": trans_out["chain_relation_logits"],
            "chain_rank_logit": chain_out["chain_rank_logit"],
            "chain_consistency_logit": chain_out["chain_consistency_logit"],
        }
