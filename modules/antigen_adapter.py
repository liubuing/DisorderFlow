"""Antigen-conditioned adapter for frozen ProteinMPNN (ASCA v1).

The adapter reads:
  - base per-H3 log-probabilities from frozen ProteinMPNN
  - H3 and antigen CA coordinates (pairwise distance is precomputed)
  - antigen residue identities

It produces:
  - adjusted 20-AA logits for each H3 position
  - a candidate-to-antigen contact logit matrix
  - the cross-attention map

The delta head is zero-initialized, so at step 0 the model reproduces the
frozen ProteinMPNN logits exactly; training learns only the antigen-conditioned
correction.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AntigenAdapter(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, dropout: float = 0.1,
                 use_antigen: bool = True):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.use_antigen = use_antigen
        self.aa_embed = nn.Embedding(20, dim)
        self.query = nn.Linear(20, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.pair = nn.Sequential(
            nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, heads))
        self.out = nn.Linear(dim, dim)
        self.delta = nn.Sequential(
            nn.Linear(20 + dim, dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim, 20))
        self.contact = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(
        self,
        base_logits: torch.Tensor,      # [B, N, 20]
        distance: torch.Tensor,         # [B, N, M]
        ag_aa: torch.Tensor,            # [B, M]
        mask_h3: torch.Tensor,          # [B, N] bool
        mask_ag: torch.Tensor,          # [B, M] bool
        ag_swap_aa: torch.Tensor | None = None,
    ):
        batch, n_h3, _ = base_logits.shape
        n_ag = ag_aa.shape[1]
        query = self.query(base_logits)
        identity = ag_aa if ag_swap_aa is None else ag_swap_aa
        embedded = self.aa_embed(identity)
        key = self.key(embedded)
        value = self.value(embedded)

        head_dim = self.dim // self.heads
        if self.use_antigen:
            bias = self.pair(torch.stack(
                [distance, torch.exp(-distance)], dim=-1))  # [B,N,M,H]
            q = query.view(batch, n_h3, self.heads, head_dim).permute(0, 2, 1, 3)
            k = key.view(batch, n_ag, self.heads, head_dim).permute(0, 2, 3, 1)
            scores = torch.matmul(q, k) / math.sqrt(head_dim)
            scores = scores + bias.permute(0, 3, 1, 2)
            scores = scores.masked_fill(
                ~mask_ag[:, None, None, :], torch.finfo(scores.dtype).min)
            attention = F.softmax(scores, dim=-1)
            context = torch.matmul(
                attention,
                value.view(batch, n_ag, self.heads, head_dim).permute(0, 2, 1, 3))
            context = context.permute(0, 2, 1, 3).reshape(batch, n_h3, self.dim)
            context = self.out(context)
        else:
            context = base_logits.new_zeros(batch, n_h3, self.dim)
            attention = base_logits.new_zeros(batch, self.heads, n_h3, n_ag)

        delta = self.delta(torch.cat([base_logits, context], dim=-1))
        logits = base_logits + delta

        q_pair = query[:, :, None, :].expand(batch, n_h3, n_ag, self.dim)
        k_pair = key[:, None, :, :].expand(batch, n_h3, n_ag, self.dim)
        contact_logits = self.contact(
            torch.cat([q_pair, k_pair], dim=-1)).squeeze(-1)
        return logits, contact_logits, attention
