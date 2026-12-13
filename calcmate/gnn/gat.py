"""A graph attention (GAT) layer in plain PyTorch, over a dense adjacency.

The case graph has a few hundred nodes, so a dense ``n x n`` attention
matrix is cheap and keeps the code readable. Besides the usual learned
attention, each head gets a learned bias times the edge weight (the WL
kernel between the two cases), so "structurally closer" neighbours start
out with more say.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        assert out_dim % heads == 0, "out_dim must split evenly across heads"
        self.heads, self.head_dim = heads, out_dim // heads
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(heads, self.head_dim))
        self.edge_bias = nn.Parameter(torch.ones(heads))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (n, in_dim); adjacency: (n, n) edge weights, 0 = no edge.
        Returns the new features (n, out_dim) and attention (n, n, heads)."""
        n = h.shape[0]
        adjacency = adjacency + torch.eye(n, device=h.device)          # self-loops
        wh = self.linear(h).view(n, self.heads, self.head_dim)
        src = (wh * self.attn_src).sum(-1)                              # (n, heads)
        dst = (wh * self.attn_dst).sum(-1)
        logits = F.leaky_relu(src[:, None, :] + dst[None, :, :], 0.2)   # (n, n, heads)
        logits = logits + self.edge_bias * adjacency[..., None]
        logits = logits.masked_fill((adjacency <= 0)[..., None], float("-inf"))
        attention = self.dropout(torch.softmax(logits, dim=1))
        out = torch.einsum("ijh,jhd->ihd", attention, wh).reshape(n, -1)
        return out, attention
