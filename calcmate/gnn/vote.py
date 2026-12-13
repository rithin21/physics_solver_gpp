"""The case GNN and its attention-based kNN vote.

  case features (WL + semantic) --fusion--> --GAT x2 over the WL case graph--> case embeddings H
  query features               --fusion--> --projection-->                    query embedding z

A query is linked to its neighbour cases N(q) (top-k by WL kernel, plus
top-k by semantic similarity). Attention over those neighbours is

    logit_j = <Wq z, Wk h_j> / sqrt(d)  +  b_wl * wl(q, j)  +  b_sem * sem(q, j)

and the vote for each recipe part is the attention mass of the neighbours
that use it:  vote = sum_j softmax(logit)_j * parts_j.  With the learned
term at zero this is plain similarity-weighted kNN, which is where training
starts from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from calcmate.embeddings.fusion import make_fusion_encoder
from calcmate.gnn.gat import GATLayer


@dataclass
class GNNConfig:
    wl_dim: int = 512
    sem_dim: int = 384
    d: int = 128
    heads: int = 4
    dropout: float = 0.2
    modality_dropout: float = 0.2
    use_wl: bool = True
    use_sem: bool = True
    use_gat: bool = True
    k: int = 10
    prior_init: float = 30.0
    extra: dict = field(default_factory=dict)


class CaseGNN(nn.Module):
    def __init__(self, config: GNNConfig) -> None:
        super().__init__()
        c = self.config = config
        self.fusion = make_fusion_encoder(c.wl_dim, c.sem_dim, c.d, c.modality_dropout, c.use_wl, c.use_sem)
        fused = self.fusion.out_dim
        self.case_in = nn.Linear(fused, c.d)
        if c.use_gat:
            self.gat1 = GATLayer(fused, c.d, c.heads, c.dropout)
            self.gat2 = GATLayer(c.d, c.d, c.heads, c.dropout)
        self.query_in = nn.Linear(fused, c.d)
        self.wq = nn.Linear(c.d, c.d, bias=False)
        self.wk = nn.Linear(c.d, c.d, bias=False)
        # Start the learned term near zero so training starts from plain kNN.
        nn.init.normal_(self.wq.weight, std=1e-3)
        self.prior_wl = nn.Parameter(torch.tensor(c.prior_init if c.use_wl else 0.0))
        self.prior_sem = nn.Parameter(torch.tensor(c.prior_init if c.use_sem else 0.0))
        self.act = nn.ELU()
        self.drop = nn.Dropout(c.dropout)

    def case_embeddings(self, wl: torch.Tensor, sem: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        h0 = self.fusion(wl, sem)
        residual = self.case_in(h0)
        if not self.config.use_gat:
            return residual
        h, _ = self.gat1(self.drop(h0), adjacency)
        h = self.act(h)
        h, _ = self.gat2(self.drop(h), adjacency)
        return self.act(h) + residual

    def vote(
        self,
        case_h: torch.Tensor,        # (n, d)
        case_parts: torch.Tensor,    # (n, P) multi-hot
        q_wl: torch.Tensor,          # (Q, wl_dim)
        q_sem: torch.Tensor,         # (Q, sem_dim)
        nbr: torch.Tensor,           # (Q, K) neighbour case indices
        nbr_mask: torch.Tensor,      # (Q, K) True where a real neighbour
        nbr_wl: torch.Tensor,        # (Q, K) WL kernel to each neighbour
        nbr_sem: torch.Tensor,       # (Q, K) semantic cosine to each neighbour
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (votes (Q, P) in [0, 1], attention (Q, K))."""
        z = self.query_in(self.fusion(q_wl, q_sem))                       # (Q, d)
        keys = self.wk(case_h)[nbr]                                         # (Q, K, d)
        learned = (self.wq(z)[:, None, :] * keys).sum(-1) / self.config.d ** 0.5
        logits = learned + self.prior_wl * nbr_wl + self.prior_sem * nbr_sem
        logits = logits.masked_fill(~nbr_mask, float("-inf"))
        attention = torch.softmax(logits, dim=1)
        votes = torch.einsum("qk,qkp->qp", attention, case_parts[nbr])
        return votes, attention
