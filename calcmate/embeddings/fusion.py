"""Fusing the structural (WL) and semantic embeddings into one node feature.

  * ``fixed_fusion`` - no training: ``[sqrt(a)*wl ; sqrt(1-a)*sem]``, so the
    cosine of two fused vectors is exactly ``a*cos_wl + (1-a)*cos_sem``.
    The kNN baseline the GNN has to beat.
  * ``FusionEncoder`` - learned: one projection per modality, concatenated,
    with modality dropout (randomly blank one side while training) so the
    model still works when one signal is weak or misleading.
"""

from __future__ import annotations

import numpy as np


def fixed_fusion(wl: np.ndarray, sem: np.ndarray, alpha: float) -> np.ndarray:
    return np.concatenate([np.sqrt(alpha) * wl, np.sqrt(1.0 - alpha) * sem], axis=-1).astype("float32")


def _torch():
    import torch

    return torch


def make_fusion_encoder(wl_dim: int, sem_dim: int, d: int = 128, modality_dropout: float = 0.2,
                        use_wl: bool = True, use_sem: bool = True):
    torch = _torch()
    nn = torch.nn

    class FusionEncoder(nn.Module):
        """(wl, sem) -> 2d fused feature."""

        def __init__(self) -> None:
            super().__init__()
            self.wl = nn.Sequential(nn.Linear(wl_dim, d), nn.LayerNorm(d))
            self.sem = nn.Sequential(nn.Linear(sem_dim, d), nn.LayerNorm(d))
            self.p = modality_dropout
            self.use_wl, self.use_sem = use_wl, use_sem
            self.out_dim = 2 * d

        def forward(self, wl, sem):
            hw = self.wl(wl) if self.use_wl else torch.zeros(wl.shape[0], d, device=wl.device)
            hs = self.sem(sem) if self.use_sem else torch.zeros(sem.shape[0], d, device=sem.device)
            if self.training and self.p > 0 and self.use_wl and self.use_sem:
                drop = torch.rand(wl.shape[0], 1, device=wl.device)
                hw = hw * (drop >= self.p / 2).float()                     # blank WL side
                hs = hs * ((drop < self.p / 2) | (drop >= self.p)).float()  # or the semantic side
            return torch.cat([hw, hs], dim=-1)

    return FusionEncoder()
