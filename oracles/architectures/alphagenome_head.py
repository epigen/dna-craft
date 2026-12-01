"""MLP head on AlphaGenome encoder features. Shared by every AlphaGenome oracle.

Used for both datasets:
  * Gosai MPRA: n_tasks=3 (hepg2, k562, sknsh), regression.
  * CATlas:     n_tasks=204 (h5ad obs order), binary logits.
The training scripts store n_positions / hidden_size / dropout (and n_tasks for
CATlas) in the checkpoint; benchmark_common.load_alphagenome_oracle rebuilds the
head from those values. Layer names (norm, fc1, dropout, fc2) must not change, or
the saved checkpoints no longer load.

Extends the encoder-only MPRAHead from alphagenome_pytorch's
``examples/notebooks/finetune_encoder_only.ipynb`` from one scalar to n_tasks outputs.

Architecture::
    encoder_output (B, n_positions, 1536)
      -> LayerNorm
      -> flatten  (B, n_positions * 1536)
      -> Linear(n_positions*1536, hidden_size) + ReLU + Dropout
      -> Linear(hidden_size, n_tasks)
      -> (B, n_tasks)
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

N_TASKS = 3  # hepg2, k562, sknsh


class MPRAHead3(nn.Module):
    ENCODER_DIM: int = 1536  # AlphaGenome encoder output channels

    def __init__(
        self,
        n_positions: int = 2,     # 200 bp (and 256 bp) -> 2 encoder positions
        hidden_size: int = 1024,
        dropout: float = 0.1,
        n_tasks: int = N_TASKS,
    ) -> None:
        super().__init__()
        flatten_dim = n_positions * self.ENCODER_DIM
        self.norm = nn.LayerNorm(self.ENCODER_DIM)
        self.fc1 = nn.Linear(flatten_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, n_tasks)

    def forward(self, encoder_output: Tensor) -> Tensor:
        x = self.norm(encoder_output)   # (B, n_pos, ENCODER_DIM)
        x = x.flatten(1)                # (B, n_pos * ENCODER_DIM)
        x = F.relu(self.fc1(x))         # (B, hidden_size)
        x = self.dropout(x)
        return self.fc2(x)              # (B, n_tasks)
