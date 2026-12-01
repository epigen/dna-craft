"""PyTorch datasets for AlphaGenome oracle training and evaluation.

The Enformer and Borzoi oracles use grelu.data.dataset.DFSeqDataset directly and
do not need these classes.

GosaiMPRADataset
----------------
Gosai MPRA dataset for AlphaGenome encoder-only fine-tuning.

Reads the homology-split Gosai CSVs (`gosai_design.csv` / `gosai_eval.csv`,
columns `seq,hepg2,k562,sknsh`; 200 bp ACGT; 3 continuous log-scale MPRA
activities) and yields (one-hot, targets) pairs for the AlphaGenome CNN encoder.

No padding is applied: AlphaGenome's ``encoder_only`` path runs the CNN encoder
directly (no length validation) and its ``Pool1d`` uses ceil-based SAME padding
at each of the 7 halving stages, so 200 bp traces 200->100->50->25->13->7->4->2,
i.e. exactly 2 encoder positions -> encoder_output (B, 2, 1536). All Gosai seqs
are uniformly 200 bp so batches are already rectangular.

No reverse-complement / shift augmentation, matching the Enformer/Borzoi gReLU
oracles (rc=False, max_seq_shift=0), which keeps the recipe comparable and lets
the probe strategy pre-cache encoder features.

CatlasAccessibilityDataset
--------------------------
CATLAS accessibility dataset for AlphaGenome encoder-only fine-tuning.

Reads the homology-split CATLAS CSVs (`catlas_design.csv` / `catlas_eval.csv`:
`seq` + 204 BINARY accessibility columns in h5ad obs order, 200 bp ACGT) and yields
(one-hot, targets) pairs for the AlphaGenome CNN encoder.

CATlas counterpart of GosaiMPRADataset. Two
differences: 204 binary targets instead of 3 continuous MPRA activities, and the
column order IS the task order -- it must match `benchmark_metrics_catlas.CATLAS_INDICES`,
so never sort or reorder the label columns.

No padding is applied: AlphaGenome's ``encoder_only`` path runs the CNN encoder directly
(no length validation) and its ``Pool1d`` uses ceil-based SAME padding at each of the 7
halving stages, so 200 bp traces 200->100->50->25->13->7->4->2, i.e. exactly 2 encoder
positions -> encoder_output (B, 2, 1536). All CATLAS peaks are uniformly 200 bp (peaks
that were not exactly 200 bp of ACGT were dropped by datasets/catlas/make_splits.py), so
batches are already rectangular.

No reverse-complement / shift augmentation, matching the Enformer/Borzoi gReLU oracles
(rc=False, max_seq_shift=0), which keeps the recipe comparable and lets the probe
strategy pre-cache encoder features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from alphagenome_pytorch.extensions.finetuning.utils import sequence_to_onehot

from oracles.evaluation.catlas_oracle_metrics import N_TASKS

CELL_LINES = ["hepg2", "k562", "sknsh"]  # order matches the Enformer/Borzoi oracles


class GosaiMPRADataset(Dataset):
    """Gosai MPRA sequences + 3 cell-type activities.

    Returns (seq_onehot, target) where:
        seq_onehot : float32 tensor of shape (200, 4)  [NLC, A/C/G/T = 0/1/2/3]
        target     : float32 tensor of shape (3,)      [hepg2, k562, sknsh]
    """

    def __init__(self, csv_path: str, subset_frac: float = 1.0, seed: int = 42) -> None:
        df = pd.read_csv(csv_path)[["seq", *CELL_LINES]]
        if subset_frac < 1.0:
            df = df.sample(frac=subset_frac, random_state=seed).reset_index(drop=True)
        self.sequences: list[str] = df["seq"].tolist()
        self.targets: np.ndarray = df[CELL_LINES].values.astype(np.float32)
        seq_len = len(self.sequences[0]) if self.sequences else 0
        print(f"Loaded {len(self.sequences):,} samples from {csv_path} "
              f"(seq_len={seq_len}, targets={CELL_LINES})")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        onehot = sequence_to_onehot(self.sequences[idx]).astype(np.float32)  # (200, 4)
        return torch.from_numpy(onehot), torch.from_numpy(self.targets[idx])


class CatlasAccessibilityDataset(Dataset):
    """CATLAS sequences + 204 binary accessibility labels.

    Returns (seq_onehot, target) where:
        seq_onehot : float32 tensor of shape (200, 4)  [NLC, A/C/G/T = 0/1/2/3]
        target     : float32 tensor of shape (204,)    [h5ad obs order, 0/1]
    """

    def __init__(self, csv_path: str, subset_frac: float = 1.0, seed: int = 42) -> None:
        df = pd.read_csv(csv_path)
        label_cols = [c for c in df.columns if c != "seq"]
        if len(label_cols) != N_TASKS:
            raise ValueError(
                f"{csv_path} has {len(label_cols)} label columns, expected {N_TASKS}. "
                f"Column order is the task order -- do not reorder it.")
        if subset_frac < 1.0:
            df = df.sample(frac=subset_frac, random_state=seed).reset_index(drop=True)
        self.label_cols = label_cols
        self.sequences: list[str] = df["seq"].tolist()
        self.targets: np.ndarray = df[label_cols].values.astype(np.float32)
        seq_len = len(self.sequences[0]) if self.sequences else 0
        pos_rate = float(self.targets.mean())
        print(f"Loaded {len(self.sequences):,} samples from {csv_path} "
              f"(seq_len={seq_len}, n_tasks={len(label_cols)}, positive rate={pos_rate:.4f})")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        onehot = sequence_to_onehot(self.sequences[idx]).astype(np.float32)  # (200, 4)
        return torch.from_numpy(onehot), torch.from_numpy(self.targets[idx])
