"""
Borzoi cross-oracle finetuning — NeurIPS 2026 revision.

Addresses the reviewers' cross-oracle concern (F89H #6/#7, U1jY limitations):
the Design and Eval oracles in the paper are both Enformer-family, so they share
inductive biases. This trains an *architecturally independent* Borzoi oracle on
the SAME MPRA design/eval splits, so DNA-CRAFT and baseline designs can be
re-scored by a model that never shared the Enformer trunk.

Mirrors `train_enformer_gosai.py`. Two differences vs the Enformer script:
  1. model_type = 'BorzoiPretrainedModel' (gReLU 1.1.0) — swaps in a fresh
     ConvHead -> 3 scalar tasks; auto-downloads pretrained Borzoi weights from
     HuggingFace `Genentech/borzoi-model` at construction.
  2. DFSeqDataset(df, seq_len=256): Borzoi's U-Net trunk needs the input length
     divisible by 128, so the 200 bp MPRA sequences MUST be padded to 256.
     seq_len=256 with the default end="both" pads with centered Ns (28 each side)
     automatically — no manual string padding needed. (Enformer tolerated raw
     200 bp because it has no U-Net skip connections; Borzoi does not.)

NOTE: 256 bp is far outside Borzoi's native 524 kb regime (~8 trunk positions
survive the 32x net downsampling). It runs and is a valid independent oracle, but
this is an out-of-distribution use of the pretrained weights — expect lower
correlation than Enformer.
"""
import os
import grelu
import pandas as pd
from grelu.lightning import LightningModel
import grelu.data.dataset
import sys
from pathlib import Path

ORACLES_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ORACLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oracles.architectures.grelu_models import borzoi_params, BORZOI_SEQ_LEN, GOSAI_N_TASKS  # noqa: E402

SPLIT_DIR = ORACLES_DIR / 'datasets' / 'gosai'
# New runs go to checkpoints/borzoi/gosai/<split>/new_runs/. The benchmark uses the
# pinned file in checkpoints/borzoi/gosai/eval/, so a new run never replaces it by itself.
CKPT_DIR = ORACLES_DIR / 'checkpoints' / 'borzoi' / 'gosai'

# Borzoi input-length requirement: multiple of 128. MPRA seqs are 200 bp -> 256.
SEQ_LEN = BORZOI_SEQ_LEN

model_params = borzoi_params(GOSAI_N_TASKS)   # hepg2, k562, sknsh


def get_train_params(model_name):
    """Dynamic training params to isolate WandB logs and checkpoints."""
    return {
        'task': 'regression',
        'loss': 'MSE',
        'lr': 1e-4,
        'logger': 'wandb',
        # Borzoi is much larger than Enformer; start conservative (inputs are
        # tiny 256 bp, but model + optimizer state dominate VRAM). Tune down if OOM.
        'batch_size': 2048,
        'num_workers': 1,
        'devices': 0,                         # single GPU index, as in the gosai script
        'save_dir': str(CKPT_DIR / model_name / 'new_runs'),
        'optimizer': 'adam',
        'max_epochs': 15,
        'checkpoint': True,
    }


def train_split_model(train_csv, val_csv, model_name):
    print(f"\n--- Initializing Borzoi training for {model_name.upper()} oracle ---")

    df_train = pd.read_csv(train_csv)[['seq', 'hepg2', 'k562', 'sknsh']]
    df_val = pd.read_csv(val_csv)[['seq', 'hepg2', 'k562', 'sknsh']]
    print(f"Training samples: {len(df_train)} | Validation samples: {len(df_val)}")

    # seq_len=256 -> centered N-padding of the 200 bp sequences (end='both' default).
    train_dataset = grelu.data.dataset.DFSeqDataset(df_train, seq_len=SEQ_LEN)
    val_dataset = grelu.data.dataset.DFSeqDataset(df_val, seq_len=SEQ_LEN)

    model = LightningModel(
        model_params=model_params,
        train_params=get_train_params(model_name),
    )

    model.train_on_dataset(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    print(f"Finished training Borzoi {model_name} oracle.\n")


if __name__ == "__main__":
    design_csv = str(SPLIT_DIR / 'gosai_design.csv')
    eval_csv = str(SPLIT_DIR / 'gosai_eval.csv')

    # 1. Borzoi DESIGN oracle: train on design half, validate on eval half.
    train_split_model(train_csv=design_csv, val_csv=eval_csv, model_name="design")

    # 2. Borzoi EVAL oracle: train on eval half, validate on design half.
    train_split_model(train_csv=eval_csv, val_csv=design_csv, model_name="eval")
