""" Borzoi CATLAS cross-oracle finetuning.
"""
import os
import argparse

import pandas as pd
import grelu
import grelu.data.dataset
from grelu.lightning import LightningModel
import sys
from pathlib import Path

ORACLES_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ORACLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oracles.architectures.grelu_models import borzoi_params, BORZOI_SEQ_LEN, CATLAS_N_TASKS

SPLIT_DIR = ORACLES_DIR / 'datasets' / 'catlas'
CKPT_DIR = ORACLES_DIR / 'checkpoints' / 'borzoi' / 'catlas'


SEQ_LEN = BORZOI_SEQ_LEN
N_TASKS = CATLAS_N_TASKS

model_params = borzoi_params(N_TASKS)


def get_train_params(model_name, batch_size, max_epochs, lr):
    return {
        'task': 'binary',        
        'loss': 'bce',
        'lr': lr,
        'logger': 'wandb',
        'batch_size': batch_size,
        'num_workers': 4,
        'devices': 0,           
        'save_dir': str(CKPT_DIR / model_name / 'new_runs'),
        'optimizer': 'adam',
        'max_epochs': max_epochs,
        'checkpoint': True,
    }


def load_split(csv_path):
    """A split CSV: 'seq' plus 204 binary label columns in h5ad obs order."""
    df = pd.read_csv(csv_path)
    label_cols = [c for c in df.columns if c != 'seq']
    assert len(label_cols) == N_TASKS, (
        f"{csv_path} has {len(label_cols)} label columns but n_tasks={N_TASKS}. "
        f"Column order IS the task order -- do not reorder it.")
    return df[['seq'] + label_cols]


def train_split_model(train_csv, val_csv, model_name, args):
    print(f"\n--- Borzoi CATLAS training: {model_name.upper()} oracle ---")
    df_train = load_split(train_csv)
    df_val = load_split(val_csv)
    print(f"Train: {len(df_train)} | Val: {len(df_val)} | {N_TASKS} binary tasks")

   
    train_dataset = grelu.data.dataset.DFSeqDataset(df_train, seq_len=SEQ_LEN)
    val_dataset = grelu.data.dataset.DFSeqDataset(df_val, seq_len=SEQ_LEN)

    model = LightningModel(
        model_params=model_params,
        train_params=get_train_params(model_name, args.batch_size, args.epochs, args.lr),
    )
    model.train_on_dataset(train_dataset=train_dataset, val_dataset=val_dataset)
    print(f"Finished Borzoi CATLAS {model_name} oracle.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', choices=['eval', 'design', 'both'], default='eval',
                    help="'eval' trains on catlas_eval.csv -- that is the cross-oracle "
                         "the benchmark scores with, since design methods are guided by "
                         "the design half.")
    ap.add_argument('--batch-size', dest='batch_size', type=int, default=512)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=1e-4)
    args = ap.parse_args()

    design_csv = str(SPLIT_DIR / 'catlas_design.csv')
    eval_csv = str(SPLIT_DIR / 'catlas_eval.csv')

    if args.split in ('eval', 'both'):
        train_split_model(eval_csv, design_csv, 'eval', args)
    if args.split in ('design', 'both'):
        train_split_model(design_csv, eval_csv, 'design', args)


if __name__ == "__main__":
    main()
