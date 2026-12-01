"""Train the Enformer Gosai MPRA oracles: design, eval and full.

  design: train on the design half, validate on the eval half.
  eval:   train on the eval half, validate on the design half.
  full:   train on gosai_all.csv, random 90/10 train/val split (seed 42).

Data:  oracles/datasets/gosai/
New runs are written to oracles/checkpoints/enformer/gosai/<split>/new_runs/.
The benchmark uses the pinned files in oracles/checkpoints/enformer/gosai/<split>/,
so a new run never replaces them by itself. See oracles/README.md.

Env: mdlmv3 (gReLU). Run: python oracles/training_scripts/train_enformer_gosai.py
"""
import wandb
import grelu
import pandas as pd
from grelu.lightning import LightningModel
import grelu.data.dataset
import os
import sys
from pathlib import Path

ORACLES_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ORACLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oracles.architectures.grelu_models import enformer_params, GOSAI_N_TASKS  # noqa: E402

SPLIT_DIR = ORACLES_DIR / 'datasets' / 'gosai'
CKPT_DIR = ORACLES_DIR / 'checkpoints' / 'enformer' / 'gosai'

model_params = enformer_params(GOSAI_N_TASKS)

def get_train_params(model_name):
    """Dynamic training params to isolate WandB logs and checkpoints."""
    return {
        'task': 'regression',          
        'loss': 'MSE',
        'lr': 1e-4,
        'logger': 'wandb',
        'batch_size': 1024,
        'num_workers': 1,
        'devices': 0,               
        'save_dir': str(CKPT_DIR / model_name / 'new_runs'),
        'optimizer': 'adam',
        'max_epochs': 15,
        'checkpoint': True,
    }

def train_split_model(train_csv, val_csv=None, model_name="model", split_frac=None):
    print(f"\n--- Initializing training for {model_name.upper()} model ---")
    
    if split_frac is not None:
        # For the full model: load one dataset and split it 90/10 dynamically
        print(f"Applying dynamic split: {split_frac*100}% Train / {(1-split_frac)*100}% Val")
        # FIXED: Removed os.path.join since absolute paths are provided in the main block
        df_all = pd.read_csv(train_csv)[['seq', 'hepg2', 'k562', 'sknsh']]
        
        # Sample 'split_frac' for training, use the remainder for validation
        df_train = df_all.sample(frac=split_frac, random_state=42)
        df_val = df_all.drop(df_train.index)
    else:
        # For the design/eval models: Load the exact respective datasets
        # FIXED: Removed os.path.join since absolute paths are provided in the main block
        df_train = pd.read_csv(train_csv)[['seq', 'hepg2', 'k562', 'sknsh']]
        df_val = pd.read_csv(val_csv)[['seq', 'hepg2', 'k562', 'sknsh']]
    
    print(f"Training samples: {len(df_train)} | Validation samples: {len(df_val)}")
    
    # Make labeled datasets
    train_dataset = grelu.data.dataset.DFSeqDataset(df_train)
    val_dataset = grelu.data.dataset.DFSeqDataset(df_val)
    
    # Init and Fit
    model = LightningModel(
        model_params=model_params, 
        train_params=get_train_params(model_name)
    )
    
    # <--- CHANGED: model.fit() is replaced by model.train_on_dataset()
    trainer = model.train_on_dataset(
        train_dataset=train_dataset, 
        val_dataset=val_dataset
    )
    print(f"Finished training {model_name} model.\n")

if __name__ == "__main__":
    # 1. Train the DESIGN model
    # (Trained on the design half, validated on the eval half)
    train_split_model(
        train_csv=str(SPLIT_DIR / "gosai_design.csv"),
        val_csv=str(SPLIT_DIR / "gosai_eval.csv"),
        model_name="design"
    )
    
    # 2. Train the EVAL model
    # (Trained on the eval half, validated on the design half)
    train_split_model(
        train_csv=str(SPLIT_DIR / "gosai_eval.csv"),
        val_csv=str(SPLIT_DIR / "gosai_design.csv"),
        model_name="eval"
    )

    # 3. Train the FULL model
    # (Trained on 90% of the full dataset, validated on the remaining 10%)
    train_split_model(
        train_csv=str(SPLIT_DIR / "gosai_all.csv"),
        model_name="full",
        split_frac=0.9
    )