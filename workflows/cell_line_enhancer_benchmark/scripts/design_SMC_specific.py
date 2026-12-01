#!/usr/bin/env python3
"""
SMC-based cell-type-specific enhancer design.
Adapted from benchmarks/baselines/SMC/smc_auto.py for the Snakemake workflow.

Loads an unconditional diffusion model and a reward oracle, then generates
sequences via importance-weighted SMC sampling guided by the MinGap reward.
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import grelu.lightning
import random
import numpy as np 
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path

import lightning as L

# ── Locate the repo and workflow dir from this file, not from the cwd ──
# scripts/ -> cell_line_enhancer_benchmark/ -> workflows/ -> dna-craft/
_HERE = Path(__file__).resolve()
WORKFLOW_DIR = _HERE.parents[1]
REPO_ROOT = _HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion_encode_update_CFG import Diffusion
import dataloader_encode_CFG
import config_utils

# Also add the scripts directory so we can import shared helpers
SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from advanced_specificity import AdvancedSpecificity

CELL_TYPE_TO_IDX = {"hepg2": 0, "k562": 1, "sknsh": 2}
CFG_CONDITION_MAP = {"CTCF": 0, "Enhancers": 1, "Open_chromatin": 2,
                     "Poised": 3, "Promoters": 4}


# ──────────────────── Reproducibility ────────────────────
def setup_seeds(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    L.seed_everything(seed)


# ──────────────────── Read params ────────────────────
seed            = int(snakemake.params.seed)
alpha           = float(snakemake.params.alpha)
target_class    = int(snakemake.params.target_class)
sequences_number = int(snakemake.params.sequences_number)
sequence_length = int(snakemake.params.sequence_length)
cell_type       = str(snakemake.params.on_tasks[0])   # e.g. "hepg2"
diffusion_ckpt  = str(snakemake.params.diffusion_model)
reward_ckpt     = str(snakemake.params.model_dir)
sampling_steps = int(snakemake.params.sampling_steps)
off_tasks       = list(snakemake.params.off_tasks)
condition       = str(snakemake.params.condition)
cfg_gamma       = float(snakemake.params.cfg_gamma)
reward_type     = str(snakemake.params.reward_type)



setup_seeds(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== DEBUG PRINT =====
print(f"\n{'='*50}")
print(f"RUNNING SMC DESIGN")
print(f"{'='*50}")
print(f"Seed: {seed}")
print(f"Alpha: {alpha}")
print(f"Target class index: {target_class}  ({cell_type})")
print(f"Sequences to generate: {sequences_number}")
print(f"Sequence length: {sequence_length}")
print(f"Diffusion model: {diffusion_ckpt}")
print(f"Reward oracle: {reward_ckpt}")
print(f"On tasks: {[cell_type]}")
print(f"Off tasks: {off_tasks}")
print(f"Device: {device}")
print(f"{'='*50}\n")
# ========================

reward_model = grelu.lightning.LightningModel.load_from_checkpoint(
    reward_ckpt,
    map_location="cpu",
)
reward_model = reward_model.to(device)
reward_model.eval()

# ──────────────────── Load diffusion model via Hydra ────────────────────
print("Loading diffusion model...")
cfg = config_utils.compose_benchmark_config(job_name="smc_design")

cfg.eval.checkpoint_path = diffusion_ckpt
cfg.guidance.cfg = True           # SMC uses the same  model
cfg.model.length = sequence_length # ensure 200 bp is sampled from the model
cfg.sampling.sequence_length = sequence_length
cfg.sampling.steps = sampling_steps  # explicit: the config default is a training value
cfg.smc.target_class = target_class
cfg.smc.reward_type = reward_type
cfg.guidance.type = "combined_class"
cfg.guidance.num_classes = 5  # Set target for MinGap reward

diffusion_model = Diffusion(cfg, eval=False).to(device)
checkpoint = torch.load(cfg.eval.checkpoint_path, map_location=device)
diffusion_model.load_state_dict(checkpoint['state_dict'], strict=True)
diffusion_model.eval()
print("Diffusion model loaded.")

# ──────────────────── Generate sequences via SMC ────────────────────
print(f"Running SMC sampling (alpha={alpha}, n={sequences_number})...")
seqs_tensor = diffusion_model.controlled_sample_SMC(
    reward_model=reward_model,
    alpha=alpha,
    eval_sp_size=sequences_number,
    cond=CFG_CONDITION_MAP[condition],
    gamma=cfg_gamma,
)

# ──────────────────── Detokenize & evaluate ────────────────────
detokenized_seqs = dataloader_encode_CFG.batch_dna_detokenize(
    seqs_tensor.cpu().numpy()
)

# Get per-cell-type predictions from the reward oracle
preds = reward_model.predict_on_seqs(detokenized_seqs)
# preds shape: [n_seqs, 3] — columns are HepG2, K562, SKNSH

# Compute MinGap specificity score
CELL_TYPE_TO_IDX = {"hepg2": 0, "k562": 1, "sknsh": 2}
on_idx  = [CELL_TYPE_TO_IDX[cell_type]]
off_idx = [CELL_TYPE_TO_IDX[ct] for ct in off_tasks]

score_function = AdvancedSpecificity(
    on_tasks=on_idx,
    off_tasks=off_idx,
    off_aggfunc="max",
    model=reward_model,
    compare_func="subtract"
)
mingap = score_function.compute(preds).squeeze()

# ──────────────────── Save results ────────────────────
output_path = str(snakemake.output.specific_sequences)
os.makedirs(os.path.dirname(output_path), exist_ok=True)

df = pd.DataFrame({
    'sequence': detokenized_seqs,
    'mingap': mingap.tolist() if hasattr(mingap, 'tolist') else [mingap],
    'HepG2':  preds[:, 0].squeeze().tolist(),
    'K562':   preds[:, 1].squeeze().tolist(),
    'SKNSH':  preds[:, 2].squeeze().tolist(),
    'seed':   seed,
    'alpha':  alpha,
    'target': cell_type,
})
df.to_csv(output_path, index=False)
print(f"Saved {len(df)} sequences to {output_path}")
