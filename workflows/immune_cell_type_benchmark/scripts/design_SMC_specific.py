#!/usr/bin/env python3
"""
SMC-based cell-type-specific enhancer design — CATLAS immune cell version.

Loads the conditional diffusion model and the CATLAS grelu oracle, then
generates sequences via importance-weighted SMC sampling guided by MinGap.
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import random
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path

import grelu.resources
import lightning as L

# ── Add repos to sys.path ──
REPO_ROOT = str(Path(__file__).resolve().parents[3])  # dna-craft root
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffusion_encode_update_CFG import Diffusion
import dataloader_encode_CFG
import config_utils


_CATLAS_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _CATLAS_REPO_ROOT not in sys.path:
    sys.path.insert(0, _CATLAS_REPO_ROOT)
from benchmark_metrics_catlas import (
    CATLAS_CELL_NAMES, CATLAS_INDICES, CATLAS_NAME_TO_INDEX,
)

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from catlas_oracles import load_design_oracle
# ---------------------------------------------------------------------------


# ──────────────────── Reproducibility ────────────────────
def setup_seeds(seed):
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
cell_type       = str(snakemake.params.on_tasks[0])   # e.g. "CD8T"
diffusion_ckpt  = str(snakemake.params.diffusion_model)
sampling_steps = int(snakemake.params.sampling_steps)
off_tasks       = list(snakemake.params.off_tasks)

setup_seeds(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Compute CATLAS on/off indices from cell type names
on_catlas_idx = [CATLAS_NAME_TO_INDEX[cell_type]]
off_catlas_idx = [CATLAS_NAME_TO_INDEX[ct] for ct in off_tasks]

print(f"\n{'='*50}")
print(f"RUNNING SMC DESIGN (CATLAS Immune)")
print(f"{'='*50}")
print(f"Seed: {seed}")
print(f"Alpha: {alpha}")
print(f"Cell type: {cell_type}")
print(f"CATLAS on indices: {on_catlas_idx}")
print(f"CATLAS off indices: {off_catlas_idx}")
print(f"Sequences to generate: {sequences_number}")
print(f"Sequence length: {sequence_length}")
print(f"Diffusion model: {diffusion_ckpt}")
print(f"Off tasks: {off_tasks}")
print(f"Device: {device}")
print(f"{'='*50}\n")

# ──────────────────── Load CATLAS reward oracle ────────────────────
print("Loading CATLAS reward oracle...")
# DESIGN oracle (homology design half). The EVAL oracle scores the results in
# evaluate_sequences.py -- keep them separate or MinGap is not held out.
design_oracle_ckpt = str(snakemake.params.design_oracle)
reward_model = load_design_oracle(design_oracle_ckpt)
reward_model.model.to(device)
reward_model.eval()
print(f"CATLAS oracle loaded on {device}")

# ──────────────────── Load diffusion model via Hydra ────────────────────
print("Loading diffusion model...")
cfg = config_utils.compose_benchmark_config(job_name="smc_design")

cfg.eval.checkpoint_path = diffusion_ckpt
cfg.guidance.cfg = True
cfg.guidance.condition = int(snakemake.params.condition)
cfg.guidance.gamma = float(snakemake.params.gamma)
cfg.model.length = sequence_length
cfg.sampling.sequence_length = sequence_length
cfg.sampling.steps = sampling_steps  # explicit: the config default is a training value
cfg.smc.target_class = target_class
cfg.smc.catlas = True
cfg.smc.catlas_on_indices = on_catlas_idx
cfg.smc.catlas_off_indices = off_catlas_idx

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
    cond=int(snakemake.params.condition),
    gamma=float(snakemake.params.gamma),
)

# ──────────────────── Detokenize & evaluate ────────────────────
detokenized_seqs = dataloader_encode_CFG.batch_dna_detokenize(
    seqs_tensor.cpu().numpy()
)

# Get CATLAS predictions for the 8 immune cell types
preds = reward_model.predict_on_seqs(detokenized_seqs)  # [n_seqs, 222, 1]
preds_np = preds.squeeze() if hasattr(preds, 'squeeze') else np.array(preds).squeeze()

# Extract only the 8 relevant immune columns
immune_preds = preds_np[:, CATLAS_INDICES] if preds_np.ndim > 1 else preds_np[CATLAS_INDICES]

on_col_idx = [CATLAS_CELL_NAMES.index(cell_type)]
off_col_idx = [CATLAS_CELL_NAMES.index(ct) for ct in off_tasks]
on_vals = np.mean(immune_preds[:, on_col_idx], axis=1)
off_vals = np.max(immune_preds[:, off_col_idx], axis=1)
mingap = on_vals - off_vals

_reward_type = str(cfg.smc.get('reward_type', 'mingap'))
mingap_logsumexp = on_vals - torch.logsumexp(
    torch.from_numpy(np.ascontiguousarray(immune_preds[:, off_col_idx])).float(), dim=1
).numpy()

# ──────────────────── Save results ────────────────────
output_path = str(snakemake.output.specific_sequences)
os.makedirs(os.path.dirname(output_path), exist_ok=True)

result_dict = {
    'sequence': detokenized_seqs,
    'mingap': mingap.tolist(),
    'mingap_logsumexp': mingap_logsumexp.tolist(),
    'reward_type': _reward_type,
    'seed': seed,
    'condition': int(snakemake.params.condition),
    'gamma': float(snakemake.params.gamma),
    'sampling_steps': int(cfg.sampling.steps),
    'alpha': alpha,
    'target': cell_type,
}
# Add columns for each immune cell type
for i, name in enumerate(CATLAS_CELL_NAMES):
    result_dict[name] = immune_preds[:, i].tolist()

df = pd.DataFrame(result_dict)
df.to_csv(output_path, index=False)
print(f"Saved {len(df)} sequences to {output_path}")
