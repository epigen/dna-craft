#!/usr/bin/env python3
"""
DNA-CRAFT cell-type-specific enhancer design for the Snakemake benchmark workflow.

Uses a conditional diffusion model (CFG) + MCTS to optimize MinGap specificity.
Key hyperparameters (num_children, num_iter) and CFG params (condition, gamma)
are received from Snakemake wildcards, enabling systematic sweeps.

Note: sampling.steps is always set equal to num_iter.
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

import grelu 
import grelu.lightning
import lightning as L

# ── dna-craft repo root first on sys.path ──
REPO_ROOT = str(Path(__file__).resolve().parents[3])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffusion_encode_update_CFG import Diffusion
import dataloader_encode_CFG
import config_utils
from general_mcts_MinGap import Node, MCTS
import grelu.resources

# ──────────────────── Define CATLAS Immune Targets ────────────────────
_CATLAS_REPO_ROOT = str(Path(__file__).resolve().parents[3])  # -> dna-craft
if _CATLAS_REPO_ROOT not in sys.path:
    sys.path.insert(0, _CATLAS_REPO_ROOT)
from benchmark_metrics_catlas import (  # noqa: E402
    CATLAS_CELL_NAMES, CATLAS_INDICES, CATLAS_NAME_TO_INDEX,
)

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from catlas_oracles import load_design_oracle


# ──────────────────── Reproducibility ────────────────────
def setup_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    L.seed_everything(seed)


# ──────────────────── Read params ────────────────────
seed             = int(snakemake.params.seed)
sequences_number = int(snakemake.params.sequences_number)
sequence_length  = int(snakemake.params.sequence_length)
cell_type        = str(snakemake.params.on_tasks[0])   # e.g. "CD8T"
off_tasks        = list(snakemake.params.off_tasks)
target_class     = int(snakemake.params.target_class)
reward_ckpt      = str(snakemake.params.reward_ckpt)

# DNA-CRAFT specific params
diffusion_ckpt   = str(snakemake.params.diffusion_model)
gamma            = float(snakemake.params.gamma)
condition        = int(snakemake.params.condition)
num_runs         = int(snakemake.params.num_runs)
num_children     = int(snakemake.params.num_children)
sampling_steps   = int(snakemake.params.sampling_steps)
num_iter         = int(snakemake.params.num_iter)
ucb_c            = float(snakemake.params.ucb_c)
reward_config    = str(snakemake.params.reward_config)
mcts_max_seqs    = int(snakemake.params.mcts_max_seqs)
child_sampling_method = str(snakemake.params.child_sampling_method)
lookahead_pool_size   = int(snakemake.params.lookahead_pool_size)

setup_seeds(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CFG condition mapping for display
CFG_CONDITION_NAMES = {0: "CTCF", 1: "Enhancers", 2: "Open_chromatin", 3: "Poised", 4: "Promoters"}

# ──────────────────── Define Target Indices ────────────────────
on_idx  = [CATLAS_NAME_TO_INDEX[cell_type]]
off_idx = [CATLAS_NAME_TO_INDEX[ct] for ct in off_tasks]

print(f"\n{'='*60}")
print(f"RUNNING DNA-CRAFT DESIGN")
print(f"{'='*60}")
print(f"Seed: {seed}")
print(f"Cell type: {cell_type}")
print(f"Sequences to generate: {sequences_number}")
print(f"Sequence length: {sequence_length}")
print(f"CFG Gamma: {gamma}")
print(f"CFG Condition: {condition} ({CFG_CONDITION_NAMES.get(condition, 'Unknown')})")
print(f"MCTS num_children: {num_children}")
print(f"MCTS num_iter: {num_iter}")
print(f"MCTS sampling_steps: {sampling_steps}")
print(f"MCTS UCB C (sample_prob): {ucb_c}")
print(f"MCTS reward_config: {reward_config}")
print(f"MCTS num_runs: {num_runs}")
print(f"MCTS max_seqs: {mcts_max_seqs}")
print(f"Lookahead: method={child_sampling_method}, pool_size={lookahead_pool_size}")
print(f"Diffusion model: {diffusion_ckpt}")
print(f"On tasks (CATLAS): {on_idx} [{cell_type}]")
print(f"Off tasks (CATLAS): {off_idx}")
print(f"Device: {device}")
print(f"{'='*60}\n")

# ──────────────────── Load diffusion model via Hydra ────────────────────
print("Loading conditional diffusion model...")

overrides = [
    f"guidance.gamma={gamma}",
    f"guidance.condition={condition}",
    f"mcts.reward_config={reward_config}",
]
cfg = config_utils.compose_benchmark_config(job_name="dna_craft_design", overrides=overrides)

# Set model config
cfg.eval.checkpoint_path = diffusion_ckpt
cfg.guidance.cfg = True
cfg.guidance.type = "combined_class"
cfg.guidance.num_classes = 5
cfg.sampling.sequence_length = sequence_length
cfg.model.length = sequence_length

cfg.mcts.num_iter = num_iter
cfg.mcts.num_children = num_children
cfg.mcts.max_seqs = mcts_max_seqs
cfg.sampling.steps = sampling_steps
cfg.mcts.sample_prob = ucb_c

print(f"Active Config -> Gamma: {cfg.guidance.gamma}, Condition: {cfg.guidance.condition}")
print(f"MCTS: children={cfg.mcts.num_children}, iter={cfg.mcts.num_iter}, steps={cfg.sampling.steps}, c={cfg.mcts.sample_prob}")

diffusion_model = Diffusion(cfg, eval=False).to(device)
checkpoint = torch.load(cfg.eval.checkpoint_path, map_location=device)
diffusion_model.load_state_dict(checkpoint['state_dict'], strict=True)
diffusion_model.eval()
print("Diffusion model loaded.")

# ──────────────────── Load CATLAS reward oracle ────────────────────
print("Loading CATLAS reward oracle...")
# DESIGN oracle (homology design half). The EVAL oracle scores the results in
# evaluate_sequences.py -- keep them separate or MinGap is not held out.
design_oracle_ckpt = str(snakemake.params.design_oracle)
reward_model = load_design_oracle(design_oracle_ckpt)
reward_model.model = reward_model.model.to("cuda" if torch.cuda.is_available() else "cpu")
reward_model.eval()
print(f"Reward oracle loaded.")

# ──────────────────── Run MCTS searches ────────────────────
all_results = []

for run_idx in range(num_runs):
    run_seed = seed + run_idx
    setup_seeds(run_seed)
    run_id = f"run_{run_idx:04d}_seed_{run_seed}"

    print(f"\n{'='*60}")
    print(f"MCTS Run {run_idx + 1}/{num_runs} | Seed: {run_seed}")
    print(f"{'='*60}")

    # Create root node (fully masked sequence)
    full_seq = diffusion_model.mask_index * torch.ones(
        sequence_length, dtype=torch.int64
    ).to(device)

    tokens_dict = {
        "input_ids": full_seq,
        "attention_mask": torch.ones_like(full_seq),
    }
    rootNode = Node(config=cfg, tokens=tokens_dict, timestep=0)

    # Initialize MCTS
    mcts = MCTS(
        config=cfg,
        reward_model=reward_model,
        on_task_indices=on_idx,
        off_task_indices=off_idx,
        max_sequence_length=sequence_length,
        mdlm=diffusion_model,
        target_class=condition,
        guidance_scale=gamma,
        child_sampling_method=child_sampling_method,
        lookahead_pool_size=lookahead_pool_size,
    )

    # Run MCTS
    print(f"Running MCTS for {cfg.mcts.num_iter} iterations...")
    all_sequences = mcts.forward(rootNode)

    print(f"MCTS completed! Total Evaluated Sequences: {len(all_sequences)}")
    print(f"Oracle calls: {mcts.oracle_call_counter}")

    # Sort all generated sequences by specificity and keep top N
    all_seqs_sorted = sorted(all_sequences.items(), key=lambda item: item[1]["specificity"], reverse=True)
    top_n_seqs = all_seqs_sorted[:min(len(all_sequences),sequences_number)]

    for seq, details in top_n_seqs:
        result = {
            "run_id": run_id,
            "seed": run_seed,
            "sequence": seq,
            "mingap": details["specificity"],
            "specificity": details["specificity"],
            "normalized_specificity": details["normalized_specificity"],
        }
        
        # Add 8 immune specific predictions
        for name in CATLAS_CELL_NAMES:
            idx = CATLAS_NAME_TO_INDEX[name]
            result[name] = details["scores"][idx]

        all_results.append(result)

    del mcts
    torch.cuda.empty_cache()


# ──────────────────── Save ────────────────────
print(f"\nAggregating results from {num_runs} MCTS runs...")
results_df = pd.DataFrame(all_results)

# Add metadata columns
results_df['target'] = cell_type
results_df['gamma'] = gamma
results_df['condition'] = condition
results_df['num_children'] = num_children
results_df['sampling_steps'] = sampling_steps
results_df['num_iter'] = num_iter
results_df['ucb_c'] = ucb_c
results_df['reward_config'] = reward_config
results_df['child_sampling_method'] = child_sampling_method
results_df['lookahead_pool_size'] = lookahead_pool_size


output_path = str(snakemake.output.specific_sequences)
os.makedirs(os.path.dirname(output_path), exist_ok=True)
results_df.to_csv(output_path, index=False)

print(f"\n{'='*60}")
print(f"DNA-CRAFT design complete!")
print(f"Total unique sequences: {len(results_df)}")
print(f"Output saved to: {output_path}")
if len(results_df) > 0:
    print(f"Top Specificity: {results_df['specificity'].max():.4f}")
    print(f"Mean Specificity: {results_df['specificity'].mean():.4f}")
print(f"{'='*60}")