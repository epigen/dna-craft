#!/usr/bin/env python3
"""
Evaluate designed sequences using all metrics from benchmark_metrics.py.

Loads the designed_sequences.csv for any method, runs the comprehensive
benchmark_sequences() function, and saves the full metrics as a single-row CSV.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the repo root to sys.path for benchmark_metrics
REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import benchmark_metrics


# ──────────────────── Read params ────────────────────
method       = str(snakemake.params.method) 
cell_type    = str(snakemake.params.cell_type)
device       = "cuda"

# Map lowercase cell type to capitalized form for benchmark_metrics
CELL_TYPE_MAP = {"hepg2": "HepG2", "k562": "K562", "sknsh": "SKNSH"}
target_cell_line = CELL_TYPE_MAP.get(cell_type, cell_type)

print(f"\n{'='*50}")
print(f"EVALUATING SEQUENCES")
print(f"{'='*50}")
print(f"Method: {method}")
print(f"Cell type: {cell_type} -> {target_cell_line}")
print(f"{'='*50}\n")

# ──────────────────── Load sequences ────────────────────
input_path = str(snakemake.input.sequences)
df = pd.read_csv(input_path)

# Detect sequence column (different methods use different names)
seq_col = None
for col_name in ['sequence', 'seq']:
    if col_name in df.columns:
        seq_col = col_name
        break

if seq_col is None:
    raise ValueError(f"No sequence column found in {input_path}. Columns: {df.columns.tolist()}")

sequences = df[seq_col].dropna().tolist()
print(f"Loaded {len(sequences)} sequences from {input_path}")

if len(sequences) == 0:
    raise ValueError(f"No valid sequences found in {input_path}")

# ──────────────────── Run full benchmark ────────────────────
# AlphaGenome checkpoint comes from config (one source of truth).
ag_cfg = dict(snakemake.params.alphagenome)
benchmark_metrics.ALPHAGENOME_ORACLE_PATH = ag_cfg['checkpoint']
benchmark_metrics.ALPHAGENOME_WEIGHTS = ag_cfg['trunk_weights']
benchmark_metrics.ALPHAGENOME_BATCH_SIZE = int(ag_cfg.get('batch_size', 256))

print("Running comprehensive benchmark...")
full_metrics = benchmark_metrics.benchmark_sequences(
    sequences=sequences,
    method_name=method,
    target_cell_line=target_cell_line,
    device=device,
    reference_percentile=snakemake.config['evaluation']['reference_percentile'],
    max_diversity_comparisons=snakemake.config['evaluation']['max_diversity_comparisons'],
    k=snakemake.config['evaluation']['k'],
    compute_borzoi=True,       # Borzoi cross-oracle MinGap
    compute_alphagenome=True,  # AlphaGenome cross-oracle MinGap
    compute_arrangement=True,  # spacing / orientation / co-occurrence naturalness (F89H W5b)
    compute_ntv2_fbd=True,     # FBD in NTv2 space, decoupled from the expression oracle
)

PROVENANCE_COLS = [
    'branch_k', 'num_particles', 'sampling_steps', 'selection_rule',
    'twist_scale', 'oracle_calls_total', 'proposal_rows', 'map_rows',
    'endpoint_unique_lineages', 'endpoint_diversity', 'walltime_seconds',
    'guidance_scale', 'beta', 'reward_type', 'off_aggfunc',
    'lookahead_pool_size',
    'gamma', 'cfg_gamma', 'condition', 'alpha', 'steps', 'num_iter', 'num_children',
    'ucb_c', 'reward_config', 'child_sampling_method',
]
for col in PROVENANCE_COLS:
    if col not in df.columns:
        continue
    vals = df[col].dropna().unique()
    if len(vals) == 0:
        continue
    if len(vals) > 1:
        raise ValueError(
            f"{col} is not constant in {input_path} ({len(vals)} distinct values: "
            f"{vals[:5]}). It is a per-run scalar and consolidation treats it as one.")
    full_metrics[col] = vals[0]
    print(f"  provenance {col} = {vals[0]}")

# Add metadata
full_metrics['method'] = method
full_metrics['target_cell_line'] = target_cell_line
full_metrics['cell_type'] = cell_type
full_metrics['num_sequences'] = len(sequences)
full_metrics['input_file'] = input_path

# ──────────────────── Save full metrics ────────────────────
output_path = str(snakemake.output.full_metrics)
os.makedirs(os.path.dirname(output_path), exist_ok=True)

metrics_df = pd.DataFrame([full_metrics])
metrics_df.to_csv(output_path, index=False)
print(f"\nSaved full metrics ({len(full_metrics)} columns) to {output_path}")
print(f"Key metrics:")
print(f"  MinGap (Oracle):  {full_metrics.get('minGap_mean', 'N/A'):.4f}")
print(f"  MinGap (Gosai):   {full_metrics.get('minGap_gosai_mean', 'N/A'):.4f}")
print(f"  MinGap (Borzoi):  {full_metrics.get('minGap_borzoi_mean', 'N/A')}")
print(f"  MinGap (AlphaGenome): {full_metrics.get('minGap_alphagenome_mean', 'N/A')}")
print(f"  Motif Corr:       {full_metrics.get('Motif_spearman_corr', 'N/A'):.4f}")
k = int(snakemake.config['evaluation']['k'])
print(f"  {k}-mer Corr:       {full_metrics[f'{k}mer_pearson_corr']:.4f}")
print(f"  Diversity:        {full_metrics.get('diversity_mean', 'N/A'):.4f}")
print(f"  FBD:              {full_metrics.get('fbd_gosai_embedding', 'N/A'):.4f}")
# No format spec below: these are NaN whenever a method yields too few motif hits to
# estimate arrangement, and ':.4f' would raise on the 'N/A' fallback.
print(f"  Motif co-occur:   {full_metrics.get('motif_cooccur_spearman', 'N/A')}")
print(f"  Spacing JSD:      {full_metrics.get('motif_spacing_jsd', 'N/A')}")
print(f"  Orientation rho:  {full_metrics.get('motif_orientation_spearman', 'N/A')}")
print(f"  Motif hits/seq:   {full_metrics.get('motif_hits_per_seq_filtered', 'N/A')}")
print(f"  FBD (NTv2):       {full_metrics.get('fbd_ntv2_embedding', 'N/A')}")
print(f"  NTv2 mean shift:  {full_metrics.get('ntv2_mean_shift_l2', 'N/A')}")
