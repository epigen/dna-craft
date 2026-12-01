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

# Add the guided-dna-diffusion repo to sys.path for benchmark_metrics
REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import benchmark_metrics_catlas
from benchmark_integrity import (SCHEMA_VERSION, evaluation_signature, file_digest,
                                 validate_metrics, validate_sequences)


# ──────────────────── Read params ────────────────────
method       = str(snakemake.params.method) 
cell_type    = str(snakemake.params.cell_type)
device       = "cuda"

# Map lowercase cell type to capitalized form for benchmark_metrics
# CATLAS Target Map
CELL_TYPE_MAP = {
    'cd4t': 'CD4T', 'cd8t': 'CD8T', 'nkt': 'NKT', 'naivet': 'NaiveT', 
    'memoryb': 'MemoryB', 'plasmab': 'PlasmaB', 'macrophage': 'Macrophage', 'mast': 'Mast'
}
target_cell_line = CELL_TYPE_MAP.get(cell_type, cell_type)

print(f"\n{'='*50}")
print(f"EVALUATING SEQUENCES")
print(f"{'='*50}")
print(f"Method: {method}")
print(f"Cell type: {cell_type} -> {target_cell_line}")
print(f"{'='*50}\n")

# ──────────────────── Load sequences ────────────────────
input_path = str(snakemake.input.sequences)
input_digest = file_digest(input_path)
run_signature = evaluation_signature(snakemake.config, str(snakemake.wildcards.task))
df = pd.read_csv(input_path)

# Detect sequence column (different methods use different names)
seq_col = None
for col_name in ['sequence', 'seq']:
    if col_name in df.columns:
        seq_col = col_name
        break

if seq_col is None:
    raise ValueError(f"No sequence column found in {input_path}. Columns: {df.columns.tolist()}")

sequences = df[seq_col].tolist()
validate_sequences(sequences, int(snakemake.config['design']['sequences_number']),
                   int(snakemake.wildcards.seq_len))
print(f"Loaded {len(sequences)} sequences from {input_path}")

if len(sequences) == 0:
    raise ValueError(f"No valid sequences found in {input_path}")

# ──────────────────── Run full benchmark ────────────────────
eval_cfg = dict(snakemake.params.evaluation_settings)
benchmark_metrics_catlas.BORZOI_ORACLE_PATH = eval_cfg['borzoi_checkpoint']
benchmark_metrics_catlas.ALPHAGENOME_ORACLE_PATH = eval_cfg['alphagenome']['checkpoint']
benchmark_metrics_catlas.ALPHAGENOME_WEIGHTS = eval_cfg['alphagenome']['trunk_weights']
benchmark_metrics_catlas.ALPHAGENOME_BATCH_SIZE = int(eval_cfg['alphagenome'].get('batch_size', 256))

task_cfg = snakemake.config.get('tasks', {}).get(str(snakemake.wildcards.task), {})
eval_oracle_ckpt = task_cfg.get('eval_oracle')
if eval_oracle_ckpt:
    module_default = benchmark_metrics_catlas.EVAL_ORACLE_PATH
    if os.path.abspath(eval_oracle_ckpt) != os.path.abspath(module_default):
        print(f"NOTE: config eval_oracle differs from the module default.\n"
              f"  config: {eval_oracle_ckpt}\n  module: {module_default}\n"
              f"  Using the config value.")
    benchmark_metrics_catlas.EVAL_ORACLE_PATH = eval_oracle_ckpt
design_oracle_ckpt = task_cfg.get('design_oracle')
if design_oracle_ckpt:
    benchmark_metrics_catlas.DESIGN_ORACLE_PATH = design_oracle_ckpt

print("Running comprehensive benchmark...")
full_metrics = benchmark_metrics_catlas.benchmark_sequences(
    sequences=sequences,
    method_name=method,
    target_cell_line=target_cell_line,
    device=device,
    k=int(eval_cfg.get('k', 3)),
    max_diversity_comparisons=eval_cfg.get('max_diversity_comparisons', 10000),
    strict=True,
)

validate_metrics(full_metrics, list(eval_cfg['metrics_for_table']) + ['overopt_gap_vs_alphagenome'])

# Add metadata
full_metrics['schema_version'] = SCHEMA_VERSION
full_metrics['prediction_scale'] = 'probability'
if (file_digest(input_path) != input_digest or
        evaluation_signature(snakemake.config, str(snakemake.wildcards.task)) != run_signature):
    raise RuntimeError('Evaluation inputs changed while scoring; rerun this job')
full_metrics['evaluation_signature'] = run_signature
full_metrics['sequence_file_sha256'] = input_digest
full_metrics['run'] = int(snakemake.wildcards.run)
full_metrics['evaluation_status'] = 'complete'
# Preserve generator settings when the generator records them.
for key in ('condition', 'gamma', 'sampling_steps', 'alpha', 'guidance_scale'):
    if key in df and df[key].nunique(dropna=False) == 1:
        full_metrics['generation_' + key] = df[key].iloc[0]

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
def _fmt(key):
    val = full_metrics.get(key)
    return f"{val:.4f}" if isinstance(val, (int, float)) and not pd.isna(val) else "N/A"

print(f"  MinGap (Eval):    {_fmt('minGap_eval_mean')}")
print(f"  MinGap (Design):  {_fmt('minGap_design_mean')}   <- if >> Eval, the method reward-hacked")
print(f"  MinGap (Atlas):   {_fmt('minGap_hf_mean')}")
print(f"  MinGap (Borzoi):  {_fmt('minGap_borzoi_mean')}")
print(f"  MinGap (AlphaGenome): {_fmt('minGap_alphagenome_mean')}")
print(f"  Motif Corr:      {_fmt('Motif_spearman_corr')}")
print(f"  3-mer Corr:      {_fmt('3mer_pearson_corr')}")
print(f"  Diversity:       {_fmt('diversity_mean')}")
print(f"  FBD:             {_fmt('fbd_gosai_embedding')}")
