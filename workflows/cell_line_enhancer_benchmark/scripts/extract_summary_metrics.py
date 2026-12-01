#!/usr/bin/env python3
"""
Extract summary metrics from full benchmark metrics.

Reads benchmark_full_metrics.csv, extracts the 7 paper-relevant metrics,
normalizes column names, and saves benchmark_summary_metrics.csv.
"""

import os
import pandas as pd
import numpy as np


# ──────────────────── Read inputs ────────────────────
input_path = str(snakemake.input.full_metrics)
df = pd.read_csv(input_path)

if len(df) == 0:
    raise ValueError(f"Empty metrics file: {input_path}")

row = df.iloc[0]

method = row.get('method', 'Unknown')
cell_type = row.get('cell_type', 'unknown')
target_cell_line = row.get('target_cell_line', 'Unknown')

print(f"Extracting summary metrics for {method} / {cell_type}")

# ──────────────────── Extract metrics ────────────────────
summary = {
    'method': method,
    'cell_type': cell_type,
    'target_cell_line': target_cell_line,
    'num_sequences': row.get('num_sequences', 0),
    'minGap_mean': row.get('minGap_mean', np.nan),
    'minGap_gosai_mean': row.get('minGap_gosai_mean', np.nan),
    'minGap_borzoi_mean': row.get('minGap_borzoi_mean', np.nan),
    # AlphaGenome cross-oracle, scored in evaluate_sequences.py.
    'minGap_alphagenome_mean': row.get('minGap_alphagenome_mean', np.nan),
    'minGap_alphagenome_median': row.get('minGap_alphagenome_median', np.nan),
    'minGap_alphagenome_std': row.get('minGap_alphagenome_std', np.nan),
    'Motif_spearman_corr': row.get('Motif_spearman_corr', np.nan),
    f"{snakemake.config['evaluation']['k']}mer_pearson_corr": row.get(
        f"{snakemake.config['evaluation']['k']}mer_pearson_corr", np.nan),
    'diversity_mean': row.get('diversity_mean', np.nan),
    'mean_difference_mean': row.get('mean_difference_mean', np.nan),
    'minGap_logsumexp_mean': row.get('minGap_logsumexp_mean', np.nan),
    'shannon_entropy': row.get('shannon_entropy', np.nan),
    'fbd_gosai_embedding': row.get('fbd_gosai_embedding', np.nan),
    'motif_cooccur_spearman': row.get('motif_cooccur_spearman', np.nan),
    'motif_spacing_jsd': row.get('motif_spacing_jsd', np.nan),
    'motif_orientation_spearman': row.get('motif_orientation_spearman', np.nan),
    'motif_hits_per_seq_filtered': row.get('motif_hits_per_seq_filtered', np.nan),
    'gc_mean': row.get('gc_mean', np.nan),
    'fbd_ntv2_embedding': row.get('fbd_ntv2_embedding', np.nan),
    'ntv2_mean_shift_l2': row.get('ntv2_mean_shift_l2', np.nan),
}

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
    if col in df.columns and not pd.isna(row.get(col, np.nan)):
        summary[col] = row[col]

# ──────────────────── Save ────────────────────
output_path = str(snakemake.output.summary_metrics)
os.makedirs(os.path.dirname(output_path), exist_ok=True)

pd.DataFrame([summary]).to_csv(output_path, index=False)
print(f"Saved summary metrics to {output_path}")
