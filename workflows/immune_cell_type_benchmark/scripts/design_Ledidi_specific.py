#!/usr/bin/env python3
"""
Ledidi cell-type-specific enhancer design — CATLAS immune cell version.

Loads the CATLAS grelu oracle and runs grelu.design.ledidi() to generate
sequences optimized for a target immune cell type via MinGap specificity.
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import random
from pathlib import Path

import torch
import grelu.design
import grelu.sequence
import grelu.resources
import pandas as pd
import numpy as np

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from advanced_specificity import AdvancedSpecificity
from catlas_oracles import load_design_oracle

# ---------------------------------------------------------------------------
_CATLAS_REPO_ROOT = str(Path(__file__).resolve().parents[3])  # -> guided-dna-diffusion
if _CATLAS_REPO_ROOT not in sys.path:
    sys.path.insert(0, _CATLAS_REPO_ROOT)
from benchmark_metrics_catlas import (  # noqa: E402
    CATLAS_CELL_NAMES, CATLAS_INDICES, CATLAS_NAME_TO_INDEX,
)
# ---------------------------------------------------------------------------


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


# ──────────────────── Read params ────────────────────
seed            = int(snakemake.params.seed)
max_iter        = int(snakemake.params.max_iter)
sequences_number = int(snakemake.params.sequences_number)
sequence_length = int(snakemake.params.sequence_length)
cell_type       = str(snakemake.params.on_tasks[0])   # e.g. "CD8T"
off_tasks       = list(snakemake.params.off_tasks)

setup_seeds(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Compute CATLAS on/off indices (into the 222-output model)
on_catlas_idx = [CATLAS_NAME_TO_INDEX[cell_type]]
off_catlas_idx = [CATLAS_NAME_TO_INDEX[ct] for ct in off_tasks]

print(f"\n{'='*50}")
print(f"RUNNING LEDIDI DESIGN (CATLAS Immune)")
print(f"{'='*50}")
print(f"Seed: {seed}")
print(f"Cell type: {cell_type}")
print(f"CATLAS on indices: {on_catlas_idx}")
print(f"CATLAS off indices: {off_catlas_idx}")
print(f"Sequences to generate: {sequences_number}")
print(f"Sequence length: {sequence_length}")
print(f"Max iterations: {max_iter}")
print(f"Off tasks: {off_tasks}")
print(f"Device: {device}")
print(f"{'='*50}\n")

# ──────────────────── Load CATLAS reward oracle ────────────────────
print("Loading CATLAS reward oracle...")
design_oracle_ckpt = str(snakemake.params.design_oracle)
model = load_design_oracle(design_oracle_ckpt)
model.model.to(device)
model.eval()
print(f"CATLAS oracle loaded on {device}")

# ──────────────────── Set up specificity transform ────────────────────
score_function = AdvancedSpecificity(
    on_tasks=on_catlas_idx,
    off_tasks=off_catlas_idx,
    on_aggfunc=snakemake.params.on_aggfunc,
    off_aggfunc=snakemake.params.off_aggfunc,
    model=model,
    compare_func=snakemake.params.compare_func,
    off_weight=float(snakemake.params.off_weight) if getattr(snakemake.params, 'off_weight', None) is not None else 1.0,
    use_bending=bool(snakemake.params.use_bending) if getattr(snakemake.params, 'use_bending', None) is not None else False,
    clip_min=float(snakemake.params.clip_min) if getattr(snakemake.params, 'clip_min', None) is not None else None,
    clip_max=float(snakemake.params.clip_max) if getattr(snakemake.params, 'clip_max', None) is not None else None,
)

# ──────────────────── Generate random starting sequences ────────────────────
print(f"Generating {sequences_number} random starting sequences...")
start_seqs = grelu.sequence.utils.generate_random_sequences(
    n=sequences_number,
    seq_len=sequence_length,
    seed=seed,
    output_format="strings"
)

# ──────────────────── Optimize each starting sequence ────────────────────
all_specific_sequences = []
all_predictions = []
all_total_scores = []

for i, start_seq in enumerate(start_seqs):
    if (i + 1) % 10 == 0 or i == 0:
        print(f"  Optimizing sequence {i+1}/{sequences_number}...")

    specific_seqs = grelu.design.ledidi(
        start_seq,
        model,
        prediction_transform=score_function,
        max_iter=max_iter,
        num_workers=1,
        devices=0,
        batch_size=1,
    )

    preds = model.predict_on_seqs(specific_seqs, device=0)
    total_score = score_function.compute(preds).squeeze()

    all_specific_sequences.extend(specific_seqs)
    all_predictions.append(preds.squeeze())
    all_total_scores.append(total_score)

# ──────────────────── Assemble & save results ────────────────────
predictions = np.vstack(all_predictions) if len(all_predictions) > 0 else np.array([])

# Extract the 8 immune columns from the full 222 predictions
immune_preds = predictions[:, CATLAS_INDICES] if predictions.ndim > 1 else predictions[CATLAS_INDICES]

# Compute minGap: on_target - max(off_targets)
on_col_idx = [CATLAS_CELL_NAMES.index(cell_type)]
off_col_idx = [CATLAS_CELL_NAMES.index(ct) for ct in off_tasks]
on_vals = np.mean(immune_preds[:, on_col_idx], axis=1)
off_vals = np.max(immune_preds[:, off_col_idx], axis=1)
mingap = on_vals - off_vals

output_path = str(snakemake.output.specific_sequences)
os.makedirs(os.path.dirname(output_path), exist_ok=True)

result_dict = {
    'sequence': all_specific_sequences,
    'mingap': mingap.tolist(),
    'total_score': all_total_scores,
    'seed': seed,
    'target': cell_type,
}
for i, name in enumerate(CATLAS_CELL_NAMES):
    result_dict[name] = immune_preds[:, i].tolist()

df = pd.DataFrame(result_dict)
df.to_csv(output_path, index=False)
print(f"Saved {len(df)} sequences to {output_path}")
