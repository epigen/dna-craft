import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import glob
import re
import random
from typing import Optional


import torch
from torch import Tensor, nn
import grelu.design
import grelu.sequence
import grelu.lightning
import pandas as pd
import numpy as np
from grelu.transforms.prediction_transforms import Specificity

def setup_seeds(seed):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

from advanced_specificity import AdvancedSpecificity

# Load the model
best_checkpoint = snakemake.params.model_dir
seed = snakemake.params.seed
setup_seeds(seed)

model = grelu.lightning.LightningModel.load_from_checkpoint(
    best_checkpoint,
    map_location="cpu",
)
model = model.to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# ===== DEBUG PRINT: SNakemake params =====
print(f"\n{'='*40}")
# print run number
print(f"RUNNING LEDIDI DESIGN")
print(f"{'='*40}")
print(f"Model checkpoint: {best_checkpoint}")
print(f"Seed: {seed}")
print(f"Sequence Length: {snakemake.params.sequence_length}")
print(f"Number of Sequences: {snakemake.params.sequences_number}")
print(f"Max Iterations: {snakemake.params.max_iter}")
print(f"On Tasks: {snakemake.params.on_tasks}")
print(f"Off Tasks: {snakemake.params.off_tasks}")
print(f"On AggFunc: {snakemake.params.on_aggfunc}")
print(f"Off AggFunc: {snakemake.params.off_aggfunc}")
print(f"Compare Func: {snakemake.params.compare_func}")
print(f"Off Weight: {getattr(snakemake.params, 'off_weight', 1.0)}")
print(f"Use Bending: {getattr(snakemake.params, 'use_bending', False)}")
print(f"Clip Min: {getattr(snakemake.params, 'clip_min', None)}")
print(f"Clip Max: {getattr(snakemake.params, 'clip_max', None)}")
print(f"{'='*40}\n")
# =========================================

score_function = AdvancedSpecificity(
    on_tasks = snakemake.params.on_tasks,
    off_tasks = snakemake.params.off_tasks,
    on_aggfunc=snakemake.params.on_aggfunc,
    off_aggfunc=snakemake.params.off_aggfunc,
    model = model,
    compare_func=snakemake.params.compare_func,
    
    # NEW ARGUMENTS
    off_weight = float(snakemake.params.off_weight) if getattr(snakemake.params, 'off_weight', None) is not None else 1.0,
    use_bending = bool(snakemake.params.use_bending) if getattr(snakemake.params, 'use_bending', None) is not None else False,
    clip_min = float(snakemake.params.clip_min) if getattr(snakemake.params, 'clip_min', None) is not None else None,
    clip_max = float(snakemake.params.clip_max) if getattr(snakemake.params, 'clip_max', None) is not None else None
)

# Generate multiple diverse starting sequences (one per desired output sequence)
num_starts = snakemake.params.sequences_number
start_seqs = grelu.sequence.utils.generate_random_sequences(
    n=num_starts,
    seq_len=int(snakemake.params.sequence_length),  # Length of the generated sequence
    seed=seed,
    output_format="strings"
) 

# Optimize each starting sequence independently with batch_size=1 for diversity
all_specific_sequences = []
all_predictions = []
all_total_scores = []

for i, start_seq in enumerate(start_seqs):
    # Run Ledidi on this single start, producing 1 optimized sequence
    specific_seqs = grelu.design.ledidi(
        start_seq,
        model,
        prediction_transform=score_function,
        max_iter=snakemake.params.max_iter,  # 20000
        num_workers=1,
        devices=0,
        batch_size=1  # Single sequence per optimization run
    )
    
    # Predict on the optimized sequence
    preds = model.predict_on_seqs(specific_seqs, device=0)
    total_score = score_function.compute(preds).squeeze()
    
    # Collect
    all_specific_sequences.extend(specific_seqs)
    all_predictions.append(preds.squeeze())
    all_total_scores.append(total_score)

# Stack predictions and scores for the full batch
# Convert numpy arrays to DataFrame/Series before concatenating
predictions = np.vstack(all_predictions) if len(all_predictions) > 0 else np.array([])
total_scores = pd.Series(all_total_scores)

# Make a df of sequences, predictions and total scores
ledidi_df = pd.DataFrame(all_specific_sequences, columns=["sequence"])
ledidi_df["total_score"] = total_scores.values

# Add prediction columns - assuming predictions is 2D array with shape (n_sequences, n_tasks)
task_names = model.data_params["tasks"]["name"]
if isinstance(task_names, list):
    for idx, task_name in enumerate(task_names):
        ledidi_df[task_name] = predictions[:, idx]
else:
    # If single task or task_names is not a list
    ledidi_df[task_names] = predictions
# Output specific_sequences dataframe
ledidi_df.to_csv(snakemake.output.specific_sequences)
