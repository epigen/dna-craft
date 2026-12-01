import os
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import scipy.stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import grelu.lightning
import grelu.data.dataset

# --- Configuration ---
ORACLES_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ORACLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from oracles.registry import checkpoint  # noqa: E402

SPLIT_DIR = ORACLES_DIR / 'datasets' / 'gosai'
tasks = ['hepg2', 'k562', 'sknsh']
batch_size = 512 # Adjust based on GPU memory

def get_best_checkpoint(model_name):
    """The pinned Enformer Gosai checkpoint for one split (see oracles/registry.py)."""
    best_ckpt = str(checkpoint('enformer', 'gosai', model_name))
    print(f"Checkpoint for {model_name}: {best_ckpt}")
    return best_ckpt

def compute_regression_metrics(y_true, y_pred):
    """Calculates a comprehensive suite of regression metrics."""
    metrics = {}
    metrics['MSE'] = mean_squared_error(y_true, y_pred)
    metrics['MAE'] = mean_absolute_error(y_true, y_pred)
    metrics['R2'] = r2_score(y_true, y_pred)
    metrics['Pearson_r'], _ = scipy.stats.pearsonr(y_true, y_pred)
    metrics['Spearman_rho'], _ = scipy.stats.spearmanr(y_true, y_pred)
    return metrics

def evaluate_model(val_csv, model_name, split_frac=None):
    print(f"\n{'='*50}")
    print(f"--- Evaluating {model_name.upper()} Model ---")
    
    # 1. Load the exact validation dataset
    if split_frac is not None:
        # Full model: reproduce the exact 10% holdout split
        df_all = pd.read_csv(val_csv)[['seq'] + tasks]
        df_train = df_all.sample(frac=split_frac, random_state=42)
        df_val = df_all.drop(df_train.index)
    else:
        # Design/Eval models: load specific validation CSV
        df_val = pd.read_csv(val_csv)[['seq'] + tasks]

    print(f"Validation sequences: {len(df_val)}")
    
    # Create gReLU dataset
    val_dataset = grelu.data.dataset.DFSeqDataset(df_val)
    
    # Extract ground truth as a numpy array [N_samples, N_tasks]
    y_true = df_val[tasks].values 

    # 2. Load the trained model from the checkpoint
    ckpt_path = get_best_checkpoint(model_name)
    model = grelu.lightning.LightningModel.load_from_checkpoint(ckpt_path, map_location="cpu")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    # 3. Run Inference
    print("Running inference on validation set...")
    # predict_on_dataset returns a dataframe if return_df=True, otherwise numpy array
    y_pred_df = model.predict_on_dataset(
        val_dataset,
        devices=0,
        num_workers=8, # Increase for faster dataloading
        batch_size=batch_size,
        return_df=True 
    )
    y_pred = y_pred_df.values # Convert predictions to numpy array

    # 4. Calculate metrics per task
    results = []
    for i, task in enumerate(tasks):
        task_y_true = y_true[:, i]
        task_y_pred = y_pred[:, i]
        
        # Calculate all metrics for this specific cell line
        metrics = compute_regression_metrics(task_y_true, task_y_pred)
        metrics['Task'] = task
        metrics['Model'] = model_name
        results.append(metrics)
        
        print(f"\nMetrics for {task} ({model_name} model):")
        for k, v in metrics.items():
            if k not in ['Task', 'Model']:
                print(f"  {k}: {v:.4f}")

    return pd.DataFrame(results)

if __name__ == "__main__":
    all_results = []

    # 1. Evaluate DESIGN model (on EVAL data)
    res_design = evaluate_model(
        val_csv=str(SPLIT_DIR / "gosai_eval.csv"),
        model_name="design"
    )
    all_results.append(res_design)

    # 2. Evaluate EVAL model (on DESIGN data)
    res_eval = evaluate_model(
        val_csv=str(SPLIT_DIR / "gosai_design.csv"),
        model_name="eval"
    )
    all_results.append(res_eval)

    # 3. Evaluate FULL model (on 10% holdout data)
    res_full = evaluate_model(
        val_csv=str(SPLIT_DIR / "gosai_all.csv"),
        model_name="full",
        split_frac=0.9
    )
    all_results.append(res_full)

    # Combine all results into one master dataframe and save it
    final_report = pd.concat(all_results, ignore_index=True)
    
    # Reorder columns to make it look nice
    cols = ['Model', 'Task', 'Pearson_r', 'Spearman_rho', 'R2', 'MSE', 'MAE']
    final_report = final_report[cols]
    
    output_report_path = str(ORACLES_DIR / "evaluation" / "evaluation_report.csv")
    final_report.to_csv(output_report_path, index=False)
    
    print(f"\n{'='*50}")
    print(f"Evaluation complete! Master report saved to:\n{output_report_path}")
    print("\nSummary:")
    print(final_report.to_string(index=False))