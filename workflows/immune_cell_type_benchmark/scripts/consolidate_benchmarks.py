#!/usr/bin/env python3
"""
Consolidate benchmark results across methods, cell types, and runs.
(Updated for CATLAS Immune Cell Benchmark)

Reads all benchmark_summary_metrics.csv files, aggregates mean ± std
over runs, and produces:
  1. A final CSV table
  2. A LaTeX table matching standard formats
"""

import os
import sys
import re
import pandas as pd
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmark_integrity import (SCHEMA_VERSION, evaluation_signature, file_digest, validate_metrics)

# ──────────────────── Read inputs ────────────────────
input_files = list(snakemake.input.summary_files)
output_csv = str(snakemake.output.final_csv)
output_tex = str(snakemake.output.final_tex)

# Config params
metric_display = dict(snakemake.params.metric_display_names)
method_display = dict(snakemake.params.method_display_names)
metrics_for_table = list(snakemake.params.metrics_for_table)
lower_is_better = set(snakemake.params.get('lower_is_better', []))

METHOD_ORDER = ['SMC', 'TDS', 'Ledidi', 'DNA_CRAFT']

display_to_key = {metric_display.get(m, m): m for m in metrics_for_table}

print(f"Consolidating {len(input_files)} summary files...")

expected_runs = set(range(int(snakemake.config['design']['runs'])))
expected_cells = set(snakemake.config['tasks'][str(snakemake.wildcards.task)]['cell_types'])
expected_sequences = int(snakemake.config['design']['sequences_number'])
expected_task = str(snakemake.wildcards.task)
output_root = Path(snakemake.config['output_dir']).resolve()
if not expected_runs or not expected_cells:
    raise ValueError("Consolidation requires at least one run and cell type.")

CELL_ORDER = list(snakemake.config['tasks'][expected_task]['cell_types'])
CELL_NORMALIZE = {cell: cell for cell in CELL_ORDER}
signature = evaluation_signature(snakemake.config, expected_task)
expected_paths = {str(Path(p).resolve()) for p in snakemake.params.expected_summary_files}
if {str(Path(p).resolve()) for p in input_files} != expected_paths:
    raise ValueError('Summary paths do not match the currently configured experiment grid')
all_data = []
for f in input_files:
    df = pd.read_csv(f)
    if len(df) != 1:
        raise ValueError(f"Expected exactly one summary row in {f}, found {len(df)}.")
    required = {'method', 'cell_type', 'target_cell_line', 'num_sequences', *metrics_for_table}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required summary columns in {f}: {sorted(missing)}")
    parts = Path(f).resolve().relative_to(output_root).parts
    if (len(parts) < 7 or not re.fullmatch(r'run_\d+', parts[2])
            or parts[-2:] != ('evaluation', 'benchmark_summary_metrics.csv')):
        raise ValueError(f"Unrecognized benchmark summary path: {f}")
    task, source_method, run_dir, cell, _seq_len = parts[:5]
    method = source_method
    row = df.iloc[0]
    if (row.get('schema_version') != SCHEMA_VERSION
            or row.get('evaluation_signature') != signature
            or row.get('evaluation_status') != 'complete'):
        raise ValueError(f'Stale or incomplete evaluation in {f}; rerun evaluations')
    source = Path(f).parent.parent / 'sequences' / (
        'designed_sequences_processed.csv' if method == 'DNA_CRAFT' else 'designed_sequences.csv')
    if row.get('sequence_file_sha256') != file_digest(source):
        raise ValueError(f'Sequences changed since evaluation: {source}')
    if row.get('run') != int(run_dir[4:]):
        raise ValueError(f'Run metadata disagrees with path: {f}')
    validate_metrics(row, metrics_for_table)
    if (task != expected_task or cell not in expected_cells
            or row['method'] != method or row['cell_type'] != cell
            or row['target_cell_line'] not in CELL_NORMALIZE
            or CELL_NORMALIZE[row['target_cell_line']] != CELL_NORMALIZE[cell]):
        raise ValueError(f"Summary metadata does not match its task/method/cell path: {f}")
    if row['num_sequences'] != expected_sequences:
        raise ValueError(f"Expected {expected_sequences} sequences in {f}, "
                         f"found {row['num_sequences']}.")
    df['run'] = int(run_dir[4:])

    df['configuration'] = '/'.join(parts[4:-2])
    df['target_cell'] = CELL_NORMALIZE[cell]
    df['source_file'] = str(f)
    all_data.append(df)

if not all_data:
    raise ValueError("No summary files were supplied.")
raw_df = pd.concat(all_data, ignore_index=True)

expected_methods = set(snakemake.params.expected_methods)
actual_methods = set(raw_df['method'])
if actual_methods != expected_methods:
    raise ValueError(f"Wrong method coverage: missing {sorted(expected_methods - actual_methods)}, "
                     f"unexpected {sorted(actual_methods - expected_methods)}.")

configuration_columns = [
    'generation_condition', 'generation_gamma', 'generation_sampling_steps',
    'generation_alpha', 'generation_guidance_scale', 'configuration', 'branch_k', 'num_particles', 'sampling_steps', 'selection_rule',
    'twist_scale', 'guidance_scale', 'beta', 'reward_type', 'off_aggfunc',
    'lookahead_pool_size',
    'gamma', 'cfg_gamma', 'condition', 'alpha', 'steps', 'num_iter', 'num_children',
    'ucb_c', 'reward_config', 'child_sampling_method',
]
for method, group in raw_df.groupby('method'):
    for col in configuration_columns:
        if col in group and group[col].nunique(dropna=False) > 1:
            raise ValueError(f"Mixed configurations for {method}: {col} has values "
                             f"{group[col].unique().tolist()}. Use a separate sweep table.")
    for cell in expected_cells:
        rows = group[group.cell_type == cell]
        runs = rows['run'].tolist()
        if set(runs) != expected_runs or len(runs) != len(expected_runs):
            raise ValueError(f"Incomplete or duplicate runs for {method}/{cell}: "
                             f"expected {sorted(expected_runs)}, found {sorted(runs)}.")


available_metrics = metrics_for_table
for metric in available_metrics:
    raw_df[metric] = pd.to_numeric(raw_df[metric], errors='raise')
    if np.isinf(raw_df[metric]).any():
        raise ValueError(f"Infinite values in metric {metric}; inspect its evaluations.")
grouped = raw_df.groupby(['target_cell', 'method'])[available_metrics].agg(['mean', 'std', 'count'])
print(f"Validated {len(raw_df)} summaries across {len(expected_runs)} runs per cell/method.")

# ──────────────────── Format as strings ────────────────────
formatted_data = {}
for metric in available_metrics:
    m_mean = grouped[(metric, 'mean')]
    m_std  = grouped[(metric, 'std')]

    formatted = m_mean.map(lambda x: f"{x:.3f}") + " (" + m_std.map(lambda x: f"{x:.3f}") + ")"
    formatted = formatted.replace(r'nan \(nan\)', '-', regex=True)

    formatted = formatted.replace(r'^(?P<m>[-0-9.]+) \(nan\)$', r'\g<m>', regex=True)

    counts = grouped[(metric, 'count')]
    for idx in formatted.index:
        n = int(counts.loc[idx])
        if n != len(expected_runs):
            formatted.loc[idx] += f" [n={n}/{len(expected_runs)}]"
            print(f"Undefined {metric} in {len(expected_runs) - n} run(s) for {idx}.")

    formatted_data[metric] = formatted

formatted_df = pd.DataFrame(formatted_data)

# ──────────────────── Reshape: (cell, metric) × method ────────────────────
# Stack metrics so index becomes (target_cell, method, metric)
stacked = formatted_df.stack()
stacked.index.names = ['target_cell', 'method', 'metric']

# Unstack method to columns
final_df = stacked.unstack('method')

# Reorder cell types dynamically
final_df = final_df.reindex(CELL_ORDER, level=0)

# Reorder methods (and include any unexpected methods not in METHOD_ORDER)
existing_methods = [m for m in METHOD_ORDER if m in final_df.columns]
existing_methods += [m for m in final_df.columns if m not in existing_methods]
final_df = final_df[existing_methods]

# Rename metric index to display names
final_df.index = final_df.index.set_levels(
    [final_df.index.levels[0],
     [metric_display.get(m, m) for m in final_df.index.levels[1]]],
)

# ──────────────────── Save CSV ────────────────────
os.makedirs(os.path.dirname(output_csv), exist_ok=True)
final_df.to_csv(output_csv)
print(f"Saved CSV: {output_csv}")


# ──────────────────── Generate LaTeX ────────────────────
def find_best_value(series, smaller_is_better=False):
    """Find the best numeric value from 'mean (std)' strings."""
    best_idx = None
    best_val = np.inf if smaller_is_better else -np.inf
    for idx, val in series.items():
        if val == '-' or pd.isna(val):
            continue
        try:
            mean_val = float(str(val).split('(')[0].strip())
        except (ValueError, IndexError):
            continue
        if (mean_val < best_val) if smaller_is_better else (mean_val > best_val):
            best_val = mean_val
            best_idx = idx
    return best_idx

with open(output_tex, 'w') as f:
    method_cols = [method_display.get(m, m) for m in existing_methods]
    n_methods = len(method_cols)

    f.write(r"\begin{table*}[!ht]" + "\n")
    f.write(r"\centering" + "\n")
    f.write(r"\caption{Comparison of methods for cell-type specific enhancer design across immune cells. "
            r"Shown are various MinGap specificities, motif correlation, 3-mer correlation, "
            r"and diversity. Values are reported as mean (std) over independent runs.}" + "\n")
    f.write(r"\label{tab:immune_enhancer_results}" + "\n")
    f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
    f.write(r"\begin{tabular}{ll" + "c" * n_methods + "}\n")
    f.write(r"\toprule" + "\n")

    # Header
    header_methods = " & ".join([rf"\textbf{{{m}}}" for m in method_cols])
    f.write(rf"\textbf{{Cell Line}} & \textbf{{Metric}} & {header_methods} \\" + "\n")
    f.write(r"\midrule" + "\n")

    # Body
    current_cell = None
    for (cell, metric), row in final_df.iterrows():
        if current_cell != cell:
            if current_cell is not None:
                f.write(r"\midrule" + "\n")
            current_cell = cell
            num_metrics = len(final_df.loc[cell])
            # Escape the cell name for LaTeX just in case
            display_cell = cell.replace("_", "\\_")
            cell_label = rf"\multirow{{{num_metrics}}}{{*}}{{\textbf{{{display_cell}}}}}"
        else:
            cell_label = ""

        # Bold the best value, respecting the metric's direction
        raw_key = display_to_key.get(metric, metric)
        smaller_better = raw_key in lower_is_better
        candidates = grouped.xs(cell, level='target_cell')
        complete = candidates[(raw_key, 'count')] == len(expected_runs)
        means = candidates.loc[complete, (raw_key, 'mean')].dropna()
        best_method = (means.idxmin() if smaller_better else means.idxmax()) if len(means) else None
        values = []
        for method_name in existing_methods:
            val = row[method_name] if method_name in row.index else "-"
            if method_name == best_method and val != '-':
                val = rf"\textbf{{{val}}}"

            values.append(val)

        arrow = r"$\downarrow$" if smaller_better else r"$\uparrow$"
        metric_with_arrow = f"{metric} {arrow}"
        values_str = " & ".join(values)
        f.write(f"{cell_label} & {metric_with_arrow} & {values_str} \\\\\n")

    f.write(r"\bottomrule" + "\n")
    f.write(r"\end{tabular}%" + "\n")
    f.write(r"}" + "\n")
    f.write(r"\end{table*}" + "\n")

print(f"Saved LaTeX: {output_tex}")
print("\nConsolidation complete!")

# Preview
print("\nTable Preview:")
print(final_df.to_string())