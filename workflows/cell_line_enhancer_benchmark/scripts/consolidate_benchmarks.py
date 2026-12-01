#!/usr/bin/env python3
"""
Consolidate benchmark results across methods, cell types, and runs.

Reads all benchmark_summary_metrics.csv files, aggregates mean ± std
over runs, and produces:
  1. A final CSV table
  2. A LaTeX table matching the ICML 2026 format

Handles SKNSH having no Agrawal MinGap (outputs "-").
Bolds the best value per metric per cell line.
"""

import os
import re
import pandas as pd
import numpy as np
from pathlib import Path


# ──────────────────── Read inputs ────────────────────
input_files = list(snakemake.input.summary_files)
output_csv = str(snakemake.output.final_csv)
output_tex = str(snakemake.output.final_tex)

# Config params
metric_display = dict(snakemake.params.metric_display_names)
method_display = dict(snakemake.params.method_display_names)
metrics_for_table = list(snakemake.params.metrics_for_table)

CELL_ORDER = ['HepG2', 'K562', 'SKNSH']

METHOD_ORDER = ['SMC', 'TDS', 'Ledidi', 'DNA_CRAFT']

print(f"Consolidating {len(input_files)} summary files...")


expected_runs = set(range(int(snakemake.config['design']['runs'])))
expected_cells = set(snakemake.config['design']['specificity']['cell_types'])
expected_sequences = int(snakemake.config['design']['sequences_number'])
expected_task = str(snakemake.wildcards.task)
output_root = Path(snakemake.config['output_dir']).resolve()
if not expected_runs or not expected_cells:
    raise ValueError("Consolidation requires at least one run and cell type.")

CELL_NORMALIZE = {"hepg2": "HepG2", "k562": "K562", "sknsh": "SKNSH",
                  "HepG2": "HepG2", "K562": "K562", "SKNSH": "SKNSH"}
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

expected_methods = set(getattr(snakemake.params, 'expected_methods', raw_df['method'].unique()))
actual_methods = set(raw_df['method'])
if actual_methods != expected_methods:
    raise ValueError(f"Wrong method coverage: missing {sorted(expected_methods - actual_methods)}, "
                     f"unexpected {sorted(actual_methods - expected_methods)}.")

configuration_columns = [
    'configuration', 'branch_k', 'num_particles', 'sampling_steps', 'selection_rule',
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
stacked = formatted_df.stack()
stacked.index.names = ['target_cell', 'method', 'metric']


final_df = stacked.unstack('method')


final_df = final_df.reindex(CELL_ORDER, level=0)
existing_methods = [m for m in METHOD_ORDER if m in final_df.columns]
unlisted = [m for m in final_df.columns if m not in METHOD_ORDER]
if unlisted:
    raise ValueError(
        f"These methods have summary metrics but are absent from METHOD_ORDER and "
        f"would be silently dropped from the table: {unlisted}. Add them to "
        f"METHOD_ORDER (and to evaluation.method_display_names).")
final_df = final_df[existing_methods]


final_df.index = final_df.index.set_levels(
    [final_df.index.levels[0],
     [metric_display.get(m, m) for m in final_df.index.levels[1]]],
)

# ──────────────────── Save CSV ────────────────────
os.makedirs(os.path.dirname(output_csv), exist_ok=True)
final_df.to_csv(output_csv)
print(f"Saved CSV: {output_csv}")


# ──────────────────── Generate LaTeX ────────────────────
LOWER_IS_BETTER_KEYS = {
    'fbd_gosai_embedding',
    'fbd_ntv2_embedding',
    'ntv2_mean_shift_l2',
    'motif_spacing_jsd',
}

LOWER_IS_BETTER = {metric_display.get(k, k) for k in LOWER_IS_BETTER_KEYS}


def find_best_value(series, lower_is_better=False):
    """Find the best numeric value from 'mean (std)' strings."""
    best_idx = None
    best_val = np.inf if lower_is_better else -np.inf
    for idx, val in series.items():
        if val == '-' or pd.isna(val) or '[n=' in val:
            continue
        try:
            mean_val = float(val.split('(')[0].strip())
            if (mean_val < best_val) if lower_is_better else (mean_val > best_val):
                best_val = mean_val
                best_idx = idx
        except (ValueError, IndexError):
            continue
    return best_idx


with open(output_tex, 'w') as f:
    method_cols = [method_display.get(m, m) for m in existing_methods]
    n_methods = len(method_cols)

    f.write(r"\begin{table*}[!ht]" + "\n")
    f.write(r"\centering" + "\n")
    f.write(r"\caption{Comparison of methods to design enhancer specific across three human cell lines. "
            r"Shown are various MinGap scores from three different studies, motif correlation, "
            r"3-mer correlation, fraction accessibility and diversity. "
            f"Values are reported as mean (std) over {len(expected_runs)} independent runs. "
            r"For undefined metrics, [n=k/N] states how many runs contribute; "
            r"a single contributing run has no standard deviation.}" + "\n")
    f.write(r"\label{tab:enhancer_results_extended}" + "\n")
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
            display_cell = "SK-N-SH" if cell == "SKNSH" else cell
            cell_label = rf"\multirow{{{num_metrics}}}{{*}}{{\textbf{{{display_cell}}}}}"
        else:
            cell_label = ""

        # Bold the best value, respecting the metric's direction
        lower_better = metric in LOWER_IS_BETTER
        best_method = find_best_value(row, lower_is_better=lower_better)
        values = []
        for method_name in existing_methods:
            val = row[method_name] if method_name in row.index else "-"
            if method_name == best_method and val != '-':
                val = rf"\textbf{{{val}}}"

            # Add upward arrow to metric name
            metric_display_name = metric
            values.append(val)

        # Add the direction arrow matching the metric
        arrow = r"$\downarrow$" if lower_better else r"$\uparrow$"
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
