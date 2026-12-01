#!/usr/bin/env python3
"""Check one completed evaluation and write its validated summary row."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmark_integrity import SCHEMA_VERSION, evaluation_signature, validate_metrics


def read_one(path):
    df = pd.read_csv(path)
    if len(df) != 1:
        raise ValueError(f'Expected exactly one metric row in {path}, found {len(df)}')
    return df.iloc[0].to_dict()


summary = read_one(snakemake.input.full_metrics)
signature = evaluation_signature(snakemake.config, str(snakemake.wildcards.task))
if (summary.get('schema_version') != SCHEMA_VERSION
        or summary.get('evaluation_signature') != signature
        or summary.get('evaluation_status') != 'complete'):
    raise ValueError('Stale or incomplete evaluation: rerun the evaluation rule')
if summary.get('prediction_scale') != 'probability':
    raise ValueError('AlphaGenome must be reevaluated on the probability scale')
validate_metrics(summary, list(snakemake.params.evaluation_settings['metrics_for_table'])
                 + ['overopt_gap_vs_alphagenome'])
output = Path(snakemake.output.summary_metrics)
output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([summary]).to_csv(output, index=False)
print(f'Saved validated summary, provenance and motif-support counts to {output}')
