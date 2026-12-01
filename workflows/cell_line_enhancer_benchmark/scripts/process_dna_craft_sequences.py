import pandas as pd
import sys
import os

input_file = snakemake.input.sequences
output_file = snakemake.output.processed_sequences

print(f"Reading from {input_file}")
df = pd.read_csv(input_file)

df = df.sort_values('mingap', ascending=False)
df_best = df.drop_duplicates(subset=['run_id'], keep='first').reset_index(drop=True)

print(f"Extracted {len(df_best)} best sequences (one per run_id) out of {len(df)} total sequences.")

os.makedirs(os.path.dirname(output_file), exist_ok=True)
df_best.to_csv(output_file, index=False)
print(f"Saved processed sequences to {output_file}")
