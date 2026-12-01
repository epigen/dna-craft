import pandas as pd
import subprocess
import numpy as np
import os


HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

# 1. Load dataset
df = pd.read_csv(os.path.join(HERE, 'gosai_all.csv'))

# 2. Blazing fast FASTA writing (Vectorized, No BioPython)
print("Writing sequences to FASTA...")
with open("sequences.fasta", "w") as f:
    # Formats all 700k rows in memory instantly
    fasta_lines = ">" + df.index.astype(str) + "\n" + df['seq'] + "\n"
    f.writelines(fasta_lines)

# 3. Run MMseqs2 (easy-linclust scales linearly, perfect for 700k short sequences)
print("Running MMseqs2 Linclust...")
# --min-seq-id 0.8 ensures 80% homology threshold
subprocess.run([
    "mmseqs", "easy-linclust", 
    "sequences.fasta", "mmseqs_out", "tmp", 
    "--min-seq-id", "0.8", "-c", "0.8", "--cov-mode", "1"
])

# 4. Parse the extremely simple TSV output 
# mmseqs_out_cluster.tsv has 2 columns: [cluster_representative, cluster_member]
print("Parsing clusters...")
clusters_df = pd.read_csv("mmseqs_out_cluster.tsv", sep='\t', header=None, names=['rep', 'member'])

# Group members by their cluster representative into a list of lists
cluster_lists = clusters_df.groupby('rep')['member'].apply(list).tolist()

# 5. Split clusters evenly
print(f"Total clusters found: {len(cluster_lists)}")
np.random.seed(42)
np.random.shuffle(cluster_lists)

design_indices, eval_indices = [], []
design_size, eval_size = 0, 0

for cluster in cluster_lists:
    if design_size <= eval_size:
        design_indices.extend(cluster)
        design_size += len(cluster)
    else:
        eval_indices.extend(cluster)
        eval_size += len(cluster)

# 6. Save the split datasets
print(f"Design half size: {design_size} | Eval half size: {eval_size}")
df_design = df.loc[design_indices]
df_eval = df.loc[eval_indices]

df_design.to_csv("gosai_design.csv", index=False)
df_eval.to_csv("gosai_eval.csv", index=False)

# Clean up temp files
os.system("rm -rf tmp mmseqs_out* sequences.fasta")
print("Done!")