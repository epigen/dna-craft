"""
Homology-aware design/eval split of the CATLAS accessibility dataset.

Mirrors oracles/datasets/gosai/make_splits.py, but:
  - reads the CATLAS AnnData (cell types x peaks, binary sparse X),
  - turns each peak into a 200 bp hg38 sequence (center +/- 100, same as
    benchmark_metrics_catlas.get_catlas_reference_seqs),
  - attaches a 204-dim BINARY accessibility label vector per sequence (one
    column per CATLAS cell type, in obs order 0..203 so the column ordering
    matches the Genentech/human-atac-catlas-model output and
    cell-type_to_index.json),
  - clusters sequences with MMseqs2 linclust (80% identity) and greedily
    assigns whole clusters ~50/50 into a design half and an eval half so no
    >80%-homologous pair straddles the split.

Outputs: catlas_design.csv, catlas_eval.csv, catlas_all.csv
Each row: seq, <204 cell-type binary columns>.

Note: requires `mmseqs` on PATH and `grelu` importable (run in the same env
used for the gosai split).
"""
import os
import subprocess
import numpy as np
import pandas as pd
import anndata
from grelu.sequence.format import intervals_to_strings

# ---------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.abspath(__file__))            # oracles/datasets/catlas
REPO_ROOT = os.path.abspath(os.path.join(OUT_DIR, "..", "..", ".."))
H5AD_PATH = os.path.join(
    REPO_ROOT, "workflows/immune_cell_type_benchmark/resources/catlas_data.h5ad")
GENOME = "hg38"
SEQ_LEN = 200          # design length / oracle input; peaks are natively 400 bp
HALF_WIN = SEQ_LEN // 2
SEED = 42
SEQ_BATCH = 100_000    # batch size for genome sequence extraction
# ---------------------------------------------------------------------------


def main():
    # 1. Load CATLAS AnnData (obs = cell types, var = peaks, X = binary CSC)
    print(f"Loading AnnData from {H5AD_PATH} ...")
    ad = anndata.read_h5ad(H5AD_PATH)
    n_cells, n_peaks = ad.shape
    cell_names = ad.obs["cell type"].astype(str).tolist()   # obs order 0..203
    print(f"  {n_cells} cell types x {n_peaks} peaks")

    # 2. Build 200 bp windows centered on each peak (center +/- 100), same recipe
    #    as get_catlas_reference_seqs.
    centers = (ad.var["start"].values + ad.var["end"].values) // 2
    coords_df = pd.DataFrame(
        {
            "chrom": ad.var["chrom"].astype(str).values,
            "start": centers - HALF_WIN,
            "end": centers + HALF_WIN,
        }
    )

    # 3. Extract sequences from hg38 in batches (bounds memory over ~1.1M peaks)
    print(f"Extracting {n_peaks} sequences ({SEQ_LEN} bp) from {GENOME} ...")
    seqs = []
    for start in range(0, n_peaks, SEQ_BATCH):
        chunk = coords_df.iloc[start:start + SEQ_BATCH].reset_index(drop=True)
        seqs.extend(intervals_to_strings(chunk, genome=GENOME))
        print(f"  extracted {min(start + SEQ_BATCH, n_peaks)}/{n_peaks}")
    seqs = np.array(seqs, dtype=object)

    # 4. Binary label matrix: peaks x 204 cell types (X is cell types x peaks)
    print("Building binary label matrix (peaks x cell types) ...")
    Y = ad.X.T.toarray().astype(np.int8)          # (n_peaks, n_cells)
    Y = (Y > 0).astype(np.int8)                   # enforce {0,1}

    # 5. Assemble dataframe; drop peaks whose extracted sequence is invalid
    df = pd.DataFrame(Y, columns=cell_names)
    df.insert(0, "seq", seqs)

    valid = df["seq"].apply(
        lambda s: isinstance(s, str)
        and len(s) == SEQ_LEN
        and set(s.upper()) <= set("ACGT")
    )
    n_dropped = int((~valid).sum())
    if n_dropped:
        print(f"Dropping {n_dropped} peaks with invalid/edge/N sequences "
              f"({n_dropped / n_peaks:.2%})")
    df = df.loc[valid].reset_index(drop=True)
    print(f"Kept {len(df)} sequences with {len(cell_names)} binary label columns")

    # 6. MMseqs2 linclust (80% identity) — same params as the gosai split
    fasta_path = os.path.join(OUT_DIR, "catlas_sequences.fasta")
    print("Writing sequences to FASTA...")
    with open(fasta_path, "w") as f:
        f.writelines(">" + df.index.astype(str) + "\n" + df["seq"] + "\n")

    print("Running MMseqs2 Linclust...")
    subprocess.run(
        [
            "mmseqs", "easy-linclust",
            fasta_path,
            os.path.join(OUT_DIR, "mmseqs_out"),
            os.path.join(OUT_DIR, "tmp"),
            "--min-seq-id", "0.8", "-c", "0.8", "--cov-mode", "1",
        ],
        check=True,
    )

    # 7. Parse clusters and split whole clusters ~50/50 (homology-safe)
    print("Parsing clusters...")
    clusters_df = pd.read_csv(
        os.path.join(OUT_DIR, "mmseqs_out_cluster.tsv"),
        sep="\t", header=None, names=["rep", "member"],
    )
    cluster_lists = clusters_df.groupby("rep")["member"].apply(list).tolist()
    print(f"Total clusters found: {len(cluster_lists)}")

    np.random.seed(SEED)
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

    print(f"Design half size: {design_size} | Eval half size: {eval_size}")

    # 8. Save splits (+ the full set for the optional 'full' oracle)
    df_design = df.loc[design_indices]
    df_eval = df.loc[eval_indices]

    print("Writing CSVs (each ~0.6 GB for 204 label columns) ...")
    df_design.to_csv(os.path.join(OUT_DIR, "catlas_design.csv"), index=False)
    df_eval.to_csv(os.path.join(OUT_DIR, "catlas_eval.csv"), index=False)
    df.to_csv(os.path.join(OUT_DIR, "catlas_all.csv"), index=False)

    # 9. Clean up temp files
    for tmp in ["tmp", "mmseqs_out*", "catlas_sequences.fasta"]:
        os.system(f"rm -rf {os.path.join(OUT_DIR, tmp)}")
    print("Done!")


if __name__ == "__main__":
    main()
