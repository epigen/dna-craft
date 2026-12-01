"""
Comprehensive benchmarking module for evaluating generated DNA sequences.
Metrics include:
- Predicted expression for 3 cell lines (HepG2, K562, SKNSH; Gosai MPRA)
- Cell-type specificity (minGap, LogSumExp, top-k percentile, mean difference)
- 3-mer Pearson correlation
- Human motif analysis (Spearman correlation) and motif arrangement
- Approximated log-likelihood
- Diversity (Hamming + Levenshtein pairwise distances, Shannon entropy)
- GC content analysis
- FBD in oracle and NTv2 embedding space

Oracle-independent metric functions live in benchmark_common.py.
"""

import os
import pickle
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import logsumexp as scipy_logsumexp
from grelu.lightning import LightningModel
from grelu.interpret.motifs import scan_sequences
from grelu.io.motifs import get_jaspar

import dataloader_encode_CFG

from benchmark_common import (  
    NT_MODELS, NTV2_DEFAULT_MODEL, NTV2_METRIC_KEYS,
    count_kmers, calculate_kmer_correlation, calculate_motif_correlation,
    hamming_distance, calculate_diversity, calculate_levenshtein_diversity,
    calculate_shannon_diversity, calculate_gc_content, calculate_log_likelihood,
    pool_embedding, embed_sequences, fbd_stats, frechet_distance, summarize_distances,
    get_ntv2_model, embed_sequences_ntv2,
    load_alphagenome_oracle, predict_alphagenome,
    compute_arrangement_metrics, ARRANGEMENT_METRIC_KEYS,
)


# ============================================================================
# Configuration
# ============================================================================
BASE_PATH = os.path.dirname(os.path.abspath(__file__))  # repo root
from oracles.registry import (  # noqa: E402
    checkpoint as oracle_checkpoint, ALPHAGENOME_WEIGHTS as ORACLE_ALPHAGENOME_WEIGHTS)
RESOURCES_DIR = os.path.join(BASE_PATH, 'workflows/cell_line_enhancer_benchmark/resources')
DATA_PATH = os.path.join(BASE_PATH, 'oracles/datasets/gosai/gosai_all.csv')

# ── Oracles ────────────────────────────────────────────────────────────────

EVAL_ORACLE_PATH = str(oracle_checkpoint('enformer', 'gosai', 'eval'))
GOSAI_FULL_ORACLE_PATH = str(oracle_checkpoint('enformer', 'gosai', 'full'))

# Borzoi requires input length divisible by 128; MPRA seqs are 200 bp -> pad to 256.
BORZOI_SEQ_LEN = 256
BORZOI_ORACLE_PATH = str(oracle_checkpoint('borzoi', 'gosai', 'eval'))

# AlphaGenome cross-oracle (eval split, full fine-tune, best val checkpoint).
ALPHAGENOME_ORACLE_PATH = str(oracle_checkpoint('alphagenome', 'gosai', 'eval'))
ALPHAGENOME_WEIGHTS = str(ORACLE_ALPHAGENOME_WEIGHTS)
ALPHAGENOME_BATCH_SIZE = 256

# Output column order of every oracle in this module.
EXPRESSION_CELL_LINES = ['HepG2', 'K562', 'SKNSH']
GOSAI_CELL_LINES = EXPRESSION_CELL_LINES   
BORZOI_CELL_LINES = EXPRESSION_CELL_LINES  


# ============================================================================
# Model Loading Functions
# ============================================================================

def get_oracle_model(mode='eval', device='cuda'):
    """Load the expression prediction oracle model."""
    if mode == 'eval':
        model = LightningModel.load_from_checkpoint(
            EVAL_ORACLE_PATH,
            map_location=device
        )
    else:
        raise ValueError(f"Mode {mode} not supported. Use 'eval'.")

    model.train_params['logger'] = None
    model.eval()
    return model


def get_gosai_model(device='cuda'):
    """
    Load the Gosai oracle trained on the full dataset (HepG2, K562, SKNSH).
    Also used as the embedding model for FBD.
    """
    model = LightningModel.load_from_checkpoint(
        GOSAI_FULL_ORACLE_PATH,
        map_location=device
    )
    model.eval()
    return model


def get_borzoi_model(device='cuda'):
    """Load the finetuned Borzoi cross-oracle (eval split) from BORZOI_ORACLE_PATH."""
    if not os.path.exists(BORZOI_ORACLE_PATH):
        raise FileNotFoundError(f"Borzoi checkpoint not found: {BORZOI_ORACLE_PATH}")
    print(f"Loading Borzoi cross-oracle from {BORZOI_ORACLE_PATH}")
    model = LightningModel.load_from_checkpoint(BORZOI_ORACLE_PATH, map_location=device)
    model.eval()
    return model


def get_alphagenome_model(device='cuda'):
    """Load the AlphaGenome cross-oracle. Returns (trunk, head)."""
    return load_alphagenome_oracle(ALPHAGENOME_ORACLE_PATH, ALPHAGENOME_WEIGHTS, device=device)


def load_dataset():
    """Load the Gosai dataset for reference calculations."""
    df = pd.read_csv(DATA_PATH, index_col=0)
    df = df.rename(columns={"hepg2": "HepG2", "k562": "K562", "sknsh": "SKNSH"})
    return df


# ============================================================================
# Expression Prediction (3 Cell Lines)
# ============================================================================

def predict_expression(
    seqs: List[str],
    model=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict expression levels for 3 cell lines (HepG2, K562, SKNSH).

    Args:
        seqs: List of DNA sequences (detokenized ACGT format)
        model: Pre-loaded oracle model (optional)
        device: Device to run on

    Returns:
        predictions: numpy array of shape [n_seqs, 3]
                    columns are [HepG2, K562, SKNSH]
    """
    if model is None:
        model = get_oracle_model(mode='eval', device=device)

    model.eval()

    # Tokenize sequences
    tokens = dataloader_encode_CFG.batch_dna_tokenize(seqs)
    tokens = torch.tensor(tokens).long().to(device)

    # Convert to one-hot encoding
    onehot_tokens = F.one_hot(tokens, num_classes=4).float()

    # Predict
    with torch.no_grad():
        preds = model(onehot_tokens.float().transpose(1, 2))

    return preds.detach().cpu().numpy().squeeze()


def predict_expression_gosai(
    seqs: List[str],
    model=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict expression levels using Gosai model (HepG2, K562, SKNSH).

    Args:
        seqs: List of DNA sequences (detokenized ACGT format)
        model: Pre-loaded Gosai model (optional)
        device: Device to run on (passed to model.predict_on_seqs)

    Returns:
        predictions: numpy array of shape [n_seqs, 3]
                    columns are [HepG2, K562, SKNSH]
    """
    if model is None:
        model = get_gosai_model(device=device)

    # Predict using model's native interface
    preds = model.predict_on_seqs(seqs, device=device)
    preds = preds.squeeze()  # shape: [n_seqs, 3]

    # Convert to numpy if it's a tensor
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()

    return preds


def predict_expression_borzoi(
    seqs: List[str],
    model=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict expression with the finetuned Borzoi cross-oracle (HepG2, K562, SKNSH).
    Sequences are padded to BORZOI_SEQ_LEN with centered Ns, as in training.

    Args:
        seqs: List of DNA sequences (detokenized ACGT format, typically 200 bp)
        model: Pre-loaded Borzoi model (optional)
        device: Device to run on

    Returns:
        predictions: numpy array of shape [n_seqs, 3], columns [HepG2, K562, SKNSH]
    """
    import grelu.sequence.utils

    if model is None:
        model = get_borzoi_model(device=device)

    # Pad 200 bp -> 256 bp (centered Ns), matching training-time padding.
    padded = grelu.sequence.utils.resize(list(seqs), BORZOI_SEQ_LEN, end="both")

    preds = model.predict_on_seqs(padded, device=device)

    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    preds = np.asarray(preds)

    # ConvHead(final_pool_func='avg') -> (n_seqs, 3, 1); drop trailing length axis.
    if preds.ndim == 3 and preds.shape[-1] == 1:
        preds = preds[..., 0]
    preds = preds.squeeze()
    if preds.ndim == 1:  # single sequence -> keep 2-D (1, 3)
        preds = preds.reshape(1, -1)

    return preds


def predict_expression_alphagenome(
    seqs: List[str],
    model=None,
    head=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict expression with the AlphaGenome cross-oracle.

    Returns: [n_seqs, 3], columns EXPRESSION_CELL_LINES (HepG2, K562, SKNSH).
    """
    if model is None or head is None:
        model, head = get_alphagenome_model(device=device)
    return predict_alphagenome(seqs, model, head, device=device,
                               batch_size=ALPHAGENOME_BATCH_SIZE)


def calculate_specificity(
    predictions: np.ndarray,
    target_cell_line: str = 'HepG2',
    cell_line_order: List[str] = EXPRESSION_CELL_LINES
) -> np.ndarray:
    """
    Calculate cell-type specificity (minGap).
    minGap = target_pred - max(other_preds)

    Args:
        predictions: Array of shape [n_seqs, 3] with predictions for 3 cell lines
        target_cell_line: Target cell line for specificity
        cell_line_order: Order of cell lines in predictions array

    Returns:
        minGap: Array of shape [n_seqs] with specificity scores
    """
    cell_line_idx = cell_line_order.index(target_cell_line)

    # Get target predictions
    target_pred = predictions[:, cell_line_idx]

    # Get max of other cell lines
    other_indices = [i for i in range(len(cell_line_order)) if i != cell_line_idx]
    other_max = np.max(predictions[:, other_indices], axis=1)

    # Calculate minGap
    minGap = target_pred - other_max

    return minGap


# ============================================================================
# Reference sequences and cached reference statistics
# ============================================================================

def get_highexp_kmers(
    target_cell_line: str = 'HepG2',
    percentile: float = 99.9,
    k: int = 3,
    use_specificity: bool = True
) -> Tuple[Dict[str, int], int, List[str]]:
    """
    Get k-mer counts from high-expression sequences.

    Args:
        target_cell_line: Cell line to use for filtering
        percentile: Percentile threshold (e.g., 99.9 for top 0.1%)
        k: K-mer length
        use_specificity: If True, use minGap for filtering; if False, use raw expression

    Returns:
        tuple: (kmer_counts dict, n_sequences, list of sequences)
    """
    df = load_dataset()

    if use_specificity:
        # Calculate minGap for all sequences
        predictions = df[EXPRESSION_CELL_LINES].values
        minGap = calculate_specificity(predictions, target_cell_line)

        # Get threshold and filter
        threshold = np.percentile(minGap, percentile)
        high_indices = minGap >= threshold
    else:
        # Use raw expression values
        threshold = np.percentile(df[target_cell_line.lower()].values, percentile)
        high_indices = df[target_cell_line.lower()].values >= threshold

    # Get sequences
    highexp_seqs = df.loc[high_indices, 'seq'].tolist()

    # Count k-mers
    kmer_counts = count_kmers(highexp_seqs, k=k)

    return kmer_counts, len(highexp_seqs), highexp_seqs


def get_cached_references(
    target_cell_line: str,
    percentile: float,
    k: int,
    use_specificity: bool
):
    resources_dir = RESOURCES_DIR
    os.makedirs(resources_dir, exist_ok=True)

    dataset_name = os.path.splitext(os.path.basename(DATA_PATH))[0]
    spec_str = 'spec' if use_specificity else 'raw'

    kmer_cache_file = os.path.join(resources_dir, f'{dataset_name}_{target_cell_line}_p{percentile}_{k}mers_{spec_str}.pkl')
    motif_cache_file = os.path.join(resources_dir, f'{dataset_name}_{target_cell_line}_p{percentile}_motifs_{spec_str}.pkl')

    if os.path.exists(kmer_cache_file) and os.path.exists(motif_cache_file):
        print(f"Loading reference frequencies from cache for {target_cell_line}...")
        with open(kmer_cache_file, 'rb') as f:
            kmer_data = pickle.load(f)
            reference_kmers = kmer_data['reference_kmers']
            n_ref_seqs = kmer_data['n_ref_seqs']

        with open(motif_cache_file, 'rb') as f:
            reference_counts = pickle.load(f)

        return reference_kmers, n_ref_seqs, reference_counts

    print(f"Computing reference frequencies for {dataset_name} ({target_cell_line})...")
    reference_kmers, n_ref_seqs, reference_seqs = get_highexp_kmers(
        target_cell_line=target_cell_line,
        percentile=percentile,
        k=k,
        use_specificity=use_specificity
    )

    # Compute motif counts
    human_jaspar_motifs = get_jaspar(tax_group="vertebrates", species=9606)
    reference_motifs = scan_sequences(reference_seqs, human_jaspar_motifs)
    reference_counts = reference_motifs['motif'].value_counts()

    with open(kmer_cache_file, 'wb') as f:
        pickle.dump({'reference_kmers': reference_kmers, 'n_ref_seqs': n_ref_seqs}, f)

    with open(motif_cache_file, 'wb') as f:
        pickle.dump(reference_counts, f)

    return reference_kmers, n_ref_seqs, reference_counts


def scan_motifs(seqs: List[str]) -> pd.DataFrame:
    """
    Scan sequences for human JASPAR motifs and return the full per-hit table
    (motif, seq_idx, start, end, strand, scores). Arrangement metrics need it.
    """
    human_jaspar_motifs = get_jaspar(tax_group="vertebrates", species=9606)
    return scan_sequences(seqs, human_jaspar_motifs)


def get_cached_reference_hits(
    target_cell_line: str,
    percentile: float,
    use_specificity: bool
):
    """
    Cache the reference set's full motif-hit table for the arrangement metrics.
    The cache file name includes the scan settings (pthresh, rc).

    Returns (reference_sites: pd.DataFrame, n_ref_seqs: int).
    """
    resources_dir = RESOURCES_DIR
    os.makedirs(resources_dir, exist_ok=True)

    dataset_name = os.path.splitext(os.path.basename(DATA_PATH))[0]
    spec_str = 'spec' if use_specificity else 'raw'
    # scan_sequences() defaults, which scan_motifs() does not override
    hits_cache_file = os.path.join(
        resources_dir,
        f'{dataset_name}_{target_cell_line}_p{percentile}_motifhits_'
        f'pthresh1e-3_rcTrue_{spec_str}.pkl'
    )

    if os.path.exists(hits_cache_file):
        print(f"Loading reference motif hits from cache for {target_cell_line}...")
        with open(hits_cache_file, 'rb') as f:
            payload = pickle.load(f)
        return payload['reference_sites'], payload['n_ref_seqs']

    print(f"Computing reference motif hit table for {target_cell_line} (one-off)...")
    _, n_ref_seqs, reference_seqs = get_highexp_kmers(
        target_cell_line=target_cell_line,
        percentile=percentile,
        k=3,
        use_specificity=use_specificity
    )
    reference_sites = scan_motifs(reference_seqs)

    # Keep only the columns the arrangement metrics use; the full table with
    # matched_seq is large and never needed again.
    keep_cols = [c for c in ['motif', 'seq_idx', 'start', 'end', 'strand',
                             'fimo_score', 'fimo_p-value'] if c in reference_sites.columns]
    reference_sites = reference_sites[keep_cols].copy()

    with open(hits_cache_file, 'wb') as f:
        pickle.dump({'reference_sites': reference_sites, 'n_ref_seqs': n_ref_seqs}, f)

    return reference_sites, n_ref_seqs


# ============================================================================
# LogSumExp and Top-k Percentile Specificity
# ============================================================================

def calculate_specificity_logsumexp(
    predictions: np.ndarray,
    target_cell_line: str = 'HepG2',
    cell_line_order: List[str] = None
) -> np.ndarray:
    """
    Calculate cell-type specificity using LogSumExp for undesired cell types.

    LogSumExp is a smooth approximation of the max function that penalises
    *all* undesired cell types, not just the worst one.

    specificity = mean(desired) - logsumexp(undesired)

    Args:
        predictions: Array [n_seqs, K] with predictions for K cell types
        target_cell_line: Target cell line name
        cell_line_order: List of cell line names matching prediction columns

    Returns:
        specificity: Array [n_seqs]
    """
    if cell_line_order is None:
        cell_line_order = EXPRESSION_CELL_LINES

    tgt = target_cell_line
    tgt_idx = cell_line_order.index(tgt)
    other_indices = [i for i in range(len(cell_line_order)) if i != tgt_idx]

    target_pred = predictions[:, tgt_idx]
    off_scores = predictions[:, other_indices]  # (n_seqs, K-1)

    # LogSumExp across undesired cell types for each sequence
    lse = scipy_logsumexp(off_scores, axis=1)  # (n_seqs,)

    return target_pred - lse


def calculate_specificity_topk(
    predictions: np.ndarray,
    target_cell_line: str = 'HepG2',
    k_pct: float = 0.5,
    cell_line_order: List[str] = None
) -> np.ndarray:
    """
    Calculate cell-type specificity using mean of top-k percentile of
    undesired cell types.

    specificity = mean(desired) - mean(top-k% of undesired)

    Args:
        predictions: Array [n_seqs, K] with predictions for K cell types
        target_cell_line: Target cell line name
        k_pct: Fraction of undesired cell types to include (0.5 = top 50%)
        cell_line_order: List of cell line names

    Returns:
        specificity: Array [n_seqs]
    """
    if cell_line_order is None:
        cell_line_order = EXPRESSION_CELL_LINES

    tgt = target_cell_line

    tgt_idx = cell_line_order.index(tgt)
    other_indices = [i for i in range(len(cell_line_order)) if i != tgt_idx]

    target_pred = predictions[:, tgt_idx]
    off_scores = predictions[:, other_indices]  # (n_seqs, K-1)

    # Sort descending per sequence, take top-k fraction
    k = max(1, int(np.ceil(k_pct * off_scores.shape[1])))
    sorted_off = np.sort(off_scores, axis=1)[:, ::-1]  # descending
    topk_mean = np.mean(sorted_off[:, :k], axis=1)

    return target_pred - topk_mean


def calculate_specificity_mean_difference(
    predictions: np.ndarray,
    target_cell_line: str,
    cell_line_order: List[str] = EXPRESSION_CELL_LINES
) -> np.ndarray:
    """
    Calculate mean difference: target_cell - mean(off_target_cells)
    """
    if target_cell_line not in cell_line_order:
        raise ValueError(f"Target cell line {target_cell_line} not in {cell_line_order}")
    tgt_idx = cell_line_order.index(target_cell_line)
    other_indices = [i for i in range(len(cell_line_order)) if i != tgt_idx]

    target_preds = predictions[:, tgt_idx]
    other_preds = predictions[:, other_indices]
    mean_other = np.mean(other_preds, axis=1)

    return target_preds - mean_other


# ============================================================================
# FBD Metrics
# ============================================================================

def get_cached_reference_embeddings(
    target_cell_line: str,
    percentile: float,
    use_specificity: bool,
    gosai_model,
    device: str
):
    """Cache the reference set's embeddings in the Gosai oracle trunk space."""
    resources_dir = RESOURCES_DIR
    os.makedirs(resources_dir, exist_ok=True)
    dataset_name = os.path.splitext(os.path.basename(DATA_PATH))[0]
    spec_str = 'spec' if use_specificity else 'raw'

    emb_cache_file = os.path.join(resources_dir, f'{dataset_name}_{target_cell_line}_p{percentile}_emb_{spec_str}.npz')

    if os.path.exists(emb_cache_file):
        print(f"Loading reference embeddings from cache for {target_cell_line}...")
        data = np.load(emb_cache_file)
        return data['embeddings']

    print(f"Computing reference embeddings for {dataset_name} ({target_cell_line})...")
    _, _, reference_seqs = get_highexp_kmers(
        target_cell_line=target_cell_line,
        percentile=percentile,
        k=3,
        use_specificity=use_specificity
    )

    ref_emb = embed_sequences(reference_seqs, gosai_model, device)

    np.savez_compressed(emb_cache_file, embeddings=ref_emb.astype(np.float32))
    return ref_emb


# ============================================================================
# Nucleotide-Transformer-v2 embedding space (representation-independent FBD)
# ============================================================================

def get_cached_reference_embeddings_ntv2(
    target_cell_line: str,
    percentile: float,
    use_specificity: bool,
    model_key: str = NTV2_DEFAULT_MODEL,
    device: str = 'cuda'
):
    """Cache the reference set's NTv2 embeddings (one file per model)."""
    resources_dir = RESOURCES_DIR
    os.makedirs(resources_dir, exist_ok=True)
    dataset_name = os.path.splitext(os.path.basename(DATA_PATH))[0]
    spec_str = 'spec' if use_specificity else 'raw'

    emb_cache_file = os.path.join(
        resources_dir,
        f'{dataset_name}_{target_cell_line}_p{percentile}_{model_key}emb_{spec_str}.npz'
    )

    if os.path.exists(emb_cache_file):
        print(f"Loading reference {model_key} embeddings from cache for {target_cell_line}...")
        return np.load(emb_cache_file)['embeddings'].astype(np.float64, copy=False)

    print(f"Computing reference {model_key} embeddings for {target_cell_line} (one-off)...")
    _, _, reference_seqs = get_highexp_kmers(
        target_cell_line=target_cell_line,
        percentile=percentile,
        k=3,
        use_specificity=use_specificity
    )
    ref_emb = embed_sequences_ntv2(reference_seqs, model_key=model_key, device=device)
    np.savez_compressed(emb_cache_file, embeddings=ref_emb.astype(np.float32))
    return ref_emb


# ============================================================================
# Comprehensive Benchmark Function
# ============================================================================

def benchmark_sequences(
    sequences: List[str],
    method_name: str,
    target_cell_line: str = 'HepG2',
    diffusion_model = None,
    use_specificity_for_reference: bool = True,
    reference_percentile: float = 99.9, # IMP: 99.95 is about 350 sequences
    max_diversity_comparisons: Optional[int] = 10000,
    k: int = 3,
    device: str = 'cuda',
    compute_borzoi: bool = False,
    compute_alphagenome: bool = False,
    compute_arrangement: bool = True,
    compute_ntv2_fbd: bool = True,
    ntv2_model: str = NTV2_DEFAULT_MODEL
) -> Dict[str, float]:
    """
    Comprehensive benchmarking of generated sequences.

    Args:
        sequences: List of generated DNA sequences (detokenized)
        method_name: Name of generation method (for identification)
        target_cell_line: Target cell line for specificity ('HepG2', 'K562', or 'SKNSH')
        diffusion_model: Pretrained diffusion model for log-likelihood (optional)
        use_specificity_for_reference: Use minGap for reference sequences
        reference_percentile: Percentile for high-expression sequences (e.g., 99.9 = top 0.1%)
        k: K-mer length
        device: Device to run on

    Returns:
        dict: Dictionary with all benchmark metrics
    """
    print(f"Benchmarking {len(sequences)} sequences for method: {method_name}")
    print(f"Target cell line: {target_cell_line}\n")

    metrics = {'method': method_name, 'n_sequences': len(sequences)}

    # 1. Expression Prediction (3 cell lines)
    print("1. Predicting expression levels...")
    expression_model = get_oracle_model(mode='eval', device=device)
    predictions = predict_expression(sequences, model=expression_model, device=device)

    for i, cell_line in enumerate(EXPRESSION_CELL_LINES):
        metrics[f'pred_expression_{cell_line}'] = float(np.median(predictions[:, i]))
        metrics[f'pred_expression_{cell_line}_mean'] = float(np.mean(predictions[:, i]))
        metrics[f'pred_expression_{cell_line}_std'] = float(np.std(predictions[:, i]))

    # Cell-Type Specificity (minGap) for eval model
    print("2. Calculating cell-type specificity (minGap)...")
    minGap = calculate_specificity(predictions, target_cell_line)
    metrics['minGap_median'] = float(np.median(minGap))
    metrics['minGap_mean'] = float(np.mean(minGap))
    metrics['minGap_std'] = float(np.std(minGap))

    # 2. Expression Prediction - Gosai Model
    print("2. Predicting expression levels (Gosai model)...")
    gosai_model = get_gosai_model(device=device)
    predictions_gosai = predict_expression_gosai(sequences, model=gosai_model, device=device)

    for i, cell_line in enumerate(GOSAI_CELL_LINES):
        metrics[f'pred_expression_{cell_line}_gosai'] = float(np.median(predictions_gosai[:, i]))
        metrics[f'pred_expression_{cell_line}_gosai_mean'] = float(np.mean(predictions_gosai[:, i]))
        metrics[f'pred_expression_{cell_line}_gosai_std'] = float(np.std(predictions_gosai[:, i]))

    # Calculate minGap for Gosai model
    minGap_gosai = calculate_specificity(predictions_gosai, target_cell_line, GOSAI_CELL_LINES)
    metrics['minGap_gosai_median'] = float(np.median(minGap_gosai))
    metrics['minGap_gosai_mean'] = float(np.mean(minGap_gosai))
    metrics['minGap_gosai_std'] = float(np.std(minGap_gosai))

    # 2b. Cross-oracle: Borzoi (different architecture, eval split). NaN if unavailable.
    if compute_borzoi:
        print("2b. Predicting expression levels (Borzoi cross-oracle)...")
        try:
            borzoi_model = get_borzoi_model(device=device)
            predictions_borzoi = predict_expression_borzoi(
                sequences, model=borzoi_model, device=device
            )
            for i, cell_line in enumerate(BORZOI_CELL_LINES):
                metrics[f'pred_expression_{cell_line}_borzoi'] = float(np.median(predictions_borzoi[:, i]))
                metrics[f'pred_expression_{cell_line}_borzoi_mean'] = float(np.mean(predictions_borzoi[:, i]))
                metrics[f'pred_expression_{cell_line}_borzoi_std'] = float(np.std(predictions_borzoi[:, i]))
            minGap_borzoi = calculate_specificity(predictions_borzoi, target_cell_line, BORZOI_CELL_LINES)
            metrics['minGap_borzoi_median'] = float(np.median(minGap_borzoi))
            metrics['minGap_borzoi_mean'] = float(np.mean(minGap_borzoi))
            metrics['minGap_borzoi_std'] = float(np.std(minGap_borzoi))
        except Exception as e:
            print(f"  [WARN] Borzoi cross-oracle scoring skipped: {e}")
            for key in ['minGap_borzoi_median', 'minGap_borzoi_mean', 'minGap_borzoi_std']:
                metrics[key] = np.nan
    else:
        for key in ['minGap_borzoi_median', 'minGap_borzoi_mean', 'minGap_borzoi_std']:
            metrics[key] = np.nan

    # 2c. Cross-oracle: AlphaGenome (third architecture, eval split). NaN if unavailable.
    ag_keys = ([f'pred_expression_{cl}_alphagenome{sfx}'
                for cl in EXPRESSION_CELL_LINES for sfx in ('', '_mean', '_std')]
               + ['minGap_alphagenome_median', 'minGap_alphagenome_mean',
                  'minGap_alphagenome_std'])
    if compute_alphagenome:
        print("2c. Predicting expression levels (AlphaGenome cross-oracle)...")
        try:
            predictions_ag = predict_expression_alphagenome(sequences, device=device)
            for i, cell_line in enumerate(EXPRESSION_CELL_LINES):
                metrics[f'pred_expression_{cell_line}_alphagenome'] = float(np.median(predictions_ag[:, i]))
                metrics[f'pred_expression_{cell_line}_alphagenome_mean'] = float(np.mean(predictions_ag[:, i]))
                metrics[f'pred_expression_{cell_line}_alphagenome_std'] = float(np.std(predictions_ag[:, i]))
            minGap_ag = calculate_specificity(predictions_ag, target_cell_line)
            metrics['minGap_alphagenome_median'] = float(np.median(minGap_ag))
            metrics['minGap_alphagenome_mean'] = float(np.mean(minGap_ag))
            metrics['minGap_alphagenome_std'] = float(np.std(minGap_ag))
        except Exception as e:
            print(f"  [WARN] AlphaGenome cross-oracle scoring skipped: {e}")
            for key in ag_keys:
                metrics[key] = np.nan
    else:
        for key in ag_keys:
            metrics[key] = np.nan

    # 5 & 6. Reference Frequencies (K-mer & Motif Correlation)
    print("5 & 6. Getting reference frequencies and computing correlations...")
    reference_kmers, n_ref_seqs, reference_counts = get_cached_references(
        target_cell_line=target_cell_line,
        percentile=reference_percentile,
        k=k,
        use_specificity=use_specificity_for_reference
    )

    kmer_corr = calculate_kmer_correlation(
        sequences,
        reference_kmers,
        n_ref_seqs,
        k=k
    )
    metrics[f'{k}mer_pearson_corr'] = float(kmer_corr)

    # One motif scan, reused by the motif correlation and the arrangement metrics.
    generated_sites = scan_motifs(sequences)

    motif_corr = calculate_motif_correlation(
        generated_seqs=sequences,
        reference_counts=reference_counts,
        generated_sites=generated_sites
    )
    metrics['Motif_spearman_corr'] = float(motif_corr)

    # 7. Log-Likelihood (if diffusion model provided)
    if diffusion_model is not None:
        print("7. Calculating approximated log-likelihood...")
        log_likelihood = calculate_log_likelihood(
            sequences,
            diffusion_model,
            device=device
        )
        metrics['log_likelihood_median'] = float(np.median(log_likelihood))
        metrics['log_likelihood_mean'] = float(np.mean(log_likelihood))
        metrics['log_likelihood_std'] = float(np.std(log_likelihood))
    else:
        print("7. Skipping log-likelihood (no diffusion model provided)")
        metrics['log_likelihood_median'] = np.nan
        metrics['log_likelihood_mean'] = np.nan
        metrics['log_likelihood_std'] = np.nan

    # 8. Diversity (Hamming)
    print("8. Calculating sequence diversity (Hamming)...")
    diversity_metrics = calculate_diversity(
        sequences,
        max_comparisons=max_diversity_comparisons
    )
    metrics.update(diversity_metrics)

    # 9. Levenshtein Diversity
    print("9. Calculating Levenshtein diversity...")
    lev_metrics = calculate_levenshtein_diversity(
        sequences,
        max_comparisons=max_diversity_comparisons
    )
    metrics.update(lev_metrics)

    # 10. GC Content
    print("10. Calculating GC content...")
    gc_metrics = calculate_gc_content(sequences)
    metrics.update(gc_metrics)

    # 11. LogSumExp Specificity
    print("11. Calculating LogSumExp specificity...")
    lse_scores = calculate_specificity_logsumexp(predictions, target_cell_line)
    metrics['minGap_logsumexp_mean'] = float(np.mean(lse_scores))
    metrics['minGap_logsumexp_median'] = float(np.median(lse_scores))
    metrics['minGap_logsumexp_std'] = float(np.std(lse_scores))

    # 12. Top-k Percentile Specificity
    print("12. Calculating top-k percentile specificity...")
    topk_scores = calculate_specificity_topk(predictions, target_cell_line, k_pct=0.5)
    metrics['minGap_topk50_mean'] = float(np.mean(topk_scores))
    metrics['minGap_topk50_median'] = float(np.median(topk_scores))
    metrics['minGap_topk50_std'] = float(np.std(topk_scores))

    # 13. Mean Difference Specificity
    print("13. Calculating mean difference specificity...")
    mean_diff_scores = calculate_specificity_mean_difference(predictions, target_cell_line)
    metrics['mean_difference_mean'] = float(np.mean(mean_diff_scores))
    metrics['mean_difference_median'] = float(np.median(mean_diff_scores))
    metrics['mean_difference_std'] = float(np.std(mean_diff_scores))

    # 14. Shannon Diversity
    print("14. Calculating Shannon diversity (position-wise entropy)...")
    shannon_div = calculate_shannon_diversity(sequences)
    metrics['shannon_entropy'] = float(shannon_div)

    # 15. FBD Metrics
    print("15. Calculating FBD metrics...")
    try:
        ref_emb = get_cached_reference_embeddings(
            target_cell_line=target_cell_line,
            percentile=reference_percentile,
            use_specificity=use_specificity_for_reference,
            gosai_model=gosai_model,
            device=device
        )
        test_emb = embed_sequences(sequences, gosai_model, device=device)

        metrics['fbd_gosai_embedding'] = frechet_distance(ref_emb, test_emb)
        dist_stats = summarize_distances(ref_emb, test_emb)
        metrics.update(dist_stats)
    except Exception as e:
        print(f"Failed to compute FBD metrics: {e}")
        metrics['fbd_gosai_embedding'] = np.nan
        for key in ['mean_embedding_l2_to_ref_mean', 'median_embedding_l2_to_ref_mean',
                    'ref_cov_trace', 'test_cov_trace', 'mean_shift_l2']:
            metrics[key] = np.nan

    # 16. Arrangement-aware naturalness (motif spacing, orientation, co-occurrence).
    if compute_arrangement:
        print("16. Calculating arrangement-aware naturalness metrics...")
        try:
            reference_sites, n_ref_seqs_hits = get_cached_reference_hits(
                target_cell_line=target_cell_line,
                percentile=reference_percentile,
                use_specificity=use_specificity_for_reference
            )
            arrangement = compute_arrangement_metrics(
                generated_sites=generated_sites,
                reference_sites=reference_sites,
                reference_counts=reference_counts,
                n_generated_seqs=len(sequences),
                n_reference_seqs=n_ref_seqs_hits,
                seq_len=len(sequences[0]) if len(sequences) > 0 else 200,
            )
            metrics.update(arrangement)
        except Exception as e:
            print(f"Failed to compute arrangement metrics: {e}")
            # Write every key as NaN so the CSV columns stay the same across runs.
            for key in ARRANGEMENT_METRIC_KEYS:
                metrics[key] = np.nan
    else:
        for key in ARRANGEMENT_METRIC_KEYS:
            metrics[key] = np.nan

    # 17. FBD in Nucleotide-Transformer-v2 space (no expression supervision).
    if compute_ntv2_fbd:
        print(f"17. Calculating FBD in {ntv2_model} embedding space...")
        try:
            ref_emb_nt = get_cached_reference_embeddings_ntv2(
                target_cell_line=target_cell_line,
                percentile=reference_percentile,
                use_specificity=use_specificity_for_reference,
                model_key=ntv2_model,
                device=device
            )
            test_emb_nt = embed_sequences_ntv2(
                sequences, model_key=ntv2_model, device=device
            )

            metrics['fbd_ntv2_embedding'] = frechet_distance(ref_emb_nt, test_emb_nt)
            nt_stats = summarize_distances(ref_emb_nt, test_emb_nt)
            # Prefix so these do not collide with the Gosai-space stats from section 15.
            for key, val in nt_stats.items():
                metrics[f'ntv2_{key}'] = val
        except Exception as e:
            print(f"Failed to compute NTv2 FBD metrics: {e}")
            for key in NTV2_METRIC_KEYS:
                metrics[key] = np.nan
    else:
        for key in NTV2_METRIC_KEYS:
            metrics[key] = np.nan

    print("\nBenchmarking complete!\n")
    return metrics
