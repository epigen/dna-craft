"""
Comprehensive benchmarking module for evaluating generated DNA sequences.
Metrics include:
- Predicted accessibility for 8 immune cell types (CATLAS)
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
import hashlib
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import anndata
from scipy.special import logsumexp as scipy_logsumexp
import grelu.resources
from grelu.lightning import LightningModel
from grelu.interpret.motifs import scan_sequences
from grelu.io.motifs import get_jaspar
from grelu.sequence.format import intervals_to_strings

import benchmark_common
from benchmark_integrity import cached_embeddings, digest, file_digest
# Shared metric functions. Imported here so callers can keep using
# `benchmark_metrics*.<name>` after the move to benchmark_common.py.
from benchmark_common import (  # noqa: F401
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
BASE_PATH = os.path.dirname(os.path.abspath(__file__))  
from oracles.registry import (  
    checkpoint as oracle_checkpoint, ALPHAGENOME_WEIGHTS as ORACLE_ALPHAGENOME_WEIGHTS)
CATLAS_DATA_PATH = os.path.join(BASE_PATH, 'workflows/immune_cell_type_benchmark/resources/catlas_data.h5ad')

# Immune cell 8 subset indices
CATLAS_CELL_NAMES = [
    'CD8T', 'CD4T', 'NKT', 'NaiveT',
    'MemoryB', 'PlasmaB', 'Macrophage', 'Mast'
]
CATLAS_INDICES = [3, 4, 5, 6, 65, 64, 54, 70] 
CATLAS_NAME_TO_INDEX = dict(zip(CATLAS_CELL_NAMES, CATLAS_INDICES))

# ── Oracles ────────────────────────────────────────────────────────────────

DESIGN_ORACLE_PATH = str(oracle_checkpoint('enformer', 'catlas', 'design'))
EVAL_ORACLE_PATH = str(oracle_checkpoint('enformer', 'catlas', 'eval'))
HF_ORACLE_REPO = 'Genentech/human-atac-catlas-model'


BORZOI_SEQ_LEN = 256
BORZOI_ORACLE_PATH = str(oracle_checkpoint('borzoi', 'catlas', 'eval'))  

ALPHAGENOME_ORACLE_PATH = str(oracle_checkpoint('alphagenome', 'catlas', 'eval'))
ALPHAGENOME_WEIGHTS = str(ORACLE_ALPHAGENOME_WEIGHTS)
ALPHAGENOME_BATCH_SIZE = 256
N_CATLAS_TASKS = 204


# ============================================================================
# Model Loading Functions
# ============================================================================

_ORACLE_CACHE = {}


def _load_local_oracle(ckpt_path, device='cuda'):
    """Load and process-cache a local 204-task gReLU CATLAS oracle checkpoint."""
    key = (ckpt_path, device)
    if key in _ORACLE_CACHE:
        return _ORACLE_CACHE[key]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"CATLAS oracle checkpoint not found: {ckpt_path}. "
            f"Set the checkpoint path constant to an existing file."
        )
    print(f"Loading CATLAS oracle from {ckpt_path}")
    model = LightningModel.load_from_checkpoint(ckpt_path, map_location=device)
    model.model = model.model.to(device)
    model.eval()
    if hasattr(model, 'train_params') and isinstance(model.train_params, dict):
        model.train_params['logger'] = None
    _ORACLE_CACHE[key] = model
    return model


def get_catlas_model(device='cuda', ckpt=None):
    """Load the EVAL CATLAS oracle (held-out scorer)."""
    return _load_local_oracle(ckpt or EVAL_ORACLE_PATH, device=device)


def get_catlas_design_model(device='cuda'):
    """Load the DESIGN CATLAS oracle (the one that guided design)."""
    return _load_local_oracle(DESIGN_ORACLE_PATH, device=device)


def get_catlas_hf_model(device='cuda'):
    """The pretrained hub oracle. It saw both halves -> reference number only."""
    key = (HF_ORACLE_REPO, device)
    if key in _ORACLE_CACHE:
        return _ORACLE_CACHE[key]
    model = grelu.resources.load_model(repo_id=HF_ORACLE_REPO)
    model.model = model.model.to(device)
    model.eval()
    _ORACLE_CACHE[key] = model
    return model


def get_catlas_borzoi_model(device='cuda'):
    """Load the finetuned Borzoi CATLAS cross-oracle (eval half) from BORZOI_ORACLE_PATH."""
    return _load_local_oracle(BORZOI_ORACLE_PATH, device=device)


# ============================================================================
# Expression Prediction (CATLAS)
# ============================================================================

def predict_expression_catlas(
    seqs: List[str],
    model=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict expression levels for all 204 CATLAS cell types.

    Args:
        seqs: List of DNA sequences (detokenized ACGT format)
        model: Pre-loaded oracle model (optional)
        device: Device to run on

    Returns:
        predictions: numpy array of shape [n_seqs, 204]
    """
    if model is None:
        model = get_catlas_model(device=device)

    # Use grelu API for prediction
    preds = model.predict_on_seqs(seqs, device=device)
    preds = preds.squeeze()

    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()

    return preds


def predict_expression_borzoi_catlas(
    seqs: List[str],
    model=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict CATLAS accessibility with the Borzoi cross-oracle.
    """
    import grelu.sequence.utils

    if model is None:
        model = get_catlas_borzoi_model(device=device)

    padded = grelu.sequence.utils.resize(list(seqs), BORZOI_SEQ_LEN, end="both")
    preds = model.predict_on_seqs(padded, device=device)
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    preds = np.asarray(preds)

    while preds.ndim > 2:
        preds = preds.squeeze(-1)
    return preds


def get_catlas_alphagenome_model(device='cuda'):
    """Load the AlphaGenome CATLAS cross-oracle. Returns (trunk, head)."""
    return load_alphagenome_oracle(ALPHAGENOME_ORACLE_PATH, ALPHAGENOME_WEIGHTS, device=device)


def predict_accessibility_alphagenome_catlas(
    seqs: List[str],
    model=None,
    head=None,
    device='cuda'
) -> np.ndarray:
    """
    Predict CATLAS accessibility probabilities with the AlphaGenome cross-oracle.

    The sigmoid is applied here, so MinGap is on the probability scale.
    Returns: [n_seqs, 204] in h5ad order, so CATLAS_INDICES applies.
    """
    if model is None or head is None:
        model, head = get_catlas_alphagenome_model(device=device)
    logits = predict_alphagenome(seqs, model, head, device=device,
                                 batch_size=ALPHAGENOME_BATCH_SIZE)
    assert logits.shape[1] == N_CATLAS_TASKS, (
        f"expected {N_CATLAS_TASKS} heads, got {logits.shape[1]}; "
        f"CATLAS_INDICES would read the wrong columns.")
    return 1.0 / (1.0 + np.exp(-logits))


def calculate_specificity(
    predictions: np.ndarray,
    target_cell_line: str = 'CD8T',
    cell_line_order: List[str] = CATLAS_CELL_NAMES
) -> np.ndarray:
    """
    Calculate cell-type specificity (minGap) across the 8 immune cell types.
    minGap = target_pred - max(other_preds)

    Args:
        predictions: Array of shape [n_seqs, 204] with predictions
        target_cell_line: Target cell line for specificity
        cell_line_order: Immune Cell Name List

    Returns:
        minGap: Array of shape [n_seqs] with specificity scores
    """
    # Restrict predictions to the 8 immune columns
    immune_preds = predictions[:, CATLAS_INDICES]

    cell_line_idx = cell_line_order.index(target_cell_line)

    # Get target predictions
    target_pred = immune_preds[:, cell_line_idx]

    # Get max of other cell lines
    other_indices = [i for i in range(len(cell_line_order)) if i != cell_line_idx]
    other_max = np.max(immune_preds[:, other_indices], axis=1)

    # Calculate minGap
    minGap = target_pred - other_max

    return minGap


# ============================================================================
# Reference sequences and cached reference statistics
# ============================================================================

def get_catlas_reference_seqs(
    target_cell_line: str = 'CD8T',
    h5ad_path: str = CATLAS_DATA_PATH,
    min_sequences: int = 100,
    max_sequences: int = 2048 # Set a hard limit
) -> List[str]:
    print(f"Loading AnnData from {h5ad_path} for target {target_cell_line}...")
    ad = anndata.read_h5ad(h5ad_path)

    # Extract the accessibility matrix for only the 8 immune cells
    X_imm = ad.X[CATLAS_INDICES, :].toarray()
    tgt_idx = CATLAS_CELL_NAMES.index(target_cell_line)

    target_active = X_imm[tgt_idx, :] > 0
    other_active_sum = X_imm.sum(axis=0) - X_imm[tgt_idx, :]

    valid_mask = target_active & (other_active_sum == 0)

    if valid_mask.sum() < min_sequences:
        valid_mask = target_active & (other_active_sum <= 1)

    valid_regions = ad.var.iloc[valid_mask]

    if len(valid_regions) > max_sequences:
        print(f"Downsampling {len(valid_regions)} reference sequences to {max_sequences} for speed...")
        valid_regions = valid_regions.sample(n=max_sequences, random_state=42)

    centers = (valid_regions['start'] + valid_regions['end']) // 2
    starts = centers - 100
    ends = centers + 100

    coords_df = pd.DataFrame({
        'chrom': valid_regions['chrom'],
        'start': starts,
        'end': ends
    })

    seqs = intervals_to_strings(coords_df, genome="hg38")
    return list(seqs)


def get_highexp_kmers(
    target_cell_line: str = 'CD8T',
    k: int = 3
) -> Tuple[Dict[str, int], int, List[str]]:
    highexp_seqs = get_catlas_reference_seqs(target_cell_line=target_cell_line)
    kmer_counts = count_kmers(highexp_seqs, k=k)
    return kmer_counts, len(highexp_seqs), highexp_seqs


def get_cached_references(
    target_cell_line: str,
    k: int
):
    workflow_path = os.path.join(BASE_PATH, 'workflows/immune_cell_type_benchmark')
    resources_dir = os.path.join(workflow_path, 'resources')
    os.makedirs(resources_dir, exist_ok=True)

    dataset_name = 'catlas_h5ad'

    kmer_cache_file = os.path.join(resources_dir, f'{dataset_name}_{target_cell_line}_{k}mers.pkl')
    motif_cache_file = os.path.join(resources_dir, f'{dataset_name}_{target_cell_line}_motifs.pkl')
    # Use to cache ref embeddings for FBD as well
    emb_cache_file = os.path.join(resources_dir, f'{dataset_name}_{target_cell_line}_embeddings.pkl')

    if os.path.exists(kmer_cache_file) and os.path.exists(motif_cache_file):
        print(f"Loading reference frequencies from cache for {target_cell_line}...")
        with open(kmer_cache_file, 'rb') as f:
            kmer_data = pickle.load(f)
            reference_kmers = kmer_data['reference_kmers']
            n_ref_seqs = kmer_data['n_ref_seqs']

        with open(motif_cache_file, 'rb') as f:
            reference_counts = pickle.load(f)

        return reference_kmers, n_ref_seqs, reference_counts, emb_cache_file

    print(f"Computing reference frequencies for {dataset_name} ({target_cell_line})...")
    reference_kmers, n_ref_seqs, reference_seqs = get_highexp_kmers(
        target_cell_line=target_cell_line,
        k=k
    )

    # Compute motif counts
    human_jaspar_motifs = get_jaspar(tax_group="vertebrates", species=9606)
    reference_motifs = scan_sequences(reference_seqs, human_jaspar_motifs)
    reference_counts = reference_motifs['motif'].value_counts()

    with open(kmer_cache_file, 'wb') as f:
        pickle.dump({'reference_kmers': reference_kmers, 'n_ref_seqs': n_ref_seqs}, f)

    with open(motif_cache_file, 'wb') as f:
        pickle.dump(reference_counts, f)

    return reference_kmers, n_ref_seqs, reference_counts, emb_cache_file


# ============================================================================
# LogSumExp and Top-k Percentile Specificity
# ============================================================================

def calculate_specificity_logsumexp(
    predictions: np.ndarray,
    target_cell_line: str = 'CD8T',
    cell_line_order: List[str] = None
) -> np.ndarray:
    """
    Calculate cell-type specificity using LogSumExp for undesired cell types.

    LogSumExp is a smooth approximation of the max function that penalises
    *all* undesired cell types, not just the worst one.

    specificity = mean(desired) - logsumexp(undesired)

    Args:
        predictions: Array [n_seqs, 204] with predictions
        target_cell_line: Target cell line name
        cell_line_order: List of cell line names matching prediction columns

    Returns:
        specificity: Array [n_seqs]
    """
    if cell_line_order is None:
        cell_line_order = CATLAS_CELL_NAMES

    immune_preds = predictions[:, CATLAS_INDICES]

    tgt = target_cell_line
    tgt_idx = cell_line_order.index(tgt)
    other_indices = [i for i in range(len(cell_line_order)) if i != tgt_idx]

    target_pred = immune_preds[:, tgt_idx]
    off_scores = immune_preds[:, other_indices]  # (n_seqs, K-1)

    # LogSumExp across undesired cell types for each sequence
    lse = scipy_logsumexp(off_scores, axis=1)  # (n_seqs,)

    return target_pred - lse


def calculate_specificity_topk(
    predictions: np.ndarray,
    target_cell_line: str = 'CD8T',
    k_pct: float = 0.5,
    cell_line_order: List[str] = None
) -> np.ndarray:
    """
    Calculate cell-type specificity using mean of top-k percentile of
    undesired cell types.

    specificity = mean(desired) - mean(top-k% of undesired)

    Args:
        predictions: Array [n_seqs, 204] with predictions
        target_cell_line: Target cell line name
        k_pct: Fraction of undesired cell types to include (0.5 = top 50%)
        cell_line_order: List of cell line names

    Returns:
        specificity: Array [n_seqs]
    """
    if cell_line_order is None:
        cell_line_order = CATLAS_CELL_NAMES

    immune_preds = predictions[:, CATLAS_INDICES]

    tgt = target_cell_line
    tgt_idx = cell_line_order.index(tgt)
    other_indices = [i for i in range(len(cell_line_order)) if i != tgt_idx]

    target_pred = immune_preds[:, tgt_idx]
    off_scores = immune_preds[:, other_indices]  # (n_seqs, K-1)

    # Sort descending per sequence, take top-k fraction
    k = max(1, int(np.ceil(k_pct * off_scores.shape[1])))
    sorted_off = np.sort(off_scores, axis=1)[:, ::-1]  # descending
    topk_mean = np.mean(sorted_off[:, :k], axis=1)

    return target_pred - topk_mean


def calculate_specificity_mean_difference(
    predictions: np.ndarray,
    target_cell_line: str = 'CD8T',
    cell_line_order: List[str] = None
) -> np.ndarray:
    """
    Calculate mean difference: target_cell - mean(off_target_cells)
    """
    if cell_line_order is None:
        cell_line_order = CATLAS_CELL_NAMES

    immune_preds = predictions[:, CATLAS_INDICES]

    if target_cell_line not in cell_line_order:
        raise ValueError(f"Target cell line {target_cell_line} not in {cell_line_order}")
    tgt_idx = cell_line_order.index(target_cell_line)
    other_indices = [i for i in range(len(cell_line_order)) if i != tgt_idx]

    target_preds = immune_preds[:, tgt_idx]
    other_preds = immune_preds[:, other_indices]
    mean_other = np.mean(other_preds, axis=1)

    return target_preds - mean_other


# ============================================================================
# FBD / Fréchet Distance (Embeddings)
# ============================================================================

def calculate_fbd(
    generated_seqs: List[str],
    target_cell_line: str,
    emb_cache_file: str,
    model=None,
    device='cuda',
    batch_size: int = 64
) -> float:
    """Calculate the Fréchet Distance (FBD) between generated and reference CATLAS sequences."""
    if model is None:
        model = get_catlas_model(device=device)

    # Get test embeddings
    test_emb = embed_sequences(generated_seqs, model, device, batch_size=batch_size)

    # Cache key = hash of the embedding weights and reference sequences, not a filename.
    state_hash = hashlib.sha256()
    embedding_model = model.model.embedding
    for name, value in sorted(embedding_model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        state_hash.update(str((name, tuple(value.shape), str(value.dtype))).encode())
        state_hash.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    ref_seqs = get_catlas_reference_seqs(target_cell_line=target_cell_line)
    identity = {
        'model_class': type(embedding_model).__module__ + '.' + type(embedding_model).__qualname__,
        'model_repr': repr(embedding_model),
        'weights_sha256': state_hash.hexdigest(),
        'reference_sha256': digest(ref_seqs),
        'target': target_cell_line,
        'embedding_code_sha256': file_digest(__file__),
        'common_code_sha256': file_digest(benchmark_common.__file__),
        'pooling': 'mean_last_axis_v1',
    }
    ref_emb = cached_embeddings(
        emb_cache_file, identity,
        lambda: embed_sequences(ref_seqs, model, device, batch_size=batch_size))

    fbd_val = frechet_distance(ref_emb, test_emb)
    return fbd_val


# ============================================================================
# Nucleotide-Transformer-v2 embedding space (representation-independent FBD)
# ============================================================================

def get_cached_reference_embeddings_ntv2(
    target_cell_line: str,
    model_key: str = NTV2_DEFAULT_MODEL,
    device: str = 'cuda'
) -> np.ndarray:
    """Cache the CATLAS reference set's NTv2 embeddings (one file per model)."""
    resources_dir = os.path.join(BASE_PATH, 'workflows/immune_cell_type_benchmark/resources')
    os.makedirs(resources_dir, exist_ok=True)
    emb_cache_file = os.path.join(
        resources_dir, f'catlas_h5ad_{target_cell_line}_{model_key}emb.npz')

    if os.path.exists(emb_cache_file):
        print(f"Loading reference {model_key} embeddings from cache for {target_cell_line}...")
        return np.load(emb_cache_file)['embeddings'].astype(np.float64, copy=False)

    print(f"Computing reference {model_key} embeddings for {target_cell_line} (one-off)...")
    reference_seqs = get_catlas_reference_seqs(target_cell_line=target_cell_line)
    ref_emb = embed_sequences_ntv2(reference_seqs, model_key=model_key, device=device)
    np.savez_compressed(emb_cache_file, embeddings=ref_emb.astype(np.float32))
    return ref_emb


# ============================================================================
# Reference motif-hit table (for arrangement metrics)
# ============================================================================

def get_cached_reference_hits(target_cell_line: str):
    """
    Cache the raw FIMO hit table for the CATLAS reference sequences.

    get_cached_references() caches only per-motif COUNTS, which are order-invariant.
    The arrangement metrics need coordinates and strands, so they need the full hit
    table. Returns (hits_dataframe, n_reference_seqs).
    """
    resources_dir = os.path.join(BASE_PATH, 'workflows/immune_cell_type_benchmark/resources')
    os.makedirs(resources_dir, exist_ok=True)
    hits_cache_file = os.path.join(
        resources_dir, f'catlas_h5ad_{target_cell_line}_motifhits.pkl')

    if os.path.exists(hits_cache_file):
        print(f"Loading reference motif hits from cache for {target_cell_line}...")
        with open(hits_cache_file, 'rb') as f:
            payload = pickle.load(f)
        return payload['sites'], payload['n_ref_seqs']

    print(f"Scanning reference motif hits for {target_cell_line} (one-off)...")
    reference_seqs = get_catlas_reference_seqs(target_cell_line=target_cell_line)
    human_jaspar_motifs = get_jaspar(tax_group="vertebrates", species=9606)
    sites = scan_sequences(reference_seqs, human_jaspar_motifs)
    with open(hits_cache_file, 'wb') as f:
        pickle.dump({'sites': sites, 'n_ref_seqs': len(reference_seqs)}, f)
    return sites, len(reference_seqs)


# ============================================================================
# Comprehensive Benchmark Function
# ============================================================================

def benchmark_sequences(
    sequences: List[str],
    method_name: str,
    target_cell_line: str = 'CD8T',
    diffusion_model = None,
    max_diversity_comparisons: Optional[int] = 10000,
    k: int = 3,
    device: str = 'cuda',
    compute_design_oracle: bool = True,
    compute_hf_oracle: bool = True,
    compute_borzoi: bool = True,
    compute_alphagenome: bool = True,
    compute_arrangement: bool = True,
    compute_ntv2_fbd: bool = True,
    ntv2_model: str = NTV2_DEFAULT_MODEL,
    strict: bool = True,
) -> Dict[str, float]:
    """
    Comprehensive benchmarking of generated sequences.

    Args:
        sequences: List of generated DNA sequences (detokenized)
        method_name: Name of generation method (for identification)
        target_cell_line: Target cell line for specificity in CATLAS
        diffusion_model: Pretrained diffusion model for log-likelihood (optional)
        k: K-mer length
        device: Device to run on

    Returns:
        dict: Dictionary with all benchmark metrics
    """
    print(f"Benchmarking {len(sequences)} sequences for method: {method_name}")
    print(f"Target cell line: {target_cell_line}\n")

    metrics = {'method': method_name, 'n_sequences': len(sequences)}

    # 1. Accessibility prediction under the HELD-OUT eval oracle (204 CATLAS tracks).
    print("1. Predicting CATLAS accessibility (EVAL oracle)...")
    catlas_model = get_catlas_model(device=device)
    predictions = predict_expression_catlas(sequences, model=catlas_model, device=device)

    for i, cell_line in enumerate(CATLAS_CELL_NAMES):
        metrics[f'pred_expression_{cell_line}'] = float(np.median(predictions[:, CATLAS_INDICES[i]]))
        metrics[f'pred_expression_{cell_line}_mean'] = float(np.mean(predictions[:, CATLAS_INDICES[i]]))
        metrics[f'pred_expression_{cell_line}_std'] = float(np.std(predictions[:, CATLAS_INDICES[i]]))

    # 2. Specificity (MinGap) under the eval oracle -- THE headline number.
    print("2. Calculating cell-type specificity (minGap, EVAL oracle)...")
    minGap = calculate_specificity(predictions, target_cell_line)
    metrics['minGap_eval_median'] = float(np.median(minGap))
    metrics['minGap_eval_mean'] = float(np.mean(minGap))
    metrics['minGap_eval_std'] = float(np.std(minGap))
    # Legacy key, same value: older summary CSVs and figure scripts read `minGap_mean`.
    metrics['minGap_median'] = metrics['minGap_eval_median']
    metrics['minGap_mean'] = metrics['minGap_eval_mean']
    metrics['minGap_std'] = metrics['minGap_eval_std']

    # 2b. Specificity under the DESIGN oracle
    if compute_design_oracle:
        print("2b. Calculating minGap under the DESIGN oracle (reward-hacking check)...")
        try:
            design_model = get_catlas_design_model(device=device)
            design_preds = predict_expression_catlas(sequences, model=design_model, device=device)
            design_gap = calculate_specificity(design_preds, target_cell_line)
            metrics['minGap_design_mean'] = float(np.mean(design_gap))
            metrics['minGap_design_median'] = float(np.median(design_gap))
            metrics['minGap_design_std'] = float(np.std(design_gap))
            metrics['overopt_gap_design_vs_eval'] = (
                metrics['minGap_design_mean'] - metrics['minGap_eval_mean'])
        except Exception as e:
            if strict:
                raise
            print(f"Failed to compute design-oracle minGap: {e}")
            for key in ['minGap_design_mean', 'minGap_design_median', 'minGap_design_std',
                        'overopt_gap_design_vs_eval']:
                metrics[key] = np.nan
    else:
        for key in ['minGap_design_mean', 'minGap_design_median', 'minGap_design_std',
                    'overopt_gap_design_vs_eval']:
            metrics[key] = np.nan

    # 2c. Specificity under the pretrained hub oracle.
    if compute_hf_oracle:
        print("2c. Calculating minGap under the pretrained hub oracle (reference)...")
        try:
            hf_model = get_catlas_hf_model(device=device)
            hf_preds = predict_expression_catlas(sequences, model=hf_model, device=device)
            hf_gap = calculate_specificity(hf_preds, target_cell_line)
            metrics['minGap_hf_mean'] = float(np.mean(hf_gap))
            metrics['minGap_hf_median'] = float(np.median(hf_gap))
            metrics['minGap_hf_std'] = float(np.std(hf_gap))
        except Exception as e:
            if strict:
                raise
            print(f"Failed to compute hub-oracle minGap: {e}")
            for key in ['minGap_hf_mean', 'minGap_hf_median', 'minGap_hf_std']:
                metrics[key] = np.nan
    else:
        for key in ['minGap_hf_mean', 'minGap_hf_median', 'minGap_hf_std']:
            metrics[key] = np.nan

    # 2d. Specificity under the Borzoi cross-oracle
    if compute_borzoi:
        print("2d. Calculating minGap under the Borzoi cross-oracle...")
        try:
            borzoi_model = get_catlas_borzoi_model(device=device)
            borzoi_preds = predict_expression_borzoi_catlas(
                sequences, model=borzoi_model, device=device)
            for i, cell_line in enumerate(CATLAS_CELL_NAMES):
                metrics[f'pred_expression_borzoi_{cell_line}_mean'] = float(
                    np.mean(borzoi_preds[:, CATLAS_INDICES[i]]))
            borzoi_gap = calculate_specificity(borzoi_preds, target_cell_line)
            metrics['minGap_borzoi_mean'] = float(np.mean(borzoi_gap))
            metrics['minGap_borzoi_median'] = float(np.median(borzoi_gap))
            metrics['minGap_borzoi_std'] = float(np.std(borzoi_gap))
        except Exception as e:
            if strict:
                raise
            print(f"Failed to compute Borzoi minGap: {e}")
            for key in ['minGap_borzoi_mean', 'minGap_borzoi_median', 'minGap_borzoi_std']:
                metrics[key] = np.nan
    else:
        for key in ['minGap_borzoi_mean', 'minGap_borzoi_median', 'minGap_borzoi_std']:
            metrics[key] = np.nan

    # 2e. Specificity under the AlphaGenome cross-oracle (third architecture family).
    ag_keys = ([f'pred_expression_{cl}_alphagenome{sfx}'
                for cl in CATLAS_CELL_NAMES for sfx in ('', '_mean', '_std')]
               + ['minGap_alphagenome_median', 'minGap_alphagenome_mean',
                  'minGap_alphagenome_std', 'overopt_gap_vs_alphagenome'])
    if compute_alphagenome:
        print("2e. Calculating minGap under the AlphaGenome cross-oracle...")
        try:
            ag_preds = predict_accessibility_alphagenome_catlas(sequences, device=device)
            for i, cell_line in enumerate(CATLAS_CELL_NAMES):
                col = ag_preds[:, CATLAS_INDICES[i]]
                metrics[f'pred_expression_{cell_line}_alphagenome'] = float(np.median(col))
                metrics[f'pred_expression_{cell_line}_alphagenome_mean'] = float(np.mean(col))
                metrics[f'pred_expression_{cell_line}_alphagenome_std'] = float(np.std(col))
            ag_gap = calculate_specificity(ag_preds, target_cell_line)
            metrics['minGap_alphagenome_median'] = float(np.median(ag_gap))
            metrics['minGap_alphagenome_mean'] = float(np.mean(ag_gap))
            metrics['minGap_alphagenome_std'] = float(np.std(ag_gap))
            # Design-oracle MinGap minus AlphaGenome MinGap: large = reward hacking.
            metrics['overopt_gap_vs_alphagenome'] = (
                metrics['minGap_design_mean'] - metrics['minGap_alphagenome_mean'])
        except Exception as e:
            if strict:
                raise
            print(f"Failed to compute AlphaGenome minGap: {e}")
            for key in ag_keys:
                metrics[key] = np.nan
    else:
        for key in ag_keys:
            metrics[key] = np.nan

    # 5 & 6. Reference Frequencies (K-mer & Motif Correlation)
    print("5 & 6. Getting reference frequencies and computing correlations...")
    reference_kmers, n_ref_seqs, reference_counts, emb_cache_file = get_cached_references(
        target_cell_line=target_cell_line,
        k=k
    )

    kmer_corr = calculate_kmer_correlation(
        sequences,
        reference_kmers,
        n_ref_seqs,
        k=k
    )
    metrics[f'{k}mer_pearson_corr'] = float(kmer_corr)

    human_jaspar_motifs = get_jaspar(tax_group="vertebrates", species=9606)
    generated_sites = scan_sequences(sequences, human_jaspar_motifs)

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
        fbd_val = calculate_fbd(sequences, target_cell_line, emb_cache_file, model=catlas_model, device=device)
        metrics['fbd_gosai_embedding'] = fbd_val # using legacy key for extraction script
    except Exception as e:
        if strict:
            raise
        print(f"Failed to compute FBD metrics: {e}")
        metrics['fbd_gosai_embedding'] = np.nan

    # 16. Arrangement-aware naturalness.
    if compute_arrangement:
        print("16. Calculating arrangement-aware naturalness metrics...")
        try:
            reference_sites, n_ref_seqs_hits = get_cached_reference_hits(
                target_cell_line=target_cell_line)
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
            if strict:
                raise
            print(f"Failed to compute arrangement metrics: {e}")
            for key in ARRANGEMENT_METRIC_KEYS:
                metrics[key] = np.nan
    else:
        for key in ARRANGEMENT_METRIC_KEYS:
            metrics[key] = np.nan

    # 17. FBD in Nucleotide-Transformer-v2 space.
    if compute_ntv2_fbd:
        print(f"17. Calculating FBD in {ntv2_model} embedding space...")
        try:
            ref_emb_nt = get_cached_reference_embeddings_ntv2(
                target_cell_line=target_cell_line, model_key=ntv2_model, device=device)
            test_emb_nt = embed_sequences_ntv2(
                sequences, model_key=ntv2_model, device=device)

            metrics['fbd_ntv2_embedding'] = frechet_distance(ref_emb_nt, test_emb_nt)
            nt_stats = summarize_distances(ref_emb_nt, test_emb_nt)
            for key, val in nt_stats.items():
                metrics[f'ntv2_{key}'] = val
        except Exception as e:
            if strict:
                raise
            print(f"Failed to compute NTv2 FBD metrics: {e}")
            for key in NTV2_METRIC_KEYS:
                metrics[key] = np.nan
    else:
        for key in NTV2_METRIC_KEYS:
            metrics[key] = np.nan

    print("\nBenchmarking complete!\n")
    return metrics
