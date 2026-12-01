"""
Metric functions shared by benchmark_metrics.py (Gosai MPRA, 3 cell lines) and
benchmark_metrics_catlas.py (CATLAS, 8 immune cell types).

Only oracle-independent code lives here: k-mer and motif correlation, motif
arrangement, diversity,
GC content, log-likelihood, embedding distances (FBD), NTv2 embeddings and the
AlphaGenome cross-oracle loader and forward pass.
"""

import itertools
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from grelu.interpret.motifs import scan_sequences
from grelu.io.motifs import get_jaspar
from grelu.sequence.format import strings_to_one_hot

import dataloader_encode_CFG
from benchmark_integrity import edit_distance

try:
    import Levenshtein as lev
except ImportError:
    lev = None


# ============================================================================
# K-mer analysis
# ============================================================================

def count_kmers(seqs: List[str], k: int = 3) -> Dict[str, int]:
    """
    Count k-mer occurrences in sequences.

    Args:
        seqs: List of DNA sequences
        k: K-mer length

    Returns:
        dict: {kmer: count}
    """
    counts = {}
    for seq in seqs:
        for i in range(len(seq) - k + 1):
            subseq = seq[i : i + k]
            counts[subseq] = counts.get(subseq, 0) + 1
    return counts


def calculate_kmer_correlation(
    generated_seqs: List[str],
    reference_kmers: Dict[str, int],
    n_reference_seqs: int,
    k: int = 3
) -> float:
    """
    Calculate Pearson correlation between generated and reference k-mer counts.

    Args:
        generated_seqs: List of generated sequences
        reference_kmers: K-mer counts from reference sequences
        n_reference_seqs: Number of reference sequences
        k: K-mer length

    Returns:
        correlation: Pearson correlation coefficient
    """
    # Count k-mers in generated sequences
    generated_kmers = count_kmers(generated_seqs, k=k)

    # Get union of all k-mers
    all_kmers = set(reference_kmers.keys()) | set(generated_kmers.keys())

    # Normalize counts
    n_generated_seqs = len(generated_seqs)
    reference_counts = np.array([
        reference_kmers.get(kmer, 0) * n_generated_seqs / n_reference_seqs
        for kmer in all_kmers
    ])
    generated_counts = np.array([
        generated_kmers.get(kmer, 0)
        for kmer in all_kmers
    ])

    # Calculate correlation
    if len(reference_counts) > 0:
        corr, _ = pearsonr(reference_counts, generated_counts)
    else:
        corr = np.nan

    return corr


# ============================================================================
# JASPAR motif analysis
# ============================================================================

def calculate_motif_correlation(
    generated_seqs: List[str],
    reference_seqs: List[str] = None,
    reference_counts: pd.Series = None,
    generated_sites: pd.DataFrame = None
) -> float:
    """
    Calculate Spearman correlation of JASPAR motif frequencies.

    Args:
        generated_seqs: List of generated sequences
        reference_seqs: List of reference sequences (e.g., top 0.1% by minGap)
        reference_counts: Optional precomputed reference counts
        generated_sites: Optional precomputed FIMO hit table for generated_seqs.
            When supplied, the scan and the JASPAR fetch are skipped so the caller can
            reuse one scan for both this metric and the arrangement metrics. Numerically
            identical to scanning here.

    Returns:
        correlation: Spearman correlation coefficient
    """

    human_jaspar_motifs = None
    if generated_sites is None:
        # 1. Fetch JASPAR motifs restricted to Human (Taxonomy ID: 9606)
        # You can sometimes pass species="Homo sapiens" depending on your gReLU version,
        # but the integer 9606 is the safest standard.
        human_jaspar_motifs = get_jaspar(
            tax_group="vertebrates",
            species=9606
        )
        # Scan sequences for motifs
        generated_motifs = scan_sequences(generated_seqs, human_jaspar_motifs)
    else:
        generated_motifs = generated_sites

    if reference_counts is None:
        if reference_seqs is None:
            raise ValueError("Either reference_seqs or reference_counts must be provided")
        if human_jaspar_motifs is None:
            human_jaspar_motifs = get_jaspar(tax_group="vertebrates", species=9606)
        reference_motifs = scan_sequences(reference_seqs, human_jaspar_motifs)
        reference_counts = reference_motifs['motif'].value_counts()

    # Count motif occurrences
    generated_counts = generated_motifs['motif'].value_counts()

    # Combine into dataframe
    motif_df = pd.concat([reference_counts, generated_counts], axis=1)
    motif_df.columns = ['reference', 'generated']
    motif_df = motif_df.fillna(0)

    # Calculate Spearman correlation
    if len(motif_df) > 0:
        corr, _ = spearmanr(motif_df['reference'], motif_df['generated'])
    else:
        corr = np.nan

    return corr


# ============================================================================
# Motif arrangement (co-occurrence, spacing, orientation)
# ============================================================================


ARRANGEMENT_PTHRESH = 1e-4      
ARRANGEMENT_TOP_K = 50          # most frequent reference motifs define the vocabulary
SPACING_BIN_SIZE = 10           # bp
ORIENTATION_MAX_DIST = 50       # bp; orientation is meaningful only at short range
ORIENTATION_MIN_OBS = 5         # min co-occurrences of a motif pair to score its orientation
DEDUP_MIN_SEPARATION = 10       # bp between two kept hits of the SAME motif in a sequence
MAX_HITS_PER_SEQ = 10           # density matching; ~= natural reference density (10.3/seq)
ARRANGEMENT_EPS = 1e-9

ORIENTATION_CATEGORIES = ("++", "+-", "-+", "--")

ARRANGEMENT_METRIC_KEYS = (
    "motif_cooccur_spearman",
    "motif_spacing_jsd",
    "motif_orientation_spearman",
    "motif_hits_per_seq_filtered",
    "motif_n_pairs_used",
    "motif_orientation_n_pairs",
    "motif_arrangement_n_motifs",
)


# ──────────────────── Hit preprocessing ────────────────────
def select_top_motifs(reference_counts: pd.Series, top_k: int = ARRANGEMENT_TOP_K) -> List[str]:
   
    if reference_counts is None or len(reference_counts) == 0:
        return []
    return list(reference_counts.sort_values(ascending=False).head(top_k).index)


def prepare_hits(
    sites: pd.DataFrame,
    keep_motifs: Sequence[str],
    pthresh: float = ARRANGEMENT_PTHRESH,
    min_separation: int = DEDUP_MIN_SEPARATION,
    max_hits_per_seq: Optional[int] = MAX_HITS_PER_SEQ,
) -> pd.DataFrame:
    
    if sites is None or len(sites) == 0:
        return pd.DataFrame(columns=["motif", "seq_idx", "start", "end", "strand", "centre"])

    hits = sites
    if keep_motifs is not None and len(keep_motifs) > 0:
        hits = hits[hits["motif"].isin(set(keep_motifs))]

    if "fimo_p-value" in hits.columns and pthresh is not None:
        hits = hits[hits["fimo_p-value"] < pthresh]

    if len(hits) == 0:
        return pd.DataFrame(columns=["motif", "seq_idx", "start", "end", "strand", "centre"])

    hits = hits.copy()
   
    hits["start"] = hits["start"].astype(np.int64)
    hits["end"] = hits["end"].astype(np.int64)
    hits["centre"] = ((hits["start"] + hits["end"]) // 2).astype(np.int64)

    hits = _dedup_same_motif(hits, min_separation=min_separation)

    if max_hits_per_seq is not None and max_hits_per_seq > 0 and len(hits) > 0:
        sort_col = "fimo_score" if "fimo_score" in hits.columns else "centre"
        hits = (
            hits.sort_values(sort_col, ascending=False)
            .groupby("seq_idx", sort=False)
            .head(max_hits_per_seq)
        )

    return hits.sort_values(["seq_idx", "centre"]).reset_index(drop=True)


def _dedup_same_motif(hits: pd.DataFrame, min_separation: int) -> pd.DataFrame:
    """
    A PWM typically fires several times in a row over one true site. Keep, per
    (seq_idx, motif), a greedy best-score set of hits separated by >= min_separation
    so a single site is not counted as a cluster of sites.
    """
    if min_separation <= 0:
        return hits

    keep_idx: List[int] = []
    sort_col = "fimo_score" if "fimo_score" in hits.columns else "centre"
    for _, grp in hits.groupby(["seq_idx", "motif"], sort=False):
        chosen: List[int] = []
        for idx, centre in (
            grp.sort_values(sort_col, ascending=False)["centre"].items()
        ):
            if all(abs(centre - c) >= min_separation for c in chosen):
                chosen.append(centre)
                keep_idx.append(idx)
    return hits.loc[sorted(keep_idx)]


# ──────────────────── Distribution helpers ────────────────────
def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """
    Base-2 Jensen-Shannon divergence between two discrete distributions.
    Bounded in [0, 1]; 0 means identical. Returns NaN if either side is empty.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p_sum, q_sum = p.sum(), q.sum()
    if p_sum <= 0 or q_sum <= 0:
        return float("nan")
    p = p / p_sum
    q = q / q_sum
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(0.5 * _kl(p, m) + 0.5 * _kl(q, m))


def _within_sequence_pairs(hits: pd.DataFrame, max_dist: Optional[int] = None):
    
    for _, grp in hits.groupby("seq_idx", sort=False):
        if len(grp) < 2:
            continue
        centres = grp["centre"].to_numpy()
        motifs = grp["motif"].to_numpy()
        strands = grp["strand"].to_numpy()
        n = len(grp)
        for i in range(n - 1):
            for j in range(i + 1, n):
                if motifs[i] == motifs[j]:
                    continue
                dist = int(abs(centres[j] - centres[i]))
                if max_dist is not None and dist > max_dist:
                    continue
                yield (motifs[i], strands[i]), (motifs[j], strands[j]), dist


# ──────────────────── Metric 1: pairwise co-occurrence ────────────────────
def cooccurrence_vector(hits: pd.DataFrame, motifs: Sequence[str], n_seqs: int) -> np.ndarray:
    
    k = len(motifs)
    if k < 2 or n_seqs <= 0:
        return np.zeros(0)

    motif_pos = {m: i for i, m in enumerate(motifs)}
    presence = np.zeros((n_seqs, k), dtype=bool)
    for seq_idx, motif in zip(hits["seq_idx"].to_numpy(), hits["motif"].to_numpy()):
        col = motif_pos.get(motif)
        if col is not None and 0 <= seq_idx < n_seqs:
            presence[int(seq_idx), col] = True

    marginal = presence.mean(axis=0)                       # P(motif present)
    observed = (presence.astype(np.float64).T @ presence.astype(np.float64)) / n_seqs
    expected = np.outer(marginal, marginal)

    iu = np.triu_indices(k, k=1)
    return np.log2((observed[iu] + ARRANGEMENT_EPS) / (expected[iu] + ARRANGEMENT_EPS))


# ──────────────────── Metric 2: inter-motif spacing ────────────────────
def spacing_histogram(
    hits: pd.DataFrame,
    seq_len: int,
    bin_size: int = SPACING_BIN_SIZE,
) -> np.ndarray:
    
    n_bins = max(1, int(np.ceil(seq_len / bin_size)))
    counts = np.zeros(n_bins, dtype=np.float64)
    for _, _, dist in _within_sequence_pairs(hits, max_dist=None):
        b = min(dist // bin_size, n_bins - 1)
        counts[b] += 1.0
    return counts


# ──────────────────── Metric 3: relative orientation ────────────────────
def orientation_distribution(
    hits: pd.DataFrame,
    max_dist: int = ORIENTATION_MAX_DIST,
) -> np.ndarray:
    
    cat_pos = {c: i for i, c in enumerate(ORIENTATION_CATEGORIES)}
    counts = np.zeros(len(ORIENTATION_CATEGORIES), dtype=np.float64)
    for (_, s_up), (_, s_down), _ in _within_sequence_pairs(hits, max_dist=max_dist):
        key = f"{s_up}{s_down}"
        pos = cat_pos.get(key)
        if pos is not None:
            counts[pos] += 1.0
    return counts


def orientation_preference(
    hits: pd.DataFrame,
    max_dist: int = ORIENTATION_MAX_DIST,
) -> Dict[frozenset, tuple]:
    
    same = {}
    total = {}
    for (m_up, s_up), (m_down, s_down), _ in _within_sequence_pairs(hits, max_dist=max_dist):
        key = frozenset((m_up, m_down))
        total[key] = total.get(key, 0) + 1
        if s_up == s_down:
            same[key] = same.get(key, 0) + 1
    return {k: (same.get(k, 0) / n, n) for k, n in total.items()}


# ──────────────────── Driver ────────────────────
def compute_arrangement_metrics(
    generated_sites: pd.DataFrame,
    reference_sites: pd.DataFrame,
    reference_counts: pd.Series,
    n_generated_seqs: int,
    n_reference_seqs: int,
    seq_len: int = 200,
    top_k: int = ARRANGEMENT_TOP_K,
    pthresh: float = ARRANGEMENT_PTHRESH,
    spacing_bin_size: int = SPACING_BIN_SIZE,
    orientation_max_dist: int = ORIENTATION_MAX_DIST,
    max_hits_per_seq: Optional[int] = MAX_HITS_PER_SEQ,
) -> Dict[str, float]:
   
    motifs = select_top_motifs(reference_counts, top_k=top_k)

   
    gen_uncapped = prepare_hits(generated_sites, motifs, pthresh=pthresh,
                                max_hits_per_seq=None)
    gen_hits = prepare_hits(generated_sites, motifs, pthresh=pthresh,
                            max_hits_per_seq=max_hits_per_seq)
    ref_hits = prepare_hits(reference_sites, motifs, pthresh=pthresh,
                            max_hits_per_seq=max_hits_per_seq)

    out: Dict[str, float] = {k: float("nan") for k in ARRANGEMENT_METRIC_KEYS}
    out["motif_arrangement_n_motifs"] = float(len(motifs))
    out["motif_hits_per_seq_filtered"] = (
        float(len(gen_uncapped) / n_generated_seqs) if n_generated_seqs else float("nan")
    )

    if len(gen_hits) == 0 or len(ref_hits) == 0 or len(motifs) < 2:
        return out

    # 1. Pairwise co-occurrence
    gen_co = cooccurrence_vector(gen_hits, motifs, n_generated_seqs)
    ref_co = cooccurrence_vector(ref_hits, motifs, n_reference_seqs)
    if len(gen_co) > 1 and np.std(gen_co) > 0 and np.std(ref_co) > 0:
        rho, _ = spearmanr(ref_co, gen_co)
        out["motif_cooccur_spearman"] = float(rho)

    # 2. Inter-motif spacing
    gen_spacing = spacing_histogram(gen_hits, seq_len, spacing_bin_size)
    ref_spacing = spacing_histogram(ref_hits, seq_len, spacing_bin_size)
    out["motif_spacing_jsd"] = jensen_shannon(ref_spacing, gen_spacing)
    out["motif_n_pairs_used"] = float(gen_spacing.sum())

    # 3. Relative orientation, per motif pair
    gen_pref = orientation_preference(gen_hits, orientation_max_dist)
    ref_pref = orientation_preference(ref_hits, orientation_max_dist)
    shared = [
        k for k in gen_pref
        if k in ref_pref
        and gen_pref[k][1] >= ORIENTATION_MIN_OBS
        and ref_pref[k][1] >= ORIENTATION_MIN_OBS
    ]
    out["motif_orientation_n_pairs"] = float(len(shared))
    if len(shared) >= 5:
        g = np.array([gen_pref[k][0] for k in shared])
        r = np.array([ref_pref[k][0] for k in shared])
        if np.std(g) > 0 and np.std(r) > 0:
            rho_o, _ = spearmanr(r, g)
            out["motif_orientation_spearman"] = float(rho_o)

    return out


# ============================================================================
# Diversity (Hamming, Levenshtein, Shannon) and GC content
# ============================================================================

def hamming_distance(seq1: str, seq2: str) -> int:
    """
    Calculate Hamming distance between two sequences of equal length.

    Args:
        seq1: First DNA sequence
        seq2: Second DNA sequence

    Returns:
        distance: Number of differing positions
    """
    if len(seq1) != len(seq2):
        raise ValueError(f"Sequences must have equal length. Got {len(seq1)} and {len(seq2)}")

    return sum(c1 != c2 for c1, c2 in zip(seq1, seq2))


def calculate_diversity(
    seqs: List[str],
    max_comparisons: Optional[int] = None,
    sample_seed: int = 42
) -> Dict[str, float]:
    """
    Calculate sequence diversity using pairwise edit distances.
    Following Ctrl-DNA implementation from baseoptimizer.py

    Args:
        seqs: List of DNA sequences (all must have same length)
        max_comparisons: Maximum number of pairwise comparisons to compute.
                        If None or >= n*(n-1)/2, compute all pairs.
                        If specified, randomly sample pairs for efficiency.
        sample_seed: Random seed for sampling pairs (if max_comparisons is set)

    Returns:
        dict: {
            'diversity_median': Median pairwise distance,
            'diversity_mean': Mean pairwise distance,
            'diversity_std': Std dev of pairwise distances,
            'diversity_min': Minimum pairwise distance,
            'diversity_max': Maximum pairwise distance,
            'n_comparisons': Number of pairwise comparisons made
        }
    """
    if len(seqs) < 2:
        return {
            'diversity_median': 0.0,
            'diversity_mean': 0.0,
            'diversity_std': 0.0,
            'diversity_min': 0.0,
            'diversity_max': 0.0,
            'n_comparisons': 0
        }

    # Check if all sequences have same length
    seq_lengths = [len(s) for s in seqs]
    if len(set(seq_lengths)) > 1:
        raise ValueError(f"All sequences must have same length. Found lengths: {set(seq_lengths)}")

    # Determine number of comparisons
    n_seqs = len(seqs)
    total_pairs = n_seqs * (n_seqs - 1) // 2

    if max_comparisons is None or max_comparisons >= total_pairs:
        # Compute all pairwise distances
        distances = [
            hamming_distance(s1, s2)
            for s1, s2 in itertools.combinations(seqs, 2)
        ]
        n_comparisons = total_pairs
    else:
        # Sample random pairs for efficiency
        np.random.seed(sample_seed)
        all_pairs = list(itertools.combinations(range(n_seqs), 2))
        sampled_indices = np.random.choice(len(all_pairs), size=max_comparisons, replace=False)
        sampled_pairs = [all_pairs[i] for i in sampled_indices]

        distances = [
            hamming_distance(seqs[i], seqs[j])
            for i, j in sampled_pairs
        ]
        n_comparisons = max_comparisons

    # Calculate statistics
    distances = np.array(distances)

    return {
        'diversity_median': float(np.median(distances)),
        'diversity_mean': float(np.mean(distances)),
        'diversity_std': float(np.std(distances)),
        'diversity_min': float(np.min(distances)),
        'diversity_max': float(np.max(distances)),
        'n_comparisons': n_comparisons
    }


def calculate_levenshtein_diversity(
    seqs: List[str],
    max_comparisons: Optional[int] = 10000,
    sample_seed: int = 42
) -> Dict[str, float]:
    """
    Calculate sequence diversity using pairwise Levenshtein (edit) distances.

    Unlike Hamming distance, Levenshtein also accounts for insertions and
    deletions, making it more informative for comparing generated sequences.

    Args:
        seqs: List of DNA sequences
        max_comparisons: Max pairwise comparisons. If None or >= total, compute all.
        sample_seed: Random seed for pair sampling

    Returns:
        dict with levenshtein_{mean, median, std, min, max, n_comparisons}
    """
    distance = lev.distance if lev is not None else edit_distance

    if len(seqs) < 2:
        return {
            'levenshtein_mean': 0.0,
            'levenshtein_median': 0.0,
            'levenshtein_std': 0.0,
            'levenshtein_min': 0.0,
            'levenshtein_max': 0.0,
            'levenshtein_n_comparisons': 0
        }

    n_seqs = len(seqs)
    total_pairs = n_seqs * (n_seqs - 1) // 2

    if max_comparisons is None or max_comparisons >= total_pairs:
        distances = [
            distance(s1, s2)
            for s1, s2 in itertools.combinations(seqs, 2)
        ]
        n_comparisons = total_pairs
    else:
        np.random.seed(sample_seed)
        all_pairs = list(itertools.combinations(range(n_seqs), 2))
        sampled_indices = np.random.choice(len(all_pairs), size=max_comparisons, replace=False)
        sampled_pairs = [all_pairs[i] for i in sampled_indices]
        distances = [
            distance(seqs[i], seqs[j])
            for i, j in sampled_pairs
        ]
        n_comparisons = max_comparisons

    distances = np.array(distances)
    return {
        'levenshtein_mean': float(np.mean(distances)),
        'levenshtein_median': float(np.median(distances)),
        'levenshtein_std': float(np.std(distances)),
        'levenshtein_min': float(np.min(distances)),
        'levenshtein_max': float(np.max(distances)),
        'levenshtein_n_comparisons': n_comparisons
    }


def calculate_shannon_diversity(sequences: List[str]) -> float:
    """Calculate mean per-position Shannon entropy (bits) of the generated sequences."""
    from scipy.stats import entropy
    if not sequences:
        return np.nan

    lengths = [len(s) for s in sequences]
    min_len = min(lengths)
    sequences = [s[:min_len] for s in sequences]

    seq_matrix = [list(s) for s in sequences]
    df_pos = pd.DataFrame(seq_matrix)

    position_entropies = []
    for col in df_pos.columns:
        value_counts = df_pos[col].value_counts()
        probs = value_counts / len(sequences)
        pos_entropy = entropy(probs, base=2)
        position_entropies.append(pos_entropy)

    return float(np.mean(position_entropies))


def calculate_gc_content(seqs: List[str]) -> Dict[str, float]:
    """
    Calculate GC content (fraction of G + C bases) for a list of DNA sequences.

    Args:
        seqs: List of DNA sequences (ACGT characters)

    Returns:
        dict with gc_{mean, median, std, min, max} as fractions in [0, 1]
    """
    gc_fractions = []
    for seq in seqs:
        seq_upper = seq.upper()
        gc_count = seq_upper.count('G') + seq_upper.count('C')
        total = len(seq_upper)
        gc_fractions.append(gc_count / total if total > 0 else 0.0)

    gc_arr = np.array(gc_fractions)
    return {
        'gc_mean': float(np.mean(gc_arr)),
        'gc_median': float(np.median(gc_arr)),
        'gc_std': float(np.std(gc_arr)),
        'gc_min': float(np.min(gc_arr)),
        'gc_max': float(np.max(gc_arr)),
    }


# ============================================================================
# Log-likelihood
# ============================================================================

def calculate_log_likelihood(
    seqs: List[str],
    diffusion_model,
    num_steps: int = 128,
    n_samples: int = 1,
    device='cuda'
) -> np.ndarray:
    """
    Calculate approximated log-likelihood using pretrained diffusion model.

    Args:
        seqs: List of DNA sequences
        diffusion_model: Pretrained diffusion model
        num_steps: Number of diffusion steps for ELBO calculation
        n_samples: Number of samples for ELBO estimation
        device: Device to run on

    Returns:
        log_likelihood: Array of shape [n_seqs] with log-likelihood values
    """
    diffusion_model.eval()

    # Tokenize sequences
    tokens = dataloader_encode_CFG.batch_dna_tokenize(seqs)
    tokens = torch.tensor(tokens).long().to(device)

    # Calculate likelihood using model's method
    with torch.no_grad():
        log_likelihood = diffusion_model.get_likelihood(
            tokens,
            num_steps=num_steps,
            n_samples=n_samples
        )

    return log_likelihood.detach().cpu().numpy()


# ============================================================================
# Embeddings and Frechet distance (FBD)
# ============================================================================

def pool_embedding(x: torch.Tensor) -> torch.Tensor:
    """Convert a trunk output tensor to one vector per sequence."""
    if x.ndim == 2:
        return x
    if x.ndim == 3:
        return x.mean(dim=-1)
    reduce_dims = tuple(range(2, x.ndim))
    return x.mean(dim=reduce_dims)


@torch.no_grad()
def embed_sequences(
    seqs: List[str],
    model,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Embed sequences with a gReLU oracle trunk (`model.model.embedding`), mean-pooled."""
    model.eval()
    model.model = model.model.to(device)
    embeddings = []

    for start in range(0, len(seqs), batch_size):
        batch = seqs[start:start+batch_size]
        onehot = strings_to_one_hot(batch, add_batch_axis=True).to(device)
        trunk = model.model.embedding(onehot)
        pooled = pool_embedding(trunk).detach().cpu().numpy()
        embeddings.append(pooled.astype(np.float64, copy=False))

    return np.concatenate(embeddings, axis=0)


def fbd_stats(emb: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    mu = emb.mean(axis=0)
    sigma = np.cov(emb, rowvar=False)
    if sigma.ndim == 0:
        sigma = np.array([[float(sigma)]])
    sigma = sigma + np.eye(sigma.shape[0]) * eps
    return mu, sigma


def frechet_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    from scipy.linalg import sqrtm
    mu_x, sig_x = fbd_stats(x, eps)
    mu_y, sig_y = fbd_stats(y, eps)
    diff = mu_x - mu_y
    covmean = sqrtm(sig_x @ sig_y)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    value = diff @ diff + np.trace(sig_x + sig_y - 2.0 * covmean)
    return float(np.maximum(value, 0.0))


def summarize_distances(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    ref_mu = ref.mean(axis=0)
    test_mu = test.mean(axis=0)
    centered = np.linalg.norm(test - ref_mu[None, :], axis=1)
    return {
        "mean_embedding_l2_to_ref_mean": float(centered.mean()),
        "median_embedding_l2_to_ref_mean": float(np.median(centered)),
        "ref_cov_trace": float(np.trace(np.cov(ref, rowvar=False))),
        "test_cov_trace": float(np.trace(np.cov(test, rowvar=False))),
        "mean_shift_l2": float(np.linalg.norm(test_mu - ref_mu)),
    }


# ============================================================================
# Nucleotide-Transformer-v2 embedding space
# ============================================================================

NT_MODELS = {
    "ntv2-50m":  "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
    "ntv2-100m": "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
    "ntv2-250m": "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species",
    "ntv2-500m": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
}
NTV2_DEFAULT_MODEL = "ntv2-500m"   # weights already in the shared local HF cache
NTV2_METRIC_KEYS = (
    'fbd_ntv2_embedding',
    'ntv2_mean_shift_l2',
    'ntv2_mean_embedding_l2_to_ref_mean',
    'ntv2_median_embedding_l2_to_ref_mean',
    'ntv2_ref_cov_trace',
    'ntv2_test_cov_trace',
)
_NTV2_CACHE = {}


def get_ntv2_model(model_key: str = NTV2_DEFAULT_MODEL, device: str = 'cuda'):
    """Load (and process-cache) an NTv2 tokenizer + model."""
    key = (model_key, device)
    if key in _NTV2_CACHE:
        return _NTV2_CACHE[key]

    from transformers import AutoTokenizer, AutoModelForMaskedLM

    repo = NT_MODELS[model_key]
    print(f"  Loading {model_key} ({repo})...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
        model = AutoModelForMaskedLM.from_pretrained(repo, trust_remote_code=True)
    except Exception as e:
        # Compute nodes may have no network; fall back to the local HF cache.
        print(f"  [WARN] hub load failed ({e}); retrying with local_files_only=True")
        tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True,
                                                  local_files_only=True)
        model = AutoModelForMaskedLM.from_pretrained(repo, trust_remote_code=True,
                                                     local_files_only=True)

    model = model.to(device).eval()
    _NTV2_CACHE[key] = (tokenizer, model)
    return tokenizer, model


@torch.no_grad()
def embed_sequences_ntv2(
    seqs: List[str],
    model_key: str = NTV2_DEFAULT_MODEL,
    device: str = 'cuda',
    batch_size: int = 32,
    layer: int = -1
) -> np.ndarray:
    """Per-sequence embedding = masked mean over the last hidden state."""
    tokenizer, model = get_ntv2_model(model_key=model_key, device=device)

    max_len = int(getattr(tokenizer, "model_max_length", 1000) or 1000)
    out = []
    for i in range(0, len(seqs), batch_size):
        batch = list(seqs[i:i + batch_size])
        enc = tokenizer.batch_encode_plus(
            batch, return_tensors="pt",
            padding="longest", truncation=True, max_length=max_len,
        )
        ids = enc["input_ids"].to(device)
        attn = (ids != tokenizer.pad_token_id)
        torch_outs = model(ids, attention_mask=attn, output_hidden_states=True)
        hidden = torch_outs["hidden_states"][layer]        # [B, T, D]
        mask = attn.unsqueeze(-1).float()                  # [B, T, 1]
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64, copy=False)


# ============================================================================
# AlphaGenome cross-oracle (shared by the Gosai and CATLAS oracles)
# ============================================================================

from oracles.architectures.alphagenome_head import MPRAHead3  # noqa: E402,F401


_ALPHAGENOME_CACHE = {}


def load_alphagenome_oracle(ckpt_path: str, weights_path: str, device: str = 'cuda'):
    """
    Build (trunk, head) from a fine-tuned AlphaGenome checkpoint. Process-cached.

    n_tasks is read from the checkpoint (3 for Gosai, 204 for CATLAS).
    Raises FileNotFoundError if a file is missing.
    """
    key = (os.path.abspath(ckpt_path), os.path.abspath(weights_path), str(device))
    if key in _ALPHAGENOME_CACHE:
        return _ALPHAGENOME_CACHE[key]
    for path, what in ((ckpt_path, 'checkpoint'), (weights_path, 'trunk weights')):
        if not os.path.exists(path):
            raise FileNotFoundError(f"AlphaGenome {what} not found: {path}")

    from alphagenome_pytorch import AlphaGenome
    from alphagenome_pytorch.extensions.finetuning.transfer import load_trunk, remove_all_heads

    print(f"Loading AlphaGenome oracle from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = AlphaGenome()
    model = load_trunk(model, weights_path, exclude_heads=True)
    model = remove_all_heads(model)
    if ckpt.get('encoder') is not None:       # full fine-tune: restore the encoder
        model.encoder.load_state_dict(ckpt['encoder'])
    model = model.to(device).eval()
    head = MPRAHead3(n_positions=ckpt['n_positions'], hidden_size=ckpt['hidden_size'],
                     dropout=ckpt['dropout'], n_tasks=ckpt.get('n_tasks', 3))
    head.load_state_dict(ckpt['head'])
    head = head.to(device).eval()
    _ALPHAGENOME_CACHE[key] = (model, head)
    return model, head


@torch.no_grad()
def predict_alphagenome(seqs: List[str], model, head, device: str = 'cuda',
                        batch_size: int = 256) -> np.ndarray:
    """
    Raw head outputs [n_seqs, n_tasks] for 200 bp sequences (no padding needed:
    the encoder maps 200 bp to 2 positions).
    """
    from contextlib import nullcontext
    from alphagenome_pytorch.extensions.finetuning.utils import sequence_to_onehot

    dev = torch.device(device)
    ctx = torch.autocast('cuda', dtype=torch.bfloat16) if dev.type == 'cuda' else nullcontext()
    out = []
    for i in range(0, len(seqs), batch_size):
        onehot = np.stack([sequence_to_onehot(s).astype(np.float32)
                           for s in seqs[i:i + batch_size]])
        x = torch.from_numpy(onehot).to(dev)                    # (B, L, 4)
        organism = torch.zeros(x.shape[0], dtype=torch.long, device=dev)
        with ctx:
            enc = model(x, organism, encoder_only=True)['encoder_output']
            # encoder_only returns NCL (B, 1536, n_pos). The head needs NLC; without
            # the transpose it silently returns wrong numbers.
            assert enc.shape[1] == 1536, (
                f"expected NCL (B, 1536, n_pos) from encoder_only, got {tuple(enc.shape)}")
            pred = head(enc.transpose(1, 2).contiguous())
        out.append(pred.float().cpu())
    return torch.cat(out).numpy()
