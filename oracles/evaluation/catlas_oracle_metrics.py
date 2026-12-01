from __future__ import annotations

import numpy as np

N_TASKS = 204


IMMUNE_CELL_NAMES = ['CD8T', 'CD4T', 'NKT', 'NaiveT',
                     'MemoryB', 'PlasmaB', 'Macrophage', 'Mast']
IMMUNE_INDICES = [3, 4, 5, 6, 65, 64, 54, 70] 

SANITY_AUROC = 0.80


def resolve_tags(tag_arg):
    """'both' -> ['best', 'last']; anything else -> a single-element list."""
    return ["best", "last"] if tag_arg == "both" else [tag_arg]


def rank_auroc(scores: np.ndarray, labels: np.ndarray) -> float:

    n_pos = float(labels.sum())
    n_neg = float(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(labels), dtype=np.float64)
    ranks[order] = np.arange(1, len(labels) + 1, dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        k = i
        while k + 1 < len(s_sorted) and s_sorted[k + 1] == s_sorted[i]:
            k += 1
        if k > i:                                    # average the tied block's ranks
            ranks[order[i:k + 1]] = (i + k + 2) / 2.0
        i = k + 1
    return (ranks[labels > 0].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (AUPRC) for one task. NaN when the task has no positive."""
    n_pos = float(labels.sum())
    if n_pos == 0:
        return np.nan
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / n_pos)


def per_task_auroc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """AUROC per column. scores/labels: (N, T) -> (T,), NaN where undefined."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    return np.array([rank_auroc(scores[:, j], labels[:, j])
                     for j in range(labels.shape[1])])


def per_task_auprc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Average precision per column. scores/labels: (N, T) -> (T,)."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    return np.array([average_precision(scores[:, j], labels[:, j])
                     for j in range(labels.shape[1])])


def summary_row(auroc: np.ndarray, auprc: np.ndarray, **extra) -> dict:
    """Build the shared result row: 204-track means, 8-immune means, per-cell AUROC."""
    row = dict(extra)
    row.update({
        "auroc_mean_204": float(np.nanmean(auroc)),
        "auprc_mean_204": float(np.nanmean(auprc)),
        "auroc_mean_immune8": float(np.nanmean([auroc[i] for i in IMMUNE_INDICES])),
        "auprc_mean_immune8": float(np.nanmean([auprc[i] for i in IMMUNE_INDICES])),
    })
    for cell, idx in zip(IMMUNE_CELL_NAMES, IMMUNE_INDICES):
        row[f"auroc_{cell}"] = float(auroc[idx])
        row[f"auprc_{cell}"] = float(auprc[idx])
    return row


def print_row(label: str, row: dict, auroc: np.ndarray, auprc: np.ndarray) -> None:
    print(f"[{label}] AUROC 204-mean={row['auroc_mean_204']:.4f} | "
          f"8-immune mean={row['auroc_mean_immune8']:.4f} | "
          f"AUPRC 204-mean={row['auprc_mean_204']:.4f}")
    for cell, idx in zip(IMMUNE_CELL_NAMES, IMMUNE_INDICES):
        print(f"    {cell:<12} AUROC={auroc[idx]:.4f}  AUPRC={auprc[idx]:.4f}")


def print_tag_comparison(rows: list, names: list, which_the_benchmark_uses: str,
                         where_to_change: str) -> None:
    """Print the best-vs-last spread per oracle, and the caveat about what is live."""
    print("\n'best' vs 'last' per oracle (8-immune AUROC):")
    for name in names:
        got = [r for r in rows if r["oracle"] == name]
        if len(got) < 2:
            continue
        for r in sorted(got, key=lambda r: r["ckpt_tag"]):
            print(f"  {name:<8} {r['ckpt_tag']:<5} {r['auroc_mean_immune8']:.4f}"
                  f"  ({r['ckpt']})")
        delta = (max(r["auroc_mean_immune8"] for r in got)
                 - min(r["auroc_mean_immune8"] for r in got))
        print(f"  {name:<8} spread {delta:.4f}")
    print(f"\nNOTE the benchmark scores with '{which_the_benchmark_uses}' regardless of "
          f"what wins here ({where_to_change}). To switch, change that -- do not just "
          f"read this table.")
