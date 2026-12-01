"""Small, dependency-free helpers for benchmark provenance and exact edit distance."""

import hashlib
import json
import os
import pickle
import tempfile
from functools import lru_cache
from pathlib import Path

SCHEMA_VERSION = 2
# These statistics can be undefined for constant vectors or insufficient motif hits.
UNDEFINED_METRICS = {
    'Motif_spearman_corr', 'motif_cooccur_spearman', 'motif_spacing_jsd',
    'motif_orientation_spearman',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     default=str).encode()).hexdigest()


@lru_cache(maxsize=128)
def _file_digest(path, size, mtime_ns, ctime_ns):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def file_digest(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _file_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def evaluation_signature(config, task):
    """Bind metrics to settings, oracle contents and evaluation implementation."""
    root = Path(__file__).resolve().parent
    workflow = root / 'workflows/immune_cell_type_benchmark'
    files = [root / name for name in (
        'benchmark_integrity.py', 'benchmark_common.py', 'benchmark_metrics_catlas.py',
        'oracles/registry.py', 'oracles/architectures/alphagenome_head.py')]
    files += [workflow / 'scripts' / name for name in (
        'evaluate_sequences.py', 'extract_summary_metrics.py')]
    task_cfg = config['tasks'][task]
    ag = config['evaluation']['alphagenome']
    files += [Path(task_cfg['design_oracle']), Path(task_cfg['eval_oracle']),
              Path(ag['checkpoint']), Path(ag['trunk_weights']),
              Path(config['evaluation']['borzoi_checkpoint']),
              workflow / 'resources/catlas_data.h5ad']
    return digest({'schema': SCHEMA_VERSION, 'task': task_cfg,
                   'evaluation': config['evaluation'],
                   'files': {str(p): file_digest(p) for p in files}})


def validate_sequences(sequences, expected_count, expected_length):
    if len(sequences) != expected_count:
        raise ValueError(f'Expected {expected_count} sequences, found {len(sequences)}')
    for i, seq in enumerate(sequences):
        if not isinstance(seq, str) or len(seq) != expected_length or set(seq) - set('ACGT'):
            raise ValueError(f'Invalid DNA sequence at row {i}: expected {expected_length} ACGT bases')


def validate_metrics(metrics, required):
    import math
    for key in required:
        if key not in metrics:
            raise ValueError(f'Missing required metric: {key}')
        value = float(metrics[key])
        if math.isinf(value) or (math.isnan(value) and key not in UNDEFINED_METRICS
                                and not key.endswith('mer_pearson_corr')):
            raise ValueError(f'Required metric {key} is not finite: {value}')


def cached_embeddings(base_path, identity, compute):
    """Use a versioned, content-keyed cache; publish atomically across GPU jobs.

    Legacy unlabelled arrays are never read. A mismatched/corrupt payload is rebuilt.
    """
    import numpy as np
    path = Path(base_path)
    path = path.with_name(f'{path.stem}.{digest(identity)}.v2.pkl')
    if path.exists():
        try:
            with path.open('rb') as handle:
                payload = pickle.load(handle)
            emb = payload['embeddings']
            if (payload['identity'] == identity and emb.ndim == 2
                    and np.isfinite(emb).all()):
                return emb
        except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, AttributeError):
            pass
    emb = compute()
    if emb.ndim != 2 or not np.isfinite(emb).all():
        raise ValueError('Reference embedding calculation returned invalid values')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = handle.name
            pickle.dump({'identity': identity, 'embeddings': emb}, handle)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return emb


def edit_distance(a, b):
    """Exact unit-cost Levenshtein distance using Myers' bit-vector recurrence.

    Python integers support the full 200-bp pattern, without an optional extension.
    """
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return len(b)
    masks = {}
    for i, char in enumerate(a):
        masks[char] = masks.get(char, 0) | (1 << i)
    positive, negative, score = ~0, 0, len(a)
    high_bit = 1 << (len(a) - 1)
    for char in b:
        equal = masks.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & high_bit) - bool(minus & high_bit)
        plus = (plus << 1) | 1
        minus <<= 1
        positive = minus | ~(vertical | plus)
        negative = plus & vertical
    return score
