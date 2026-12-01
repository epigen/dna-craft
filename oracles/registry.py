"""One place that names every oracle checkpoint the benchmarks use.

Layout: oracles/checkpoints/<architecture>/<dataset>/<split>/<file>.
Paths are pinned on purpose. A retrain writes to <split>/new_runs/ and changes
nothing here until someone edits this table (and the workflow configs).

Run ids from training (W&B / Lightning), kept for traceability:
  enformer gosai  -> uqg438v4      enformer catlas -> n5iba2jc
  borzoi gosai    -> ne3uscsh      borzoi catlas   -> g740ar16
"""
from pathlib import Path

ORACLES_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = ORACLES_DIR / 'checkpoints'
ALPHAGENOME_WEIGHTS = ORACLES_DIR / 'architectures' / 'pretrained_weights' / 'model_fold_0.safetensors'

# (architecture, dataset, split) -> file name inside checkpoints/<arch>/<dataset>/<split>/
PINNED = {
    ('enformer', 'gosai', 'design'): 'epoch=7-step=2872.ckpt',    # best val; guides design
    ('enformer', 'gosai', 'eval'): 'epoch=8-step=3231.ckpt',      # best val; scores designs
    ('enformer', 'gosai', 'full'): 'epoch=14-step=9705.ckpt',     # best val; minGap_gosai
    ('enformer', 'catlas', 'design'): 'epoch=6-step=3836.ckpt',   # best val; guides design
    ('enformer', 'catlas', 'eval'): 'epoch=7-step=4384.ckpt',     # best val; scores designs
    ('enformer', 'catlas', 'full'): 'epoch=0-step=986.ckpt',      # best val; not used by the benchmark
    # Release selection. Historical published Gosai Borzoi scores used last.ckpt.
    ('borzoi', 'gosai', 'eval'): 'epoch=3-step=720.ckpt',
    ('borzoi', 'catlas', 'eval'): 'epoch=1-step=548.ckpt',        # best val
    ('alphagenome', 'gosai', 'eval'): 'best.pt',                  # full fine-tune, epoch 5
    ('alphagenome', 'catlas', 'eval'): 'best.pt',                 # full fine-tune, epoch 2
}


def checkpoint(architecture: str, dataset: str, split: str) -> Path:
    """Absolute path of the pinned checkpoint for one oracle."""
    key = (architecture, dataset, split)
    if key not in PINNED:
        raise KeyError(f"No pinned oracle for {key}. Known: {sorted(PINNED)}")
    return CHECKPOINTS_DIR / architecture / dataset / split / PINNED[key]
