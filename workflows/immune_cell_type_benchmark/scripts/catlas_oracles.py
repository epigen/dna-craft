"""Shared CATLAS oracle loaders for the immune design benchmark.
"""

import os
from functools import lru_cache


@lru_cache(maxsize=4)
def load_oracle_ckpt(ckpt_path, device='cuda'):
    """Load a local gReLU CATLAS oracle checkpoint (204 binary accessibility heads)."""
    from grelu.lightning import LightningModel

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"CATLAS oracle checkpoint not found: {ckpt_path}\n"
            f"Train it with oracles/training_scripts/train_enformer_catlas.py, or check "
            f"tasks.immune_cell.{{design,eval}}_oracle in config/config.yaml and "
            f"oracles/registry.py."
        )
    model = LightningModel.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval()
    if hasattr(model, 'train_params') and isinstance(model.train_params, dict):
        model.train_params['logger'] = None
    return model


def load_design_oracle(ckpt_path, device='cuda'):
    """The oracle that guides design. Never use this to score results."""
    print(f"[catlas_oracles] DESIGN oracle: {ckpt_path}")
    return load_oracle_ckpt(ckpt_path, device)


def load_eval_oracle(ckpt_path, device='cuda'):
    """The held-out oracle that scores results. Never use this to guide design."""
    print(f"[catlas_oracles] EVAL oracle: {ckpt_path}")
    return load_oracle_ckpt(ckpt_path, device)


@lru_cache(maxsize=1)
def load_hf_oracle(repo_id='Genentech/human-atac-catlas-model', device='cuda'):
    """The pretrained hub oracle. It saw both halves, so it is a reference scorer only."""
    import grelu.resources

    print(f"[catlas_oracles] HF reference oracle: {repo_id}")
    model = grelu.resources.load_model(repo_id=repo_id)
    model.eval()
    return model
