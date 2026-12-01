"""Shared Hydra/OmegaConf setup for training and for the benchmark drivers.

"""
import datetime
import os
import random
import string
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = REPO_ROOT / 'configs_encode'


def register_resolvers():
    """Register the custom OmegaConf resolvers that configs_encode/ uses.

    """
    resolvers = {
        'uuid': (lambda: ''.join(random.choice(string.ascii_letters) for _ in range(10))
                 + '_' + str(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))),
        'cwd': os.getcwd,
        'repo_root': lambda: str(REPO_ROOT),
        'world_size': lambda devices, nodes: (devices if isinstance(devices, int) else len(devices)) * nodes,
        'device_count': torch.cuda.device_count,
        'eval': eval,
        'div_up': lambda x, y: (x + y - 1) // y,
    }
    for name, fn in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)


def compose_benchmark_config(overrides=(), job_name='benchmark'):
    """Compose configs_encode/config_encode.yaml for a benchmark job."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    register_resolvers()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), job_name=job_name, version_base=None):
        return compose(config_name='config_encode', overrides=list(overrides))
