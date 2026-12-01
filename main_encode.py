import os
import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch

import dataloader_encode_CFG as dataloader_encode
import diffusion_encode_update_CFG as diffusion_encode
import utils
import config_utils
import wandb

from lightning.pytorch.callbacks import LearningRateMonitor

# Custom resolvers used by configs_encode/ (shared with the benchmark drivers).
config_utils.register_resolvers()


@L.pytorch.utilities.rank_zero_only
def _print_config(
  config: omegaconf.DictConfig,
  resolve: bool = True,
  save_cfg: bool = True) -> None:
  """Prints content of DictConfig using Rich library and its tree structure.
  
  Args:
    config (DictConfig): Configuration composed by Hydra.
    resolve (bool): Whether to resolve reference fields of DictConfig.
    save_cfg (bool): Whether to save the configuration tree to a file.
  """

  style = 'dim'
  tree = rich.tree.Tree('CONFIG', style=style, guide_style=style)

  fields = config.keys()
  for field in fields:
    branch = tree.add(field, style=style, guide_style=style)

    config_section = config.get(field)
    branch_content = str(config_section)
    if isinstance(config_section, omegaconf.DictConfig):
      branch_content = omegaconf.OmegaConf.to_yaml(
        config_section, resolve=resolve)

    branch.add(rich.syntax.Syntax(branch_content, 'yaml'))
  rich.print(tree)
  if save_cfg:
    with fsspec.open(
      '{}/config_tree.txt'.format(
        config.checkpointing.save_dir), 'w') as fp:
      rich.print(tree, file=fp)


def _train(config, logger):
  logger.info('Starting Training.')
  wandb_logger = False
  if config.get('wandb', None) is not None and not config.debug_mode:
    wandb_logger = L.pytorch.loggers.WandbLogger(
      config=omegaconf.OmegaConf.to_object(config),
      settings=wandb.Settings(base_url='https://api.wandb.ai'),
      ** config.wandb)

  ckpt_path = None
  if config.checkpointing.resume_from_ckpt:
    configured_path = config.checkpointing.resume_ckpt_path
    if not configured_path:
      raise ValueError("Set checkpointing.resume_ckpt_path when requesting resume.")
    ckpt_path = str(dataloader_encode.resolve_repo_path(configured_path))
    if not utils.fsspec_exists(ckpt_path):
      raise FileNotFoundError(f"Requested resume checkpoint does not exist: {ckpt_path}")

  # Lightning callbacks
  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      instance = hydra.utils.instantiate(callback)
      if wandb_logger is False and isinstance(instance, LearningRateMonitor):
        continue
      callbacks.append(instance)
  train_ds, valid_ds, test_ds = dataloader_encode.get_dataloaders_encode(config)

  model = diffusion_encode.Diffusion(
    config, 
    eval = False,
    )

  strategy = 'auto' if config.strategy == 'auto' else hydra.utils.instantiate(config.strategy)
  if (isinstance(strategy, L.pytorch.strategies.DDPStrategy)
      and config.model.type == 'ddit'):

    strategy = hydra.utils.instantiate(config.strategy, find_unused_parameters=True)

  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=strategy,
    logger=wandb_logger)
  print('Start training...')
  trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path)


@hydra.main(version_base=None, config_path='configs_encode',
            config_name='config_encode')
def main(config):
  """Main entry point for training."""
  L.seed_everything(config.seed)
  dataloader_encode.configured_world_size(config)
  _print_config(config, resolve=True, save_cfg=True)
  logger = utils.get_logger(__name__)
  if config.mode != 'train':
    raise ValueError('main_encode.py currently supports mode=train only.')
  _train(config, logger)


if __name__ == '__main__':
  main()
