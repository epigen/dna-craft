import itertools
import math
import warnings
from dataclasses import dataclass

import hydra.utils
import lightning as L
import numpy as np 
import torch
import torch.nn.functional as F 
import torchmetrics
from torch import Tensor
from tqdm.auto import tqdm

import dataloader_encode_CFG
import models
import noise_schedule
import utils
#import oracle
from scipy.stats import wasserstein_distance, pearsonr

LOG2 = math.log(2)
LOGGER = utils.get_logger(__name__)

def _sample_categorical(categorical_probs):
  gumbel_norm = (1e-10 - (torch.rand_like(categorical_probs) + 1e-10).log())
  return (categorical_probs / gumbel_norm).argmax(dim=-1)


def _unsqueeze(x, reference):
  return x.view(
    * x.shape,
    * ((1,) * (len(reference.shape) - len(x.shape))))

@dataclass
class Loss:
  loss: torch.FloatTensor
  nlls: torch.FloatTensor
  token_mask: torch.FloatTensor

class NLL(torchmetrics.aggregation.MeanMetric):
  pass
class BPD(NLL):
  def compute(self) -> Tensor:
    """Computes the bits per dimension.

    Returns:
      bpd
    """
    return self.mean_value / self.weight / LOG2
class Perplexity(NLL):
  def compute(self) -> Tensor:
    """Computes the Perplexity.

    Returns:
     Perplexity
    """
    return torch.exp(self.mean_value / self.weight)

class Diffusion(L.LightningModule):
  def __init__(
    self,
    config,
    eval=False):
    super().__init__()
    self.save_hyperparameters()
    self.config = config

    # for CFG
    self.cfg = self.config.guidance.cfg
    self.num_classes = self.config.guidance.get('num_classes', 2) # 2 or 8
    self.null_class = self.num_classes # null class index will be num_classes + 1
    self.guidance_scale = self.config.guidance.get('guidance_scale', 1.0)
    self.guidance_type = self.config.guidance.get('type', 'species') # 'species' or 'class' i.e. enhnacer class
    self.cond_dropout = self.config.guidance.get('cond_dropout', 0.2)
    self.gamma = self.config.guidance.get('gamma', 0.0) 

    self.vocab_size = 5
    self.pad_token_id = 4
    self.mask_index = self.vocab_size
    self.vocab_size += 1
    self.sampler = self.config.sampling.predictor
    self.antithetic_sampling = self.config.training.antithetic_sampling
    self.importance_sampling = self.config.training.importance_sampling
    self.change_of_variables = self.config.training.change_of_variables
    self.parameterization = self.config.parameterization

    if self.config.model.type == 'cnn':
      self.backbone = models.dnaconv.CNNModel(
        self.config.model,
        alphabet_size=self.vocab_size,
        num_cls=self.num_classes + 1,
        cfg_enabled=self.cfg)
    elif self.config.model.type == 'ddit':
      self.backbone = models.dnaddit.create_transformer_model(
         self.config.model,
         vocab_size=self.vocab_size, 
         num_cls=self.num_classes + 1)
    elif self.config.model.type == 'dimamba':
      self.backbone = models.dimamba.DiMamba(
         self.config, 
         vocab_size=self.vocab_size, 
         pad_token_id=self.pad_token_id)
    else:
      raise ValueError(
        f'Unknown backbone: {self.config.model.type}')

    self.T = self.config.T
    self.subs_masking = self.config.subs_masking

    self.softplus = torch.nn.Softplus()
    # metrics are automatically reset at end of epoch
    metrics = torchmetrics.MetricCollection({
      'nll': NLL(),
      'bpd': BPD(),
      'ppl': Perplexity(),
    })
    metrics.set_dtype(torch.float64)
    self.train_metrics = metrics.clone(prefix='train/')
    self.valid_metrics = metrics.clone(prefix='val/')
    self.test_metrics = metrics.clone(prefix='test/')

    # Subset metrics for speices class
    self.human_val_metrics = metrics.clone(prefix='val_human/')
    self.mouse_val_metrics = metrics.clone(prefix='val_mouse/')
    
    # Class-specific metrics for 8 enhancer classes
    self.class_names = {0: 'CA', 1: 'CA-CTCF', 2: 'CA-H3K4me3', 3: 'CA-TF', 
                        4: 'PLS', 5: 'TF', 6: 'dELS', 7: 'pELS'}
    self.class_val_metrics = torch.nn.ModuleDict({
        f'class_{i}': metrics.clone(prefix=f'val_{self.class_names[i]}/')
        for i in range(self.num_classes)
    })
    
    if self.guidance_type == 'combined_class':
      self.combined_class_names = {0: "CTCF", 1: "Enhancers", 2: "Open_chromatin",3: "Poised",4: "Promoters"}
      self.combined_class_val_metrics = torch.nn.ModuleDict({
          f'class_{i}': metrics.clone(prefix=f'val_{self.combined_class_names[i]}/')
          for i in range(self.num_classes)
      })

    # generative perplexity
    self.gen_ppl_metric = Perplexity()
    self.noise = noise_schedule.get_noise(self.config,
                                          dtype=self.dtype)
    if self.config.training.ema > 0:
      self.ema = models.ema.ExponentialMovingAverage(
        itertools.chain(self.backbone.parameters(),
                        self.noise.parameters()),
        decay=self.config.training.ema)
    else:
      self.ema = None
    
    self.lr = self.config.optim.lr
    self.sampling_eps = self.config.training.sampling_eps
    self.time_conditioning = self.config.time_conditioning
    self.neg_infinity = -1000000.0
    self._validate_configuration()

  
  def _validate_configuration(self):
    if self.config.get('diffusion', 'absorbing_state') != 'absorbing_state' or self.subs_masking:
      raise ValueError('Only absorbing_state diffusion with subs_masking=false is implemented.')
    if self.config.model.type == 'cnn' and self.config.model.get('clean_data', False):
      raise ValueError('Diffusion CNN training requires model.clean_data=false.')
    if self.parameterization != 'subs' or self.T != 0:
      raise ValueError("Only continuous-time SUBS training is implemented (parameterization=subs, T=0).")
    if self.change_of_variables and self.importance_sampling:
      raise ValueError("change_of_variables and importance_sampling cannot both be enabled.")
    if (self.change_of_variables or self.importance_sampling) and self.config.noise.type not in ('linear', 'loglinear'):
      raise ValueError("Importance sampling/change of variables require linear or loglinear noise.")
    if not 0 <= self.cond_dropout <= 1 or not 0 < self.sampling_eps < 1:
      raise ValueError("cond_dropout must be in [0, 1] and sampling_eps in (0, 1).")

  def on_load_checkpoint(self, checkpoint):
    if self.ema:
      if 'ema' not in checkpoint:
        raise ValueError("EMA is enabled but this checkpoint has no EMA state; use the matching training configuration.")
      self.ema.load_state_dict(checkpoint['ema'])
    if checkpoint.get('training_data_state_version') != 1 and checkpoint.get('global_step', 0):
      warnings.warn("Legacy checkpoint has no resumable sampler state; the current epoch's data may be replayed.")

  def on_save_checkpoint(self, checkpoint):
    if self.ema:
      checkpoint['ema'] = self.ema.state_dict()
    checkpoint['training_data_state_version'] = 1
    loader = self.trainer.train_dataloader
    if loader is not None and isinstance(loader.sampler, dataloader_encode_CFG.ResumableDistributedSampler):
      checkpoint['training_sampler'] = loader.sampler.state_dict()

  def on_train_start(self):
    if self.ema:
      self.ema.move_shadow_params_to_device(self.device)
    sampler = self.trainer.train_dataloader.sampler
    if isinstance(sampler, dataloader_encode_CFG.ResumableDistributedSampler):
      if sampler.num_replicas != self.trainer.world_size:
        raise ValueError("Configured device count does not match Lightning's actual world size.")
      sampler.rank = self.trainer.global_rank

  def on_train_batch_start(self, batch, batch_idx):
    sampler = self.trainer.train_dataloader.sampler
    if isinstance(sampler, dataloader_encode_CFG.ResumableDistributedSampler):
      # DataLoader can prefetch; count only batches actually given to training.
      sampler.consumed += len(batch['seqs'])

  def optimizer_step(self, *args, **kwargs):
    super().optimizer_step(*args, **kwargs)
    if self.ema:
      self.ema.update(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters()))

  def _subs_parameterization(self, logits, xt):
    logits[:, :, self.mask_index] += self.neg_infinity
    logits = logits - torch.logsumexp(logits, dim=-1,
                                      keepdim=True)
    if xt.ndim > 2 and xt.shape[-1] == self.vocab_size:
      # this is for finetuning setting when the input is one-hot encoded or probs
      xt = xt.argmax(dim=-1)
    unmasked_indices = (xt != self.mask_index)
    logits[unmasked_indices] = self.neg_infinity
    logits[unmasked_indices, xt[unmasked_indices]] = 0
    return logits

  def _process_sigma(self, sigma):
    if sigma is None:
      assert self.parameterization == 'ar'
      return sigma
    if sigma.ndim > 1:
      sigma = sigma.squeeze(-1)
    if not self.time_conditioning:
      sigma = torch.zeros_like(sigma)
    assert sigma.ndim == 1, sigma.shape
    return sigma
    
  def _x0_argmax_onehot(self, x0_scores):
      """MAP-decode x0 to a [B, L, 4] ACGT one-hot the oracle can accept.

      The argmax MUST be restricted to the 4 base columns. Taking it over the
      full 6-token vocab lets PAD (index 4) win -- mask is at -1e6 so it cannot,
      but PAD carries a live logit -- and `one_hot(4, num_classes=4)` then
      raises. Slicing first makes the failure impossible rather than unlikely.
      """
      return torch.nn.functional.one_hot(
          torch.argmax(x0_scores[:, :, :4], dim=2), num_classes=4)

  def _resolve_on_off_indices(self, n_tasks):
      """(on_indices, off_indices) for the current task, as plain int lists."""
      if self.config.smc.catlas:
        return (list(self.config.smc.catlas_on_indices),
                list(self.config.smc.catlas_off_indices))
      target_idx = int(self.config.smc.target_class)  # e.g., 0 for HepG2
      return [target_idx], [i for i in range(3) if i != target_idx]

  def compute_mingap_reward(self, r):
      """Specificity reward, dispatched on `config.smc.reward_type`.

        mingap            ON - max(OFF)                 (hard max, the original)
        mingap_logsumexp  ON - logsumexp(OFF)           (smooth max)

      The logsumexp form is what DNA-CRAFT already optimises
      (general_mcts_MinGap.compute_specificity) and what the results table
      reports as `minGap_logsumexp_mean`
      (benchmark_metrics.calculate_specificity_logsumexp). The hard max is
      non-smooth: its gradient is a straight-through pick of a single
      off-target, which makes the CG/TDS guidance signal needlessly noisy.

      ON is the mean over on-target tasks; for the ENCODE/gosai path that is a
      single cell line, so the mean is a no-op there.

      For CATLAS: reads on/off indices from config.smc.catlas_on_indices
      and config.smc.catlas_off_indices so that each immune cell type
      can be targeted independently.
      """
      r = r.squeeze(-1)  # [batch_size, N_tasks]

      if r.ndim == 1:
          return r
      if r.shape[-1] == 1:
          return r.squeeze(-1)

      on_idx, off_idx = self._resolve_on_off_indices(r.shape[-1])
      on_vals = torch.mean(r[:, on_idx], dim=1)          # [batch_size]
      off_vals = torch.stack([r[:, j] for j in off_idx], dim=1)  # [batch_size, n_off]

      # .get with a default, not attribute access: omegaconf runs in struct mode,
      # so a missing key RAISES rather than falling back -- and getattr's default
      # does not help. Older configs (catlas, immune) have no reward_type and must
      # keep their existing hard-max behaviour.
      reward_type = self.config.smc.get('reward_type', 'mingap')
      if reward_type == 'mingap_logsumexp':
        return on_vals - torch.logsumexp(off_vals, dim=1)
      elif reward_type == 'mingap':
        return on_vals - torch.max(off_vals, dim=1)[0]
      raise ValueError(
          f"unknown config.smc.reward_type={reward_type!r}; "
          f"expected 'mingap' or 'mingap_logsumexp'")

  def forward(self, x, sigma, cond=None): # Add class here
    """Returns log score."""
    sigma = self._process_sigma(sigma) # remove extra dims
    if cond is not None and self.cfg:
      if cond.ndim > 1:
        cond = cond.squeeze(-1) # remove extra dims
      with torch.autocast(device_type=x.device.type, enabled=False):
        logits = self.backbone(x, sigma, cond) 
    else:
      with torch.autocast(device_type=x.device.type, enabled=False):
        logits = self.backbone(x, sigma) # No conditioning for CFG

    if self.parameterization == 'subs':
      return self._subs_parameterization(logits=logits,xt=x)
    
    return logits

  def _compute_loss(self, batch, prefix):
    if 'attention_mask' in batch:
      attention_mask = batch['attention_mask']
    else:
      attention_mask = None
    
    cond = None
    if self.cfg:
      if 'clss' in batch:
        cond = batch['clss']
      else:
        raise RuntimeError( f"Conditioning clss not found in batch.")
      
    losses = self._loss(batch['seqs'], attention_mask, cond=cond)
    loss = losses.loss

    if prefix == 'val' and 'clss' in batch:
      seqs = batch['seqs']  # [batch_size, seq_len]
      clss = batch['clss']  # [batch_size, 1]
      
      if self.guidance_type == 'species':   
        # Class 0: Human
        human_mask = (clss == 0)
        human_mask = human_mask.reshape(-1)
        if human_mask.sum().item() > 0:
            losses_human = self._loss(seqs[human_mask], attention_mask[human_mask] if attention_mask is not None else None, clss[human_mask])
            # self.val_human_ppl.update(losses_human.nlls, losses_human.token_mask)
            # self.val_human_bpd.update(losses_human.nlls, losses_human.token_mask)
            self.human_val_metrics.update(losses_human.nlls, losses_human.token_mask)

        # Class 3: Mouse homologous
        mouse_mask = (clss == 1)
        mouse_mask = mouse_mask.reshape(-1)
        if mouse_mask.sum().item() > 0:
            losses_mouse = self._loss(seqs[mouse_mask], attention_mask[mouse_mask] if attention_mask is not None else None, clss[mouse_mask])
            # self.val_mouse_ppl.update(losses_mouse.nlls, losses_mouse.token_mask)
            # self.val_mouse_bpd.update(losses_mouse.nlls, losses_mouse.token_mask)
            self.mouse_val_metrics.update(losses_mouse.nlls, losses_mouse.token_mask)
        
      # Class-specific metrics for 8 enhancer classes
      elif self.guidance_type == 'class':
        # Enhancer class-specific metrics (8 classes)
            for class_idx in range(self.num_classes):
                class_mask = (clss == class_idx).reshape(-1)
                if class_mask.sum().item() > 0:
                    losses_class = self._loss(seqs[class_mask],
                                             attention_mask[class_mask] if attention_mask is not None else None,
                                             clss[class_mask])
                    self.class_val_metrics[f'class_{class_idx}'].update(
                        losses_class.nlls, losses_class.token_mask)
      # Combined class-specific metrics for 5 classes
      elif self.guidance_type == 'combined_class':
        # Combined class-specific metrics (5 classes)
        for class_idx in range(self.num_classes):
            class_mask = (clss == class_idx).reshape(-1)
            if class_mask.sum().item() > 0:
                losses_class = self._loss(seqs[class_mask],
                                          attention_mask[class_mask] if attention_mask is not None else None,
                                          clss[class_mask])
                self.combined_class_val_metrics[f'class_{class_idx}'].update(
                    losses_class.nlls, losses_class.token_mask)
    

    if prefix == 'train':
      self.train_metrics.update(losses.nlls, losses.token_mask)
      metrics = self.train_metrics
    elif prefix == 'val':
      self.valid_metrics.update(losses.nlls, losses.token_mask)
      metrics = self.valid_metrics
    elif prefix == 'test':
      self.test_metrics.update(losses.nlls, losses.token_mask)
      metrics = self.test_metrics
    else:
      raise ValueError(f'Invalid prefix: {prefix}')

    self.log_dict(metrics,
                  on_step=False,
                  on_epoch=True,
                  sync_dist=True)
    return loss

  def on_train_epoch_start(self):
    self.backbone.train()
    self.noise.train()

  def training_step(self, batch, batch_idx):
    loss = self._compute_loss(batch, prefix='train')
    self.log(name='trainer/loss',
             value=loss.item(),
             on_step=True,
             on_epoch=False,
             sync_dist=True)
    return loss

  def _subset_validation_metrics(self):
    if self.guidance_type == 'species':
      return [self.human_val_metrics, self.mouse_val_metrics]
    if self.guidance_type == 'class':
      return list(self.class_val_metrics.values())
    return list(self.combined_class_val_metrics.values())

  def on_validation_epoch_start(self):
    for metrics in self._subset_validation_metrics():
      metrics.reset()
      # A rank may see no examples of a rare class. Initialize its zero-weight
      # contribution so all ranks can participate in metric synchronization.
      metrics.update(0.0, 0.0)
    if self.ema:
      self.ema.move_shadow_params_to_device(self.device)
      self.ema.store(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters()))
      self.ema.copy_to(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters()))
    self.backbone.eval()
    self.noise.eval()
    assert self.valid_metrics.nll.mean_value == 0
    assert self.valid_metrics.nll.weight == 0

  def validation_step(self, batch, batch_idx):
    loss = self._compute_loss(batch, prefix='val')
    return loss

  def on_validation_epoch_end(self): # Add cls related validation here
    if self.ema:
      self.ema.restore(
        itertools.chain(self.backbone.parameters(),
                        self.noise.parameters()))
      
    # All ranks compute every collection, including ranks with no local examples.
    # Filtering after synchronization avoids deadlocks for rare classes in DDP.
    for metrics in self._subset_validation_metrics():
      count = metrics.nll.weight.clone()
      if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
      if count == 0:
        metrics.reset()
        continue
      values = metrics.compute()
      finite = {key: value for key, value in values.items() if torch.isfinite(value)}
      if finite:
        self.log_dict(finite, on_step=False, on_epoch=True, sync_dist=True)
      metrics.reset()

  def configure_optimizers(self):
    # TODO(yair): Lightning currently giving this warning when using `fp16`:
    #  "Detected call of `lr_scheduler.step()` before `optimizer.step()`. "
    #  Not clear if this is a problem or not.
    #  See: https://github.com/Lightning-AI/pytorch-lightning/issues/5558
    optimizer = torch.optim.AdamW(
      itertools.chain(self.backbone.parameters(),
                      self.noise.parameters()),
      lr=self.config.optim.lr,
      betas=(self.config.optim.beta1,
             self.config.optim.beta2),
      eps=self.config.optim.eps,
      weight_decay=self.config.optim.weight_decay)

    scheduler = hydra.utils.instantiate(
      self.config.lr_scheduler, optimizer=optimizer)
    scheduler_dict = {
      'scheduler': scheduler,
      'interval': 'step',
      'monitor': 'val/loss',
      'name': 'trainer/lr',
    }
    return [optimizer], [scheduler_dict]

  def q_xt(self, x, move_chance):
    """Computes the noisy sample xt.

    Args:
      x: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length), input. 
      move_chance: float torch.Tensor with shape (batch_size, 1).
    """
    move_indices = torch.rand(
      * x.shape, device=x.device) < move_chance
    xt = torch.where(move_indices, self.mask_index, x)
    return xt

  def _sample_prior(self, *batch_dims):
    return self.mask_index * torch.ones(
      * batch_dims, dtype=torch.int64)

  def _ddpm_caching_update(self, x, t, dt, p_x0=None):
    assert self.config.noise.type == 'loglinear'
    sigma_t, _ = self.noise(t)
    if t.ndim > 1:
      t = t.squeeze(-1)
    assert t.ndim == 1
    move_chance_t = t[:, None, None]
    move_chance_s = (t - dt)[:, None, None]
    assert move_chance_t.ndim == 3, move_chance_t.shape
    if p_x0 is None:
      p_x0 = self.forward(x, sigma_t).exp()
    
    assert move_chance_t.ndim == p_x0.ndim
    q_xs = p_x0 * (move_chance_t - move_chance_s)
    q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
    _x = _sample_categorical(q_xs)
    
    copy_flag = (x != self.mask_index).to(x.dtype)
    return p_x0, copy_flag * x + (1 - copy_flag) * _x

  def _ddpm_update(self, xt, t, dt,cond=None, gamma: float = 1.0, return_process=False):
    # Get noise levels for current and next timestep
    sigma_t, _ = self.noise(t)
    sigma_s, _ = self.noise(t - dt)
    if sigma_t.ndim > 1:
      sigma_t = sigma_t.squeeze(-1)
    if sigma_s.ndim > 1:
      sigma_s = sigma_s.squeeze(-1)
    assert sigma_t.ndim == 1, sigma_t.shape
    assert sigma_s.ndim == 1, sigma_s.shape

    # Calculate masking probabilities
    move_chance_t = 1 - torch.exp(-sigma_t) # t
    move_chance_s = 1 - torch.exp(-sigma_s)
    move_chance_t = move_chance_t[:, None, None]
    move_chance_s = move_chance_s[:, None, None]

    # Get model predictions
    unet_conditioning = sigma_t 
    if self.cfg and cond is not None: # If CFG is enabled and cond is provided
      # CFG compute conditioned and unconditioned logits
      if gamma ==0.0: # sample unconditionally
        mask_cond = (torch.ones_like(cond) * self.null_class)
        log_p_x0_uncond = self.forward(xt, unet_conditioning, cond=mask_cond)
        log_p_x0_cond = None
      elif gamma == 1.0: # sample conditionally
        log_p_x0_cond = self.forward(xt, unet_conditioning, cond=cond)
        log_p_x0_uncond = None
      else: # CFG sampling
        log_p_x0_cond = self.forward(xt, unet_conditioning, cond=cond)
        mask_cond = (torch.ones_like(cond) * self.null_class) # Maybe check device
        log_p_x0_uncond = self.forward(xt, unet_conditioning, cond=mask_cond)

      # Compute (weighted) posterior
      if (log_p_x0_cond is None # gamma == 0.0
          or log_p_x0_uncond is None): # gamma == 1.0
        log_p_x0 = log_p_x0_cond if log_p_x0_uncond is None else log_p_x0_uncond
        x_theta = log_p_x0.exp()
      else:
        log_p_x0 = (gamma * log_p_x0_cond + (1-gamma) * log_p_x0_uncond) 
        x_theta = log_p_x0.softmax(dim=-1) 
    else:  # Original (training, single forward)
      log_p_x0 = self.forward(xt, unet_conditioning)
      x_theta = log_p_x0.exp()

    assert move_chance_t.ndim == log_p_x0.ndim

    # Caluculate sampling probabilities
    q_xs = x_theta * (move_chance_t - move_chance_s) 
    q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
    q_xs /= move_chance_t

    # Sample new tokens where masked: It uses the gumbel-softmax trick for categorical sampling
    xs = _sample_categorical(q_xs)

    # Only update masked positions, keep unmasked positions the same
    copy_flag = (xt != self.mask_index).to(torch.bool)
    q_xs[copy_flag] = 0.0
    q_xs[copy_flag, xt[copy_flag]] = 1.0
    xs = torch.where(copy_flag, xt, xs)
    
    return xs

  @torch.no_grad()
  def _sample(self, num_steps=None, eps=1e-5, eval_sp_size=None, cond=None, gamma=None, sequence_length=None):
    """
    Generate samples from the model with optional CFG.
    
    Args:
        num_steps: Number of denoising steps
        eps: Minimum time value
        eval_sp_size: Batch size
        cond: Conditioning labels (optional)
        gamma: CFG guidance scale; defaults to guidance.gamma
    """
    # Omitted CFG strength follows guidance.gamma; explicit zero stays unconditional.
    if gamma is None:
        gamma = self.gamma
    
    # Set batch size for generation
    if eval_sp_size is None:
      batch_size_per_gpu = self.config.loader.eval_batch_size
    else:
      batch_size_per_gpu = eval_sp_size

    # Add CFG based conditional generation here
    if self.cfg:
      if cond is None:
          # Fallback to config if no argument passed
          cond_val = self.config.guidance.condition
          cond = (torch.ones(batch_size_per_gpu, device=self.device) * cond_val).to(torch.long)
      elif isinstance(cond, int):
          # Handle integer input by broadcasting
          cond = torch.full((batch_size_per_gpu,), cond, device=self.device, dtype=torch.long)
      # If cond is already a Tensor, we keep it as is
    else:
      cond = None

    if num_steps is None:
      num_steps = self.config.sampling.steps
    # Start with fully masked sequence
    
    if sequence_length is None:
      sequence_length = self.config.model.length
    
    
    x = self._sample_prior(batch_size_per_gpu, sequence_length).to(self.device)
    # Create sequence of timesteps from 1 to eps
    timesteps = torch.linspace(1, eps, num_steps + 1, device=self.device)
    dt = (1 - eps) / num_steps
    p_x0_cache = None

    pbar = tqdm(range(num_steps),desc='Sampling',leave=False)
    # Iteratively denoise the sequence
    for i in pbar:
      t = timesteps[i] * torch.ones(x.shape[0], 1, device=self.device)
      if self.sampler == 'ddpm':
        x = self._ddpm_update(x, t, dt, cond, gamma)
      elif self.sampler == 'ddpm_cache':
        p_x0_cache, x_next = self._ddpm_caching_update(x, t, dt, p_x0=p_x0_cache)
        if (not torch.allclose(x_next, x) or self.time_conditioning):
          p_x0_cache = None
        x = x_next
      else:
        x = self._analytic_update(x, t, dt)

    # Optional final noise removal step: True in our case
    if self.config.sampling.noise_removal:
      t = timesteps[-1] * torch.ones(x.shape[0], 1,
                                     device=self.device)
      if self.sampler == 'analytic':
        x = self._denoiser_update(x, t)
      else:
        unet_conditioning = self.noise(t)[0]
        logits = self._get_cfg_logits(x, unet_conditioning, cond, gamma)
        x = logits[:, :, :-1].argmax(dim=-1)
    return x
  
  @torch.no_grad()
  def _ddpm_update_controlled_SMC(self, x, t, dt, reward_model, alpha = 1.0, cond=None, gamma=0.0):

    sigma_t, _ = self.noise(t) # computes  current noise levels
    sigma_s, _ = self.noise(t - dt) # computes previous noise levels
    if sigma_t.ndim > 1:
      sigma_t = sigma_t.squeeze(-1)
    if sigma_s.ndim > 1:
      sigma_s = sigma_s.squeeze(-1)
    assert sigma_t.ndim == 1, sigma_t.shape
    assert sigma_s.ndim == 1, sigma_s.shape
    move_chance_t = 1 - torch.exp(-sigma_t) # Calculate move chance (prob of unmasking) for current timestep
    move_chance_s = 1 - torch.exp(-sigma_s)
    move_chance_t = move_chance_t[:, None, None]
    move_chance_s = move_chance_s[:, None, None]
    unet_conditioning = sigma_t
    
    # NEW: Fetch CFG probabilities instead of raw forward
    if self.cfg:
        p_x0 = self._get_cfg_logits(x, unet_conditioning, cond=cond, gamma=gamma)
    else:
        p_x0 = self.forward(x, unet_conditioning).exp()
        
    assert move_chance_t.ndim == p_x0.ndim
    q_xs = p_x0 * (move_chance_t - move_chance_s) # Calculate the sampling probabilities
    q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
    copy_flag = (x != self.mask_index).to(x.dtype)
    sample = copy_flag * x + (1 - copy_flag) * _sample_categorical(q_xs) # Sample new tokens using Gumbel-softmax trick
    '''
    Calcualte exp(v_{t-1}(x_{t-1})/alpha)
    '''
    # NEW: Numerator CFG awareness
    if self.cfg:
        expected_x0_probs = self._get_cfg_logits(sample, sigma_s, cond=cond, gamma=gamma)
    else:
        expected_x0_probs = self.forward(sample, sigma_s) # for the new sample, predicts the denoised sequence
    expected_x0_onehot = self._x0_argmax_onehot(expected_x0_probs)
    reward_num = self.compute_mingap_reward(reward_model(expected_x0_onehot.float().transpose(1, 2))).detach() # Predict the reward for step t-1
    '''
    Calcualte exp(v_{t}(x_{t})/alpha)
    '''
    # The denominator is the parent value v_t(x_t), at the parent noise level.
    if self.cfg:
        expected_x0_probs = self._get_cfg_logits(x, sigma_t, cond=cond, gamma=gamma)
    else:
        expected_x0_probs = self.forward(x, sigma_t)
    expected_x0_onehot = self._x0_argmax_onehot(expected_x0_probs)
    reward_den = self.compute_mingap_reward(reward_model(expected_x0_onehot.float().transpose(1, 2))).detach() # Predict the reward for step t
  
    # Importance weighting: softmax of the log weight (v_{t-1}(x_{t-1}) - v_t(x_t))/alpha.
    # Algebraically identical to ratio/ratio.sum(), but it cannot overflow before
    # the normalisation does its job.
    log_w = (1.0 / alpha) * (reward_num - reward_den)
    weights = torch.softmax(log_w.float(), dim=0).detach().cpu().numpy()
    weights = weights / weights.sum()
    final_sample_indices = np.random.choice(reward_num.shape[0], reward_num.shape[0], p=weights) # Resampling the batch according to the computed weights
    return sample[final_sample_indices]
  
  # Used by TDS (_ddpm_update_finetune_controlled_TDS): gradient of the MinGap reward
  # w.r.t. the one-hot input. Keep it even though the CG sampler was removed.
  def compute_gradient_CG(self, x_onehot, x, reward_model, sigma_s, cond=None, gamma=0.0):
    x_onehot.requires_grad_(True)
    
    # NEW: Handle CFG for the continuous gradient pass
    if self.cfg:
        if gamma == 0.0 or cond is None:
            # Pure unconditional
            mask_cond = torch.ones(x.shape[0], device=self.device, dtype=torch.long) * self.null_class
            expected_x0 = self.forward(x_onehot, sigma_s, cond=mask_cond)
        else:
            # CFG Logit mixing
            log_p_cond = self.forward(x_onehot, sigma_s, cond=cond)
            mask_cond = torch.ones(x.shape[0], device=self.device, dtype=torch.long) * self.null_class
            log_p_uncond = self.forward(x_onehot, sigma_s, cond=mask_cond)
            expected_x0 = gamma * log_p_cond + (1 - gamma) * log_p_uncond
    else:
        expected_x0 = self.forward(x_onehot, sigma_s)

    soft_x0 = F.softmax(expected_x0[:, :, :4], dim=-1) # to adjust for padding and mask token
    scores = self.compute_mingap_reward(reward_model(soft_x0.float().transpose(1, 2)))
    scores = scores.sum()
    scores.backward()
    x_grad = x_onehot.grad.clone()
    return x_grad

  def _ddpm_update_finetune_controlled_TDS(self, x, t, dt, reward_model, alpha = 1.0, guidance_scale=1000, cond=None, gamma=0.0):
    # SMC with the twisted proposal

    sigma_t, _ = self.noise(t)
    sigma_s, _ = self.noise(t - dt)
    if sigma_t.ndim > 1:
      sigma_t = sigma_t.squeeze(-1)
    if sigma_s.ndim > 1:
      sigma_s = sigma_s.squeeze(-1)
    assert sigma_t.ndim == 1, sigma_t.shape
    assert sigma_s.ndim == 1, sigma_s.shape
    move_chance_t = 1 - torch.exp(-sigma_t)
    move_chance_s = 1 - torch.exp(-sigma_s)
    move_chance_t = move_chance_t[:, None, None]
    move_chance_s = move_chance_s[:, None, None]
    unet_conditioning = sigma_t
    
    # NEW: Fetch CFG probabilities instead of raw forward
    if self.cfg:
        p_x0 = self._get_cfg_logits(x, unet_conditioning, cond=cond, gamma=gamma)
    else:
        p_x0 = self.forward(x, unet_conditioning).exp()
        
    assert move_chance_t.ndim == p_x0.ndim
    q_xs = p_x0 * (move_chance_t - move_chance_s) 
    # Keep the untwisted transition for the exact importance correction below.
    q_base = q_xs.clone()
    q_base[:, :, self.mask_index] = move_chance_s[:, :, 0]
    x_onehot = F.one_hot(x, num_classes=6).float()

    # Pass cond and gamma to gradient computer
    x_grad = self.compute_gradient_CG(x_onehot, x, reward_model, sigma_s, cond=cond, gamma=gamma)
    guidance = guidance_scale * (x_grad - x_grad[:, :, self.mask_index][:, :, None])

    # Tilt only the four bases and preserve the noise schedule's unmask mass.
    # Log-space normalization avoids overflow at large guidance scales.
    guided_base_probs = torch.softmax(
        p_x0[:, :, :4].log() + guidance[:, :, :4], dim=-1)
    q_xs = torch.zeros_like(q_base)
    q_xs[:, :, :4] = guided_base_probs * (move_chance_t - move_chance_s)
    q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]

    _x = _sample_categorical(q_xs)
    copy_flag = (x != self.mask_index).to(x.dtype)
    sample = copy_flag * x + (1 - copy_flag) * _x

    selected = _x.unsqueeze(-1)
    log_q = (q_xs.gather(2, selected).squeeze(-1).log()
             - q_xs.sum(dim=-1).log())
    log_base = (q_base.gather(2, selected).squeeze(-1).log()
                - q_base.sum(dim=-1).log())
    # Already-unmasked positions are copied deterministically, not sampled.
    log_prob_multiplier = torch.where(
        x == self.mask_index, log_q - log_base, torch.zeros_like(log_q))
    '''
    Calculate exp(v_{t-1}(x_{t-1})/alpha)
    '''
    # NEW: Numerator CFG awareness
    if self.cfg:
        expected_x0_probs = self._get_cfg_logits(sample, sigma_s, cond=cond, gamma=gamma)
    else:
        expected_x0_probs = self.forward(sample, sigma_s)
    expected_x0_onehot = self._x0_argmax_onehot(expected_x0_probs)
    reward_num = self.compute_mingap_reward(reward_model(expected_x0_onehot.float().transpose(1, 2))).detach()

    '''
    Calculate exp(v_{t}(x_{t})/alpha)
    '''
    # The denominator is the parent value v_t(x_t), at the parent noise level.
    if self.cfg:
        expected_x0_probs = self._get_cfg_logits(x, sigma_t, cond=cond, gamma=gamma)
    else:
        expected_x0_probs = self.forward(x, sigma_t)
    expected_x0_onehot = self._x0_argmax_onehot(expected_x0_probs)
    reward_den = self.compute_mingap_reward(reward_model(expected_x0_onehot.float().transpose(1, 2))).detach()

    log_w = (1.0 / alpha) * (reward_num - reward_den) - log_prob_multiplier.sum(dim=-1)
    log_w = torch.nan_to_num(log_w, nan=-float('inf'),
                             posinf=float('inf'), neginf=-float('inf'))
    if not torch.isfinite(log_w).any():
      log_w = torch.zeros_like(log_w)  # every particle degenerate -> uniform
    weights = torch.softmax(log_w.float(), dim=0).detach().cpu().numpy()
    weights = weights / weights.sum()
    final_sample_indices = np.random.choice(reward_num.shape[0], reward_num.shape[0], p=weights)

    return sample[final_sample_indices]
  
  @torch.no_grad()
  def controlled_sample_SMC(self, reward_model, alpha, num_steps=None, eps=1e-5, eval_sp_size=None, cond=None, gamma=None):
    """Generate samples from the model."""
    # Omitted CFG strength follows guidance.gamma; explicit zero stays unconditional.
    if gamma is None:
        gamma = self.gamma
    if eval_sp_size is None:
      batch_size_per_gpu = self.config.loader.eval_batch_size
    else:
      batch_size_per_gpu = eval_sp_size

    if self.cfg:
      if cond is None or gamma == 0.0:
          warnings.warn(
              f"cfg=True but sampling UNCONDITIONALLY (cond={cond}, gamma={gamma}). "
              f"Pass cond=<class index> and gamma>0 to use the conditional prior.",
              RuntimeWarning, stacklevel=2)
      if cond is None:
          # Default to null class (unconditional) if no condition is provided
          cond = torch.full((batch_size_per_gpu,), self.null_class, device=self.device, dtype=torch.long)
      elif isinstance(cond, int):
          # Handle single integer input by broadcasting to batch
          cond = torch.full((batch_size_per_gpu,), cond, device=self.device, dtype=torch.long)
    else:
      cond = None
    # ---------------------------------------


    if num_steps is None:
      num_steps = self.config.sampling.steps
    x = self._sample_prior(batch_size_per_gpu, self.config.model.length).to(self.device) 
    timesteps = torch.linspace(1, eps, num_steps + 1, device=self.device)
    dt = (1 - eps) / num_steps
    p_x0_cache = None

    for i in range(num_steps):
      t = timesteps[i] * torch.ones(
        x.shape[0], 1, device=self.device)
      if self.sampler == 'ddpm':
        x  = self._ddpm_update_controlled_SMC(x, t, dt, reward_model, alpha, cond=cond, gamma=gamma)

    if self.config.sampling.noise_removal:
      t = timesteps[-1] * torch.ones(x.shape[0], 1,
                                     device=self.device)
      
      unet_conditioning = self.noise(t)[0]
      logits = self._get_cfg_logits(x, unet_conditioning, cond, gamma)
      x = logits[:, :, :-1].argmax(dim=-1)
    return x

  def controlled_sample_TDS(self, reward_model, alpha, guidance_scale, num_steps=None, eps=1e-5, eval_sp_size=None, cond=None, gamma=None):
    """Generate samples from the model."""
    # Omitted CFG strength follows guidance.gamma; explicit zero stays unconditional.
    if gamma is None:
        gamma = self.gamma
    if eval_sp_size is None:
      batch_size_per_gpu = self.config.loader.eval_batch_size
    else:
      batch_size_per_gpu = eval_sp_size

    if self.cfg:
      if cond is None or gamma == 0.0:
          warnings.warn(
              f"cfg=True but sampling UNCONDITIONALLY (cond={cond}, gamma={gamma}). "
              f"Pass cond=<class index> and gamma>0 to use the conditional prior.",
              RuntimeWarning, stacklevel=2)
      if cond is None:
          # Default to null class (unconditional) if no condition is provided
          cond = torch.full((batch_size_per_gpu,), self.null_class, device=self.device, dtype=torch.long)
      elif isinstance(cond, int):
          # Handle single integer input by broadcasting to batch
          cond = torch.full((batch_size_per_gpu,), cond, device=self.device, dtype=torch.long)
    else:
      cond = None
    # ---------------------------------------


    if num_steps is None:
      num_steps = self.config.sampling.steps
    x = self._sample_prior(
      batch_size_per_gpu,
      self.config.model.length).to(self.device)
    timesteps = torch.linspace(
      1, eps, num_steps + 1, device=self.device)
    dt = (1 - eps) / num_steps
    p_x0_cache = None

    for i in range(num_steps):
      t = timesteps[i] * torch.ones(
        x.shape[0], 1, device=self.device)
      if self.sampler == 'ddpm':
        x  = self._ddpm_update_finetune_controlled_TDS(x, t, dt, reward_model,alpha, guidance_scale, cond=cond, gamma=gamma)
      else:
        x = self._analytic_update(x, t, dt)

    if self.config.sampling.noise_removal:
      t = timesteps[-1] * torch.ones(x.shape[0], 1,
                                     device=self.device)
      if self.sampler == 'analytic':
        x = self._denoiser_update(x, t)
      else:
        unet_conditioning = self.noise(t)[0]
        logits = self._get_cfg_logits(x, unet_conditioning, cond, gamma)
        x = logits[:, :, :-1].argmax(dim=-1)
    return x

  @torch.no_grad()
  def get_likelihood(self, x0, num_steps=None, eps=1e-5, n_samples=1):
    """Compute the likelihood of a sequence under the model.
    x0: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length)
    """
    if num_steps is None:
      num_steps = self.config.sampling.steps
    timesteps = torch.linspace(
      1, eps, num_steps + 1, device=self.device) # t=0 is clean data
    dt = (1 - eps) / num_steps
    log_p_sample_list = []
    for _ in range(n_samples):
      log_p_at_time_list = []
      for i in range(num_steps):
        t = timesteps[i] * torch.ones(
          x0.shape[0], 1, device=self.device)
        sigma_t, _ = self.noise(t)
        sigma_s, _ = self.noise(t - dt)
        if sigma_t.ndim > 1:
          sigma_t = sigma_t.squeeze(-1)
        if sigma_s.ndim > 1:
          sigma_s = sigma_s.squeeze(-1)
        assert sigma_t.ndim == 1, sigma_t.shape
        assert sigma_s.ndim == 1, sigma_s.shape
        move_chance_t = 1 - torch.exp(-sigma_t) # (1-eps)*t
        move_chance_s = 1 - torch.exp(-sigma_s)
        move_chance_t = move_chance_t[:, None] # [bsz, 1]
        move_chance_s = move_chance_s[:, None]
        unet_conditioning = sigma_t # [bsz]
        multiplier = (move_chance_t - move_chance_s)/move_chance_t # [bsz, 1]
        xt = self.q_xt(x0, move_chance_t) # [bsz, seq_len]
        # log prob, already apply subs parametrization (unmasked token remains unchanged)
        model_output = self.forward(xt, unet_conditioning) # [bsz, seq_len, vocab_size]
        # take the log prob of the token that corresponds to x0
        log_p_x0 = model_output.gather(-1, x0[..., None]).squeeze(-1) # [bsz, seq_len]
        log_p_x0 = log_p_x0 * multiplier
        log_p_at_time_list.append(log_p_x0)
      log_p_x0 = torch.stack(log_p_at_time_list, dim=0).sum(dim=0) # [bsz, seq_len]
      log_p_sample_list.append(log_p_x0.sum(dim=-1))
    log_p_sample = torch.stack(log_p_sample_list, dim=0).mean(dim=0)
    return log_p_sample

  def get_score(self, x, sigma):
    model_output = self.forward(x, sigma)
    if self.parameterization == 'subs':
      
      log_k = - torch.log(torch.expm1(sigma)).squeeze(-1)
      assert log_k.ndim == 1
      
      masked_score = model_output + log_k[:, None, None]
      masked_score[:, :, self.mask_index] = 0

      unmasked_score = self.neg_infinity * torch.ones_like(
        model_output)
      unmasked_score = torch.scatter(
        unmasked_score,
        -1,
        x[..., None],
        torch.zeros_like(unmasked_score[..., :1]))
      unmasked_score[:, :, self.mask_index] = - (
        log_k[:, None] * torch.ones_like(x))
      
      masked_indices = (x == self.mask_index).to(
        model_output.dtype)[:, :, None]
      model_output = (
        masked_score * masked_indices
        + unmasked_score * (1 - masked_indices))
    return model_output.exp()

  def _staggered_score(self, score, dsigma):
    score = score.clone()
    extra_const = (1 - dsigma.exp()) * score.sum(dim=-1)
    score *= dsigma.exp()[:, None]
    score[..., self.mask_index] += extra_const
    return score

  def _analytic_update(self, x, t, step_size):
    curr_sigma, _ = self.noise(t)
    next_sigma, _ = self.noise(t - step_size)
    dsigma = curr_sigma - next_sigma
    score = self.get_score(x, curr_sigma)
    stag_score = self._staggered_score(score, dsigma)
    probs = stag_score * self._transp_transition(x, dsigma)
    return _sample_categorical(probs)

  def _denoiser_update(self, x, t):
    sigma, _ = self.noise(t)
    score = self.get_score(x, sigma)
    stag_score = self._staggered_score(score, sigma)
    probs = stag_score * self._transp_transition(x, sigma)
    probs[..., self.mask_index] = 0
    samples = _sample_categorical(probs)
    return samples

  def _transp_transition(self, i, sigma):
    sigma = _unsqueeze(sigma, reference=i[..., None])
    edge = torch.exp(-sigma) * F.one_hot(
      i, num_classes=self.vocab_size)
    edge += torch.where(i == self.mask_index,
                        1 - torch.exp(-sigma).squeeze(-1),
                        0)[..., None]
    return edge

  def _sample_t(self, n, device):
    _eps_t = torch.rand(n, device=device)
    if self.antithetic_sampling:
      # for variance reduction
      offset = torch.arange(n, device=device) / n
      _eps_t = (_eps_t / n + offset) % 1
    t = (1 - self.sampling_eps) * _eps_t + self.sampling_eps
    if self.importance_sampling:
      return self.noise.importance_sampling_transformation(t)
    return t

  def _maybe_sub_sample(self, x0, attention_mask):
    seqlen = x0.shape[1]
    if seqlen > self.config.model.length:
      raise NotImplementedError('Sub-sampling not implemented')
    elif self.parameterization == 'ar':
      input_tokens = x0[:, :-1]
      output_tokens = x0[:, 1:]
      new_attention_mask = attention_mask[:, 1:]
    else:
      input_tokens = x0
      output_tokens = None
      new_attention_mask = attention_mask
    return input_tokens, output_tokens, new_attention_mask

  def _forward_pass_diffusion(self, x0, cond=None): # class is also added here
    t = self._sample_t(x0.shape[0], x0.device)
    if self.T > 0:
      t = (t * self.T).to(torch.int)
      t = t / self.T
      t += (1 / self.T)

    if self.change_of_variables: # False
      time_conditioning = t[:, None]
      f_T = torch.log1p(- torch.exp(- self.noise.sigma_max))
      f_0 = torch.log1p(- torch.exp(- self.noise.sigma_min))
      move_chance = torch.exp(f_0 + t * (f_T - f_0))
      move_chance = move_chance[:, None]
    else:
      sigma, dsigma = self.noise(t) # total noise, rate noise
      time_conditioning = sigma[:, None]
      move_chance = 1 - torch.exp(-sigma[:, None])

    xt = self.q_xt(x0, move_chance) # q(xt|x0)
    model_output = self.forward(xt, time_conditioning, cond=cond) # Here the class is also added
    utils.print_nans(model_output, 'model_output')
    
    if self.T > 0:
      diffusion_loss = self._d3pm_loss(model_output=model_output, xt=xt, x0=x0, t=t)
      if self.parameterization == 'subs':
        reconstruction_loss = 0
      return reconstruction_loss + diffusion_loss
    
    # SUBS parameterization, continuous time.
    log_p_theta = torch.gather(input=model_output,dim=-1,index=x0[:, :, None]).squeeze(-1)
    
    if self.change_of_variables or self.importance_sampling:
      return log_p_theta * torch.log1p(- torch.exp(- self.noise.sigma_min))
    
    return - log_p_theta * (dsigma / torch.expm1(sigma))[:, None]

  def _loss(self, x0, attention_mask, cond=None): # CFG classes are added here
    (input_tokens, output_tokens, attention_mask) = self._maybe_sub_sample(x0, attention_mask)

    # CFG training: randomly dropout conditioning
    if (cond is not None and self.cfg and self.cond_dropout>0):
      cond = cond.clone()
      # Randomly mask out the conditioning for classifier-free guidance
      p = torch.bernoulli(torch.ones_like(cond) * self.cond_dropout).to(torch.bool)
      # Use a special token to indicate unconditional generation
      cond[p] = self.null_class

    loss = self._forward_pass_diffusion(input_tokens, cond=cond)
    
    if attention_mask is None:
      attention_mask = (x0 != self.pad_token_id).to(loss.dtype)
    nlls = loss * attention_mask # attention mask to ignore padding tokens
    count = attention_mask.sum() 
    
    batch_nll = nlls.sum()
    # Avoid division by zero
    if count > 0:
        token_nll = batch_nll / count
    else:
        token_nll = torch.tensor(0.0, device=loss.device)

    return Loss(loss=token_nll,nlls=nlls,token_mask=attention_mask)
  
  def _get_cfg_logits(self, x, sigma, cond, gamma):
    """Helper function to compute CFG mixed logits/probabilities."""
    # if no CFG, unconditional generation
    if not self.cfg:
      log_p_x0 = self.forward(x, sigma)
      return log_p_x0.exp()
    
    # gamma=0 or no condition: pure unconditional (single forward pass)
    if gamma == 0 or cond is None:
      null_cond = torch.ones(x.shape[0], device=self.device, dtype=torch.long) * self.null_class
      return self.forward(x, sigma, cond=null_cond).exp()

    # gamma=1.0: pure conditional (single forward pass)
    if gamma == 1.0:
      return self.forward(x, sigma, cond=cond).exp()
    
    # CFG mixing: two forward passes
    # 1. Conditional forward pass
    # CFG mixing
    # 1. conditional forwad pass 
    log_p_x0_cond = self.forward(x, sigma, cond=cond)
    
    # 2. Unconditional forward pass
    mask_cond = (torch.ones_like(cond) * self.null_class)
    log_p_x0_uncond = self.forward(x, sigma, cond=mask_cond)
    
    # 3. Mix logits with guidance scale gamma
    log_p_x0_mixed = (gamma * log_p_x0_cond + (1 - gamma) * log_p_x0_uncond)

    # 4. Softmax to get probabilities
    return log_p_x0_mixed.softmax(dim=-1)
      
  
  def batch_cached_reverse_step_with_probs(self, token_array, t, dt, batch_size, cond=None, gamma=1.0):
    """
    Like batch_cached_reverse_step but also returns sampling probabilities
    
    Returns:
        p_x0_cache: Cached predictions
        x_children: Sampled sequences [batch_size, seq_len]
        log_probs: Log probability of each sampled sequence [batch_size]
    """
    # Get noise levels
    sigma_t, _ = self.noise(t)
    sigma_s, _ = self.noise(t - dt)
    
    if sigma_t.ndim > 1:
        sigma_t = sigma_t.squeeze(-1)
    if sigma_s.ndim > 1:
        sigma_s = sigma_s.squeeze(-1)
    
    move_chance_t = 1 - torch.exp(-sigma_t)
    move_chance_s = 1 - torch.exp(-sigma_s)
    move_chance_t = move_chance_t[:, None, None]
    move_chance_s = move_chance_s[:, None, None]
    
    # Expand token_array to batch_size
    x = token_array.unsqueeze(0).expand(batch_size, -1)
    
    # Handle Condition Expansion
    if cond is not None:
        # If cond is a scalar or single item, expand it to batch size
        if cond.ndim == 0 or len(cond) == 1:
              cond_batch = cond.expand(batch_size) # [batch_size]
        else:
              cond_batch = cond # Assumes already batched
    else:
        cond_batch = None
    
    # Get model predictions
    unet_conditioning = sigma_t
    #log_p_x0 = self.forward(x, unet_conditioning)
    #p_x0 = log_p_x0.exp()
    p_x0 = self._get_cfg_logits(x, unet_conditioning, cond=cond_batch, gamma=gamma)
    
    # Calculate sampling probabilities
    q_xs = p_x0 * (move_chance_t - move_chance_s)
    q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
    q_xs /= move_chance_t
    
    # Sample using Gumbel-softmax
    gumbel_norm = (1e-10 - (torch.rand_like(q_xs) + 1e-10).log())
    sampled_indices = (q_xs / gumbel_norm).argmax(dim=-1)
    
    # Compute log probability of each sampled sequence
    # For each position, gather the probability of the sampled token
    log_probs_per_position = torch.log(q_xs + 1e-10).gather(
        dim=-1, 
        index=sampled_indices.unsqueeze(-1)
    ).squeeze(-1)  # [batch_size, seq_len]
    
    # Only consider masked positions (where tokens were actually sampled)
    mask_positions = (x == self.mask_index).float()
    
    # Sum log probabilities only for masked positions
    log_probs = (log_probs_per_position * mask_positions).sum(dim=-1)  # [batch_size]
    
    # Copy unmasked tokens
    copy_flag = (x != self.mask_index).to(torch.bool)
    x_children = torch.where(copy_flag, x, sampled_indices)
    
    return p_x0, x_children, log_probs