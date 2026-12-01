import torch
import pandas as pd
import typing
import math
import utils
import numpy as np
from pathlib import Path
from random import random

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = 'data/processed/human_mouse_enhancers_variable_len_class_homologous_splits_combined_classes.csv'
LOGGER = utils.get_logger(__name__)

PAD_TOKEN = 4
PAD_CHAR = 'P'  # Using 'P' to represent padding in DNA sequences
DNA_ALPHABET = {'A': 0, 'C': 1, 'G': 2, 'T': 3, PAD_CHAR: PAD_TOKEN, 'M': 5}  # Extended alphabet with padding and ambiguous base
INDEX_TO_DNA = {v: k for k, v in DNA_ALPHABET.items()}
lookup_array = np.array(['A', 'C', 'G', 'T', 'P', 'M'])  # Indices 0-5

STRING_COMPLEMENT_MAP = {
    "A": "T", "C": "G", "G": "C", "T": "A", "a": "t", "c": "g", "g": "c", "t": "a",
    "N": "N", "n": "n",
}


def string_reverse_complement(seq):
    """Reverse complement DNA, preserving case and unmapped characters."""
    rev_comp = ""
    for base in seq[::-1]:
        if base in STRING_COMPLEMENT_MAP:
            rev_comp += STRING_COMPLEMENT_MAP[base]
        # if bp not complement map, use the same bp
        else:
            rev_comp += base
    return rev_comp


def dna_detokenize(seq):
    return ''.join([INDEX_TO_DNA[int(i)] for i in seq])

def batch_dna_detokenize(batch_seq):
    """
    batch_seq: numpy array of shape [batch_size, seq_len]
    return: list of strings
    """
    detokenized_batch = lookup_array[batch_seq]
    detokenized_batch = [''.join(seq) for seq in detokenized_batch]
    return detokenized_batch

def dna_tokenize(seq, max_length=None, truncation=False):
    """
    Tokenize DNA sequence with optional padding and truncation.
    
    Args:
        seq: DNA sequence string
        max_length: Maximum sequence length. If None, no padding/truncation is applied.
        truncation: Whether to truncate sequences longer than max_length.
                   If False and sequence is longer than max_length, raises an error.
    
    Returns:
        List of token IDs
    """
    # Handle padding and truncation before tokenization
    if max_length is not None:
        assert max_length >= 0, "max_length should be a positive integer."
        if len(seq) < max_length:
            # Pad sequence to max_length
            seq = seq + PAD_CHAR * (max_length - len(seq))
        elif len(seq) > max_length:
            if truncation:
                # Truncate sequence to max_length
                seq = seq[:max_length]
            else:
                raise ValueError(
                    f"Sequence length {len(seq)} exceeds max_length {max_length}. "
                    f"Set truncation=True to enable truncation."
                )
    
    # Tokenize using the extended alphabet
    return [DNA_ALPHABET[c.upper()] for c in seq]

def batch_dna_tokenize(batch_seq, max_length=None, truncation=False):
    """
    batch_seq: list of strings
    max_length: optional maximum sequence length
    truncation: whether to truncate sequences longer than max_length
    return: numpy array of shape [batch_size, seq_len]
    """
    tokenized_batch = np.array([
        dna_tokenize(seq, max_length=max_length, truncation=truncation) 
        for seq in batch_seq
    ])
    return tokenized_batch

class EncodeDataset(torch.utils.data.Dataset):
    def __init__(self, data_df=None, rc_aug=False, max_length=None, truncation=True, guidance_type="combined_class"):
      """
        Args:
            data_df: DataFrame containing sequences
            rc_aug: Whether to apply reverse complement augmentation
            max_length: Maximum sequence length for padding/truncation. 
                       If None, uses the maximum sequence length in the dataset.
            truncation: Whether to truncate sequences longer than max_length.
            guidance_type: Type of guidance: Species or Sequence category
        """
      if data_df is None:
          data_df = read_training_data(DEFAULT_DATA_PATH, guidance_type)
          
      # store raw sequences for RC augmentation
      self.raw_seqs =  data_df['sequence'].tolist()
      
      # Determine max_length if not provided
      if max_length is None:
          self.max_length = max(len(seq) for seq in self.raw_seqs)
          LOGGER.info(f'Automatically determined max_length: {self.max_length}')
      else:
          self.max_length = max_length
      
      self.truncation = truncation
      self.guidance_type = guidance_type
      if self.guidance_type == 'species':
        self.clss = torch.tensor(data_df[['species_label']].to_numpy(), dtype=torch.long)
      elif self.guidance_type == 'class':
        self.clss = torch.tensor(data_df[['class_label']].to_numpy(), dtype=torch.long)
      elif self.guidance_type == 'combined_class':
        self.clss = torch.tensor(data_df[['combined_class_label']].to_numpy(), dtype=torch.long)
      # One hot encoded human and mouse labels
        
      # convert to string list for RC augmentation
      self.rc_aug = rc_aug
      LOGGER.info(f'Loaded data: {len(self.raw_seqs)} sequences, max_length: {self.max_length}, truncation: {self.truncation}, rc_aug: {self.rc_aug}')

    def __len__(self):
        return len(self.raw_seqs)

    def __getitem__(self, idx):
        raw_seq = self.raw_seqs[idx]
        
        if self.rc_aug and random() > 0.5:
          # Apply RC: reverse complement the raw sequence, then re-tokenize
          raw_seq = string_reverse_complement(raw_seq)
          
        seq_tensor = torch.tensor(dna_tokenize(raw_seq, max_length=self.max_length, truncation=self.truncation), dtype=torch.long)
        
        # Create attention mask (1 for real tokens, 0 for padding)
        # Count non-padding tokens (all tokens before first PAD_TOKEN)
        original_length = min(len(raw_seq), self.max_length)
        attention_mask = [1] * original_length + [0] * (self.max_length - original_length)
        
        return {
            'seqs': seq_tensor,
            'clss': self.clss[idx].clone(),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        }

def create_split_dataset(split_df, rc_aug=False, max_length=None, truncation=True, guidance_type="combined_class"):
    """Helper to create a dataset from a filtered DataFrame."""
    return EncodeDataset(split_df, rc_aug=rc_aug, max_length=max_length, truncation=truncation, guidance_type=guidance_type)


def resolve_repo_path(path):
    """Resolve user paths independently of Hydra's current working directory."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def read_training_data(path, guidance_type, num_classes=None):
    path = resolve_repo_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Training data not found: {path}. See README.md for download/preparation instructions or set data.path.")
    df = pd.read_csv(path)
    label_columns = {'species': ('species_label', 2), 'class': ('class_label', 8),
                     'combined_class': ('combined_class_label', 5)}
    if guidance_type not in label_columns:
        raise ValueError(f"Unsupported guidance.type: {guidance_type!r}")
    column, expected_classes = label_columns[guidance_type]
    if num_classes is not None and num_classes != expected_classes:
        raise ValueError(f"guidance.num_classes must be {expected_classes} for {guidance_type}")
    missing = {'sequence', 'split', column} - set(df.columns)
    if missing:
        raise ValueError(f"Training CSV is missing columns: {sorted(missing)}")
    if df.empty or df['split'].isna().any() or set(df['split']) != {'train', 'valid', 'test'}:
        raise ValueError("CSV split must contain nonempty train, valid and test sets, with no other values.")
    if not df['sequence'].map(lambda s: isinstance(s, str)).all() or not df['sequence'].str.fullmatch('[ACGTacgt]+').all():
        raise ValueError("Sequences must be nonempty strings containing only A, C, G and T.")
    labels = pd.to_numeric(df[column], errors='coerce')
    if labels.isna().any() or not ((labels % 1 == 0) & labels.between(0, expected_classes - 1)).all():
        raise ValueError(f"{column} must contain integer labels from 0 to {expected_classes - 1}.")
    df[column] = labels.astype('int64')
    return df


def configured_world_size(config):
    devices = config.trainer.devices
    if isinstance(devices, int):
        count = devices
    elif not isinstance(devices, str):
        count = len(devices)
    else:
        raise ValueError("Set trainer.devices to a positive count or a list of GPU indices.")
    nodes = config.trainer.num_nodes
    if count < 1 or nodes < 1:
        raise ValueError("At least one device and node are required. Obtain GPU access, or explicitly use trainer.accelerator=cpu trainer.devices=1 for tests.")
    return count * nodes


def validate_batch_sizes(config):
    world = configured_world_size(config)
    accum = config.trainer.accumulate_grad_batches
    if not isinstance(accum, int) or accum < 1:
        raise ValueError("trainer.accumulate_grad_batches must be a positive integer.")
    batch, eval_batch = config.loader.batch_size, config.loader.eval_batch_size
    if batch < 1 or batch * world * accum != config.loader.global_batch_size:
        raise ValueError("global_batch_size must equal batch_size * configured devices * num_nodes * accumulate_grad_batches.")
    if eval_batch < 1 or eval_batch * world != config.loader.eval_global_batch_size:
        raise ValueError("eval_global_batch_size must equal eval_batch_size * configured devices * num_nodes.")
    return world


def get_dataloaders_encode(config, skip_valid=False, valid_seed=None):
    world = validate_batch_sizes(config)
    rc_aug = config.loader.get('rc_aug', False)
    guidance_type = config.guidance.get('type', 'species')
    max_length = config.loader.get('max_length', config.model.length)
    truncation = config.loader.get('truncation', True)
    if max_length is None or max_length <= 0 or max_length > config.model.length:
        raise ValueError("loader.max_length must be positive and no greater than model.length.")
    full_df = read_training_data(config.data.get('path', DEFAULT_DATA_PATH), guidance_type,
                                 config.guidance.num_classes)
    if not truncation and full_df.sequence.str.len().max() > max_length:
        raise ValueError("Some sequences exceed loader.max_length; enable loader.truncation.")
    train_df, valid_df, test_df = [full_df[full_df['split'] == split].reset_index(drop=True)
                                 for split in ('train', 'valid', 'test')]

    if config.loader.testing == True: # Sample 10% of the data for quick testing
        train_df = train_df.sample(n=max(1, round(len(train_df) * 0.1)), random_state=42).reset_index(drop=True)
        valid_df = valid_df.sample(n=max(1, round(len(valid_df) * 0.1)), random_state=42).reset_index(drop=True)
        test_df = test_df.sample(n=max(1, round(len(test_df) * 0.1)), random_state=42).reset_index(drop=True)
       

    LOGGER.info(f'Train samples: {len(train_df)}')
    LOGGER.info(f'Valid samples: {len(valid_df)}')
    LOGGER.info(f'Test samples: {len(test_df)}')

    # Create split datasets with padding support
    train_set = create_split_dataset(train_df, rc_aug=rc_aug, max_length=max_length, truncation=truncation, guidance_type=guidance_type)
    valid_set = create_split_dataset(valid_df, rc_aug=False, max_length=max_length, truncation=truncation, guidance_type=guidance_type)
    test_set = create_split_dataset(test_df, rc_aug=False, max_length=max_length, truncation=truncation, guidance_type=guidance_type)

    # DataLoaders for valid and test (no shuffling since splits are fixed)
    if valid_seed is None:
        shuffle_valid = False
        generator = None
    else:
        shuffle_valid = False  
        generator = torch.Generator().manual_seed(valid_seed)

    valid_loader = torch.utils.data.DataLoader(
        valid_set,
        batch_size=config.loader.eval_batch_size,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        shuffle=shuffle_valid,
        generator=generator)
    
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=config.loader.eval_batch_size,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        shuffle=shuffle_valid,
        generator=generator)

    train_loader = ResumableDataLoader(
        train_set,
        batch_size=config.loader.batch_size,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        sampler=ResumableDistributedSampler(train_set, num_replicas=world, rank=0,
            shuffle=not config.data.streaming, seed=config.seed),
        persistent_workers=config.loader.persistent_workers and config.loader.num_workers > 0
    )

    return train_loader, None if skip_valid else valid_loader, test_loader

# Samplers adapted from: https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/fault_tolerant_sampler.py
class RandomFaultTolerantSampler(torch.utils.data.RandomSampler):

  def __init__(self, *args, generator=None, **kwargs):
    # TD [2022-07-17]: We don't force the seed to be zero. We generate random seed,
    # which should be reproducible if pl.seed_everything was called beforehand.
    # This means that changing the seed of the experiment will also change the
    # sampling order.
    if generator is None:
      seed = int(torch.empty((), dtype=torch.int64).random_().item())
      generator = torch.Generator().manual_seed(seed)
    kwargs.pop('shuffle', None)
    super().__init__(*args, generator=generator, **kwargs)
    self.counter = 0
    self.restarting = False

  def state_dict(self):
    return {'random_state': self.generator.get_state(),
            'counter': self.counter}

  def load_state_dict(self, state_dict):
    self.generator.set_state(state_dict.get('random_state'))
    self.counter = state_dict['counter']
    # self.start_counter = self.counter
    self.restarting = True

  def __iter__(self) -> typing.Iterator[int]:
    n = len(self.data_source)

    self.state = self.generator.get_state()
    indices = torch.randperm(n, generator=self.generator).tolist()

    if not self.restarting:
      self.counter = 0
    else:
      indices = indices[self.counter:]
      self.restarting = False

    for index in indices:
      self.counter += 1
      yield index

    self.counter = 0


class FaultTolerantDistributedSampler(torch.utils.data.DistributedSampler):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.counter = 0
    self.restarting = False

  def state_dict(self):
    return {'epoch': self.epoch, 'counter': self.counter}

  def load_state_dict(self, state_dict):
    self.epoch = state_dict['epoch']
    self.counter = state_dict['counter']
    self.restarting = True

  # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
  # epoch, and subsequent epoch will have very few batches.
  def __iter__(self):
    if self.shuffle:
      # deterministically shuffle based on epoch and seed
      g = torch.Generator()
      g.manual_seed(self.seed + self.epoch)
      indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
    else:
      indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

    if not self.drop_last:
      # add extra samples to make it evenly divisible
      padding_size = self.total_size - len(indices)
      if padding_size <= len(indices):
        indices += indices[:padding_size]
      else:
        indices += (indices * math.ceil(
          padding_size / len(indices)))[:padding_size]
    else:
      # remove tail of data to make it evenly divisible.
      indices = indices[:self.total_size]
    assert len(indices) == self.total_size

    # subsample
    indices = indices[self.rank:self.total_size:self.num_replicas]
    assert len(indices) == self.num_samples

    if not self.restarting:
      self.counter = 0
    else:
      indices = indices[self.counter:]
      self.restarting = False

    for index in indices:
      self.counter += 1
      yield index

    self.counter = 0



class ResumableDistributedSampler(torch.utils.data.DistributedSampler):
    """Epoch-seeded sample order with a consumed (not prefetched) offset.

    Lightning sets the epoch. The diffusion hooks set the rank after distributed
    initialization and record consumed examples before checkpoint callbacks run.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.consumed = 0

    def __iter__(self):
        return iter(list(super().__iter__())[self.consumed:])

    def set_epoch(self, epoch):
        if epoch != self.epoch:
            self.consumed = 0
        super().set_epoch(epoch)

    def state_dict(self):
        return dict(epoch=self.epoch, consumed=self.consumed, seed=self.seed,
                    num_replicas=self.num_replicas, dataset_size=len(self.dataset))

    def load_state_dict(self, state):
        if state['num_replicas'] != self.num_replicas or state['dataset_size'] != len(self.dataset):
            raise ValueError("Resume requires the same world size and training dataset size.")
        self.epoch, self.consumed, self.seed = state['epoch'], state['consumed'], state['seed']
        if not 0 <= self.consumed <= self.num_samples:
            raise ValueError("Invalid consumed-example count in checkpoint.")


class ResumableDataLoader(torch.utils.data.DataLoader):
    """Lightning's public stateful-loader protocol restores before prefetching."""
    def state_dict(self):
        return self.sampler.state_dict()

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state)

    def __iter__(self):
        # Defer worker prefetch until Lightning has called sampler.set_epoch().
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self.sampler.rank = torch.distributed.get_rank()
            if self.sampler.num_replicas != torch.distributed.get_world_size():
                raise ValueError("Configured world size differs from the process group.")
        elif self.sampler.num_replicas != 1:
            raise ValueError("Distributed loader requires an initialized process group.")
        yield from super().__iter__()
