"""
Pure Transformer Architecture for D3-DNA Discrete Diffusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from omegaconf import OmegaConf, DictConfig
import math

from einops import rearrange
from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func

from . import rotary
from .layers import (
    LayerNorm, TimestepEmbedder, LabelEmbedder, #EmbeddingLayer,
    modulate_fused, get_bias_dropout_scale
)


class DDiTBlock(nn.Module):
    """
    Diffusion Transformer Block with attention and feed-forward layers.
    """
    
    def __init__(self, dim: int, n_heads: int, cond_dim: int, 
                 mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout

        # Attention layers
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)

        # Feed-forward layers
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True)
        )
        self.dropout2 = nn.Dropout(dropout)

        # Adaptive layer normalization
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def _get_bias_dropout_scale(self):
        return get_bias_dropout_scale()(self.training)

    def forward(self, x: torch.Tensor, rotary_cos_sin: Tuple[torch.Tensor, torch.Tensor], 
                c: torch.Tensor, seqlens: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_length, dim)
            rotary_cos_sin: Rotary position encoding (cos, sin)
            c: Conditioning tensor (batch_size, cond_dim)
            seqlens: Optional sequence lengths for variable-length attention
            
        Returns:
            Output tensor (batch_size, seq_length, dim)
        """
        batch_size, seq_len = x.shape[0], x.shape[1]
        bias_dropout_scale_fn = self._get_bias_dropout_scale()

        # Adaptive layer normalization modulation
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)

        # Multi-head self-attention
        x_skip = x
        x = modulate_fused(self.norm1(x), shift_msa, scale_msa)

        qkv = self.attn_qkv(x)
        qkv = rearrange(qkv, 'b s (three h d) -> b s three h d', three=3, h=self.n_heads)
        
        # Apply rotary position embedding
        with torch.amp.autocast('cuda', enabled=False):
            cos, sin = rotary_cos_sin
            qkv = rotary.apply_rotary_pos_emb(qkv, cos.to(qkv.dtype), sin.to(qkv.dtype))
        
        qkv = rearrange(qkv, 'b s ... -> (b s) ...')
        
        # Prepare sequence lengths for flash attention
        if seqlens is None:
            cu_seqlens = torch.arange(
                0, (batch_size + 1) * seq_len, step=seq_len,
                dtype=torch.int32, device=x.device
            )
        else:
            cu_seqlens = seqlens.cumsum(-1)
            
        # Flash attention
        x = flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, seq_len, 0., causal=False)
        x = rearrange(x, '(b s) h d -> b s (h d)', b=batch_size)

        # Apply attention output projection with gating
        x = bias_dropout_scale_fn(self.attn_out(x), None, gate_msa, x_skip, self.dropout)

        # Feed-forward network with gating
        x = bias_dropout_scale_fn(
            self.mlp(modulate_fused(self.norm2(x), shift_mlp, scale_mlp)), 
            None, gate_mlp, x, self.dropout
        )
        
        return x
    
class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab_dim, signal_dim=2):
        """
        Mode arg: 0 -> use a learned layer, 1 -> use eigenvectors, 
        2-> add in eigenvectors, 3 -> use pretrained embedding matrix
        """
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        #remove if label embedding is used
        self.signal_embedding = nn.Linear(signal_dim, dim)
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x, y):
        vocab_embed = self.embedding[x] #return only this if label embedding is used
        if y is not None:
            signal_embed = self.signal_embedding(y.to(torch.bf16))
            return torch.add(vocab_embed, signal_embed[:, None, :]) #[:, None, :] extra for deepstarr
        else:
            # For unconditional generation, return only vocab embedding
            return vocab_embed


class DDitFinalLayer(nn.Module):
    """Final output layer for the transformer."""
    
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()

        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        x = modulate_fused(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class TransformerModel(nn.Module):
    """
    Pure Transformer SEDD Model.
    """
    
    def __init__(self, config: DictConfig, vocab_size: int, num_cls: int):
        super().__init__()
        
        if isinstance(config, dict):
            config = OmegaConf.create(config)
            
        self.config = config
        
        # Extract dataset-agnostic parameters from config
        vocab_size = vocab_size
        num_classes = num_cls
        
        # Core components
        self.vocab_embed = EmbeddingLayer(
            dim=config.hidden_size, 
            vocab_dim=vocab_size,
            signal_dim=0, # Placeholder
        )

        self.sigma_map = TimestepEmbedder(config.cond_dim) # Model config is passed
        self.label_embed = LabelEmbedder(num_classes, config.cond_dim) # Will only be used if cfg is True
        self.rotary_emb = rotary.Rotary(config.hidden_size // config.n_heads)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            DDiTBlock(
                dim=config.hidden_size, 
                n_heads=config.n_heads, 
                cond_dim=config.cond_dim,
                dropout=config.dropout
            ) 
            for _ in range(config.n_blocks)
        ])
        
        # Output layer
        self.output_layer = DDitFinalLayer(
            hidden_size=config.hidden_size, 
            out_channels=vocab_size, 
            cond_dim=config.cond_dim
        )
        
        # Model configuration
        #self.scale_by_sigma = getattr(config, 'scale_by_sigma', False)

    def forward(self, indices: torch.Tensor, sigma: torch.Tensor = None, cond: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass through the transformer.
        
        Args:
            indices: Token indices (batch_size, seq_length)
            sigma: Noise level (batch_size,)
            
        Returns:
            Model output (batch_size, seq_length, vocab_size)
        """

        x = self.vocab_embed(indices, None)
        
        # Conditioning
        c = F.silu(self.sigma_map(sigma))
        # Note: label_embed could be added here if needed: + self.label_embed(labels, train)

        # Add label conditioning if provided
        if cond is not None:
            # Pass cond directly, no dropout here since diffusion module handles it
            label_emb = F.silu(self.label_embed(cond))
            if c is not None:
                c = c + label_emb  # Combine timestep and label embeddings
            else: 
                c = label_emb
        
        # Rotary position encoding
        rotary_cos_sin = self.rotary_emb(x)

        # Forward through transformer blocks
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for block in self.blocks:
                x = block(x, rotary_cos_sin, c, seqlens=None)
            x = self.output_layer(x, c)
        
        return x


def create_transformer_model(config: DictConfig, vocab_size, num_cls) -> TransformerModel:
    """
    Factory function to create a transformer model.
    
    Args:
        config: Configuration containing model and dataset parameters
        
    Returns:
        Transformer model instance
    """
    return TransformerModel(config, vocab_size, num_cls)