"""LayerNorm (GPT-2 Medium configuration).

x=[1,1024,1024], weight=[1024], bias=[1024].
Standard LayerNorm as used in GPT-2 Medium (hidden_dim=1024, seq_len=1024).
Written with MEAN, SUB, MUL, SQRT, ADD, DIV.
Unlike RMSNorm (used in LLaMA), LayerNorm subtracts the mean and includes a bias term.
"""
import torch


def layernorm(x: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor) -> torch.Tensor:
    """LayerNorm (GPT-2 Medium).

    Args:
        x: (B, S, D) input hidden states — D=1024
        weight: (D,) learned scale parameter (gamma)
        bias: (D,) learned shift parameter (beta)
    Returns:
        (B, S, D) normalized output
    """
    eps = 1e-5
    mean = x.mean(dim=-1, keepdim=True)          # (B, S, 1)
    centered = x - mean                           # (B, S, D)
    var = (centered * centered).mean(dim=-1, keepdim=True)  # (B, S, 1)
    normalized = centered / torch.sqrt(var + eps) # (B, S, D)
    return normalized * weight + bias             # scale + shift


ENTRY_POINT = 'layernorm'

TEST_SHAPES = [
    # GPT-2 Medium: x=[1,1024,1024], weight=[1024], bias=[1024]
    ((1, 1024, 1024), (1024,), (1024,)),
]


def JAX_BASELINE(x, weight, bias):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax.numpy as jnp
    mean = jnp.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    var = jnp.mean(centered * centered, axis=-1, keepdims=True)
    return centered / jnp.sqrt(var + 1e-5) * weight + bias
