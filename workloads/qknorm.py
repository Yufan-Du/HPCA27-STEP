"""QK Normalization before attention (Chameleon-7B style).

Applies RMSNorm independently to Q and K along head_dim, then scales.
Chameleon-7B: Q=[1,32,2048,128], K=[1,32,2048,128], norm weights=[128] each.
"""
import torch
import math


def qknorm(Q: torch.Tensor, K: torch.Tensor,
           q_weight: torch.Tensor, k_weight: torch.Tensor) -> torch.Tensor:
    """QK normalization: RMSNorm on Q and K, then scaled dot-product.

    Args:
        Q: (B, nH, S, Dh) query tensor
        K: (B, nH, S, Dh) key tensor
        q_weight: (Dh,) learned RMSNorm scale for Q
        k_weight: (Dh,) learned RMSNorm scale for K
    Returns:
        (B, nH, S, S) attention scores (pre-softmax)
    """
    # RMSNorm on Q along head_dim
    q_ms = torch.mean(Q ** 2, dim=-1, keepdim=True)
    q_rms = torch.sqrt(q_ms + 1e-6)
    Q_norm = (Q / q_rms) * q_weight

    # RMSNorm on K along head_dim
    k_ms = torch.mean(K ** 2, dim=-1, keepdim=True)
    k_rms = torch.sqrt(k_ms + 1e-6)
    K_norm = (K / k_rms) * k_weight

    # Scaled dot product
    scale = 1.0 / math.sqrt(float(Q.shape[-1]))
    scores = torch.matmul(Q_norm, K_norm.transpose(-2, -1)) * scale
    return scores


ENTRY_POINT = 'qknorm'

TEST_SHAPES = [
    # Chameleon-7B: B=1, nH=32, S=2048, Dh=128
    ((1, 32, 2048, 128), (1, 32, 2048, 128), (128,), (128,)),
]


def JAX_BASELINE(Q, K, q_weight, k_weight):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax.numpy as jnp
    Q_norm = Q / jnp.sqrt(jnp.mean(Q ** 2, axis=-1, keepdims=True) + 1e-6) * q_weight
    K_norm = K / jnp.sqrt(jnp.mean(K ** 2, axis=-1, keepdims=True) + 1e-6) * k_weight
    scale = 1.0 / math.sqrt(float(Q.shape[-1]))
    return jnp.matmul(Q_norm, jnp.swapaxes(K_norm, -2, -1)) * scale
