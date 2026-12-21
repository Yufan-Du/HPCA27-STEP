"""RoPE (Rotary Position Embeddings) on Q and K tensors.

LLaMA-2-7B prefill: Q=[1,32,2048,128], K=[1,32,2048,128], cos/sin=[2048,128].
Split-half rotation: standard implementation used across LLaMA family.
"""
import torch


def rope(Q: torch.Tensor, K: torch.Tensor,
         sin: torch.Tensor, cos: torch.Tensor):
    """Split-half RoPE applied to both Q and K.

    Args:
        Q: (batch, heads, seq, head_dim) query tensor
        K: (batch, heads, seq, head_dim) key tensor
        sin: (seq, head_dim) position sin table
        cos: (seq, head_dim) position cos table
    Returns:
        (Q_out, K_out) rotated tensors
    """
    D = Q.shape[-1]
    half = D // 2
    # Q rotation
    Q1 = Q[..., :half]
    Q2 = Q[..., half:]
    Q_rot = torch.cat([-Q2, Q1], dim=-1)
    Q_out = Q * cos + Q_rot * sin
    # K rotation
    K1 = K[..., :half]
    K2 = K[..., half:]
    K_rot = torch.cat([-K2, K1], dim=-1)
    K_out = K * cos + K_rot * sin
    return Q_out, K_out


ENTRY_POINT = 'rope'

TEST_SHAPES = [
    # LLaMA-2-7B prefill: batch=1, heads=32, seq=2048, head_dim=128
    ((1, 32, 2048, 128), (1, 32, 2048, 128), (2048, 128), (2048, 128)),
]


def JAX_BASELINE(Q, K, sin, cos):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax.numpy as jnp
    half = Q.shape[-1] // 2
    Q_rot = jnp.concatenate([-Q[..., half:], Q[..., :half]], axis=-1)
    K_rot = jnp.concatenate([-K[..., half:], K[..., :half]], axis=-1)
    return Q * cos + Q_rot * sin, K * cos + K_rot * sin
