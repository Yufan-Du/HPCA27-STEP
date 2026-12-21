"""Multi-head Q/K/V projection: 3 parallel matmuls with shared input.

x @ W_Q, x @ W_K, x @ W_V — shared input, 3 output projections.
Shapes: x=[1,2048,4096], W_Q=[4096,4096], W_K=[4096,4096], W_V=[4096,4096].
This is the projection stage before attention (LLaMA-2-7B scale).
"""
import torch


def mha_qkv_proj(x: torch.Tensor, W_Q: torch.Tensor,
                 W_K: torch.Tensor, W_V: torch.Tensor) -> torch.Tensor:
    """Multi-head Q/K/V projection.

    Args:
        x: (B, S, D) input hidden states
        W_Q: (D, D) query projection weight
        W_K: (D, D) key projection weight
        W_V: (D, D) value projection weight
    Returns:
        (B, S, D) sum of Q+K+V projections (single output)
    """
    Q = x @ W_Q.T
    K = x @ W_K.T
    V = x @ W_V.T
    return Q + K + V


ENTRY_POINT = 'mha_qkv_proj'

TEST_SHAPES = [
    # LLaMA-2-7B: x=[1,2048,4096], W_Q=W_K=W_V=[4096,4096]
    ((1, 2048, 4096), (4096, 4096), (4096, 4096), (4096, 4096)),
]


def JAX_BASELINE(x, W_Q, W_K, W_V):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    return x @ W_Q.T + x @ W_K.T + x @ W_V.T
