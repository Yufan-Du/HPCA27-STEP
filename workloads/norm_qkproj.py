"""RMSNorm → Q,K dual projection (pre-attention pattern).

x=[1,2048,4096], weight=[4096], W_q=[4096,4096], W_k=[4096,4096].
RMSNorm normalizes input, then Q and K projections share the normalized LHS.
Exercises factored-prologue: normalized output stays in SBUF, feeds both matmuls.
"""
import torch


def norm_qkproj(x: torch.Tensor, weight: torch.Tensor,
                W_q: torch.Tensor, W_k: torch.Tensor) -> torch.Tensor:
    """RMSNorm → Q + K projections.

    Args:
        x: (B, S, D) input hidden states
        weight: (D,) RMSNorm learned scale
        W_q: (D, D) Q projection weight
        W_k: (D, D) K projection weight
    Returns:
        (B, S, D) sum of Q and K projections
    """
    mean_square = torch.mean(x ** 2, dim=-1, keepdim=True)
    rms = torch.sqrt(mean_square + 1e-6)
    normed = (x / rms) * weight
    Q = torch.matmul(normed, W_q.T)
    K = torch.matmul(normed, W_k.T)
    return Q + K


ENTRY_POINT = 'norm_qkproj'

TEST_SHAPES = [
    # LLaMA-2-7B: x=[1,2048,4096], weight=[4096], W_q=[4096,4096], W_k=[4096,4096]
    ((1, 2048, 4096), (4096,), (4096, 4096), (4096, 4096)),
]


def JAX_BASELINE(x, weight, W_q, W_k):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax.numpy as jnp
    rms = jnp.sqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)
    normed = (x / rms) * weight
    return normed @ W_q.T + normed @ W_k.T
