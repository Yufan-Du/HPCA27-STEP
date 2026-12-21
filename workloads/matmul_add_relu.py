"""Matmul + bias + ReLU: fused linear projection with activation.

Shape: [1, 2048, 4096] @ [4096, 11264] + bias[11264] -> ReLU
Dimensions follow LLaMA-2-7B's FFN (hidden=4096, intermediate=11008 padded to 11264);
LLaMA itself has no bias in its linear layers. The workload is a generic biased
linear + ReLU at LLaMA scale.
"""
import torch
import torch.nn.functional as F


def matmul_add_relu(x: torch.Tensor, W: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Linear projection with bias and ReLU activation.

    Args:
        x: (B, S, K) input activations
        W: (K, N) weight matrix
        bias: (N,) bias vector
    Returns:
        (B, S, N) output
    """
    out = torch.matmul(x, W)  # (1, 2048, 11264)
    out = out + bias          # broadcast add
    return F.relu(out)


ENTRY_POINT = 'matmul_add_relu'

TEST_SHAPES = [
    # LLaMA-2-7B FFN gate_proj: x=[1,2048,4096], W=[4096,11264], bias=[11264]
    # N=11008 padded to 11264 (multiple of 512)
    ((1, 2048, 4096), (4096, 11264), (11264,)),
]


def JAX_BASELINE(x, W, bias):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax
    return jax.nn.relu(x @ W + bias)
