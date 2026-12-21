"""LLaMA-2-7B SwiGLU FFN block.

x=[1,2048,4096], gate_proj=[11264,4096], up_proj=[11264,4096], down_proj=[4096,11264].
SwiGLU: silu(x @ gate_proj^T) * (x @ up_proj^T) then down-project.
The LLaMA-2-7B intermediate size 11008 is padded to 11264, a multiple of 512.
"""
import torch
import torch.nn.functional as F


def ffn_block(x: torch.Tensor, W_gate: torch.Tensor,
              W_up: torch.Tensor, W_down: torch.Tensor) -> torch.Tensor:
    """LLaMA SwiGLU FFN.

    Args:
        x: (B, S, D) input hidden states
        W_gate: (I, D) gate projection weight
        W_up: (I, D) up projection weight
        W_down: (D, I) down projection weight
    Returns:
        (B, S, D) output
    """
    gate = torch.matmul(x, W_gate.T)   # (1, 2048, 11264)
    up = torch.matmul(x, W_up.T)       # (1, 2048, 11264)
    hidden = F.silu(gate) * up          # SwiGLU gating
    return torch.matmul(hidden, W_down.T)  # (1, 2048, 4096)


ENTRY_POINT = 'ffn_block'

TEST_SHAPES = [
    # LLaMA-2-7B: D=4096, I=11008 padded to 11264 (multiple of 512)
    ((1, 2048, 4096), (11264, 4096), (11264, 4096), (4096, 11264)),
]


def JAX_BASELINE(x, W_gate, W_up, W_down):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax
    hidden = jax.nn.silu(x @ W_gate.T) * (x @ W_up.T)
    return hidden @ W_down.T
