"""Dense attention core: Q*K^T -> scale -> softmax -> *V.

LLaMA-2-7B prefill: Q=K=V=[1,32,2048,128].
This is the inner attention computation without projections or RoPE.
Uses causal mask for autoregressive prefill.
"""
import torch
import math
import step


def attention_core(Q: torch.Tensor, K: torch.Tensor,
                   V: torch.Tensor) -> torch.Tensor:
    """Scaled dot-product attention with causal mask.

    Args:
        Q: (B, nH, S, Dh) query
        K: (B, nH, S, Dh) key
        V: (B, nH, S, Dh) value
    Returns:
        (B, nH, S, Dh) attention output
    """
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    with step.causal_mask():
        attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V)


ENTRY_POINT = attention_core

TEST_SHAPES = [
    # LLaMA-2-7B prefill: B=1, nH=32, S=2048, Dh=128
    ((1, 32, 2048, 128), (1, 32, 2048, 128), (1, 32, 2048, 128)),
]

COMPILER_INTENTS = {
    'numerical': {
        'stability': 'online',
    }
}


def REFERENCE_FUNC(Q, K, V):
    """Reference without causal_mask context manager."""
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    S = scores.shape[-1]
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool, device=scores.device), diagonal=1)
    scores.masked_fill_(mask, float('-inf'))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V)


def JAX_BASELINE(Q, K, V):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax
    import jax.numpy as jnp
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = jnp.matmul(Q, jnp.swapaxes(K, -2, -1)) * scale
    S = scores.shape[-1]
    mask = jnp.triu(jnp.ones((S, S), dtype=jnp.bool_), k=1)
    scores = jnp.where(mask, -jnp.inf, scores)
    attn = jax.nn.softmax(scores, axis=-1)
    return jnp.matmul(attn, V)
