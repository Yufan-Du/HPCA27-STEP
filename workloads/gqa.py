"""Grouped-Query Attention (LLaMA-3 8B configuration).

Q=[1,32,2048,128], K=[1,8,2048,128], V=[1,8,2048,128].
32 query heads, 8 KV heads (4:1 ratio). Uses repeat_interleave for KV expansion.
No causal mask.
"""
import torch
import math


def gqa(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Grouped-query attention (no causal mask).

    Args:
        Q: (B, nH, S, Dh) query -- 32 heads
        K: (B, nKV, S, Dh) key -- 8 heads
        V: (B, nKV, S, Dh) value -- 8 heads
    Returns:
        (B, nH, S, Dh) attention output
    """
    nH = Q.shape[1]    # 32
    nKV = K.shape[1]   # 8
    R = nH // nKV       # 4

    # Expand KV heads to match Q heads
    K_exp = K.repeat_interleave(R, dim=1)  # (B, 32, S, Dh)
    V_exp = V.repeat_interleave(R, dim=1)  # (B, 32, S, Dh)

    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K_exp.transpose(-2, -1)) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V_exp)


ENTRY_POINT = gqa

TEST_SHAPES = [
    # LLaMA-3 8B: B=1, nH=32, nKV=8, S=2048, Dh=128
    ((1, 32, 2048, 128), (1, 8, 2048, 128), (1, 8, 2048, 128)),
]

NO_BATCH_COLLAPSE = True

COMPILER_INTENTS = {
    'numerical': {
        'stability': 'online',
    }
}


def REFERENCE_FUNC(Q, K, V):
    """Reference implementation (no context managers)."""
    nH = Q.shape[1]
    nKV = K.shape[1]
    R = nH // nKV
    K_exp = K.repeat_interleave(R, dim=1)
    V_exp = V.repeat_interleave(R, dim=1)
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K_exp.transpose(-2, -1)) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V_exp)


def _gqa_dense(Q, K, V):
    """Baseline for the Neuron compiler path: expands KV heads with expand instead of repeat_interleave."""
    B, nH, S, Dh = Q.shape
    nKV = K.shape[1]
    R = nH // nKV
    # expand is a view (no copy), contiguous materializes for matmul
    K_exp = K.unsqueeze(2).expand(B, nKV, R, S, Dh).reshape(B, nH, S, Dh).contiguous()
    V_exp = V.unsqueeze(2).expand(B, nKV, R, S, Dh).reshape(B, nH, S, Dh).contiguous()
    scale = 1.0 / math.sqrt(Dh)
    scores = torch.matmul(Q, K_exp.transpose(-2, -1)) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V_exp)


DENSE_BASELINE = _gqa_dense


def JAX_BASELINE(Q, K, V):
    """The same computation in JAX, compiled by XLA (TPU baseline)."""
    import jax
    import jax.numpy as jnp
    R = Q.shape[1] // K.shape[1]
    K_exp = jnp.repeat(K, R, axis=1)
    V_exp = jnp.repeat(V, R, axis=1)
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = jnp.matmul(Q, jnp.swapaxes(K_exp, -2, -1)) * scale
    attn = jax.nn.softmax(scores, axis=-1)
    return jnp.matmul(attn, V_exp)
