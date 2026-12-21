"""Mamba SSM block (Mamba-2.8B configuration).

x=[1,256,2560], d_state=16, expand=2, d_inner=5120.
Simplified Mamba: linear projections + selective scan (using step.fuse for recurrence).
The short (d_conv=4) causal conv1d + SiLU path between the input projection and the
SSM scan is approximated by the linear input projection.
L=256 (the scan is unrolled L times at trace time).
Uses float16 (matching default input dtype); the recurrent state h is initialized to match.
"""
import torch
import step


def mamba(x: torch.Tensor, W_in: torch.Tensor, W_out: torch.Tensor,
          A: torch.Tensor, Delta: torch.Tensor, B: torch.Tensor,
          C: torch.Tensor) -> torch.Tensor:
    """Simplified Mamba SSM block.

    Args:
        x: (B, L, D) input — D=2560
        W_in: (D_inner, D) input projection — D_inner=5120
        W_out: (D, D_inner) output projection
        A: (D_inner, N) state matrix — N=16
        Delta: (B, L, D_inner) discretization steps
        B: (B, L, N) input-dependent B
        C: (B, L, N) input-dependent C
    Returns:
        (B, L, D) output
    """
    B_batch, L, D = x.shape
    N = A.shape[1]

    # Input projection (approximates conv1d + SiLU path)
    x_inner = torch.matmul(x, W_in.T)  # (B, L, D_inner)

    # Selective scan with recurrence
    D_inner = x_inner.shape[-1]
    h = torch.zeros(B_batch, D_inner, N, dtype=x.dtype, device=x.device)
    ys = []
    for t in range(L):
        with step.fuse():
            dA_t = torch.exp(Delta[:, t].unsqueeze(-1) * A.unsqueeze(0))
            dBu_t = (Delta[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1)) * x_inner[:, t].unsqueeze(-1)
            h = dA_t * h + dBu_t
            y_t = (C[:, t].unsqueeze(1) * h).sum(dim=-1)
        ys.append(y_t)

    y = torch.stack(ys, dim=1)  # (B, L, D_inner)

    # Output projection
    return torch.matmul(y, W_out.T)  # (B, L, D)


ENTRY_POINT = mamba

# Mamba-2.8B: D=2560, D_inner=5120, N=16
# L=256 (the scan unrolls L times)
TEST_SHAPES = [
    # x, W_in, W_out, A, Delta, B, C
    ((1, 256, 2560), (5120, 2560), (2560, 5120),
     (5120, 16), (1, 256, 5120), (1, 256, 16), (1, 256, 16)),
]


def REFERENCE_FUNC(x, W_in, W_out, A, Delta, B, C):
    """Reference without step.fuse()."""
    B_batch, L, D = x.shape
    N = A.shape[1]
    x_inner = torch.matmul(x, W_in.T)
    D_inner = x_inner.shape[-1]
    h = torch.zeros(B_batch, D_inner, N, dtype=x.dtype, device=x.device)  # match input dtype
    ys = []
    for t in range(L):
        dA_t = torch.exp(Delta[:, t].unsqueeze(-1) * A.unsqueeze(0))
        dBu_t = (Delta[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1)) * x_inner[:, t].unsqueeze(-1)
        h = dA_t * h + dBu_t
        y_t = (C[:, t].unsqueeze(1) * h).sum(dim=-1)
        ys.append(y_t)
    y = torch.stack(ys, dim=1)
    return torch.matmul(y, W_out.T)
