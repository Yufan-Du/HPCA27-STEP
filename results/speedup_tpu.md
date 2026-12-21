# STEP vs XLA on TPU v6e

| Workload | Correct (max err %) | XLA (us) | STEP (us) | Speedup |
|---|---|---|---|---|
| RoPE | PASS (0.0477) | 336.0 | 288.2 | 1.17x |
| LayerNorm | PASS (0.2939) | 165.2 | 163.7 | 1.01x |
| MHA | PASS (0.0766) | 626.2 | 307.5 | 2.04x |
| GQA | PASS (0.0039) | 595.0 | 376.2 | 1.58x |
| QKV Proj | PASS (0.3214) | 453.7 | 256.1 | 1.77x |
| Norm+QKProj | PASS (0.4517) | 366.2 | 317.2 | 1.15x |
| QKNorm | PASS (0.0387) | 376.4 | 357.0 | 1.05x |
| SwiGLU FFN | PASS (0.3442) | 1058.5 | 862.0 | 1.23x |
| MatMul+ReLU | PASS (0.2258) | 415.0 | 397.6 | 1.04x |

Geometric-mean speedup over 9 workloads: **1.30x**

Environment:

- date_utc: 2026-12-21
- accelerator: TPU v6 lite x1
- jax: 0.12.2
- jaxlib: 0.12.2
- libtpu: 0.0.55
- torch: 2.16.0+cpu
- ortools: 9.15.6755
