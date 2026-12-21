# Latency estimation accuracy

Spearman per workload where it has at least 5 kernels.

| Workload | Kernels | Spearman | Median abs err |
|---|---|---|---|
| RoPE | 1 | - | 8.1% |
| LayerNorm | 1 | - | 36.9% |
| MHA | 1 | - | 35.5% |
| GQA | 1 | - | 41.3% |
| QKV Proj | 16 | 0.853 | 10.4% |
| Norm+QKProj | 19 | 0.963 | 5.5% |
| QKNorm | 5 | 0.700 | 0.8% |
| SwiGLU FFN | 14 | 0.675 | 4.3% |
| MatMul+ReLU | 19 | 0.989 | 2.2% |
| Mamba SSM | 18 | 0.752 | 15.8% |
| Pooled | 95 | 0.971 | 6.2% |

Environment:

- date_utc: 2026-12-20
- instance_type: trn2.48xlarge
- neuronx-cc: 2.0.260498.0a0+15be4ee3
- torch: 2.11.0
- torch-xla: 2.11.0
- torch-neuronx: 2.11.3.0.19138+4dee388.dev
- ortools: 9.15.6755
- aws-neuronx-runtime-lib: 2.34.10.0-ac18d186d
- aws-neuronx-tools: 2.32.28.0-526c2b7f6
- sampling seed: 0
