# STEP vs NeuronXCC

| Workload | Correct (max err %) | NeuronXCC (us) | STEP (us) | Speedup |
|---|---|---|---|---|
| RoPE | PASS (0.0103) | 3141.8 | 387.0 | 8.12x |
| LayerNorm | PASS (0.0465) | 559.0 | 60.0 | 9.32x |
| MHA | PASS (0.0101) | 7433.0 | 3740.0 | 1.99x |
| GQA | PASS (0.0003) | 7216.4 | 3269.0 | 2.21x |
| QKV Proj | PASS (0.0481) | 3984.0 | 1439.0 | 2.77x |
| Norm+QKProj | PASS (0.0458) | 3085.3 | 1331.0 | 2.32x |
| QKNorm | PASS (0.0048) | 3300.8 | 2069.0 | 1.60x |
| SwiGLU FFN | PASS (0.0375) | 10370.2 | 7697.0 | 1.35x |
| MatMul+ReLU | PASS (0.0282) | 3289.5 | 2580.0 | 1.28x |
| Mamba SSM | PASS (0.2516) | 88539.3 | 1292.0 | 68.53x |

Geometric-mean speedup over 10 workloads: **3.64x**

Environment:

- date_utc: 2026-12-19
- instance_type: trn2.48xlarge
- neuronx-cc: 2.27.5334.0+f702b353
- torch: 2.9.1
- torch-xla: 2.9.0
- torch-neuronx: 2.9.0.2.15.32035+de43f57c
- ortools: 9.15.6755
- aws-neuronx-runtime-lib: 2.34.10.0-ac18d186d
- aws-neuronx-tools: 2.32.28.0-526c2b7f6
